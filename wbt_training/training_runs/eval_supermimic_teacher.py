"""Gate 3: Zero-shot IsaacSim Sim2Sim evaluation of a SuperMimic v6 terrain-field teacher.

Evaluates a frozen SuperMimic v6 checkpoint inside the exact IsaacSim PhysX
environment used by ``g1_wbt_terrain_warp_distill_supermimic`` (implicit PD,
``action_scale=1.0``, ``torso_link`` anchor, pelvis ``height_scanner``,
``PhpMotionCommand`` skill-balanced sampling, and ``SuperMimicTeacherAdapter``).

Usage::

    python -m wbt_training.training_runs.eval_supermimic_teacher \\
        --checkpoint /abs/path/to/ckpt_080000.pt \\
        --registry file:///.../motions-low-step,file:///.../motions-high-step,... \\
        --num-envs 64 --max-eval-steps 1500
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

import torch
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.config_types.randomization import RandomizationManagerCfg
from holosoma.config_values.logger import disabled as disabled_logger
from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment
from loguru import logger

from wbt_training.config_values.depth_distillation import (
    g1_29dof_wbt_terrain_distill_command,
    wbt_distill_teacher_obs,
)
from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale
from wbt_training.utils.checkpoint import apply_preprocess_hook
from wbt_training.utils.isaacsim_clock import use_php_isaacsim
from wbt_training.utils.registry import RegistryResolver
from wbt_training.utils.supermimic_teacher import (
    SuperMimicTeacherAdapter,
    load_supermimic_v6_checkpoint,
)
from wbt_training.utils.video_helper import (
    ensure_recording_started,
    finalize_recorded_video,
    with_headless_video,
)


def _build_eval_config(args: argparse.Namespace):
    registries = RegistryResolver().resolve(args.registry)
    skill_labels = [r.directory.name for r in registries]

    cfg = dataclasses.replace(
        g1_wbt_terrain_ref_noscale,
        logger=disabled_logger,
        training=dataclasses.replace(
            g1_wbt_terrain_ref_noscale.training,
            num_envs=args.num_envs,
            headless=args.headless,
            seed=args.seed,
            registry_name=",".join(r.reference for r in registries),
            preprocess_hook_kwargs=json.dumps(
                {
                    "add_onpath_obstacle": not args.no_obstacles,
                    "num_variants": args.num_variants,
                    "obstacle_seed": args.seed,
                    "add_mesh_noise": not args.raw_terrain,
                    "yaw_noise_rad": args.yaw_noise_rad,
                }
            ),
        ),
        terrain=dataclasses.replace(
            g1_wbt_terrain_ref_noscale.terrain,
            terrain_term=dataclasses.replace(
                g1_wbt_terrain_ref_noscale.terrain.terrain_term,
                spawn=dataclasses.replace(
                    g1_wbt_terrain_ref_noscale.terrain.terrain_term.spawn,
                    randomize_tiles=True,
                ),
            ),
        ),
        command=g1_29dof_wbt_terrain_distill_command,
        observation=ObservationManagerCfg(
            groups={"teacher_obs": wbt_distill_teacher_obs}
        ),
    )

    if args.disable_dr:
        # Clean deterministic Sim2Sim check: disable pushes/DR and initial pose noise.
        mc_term = cfg.command.setup_terms["motion_command"]
        mc_params = dict(mc_term.params)
        mc_cfg = mc_params["motion_config"]
        mc_cfg = dataclasses.replace(
            mc_cfg,
            noise_to_initial_pose=dataclasses.replace(
                mc_cfg.noise_to_initial_pose, overall_noise_scale=0.0
            ),
        )
        mc_params["motion_config"] = mc_cfg
        cfg = dataclasses.replace(
            cfg,
            command=dataclasses.replace(
                cfg.command,
                setup_terms={
                    **cfg.command.setup_terms,
                    "motion_command": dataclasses.replace(mc_term, params=mc_params),
                },
            ),
            randomization=RandomizationManagerCfg(
                setup_terms={}, reset_terms={}, step_terms={}
            ),
        )

    cfg = use_php_isaacsim(cfg)
    cfg = apply_preprocess_hook(cfg)
    return cfg, skill_labels


def _log_sim2sim_sanity(env, adapter: SuperMimicTeacherAdapter) -> None:
    """Verify ray-grid ordering, sensor mount height, and unit action scale at startup."""
    scales = getattr(env, "action_scales", None)
    if scales is not None:
        s_min, s_max = float(scales.min().item()), float(scales.max().item())
        logger.info(f"[Gate3 sanity] env.action_scales range: [{s_min:.4f}, {s_max:.4f}]")
        if abs(s_min - 1.0) > 1e-5 or abs(s_max - 1.0) > 1e-5:
            raise RuntimeError(
                f"Expected unit action_scales == 1.0 for SuperMimic v6, got [{s_min}, {s_max}]"
            )

    sensor = env.simulator.scene.sensors.get("height_scanner")
    if sensor is not None:
        pos_w = sensor.data.pos_w[0].detach().cpu().tolist()
        root_p = env.simulator.robot_root_states[0, :3].detach().cpu().tolist()
        logger.info(
            f"[Gate3 sanity] height_scanner.pos_w[0]={pos_w} vs pelvis root_pos[0]={root_p}"
        )
        ray_starts = getattr(sensor, "ray_starts", None)
        if ray_starts is not None:
            rs = ray_starts[0].detach().cpu()
            logger.info(
                f"[Gate3 sanity] ray_starts shape={tuple(rs.shape)}, "
                f"r[0]={rs[0].tolist()}, r[1]={rs[1].tolist()}, "
                f"r[16]={rs[16].tolist()}, r[17]={rs[17].tolist()}, r[-1]={rs[-1].tolist()}"
            )
    logger.info(
        f"[Gate3 sanity] teacher_obs dim={adapter.layout.total_dim}, "
        f"routing_col={adapter.layout.routing_column}, "
        f"root_body_raw_idx={adapter.root_body_raw_idx}, "
        f"default_dof_pos[:6]={adapter.default_dof_pos[:6].detach().cpu().tolist()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="SuperMimic v6 .pt checkpoint")
    parser.add_argument(
        "--registry",
        required=True,
        help="Comma-separated file:///abs/bundle directories",
    )
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--max-eval-steps", type=int, default=1500)
    parser.add_argument("--num-variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--disable-dr",
        action="store_true",
        help="Disable pushes, DR, and init pose noise for clean Sim2Sim baseline",
    )
    parser.add_argument(
        "--no-obstacles",
        action="store_true",
        help="Skip add_onpath_obstacle vertex-noise generation",
    )
    parser.add_argument(
        "--raw-terrain",
        action="store_true",
        help="Build exact unperturbed box meshes (no yaw spin or +-7cm vertex noise)",
    )
    parser.add_argument(
        "--yaw-noise-rad",
        type=float,
        default=None,
        help="Symmetric on-path obstacle yaw noise half-range in rad when mesh noise is enabled (default: None -> legacy +-pi; 0.35 -> paper +-20 deg)",
    )
    parser.add_argument(
        "--headless",
        type=lambda x: str(x).lower() not in ("0", "false", "no"),
        default=True,
    )
    parser.add_argument("--output", default="", help="Optional JSON summary output path")
    parser.add_argument(
        "--record-video",
        default="",
        help="Optional output .mp4 path for headless IsaacSim video capture of env 0",
    )
    args = parser.parse_args()
    # Prevent IsaacLab's AppLauncher parser from seeing our CLI flags (e.g. --headless True).
    sys.argv = [sys.argv[0]]

    logger.info(
        f"[Gate3] Building eval config & terrain meshes "
        f"(num_envs={args.num_envs}, num_variants={args.num_variants}, "
        f"yaw_noise_rad={args.yaw_noise_rad}, raw_terrain={args.raw_terrain})..."
    )
    cfg, skill_labels = _build_eval_config(args)
    video_tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="php_teacher_video_")
        if args.record_video
        else None
    )
    if video_tmp_ctx is not None:
        cfg = with_headless_video(cfg, video_tmp_ctx.name)
    logger.info(
        f"[Gate3] Config ready for {len(skill_labels)} skills {skill_labels}; "
        f"booting IsaacSim..."
    )
    env, device, simulation_app = setup_simulation_environment(cfg)
    logger.info(f"[Gate3] IsaacSim ready on {device}; loading checkpoint {args.checkpoint}...")

    try:
        # Reset before building the adapter so sensor and command buffers are populated.
        obs_dict = env.reset_all()
        if video_tmp_ctx is not None:
            ensure_recording_started(env)
        policy, ckpt_cfg = load_supermimic_v6_checkpoint(args.checkpoint, device)
        adapter = SuperMimicTeacherAdapter(
            env,
            group_name="teacher_obs",
            require_routing=True,
            hist=policy.hist,
            goal_frames=policy.goal_frames,
            device=device,
        )
        adapter.reset(None)
        _log_sim2sim_sanity(env, adapter)

        cmd = env.command_manager.get_state("motion_command")
        num_skills = len(skill_labels)
        num_envs = env.num_envs

        stats = {
            i: {
                "skill": skill_labels[i],
                "steps": 0,
                "lost_steps": 0,
                "clip_completions": 0,
                "timeouts": 0,
                "failures": 0,
                "early_failures_le5": 0,
                "reward_sum": 0.0,
            }
            for i in range(num_skills)
        }

        scan_min = float("inf")
        scan_max = float("-inf")
        scan_nonfinite = 0

        ep_age = torch.zeros(num_envs, dtype=torch.long, device=device)

        with torch.inference_mode():
            for step in range(args.max_eval_steps):
                teacher_obs = obs_dict["teacher_obs"].to(device)
                ts_clamped = cmd.time_steps.clamp(0, cmd.motion.time_step_total - 1)
                cur_skill = cmd.motion.motion_idxs[ts_clamped].long()

                raw_frame, routing = adapter.extract_frame_and_routing(teacher_obs)
                raw_scan = teacher_obs.index_select(
                    1, adapter.layout.gather_indices[160:]
                )
                scan_nonfinite += int((~torch.isfinite(raw_scan)).sum().item())
                finite_scan = raw_scan[torch.isfinite(raw_scan)]
                if finite_scan.numel() > 0:
                    scan_min = min(scan_min, float(finite_scan.min().item()))
                    scan_max = max(scan_max, float(finite_scan.max().item()))

                actions = adapter.act(policy, teacher_obs)
                next_obs, rewards, dones, infos = env.step({"actions": actions})
                rewards = rewards.to(device)
                dones = dones.to(device).bool()
                ep_age += 1
                time_outs = infos.get("time_outs")
                if time_outs is None:
                    time_outs = torch.zeros_like(dones)
                else:
                    time_outs = time_outs.to(device).bool()
                failures = dones & ~time_outs
                early_fail = failures & (ep_age <= 5)
                clip_done = getattr(cmd, "motion_end_reset", torch.zeros_like(dones)).to(
                    device
                ).bool() & ~failures
                lost = (routing < 0.0) if routing is not None else torch.zeros_like(dones)

                for i in range(num_skills):
                    m = cur_skill == i
                    if m.any():
                        s = stats[i]
                        s["steps"] += int(m.sum().item())
                        s["lost_steps"] += int((m & lost).sum().item())
                        s["clip_completions"] += int((m & clip_done).sum().item())
                        s["timeouts"] += int((m & dones & time_outs).sum().item())
                        s["failures"] += int((m & failures).sum().item())
                        s["early_failures_le5"] += int((m & early_fail).sum().item())
                        s["reward_sum"] += float(rewards[m].sum().item())

                ep_age = torch.where(dones | clip_done, torch.zeros_like(ep_age), ep_age)
                adapter.reset(dones)
                obs_dict = next_obs

                if (step + 1) % 300 == 0:
                    tot_fail = sum(s["failures"] for s in stats.values())
                    tot_ok = sum(
                        s["timeouts"] + s["clip_completions"] for s in stats.values()
                    )
                    tot_steps = sum(s["steps"] for s in stats.values())
                    tot_lost = sum(s["lost_steps"] for s in stats.values())
                    logger.info(
                        f"[Gate3 step {step + 1}/{args.max_eval_steps}] "
                        f"ok={tot_ok} fail={tot_fail} "
                        f"lost_frac={tot_lost / max(tot_steps, 1):.4f}"
                    )

        summary_skills = {}
        total_steps = total_lost = total_ok = total_fail = total_timeouts = total_clips = 0
        total_reward = 0.0
        for i in range(num_skills):
            s = stats[i]
            ok = s["timeouts"] + s["clip_completions"]
            events = ok + s["failures"]
            ep_total = s["timeouts"] + s["failures"]
            summary_skills[s["skill"]] = {
                "steps": s["steps"],
                "clip_completions": s["clip_completions"],
                "timeouts": s["timeouts"],
                "failures": s["failures"],
                "early_failures_le5": s["early_failures_le5"],
                "event_success_rate": ok / events if events > 0 else 1.0,
                "episode_non_fail_rate": (
                    s["timeouts"] / ep_total if ep_total > 0 else 1.0
                ),
                "mean_steps_per_failure": (
                    s["steps"] / s["failures"] if s["failures"] > 0 else None
                ),
                "which_motion_lost_frac": s["lost_steps"] / max(s["steps"], 1),
                "mean_step_reward": s["reward_sum"] / max(s["steps"], 1),
            }
            total_steps += s["steps"]
            total_lost += s["lost_steps"]
            total_ok += ok
            total_fail += s["failures"]
            total_timeouts += s["timeouts"]
            total_clips += s["clip_completions"]
            total_reward += s["reward_sum"]

        total_events = total_ok + total_fail
        total_ep = total_timeouts + total_fail
        report = {
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_format": ckpt_cfg.get("format"),
            "checkpoint_skills": ckpt_cfg.get("skills"),
            "eval_registries": skill_labels,
            "num_envs": num_envs,
            "max_eval_steps": args.max_eval_steps,
            "num_variants": args.num_variants,
            "disable_dr": args.disable_dr,
            "raw_terrain": args.raw_terrain,
            "height_scan_diagnostics": {
                "min": scan_min,
                "max": scan_max,
                "nonfinite_rays": scan_nonfinite,
            },
            "overall": {
                "steps": total_steps,
                "clip_completions": total_clips,
                "timeouts": total_timeouts,
                "failures": total_fail,
                "event_success_rate": (
                    total_ok / total_events if total_events > 0 else 1.0
                ),
                "episode_non_fail_rate": (
                    total_timeouts / total_ep if total_ep > 0 else 1.0
                ),
                "which_motion_lost_frac": total_lost / max(total_steps, 1),
                "mean_step_reward": total_reward / max(total_steps, 1),
            },
            "per_skill": summary_skills,
        }

        print("\n=== GATE 3 ISAACSIM ZERO-SHOT SIM2SIM REPORT ===")
        print(json.dumps(report, indent=2))
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2) + "\n")
            logger.info(f"Saved Gate 3 report to {out_path}")
        if video_tmp_ctx is not None:
            finalize_recorded_video(env, video_tmp_ctx.name, args.record_video)
    finally:
        if video_tmp_ctx is not None:
            video_tmp_ctx.cleanup()
        if simulation_app:
            close_simulation_app(simulation_app)


if __name__ == "__main__":
    main()
