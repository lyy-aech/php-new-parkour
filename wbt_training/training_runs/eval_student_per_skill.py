"""In-distribution per-skill IsaacSim evaluation for distilled depth students.

Evaluates a distilled depth student checkpoint across all training skill
registries inside the exact Gate 3 / training-distribution IsaacSim environment
(onboard D435i 58x87 Warp depth + proprioception + 15D vel_cmd, deterministic
``act_inference``, strict 1.0x ``bad_tracking`` without curriculum relaxation)
and reports per-skill completion, failure, and tracking metrics.

Usage::

    python -m wbt_training.training_runs.eval_student_per_skill \\
        --checkpoint /abs/path/to/model_10000.pt \\
        --num-envs 64 --max-eval-steps 1500 \\
        --output logs/eval_student_per_skill_10k.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.config_types.randomization import RandomizationManagerCfg
from holosoma.config_values.logger import disabled as disabled_logger
from holosoma.utils.eval_utils import CheckpointConfig
from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment
from loguru import logger

from wbt_training.training_runs.eval_parkour_course import _load_student_inference_policy
from wbt_training.utils.checkpoint import (
    apply_preprocess_hook,
    load_saved_experiment_config,
    resolve_checkpoint_reference,
)
from wbt_training.utils.isaacsim_clock import use_php_isaacsim
from wbt_training.utils.registry import RegistryResolver
from wbt_training.utils.video_helper import (
    ensure_recording_started,
    finalize_recorded_video,
    with_headless_video,
)


def _build_per_skill_eval_config(
    saved_cfg: Any, args: argparse.Namespace
) -> tuple[Any, list[str]]:
    registry_str = args.registry or saved_cfg.training.registry_name
    if not registry_str:
        raise ValueError("No registry provided and checkpoint has empty registry_name")
    registries = RegistryResolver().resolve(registry_str)
    skill_labels = [r.directory.name for r in registries]

    eval_cfg = saved_cfg.get_eval_config()

    # Keep only student-facing observation groups (actor_obs + depth_camera).
    actor_group = eval_cfg.observation.groups["actor_obs"]
    actor_group = dataclasses.replace(
        actor_group, enable_noise=not args.disable_obs_noise
    )
    depth_group = eval_cfg.observation.groups["depth_camera"]
    obs_cfg = ObservationManagerCfg(
        groups={"actor_obs": actor_group, "depth_camera": depth_group}
    )

    # Disable PPO residual gate bookkeeping and optionally initial pose noise.
    mc_term = eval_cfg.command.setup_terms["motion_command"]
    mc_params = dict(mc_term.params)
    mc_params["ppo_gate_enabled"] = False
    if args.disable_dr:
        mc_cfg = mc_params["motion_config"]
        if isinstance(mc_cfg, dict):
            noise_cfg = mc_cfg.get("noise_to_initial_pose")
            if isinstance(noise_cfg, dict):
                noise_cfg = {**noise_cfg, "overall_noise_scale": 0.0}
            elif noise_cfg is not None:
                noise_cfg = dataclasses.replace(noise_cfg, overall_noise_scale=0.0)
            mc_cfg = {
                **mc_cfg,
                **({"noise_to_initial_pose": noise_cfg} if noise_cfg is not None else {}),
            }
        else:
            mc_cfg = dataclasses.replace(
                mc_cfg,
                noise_to_initial_pose=dataclasses.replace(
                    mc_cfg.noise_to_initial_pose, overall_noise_scale=0.0
                ),
            )
        mc_params["motion_config"] = mc_cfg
    cmd_cfg = dataclasses.replace(
        eval_cfg.command,
        setup_terms={
            **eval_cfg.command.setup_terms,
            "motion_command": dataclasses.replace(mc_term, params=mc_params),
        },
    )

    # Drop relax_termination so bad_tracking stays at strict 1.0x (0.5 m),
    # while keeping average_episode_tracker required by WholeBodyTrackingManager.
    cur_cfg = eval_cfg.curriculum
    if cur_cfg is not None and "relax_termination" in cur_cfg.step_terms:
        cur_cfg = dataclasses.replace(
            cur_cfg,
            step_terms={
                k: v for k, v in cur_cfg.step_terms.items() if k != "relax_termination"
            },
        )

    rand_cfg = (
        RandomizationManagerCfg(setup_terms={}, reset_terms={}, step_terms={})
        if args.disable_dr
        else eval_cfg.randomization
    )

    hook_kwargs: dict[str, Any] = {
        "add_onpath_obstacle": not args.no_obstacles,
        "num_variants": args.num_variants,
        "obstacle_seed": args.seed,
        "add_mesh_noise": not args.raw_terrain,
        "yaw_noise_rad": args.yaw_noise_rad,
    }

    cfg = dataclasses.replace(
        eval_cfg,
        logger=disabled_logger,
        training=dataclasses.replace(
            eval_cfg.training,
            num_envs=args.num_envs,
            headless=args.headless,
            seed=args.seed,
            registry_name=",".join(r.reference for r in registries),
            preprocess_hook=saved_cfg.training.preprocess_hook
            or "wbt_training.config_values.terrain:apply_terrain_preprocess",
            preprocess_hook_kwargs=json.dumps(hook_kwargs),
        ),
        simulator=dataclasses.replace(
            eval_cfg.simulator,
            config=dataclasses.replace(
                eval_cfg.simulator.config,
                sim=dataclasses.replace(
                    eval_cfg.simulator.config.sim,
                    max_episode_length_s=float(args.max_episode_s),
                ),
            ),
        ),
        terrain=dataclasses.replace(
            eval_cfg.terrain,
            terrain_term=dataclasses.replace(
                eval_cfg.terrain.terrain_term,
                spawn=dataclasses.replace(
                    eval_cfg.terrain.terrain_term.spawn,
                    randomize_tiles=True,
                ),
            ),
        ),
        command=cmd_cfg,
        observation=obs_cfg,
        curriculum=cur_cfg,
        randomization=rand_cfg,
    )
    cfg = use_php_isaacsim(cfg)
    cfg = apply_preprocess_hook(cfg)
    return cfg, skill_labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Distilled student .pt checkpoint")
    parser.add_argument(
        "--registry",
        default="",
        help="Optional comma-separated file:///abs/bundle directories (defaults to checkpoint's registry_name)",
    )
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--max-eval-steps", type=int, default=1500)
    parser.add_argument("--max-episode-s", type=float, default=10.0)
    parser.add_argument("--num-variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--yaw-noise-rad", type=float, default=0.35)
    parser.add_argument("--disable-dr", action="store_true")
    parser.add_argument("--disable-obs-noise", action="store_true")
    parser.add_argument("--no-obstacles", action="store_true")
    parser.add_argument("--raw-terrain", action="store_true")
    parser.add_argument(
        "--headless",
        type=lambda x: str(x).lower() not in ("0", "false", "no"),
        default=True,
    )
    parser.add_argument("--output", default="", help="Optional JSON report path")
    parser.add_argument(
        "--record-video",
        default="",
        help="Optional output .mp4 path for headless IsaacSim video capture of env 0",
    )
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]

    ckpt_ref = resolve_checkpoint_reference(args.checkpoint)
    saved_cfg, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=ckpt_ref))

    logger.info(
        f"[StudentPerSkill] Building 5-skill training-distribution eval config "
        f"(num_envs={args.num_envs}, num_variants={args.num_variants}, "
        f"yaw_noise_rad={args.yaw_noise_rad}, disable_dr={args.disable_dr})..."
    )
    cfg, skill_labels = _build_per_skill_eval_config(saved_cfg, args)
    video_tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="php_student_video_")
        if args.record_video
        else None
    )
    if video_tmp_ctx is not None:
        cfg = with_headless_video(cfg, video_tmp_ctx.name)
    logger.info(
        f"[StudentPerSkill] Config ready for {len(skill_labels)} skills {skill_labels}; "
        f"booting IsaacSim..."
    )
    env, device, simulation_app = setup_simulation_environment(cfg)
    logger.info(f"[StudentPerSkill] IsaacSim ready on {device}; loading student checkpoint...")

    try:
        obs_dict = env.reset_all()
        if video_tmp_ctx is not None:
            ensure_recording_started(env)
        actor_obs_dim = int(obs_dict["actor_obs"].shape[-1])
        policy, ckpt_iter = _load_student_inference_policy(
            saved_cfg,
            str(ckpt_ref),
            actor_obs_dim,
            int(env.robot_config.actions_dim),
            device,
        )
        policy.reset(None)

        cmd = env.command_manager.get_state("motion_command")
        num_skills = len(skill_labels)
        num_envs = env.num_envs

        stats = {
            i: {
                "skill": skill_labels[i],
                "steps": 0,
                "clip_completions": 0,
                "timeouts": 0,
                "failures": 0,
                "early_failures_le5": 0,
                "reward_sum": 0.0,
                "ref_pos_err_sum": 0.0,
            }
            for i in range(num_skills)
        }
        ep_age = torch.zeros(num_envs, dtype=torch.long, device=device)

        with torch.inference_mode():
            for step in range(args.max_eval_steps):
                ts_clamped = cmd.time_steps.clamp(0, cmd.motion.time_step_total - 1)
                cur_skill = cmd.motion.motion_idxs[ts_clamped].long()

                actor_obs = obs_dict["actor_obs"].to(device)
                depth_entry = obs_dict["depth_camera"]
                depth_obs = (
                    depth_entry["depth_cam"].to(device)
                    if isinstance(depth_entry, dict)
                    else depth_entry.to(device)
                )
                ref_pos_err = torch.norm(cmd.ref_pos_w - cmd.robot_ref_pos_w, dim=1)

                actions = policy.act_inference(
                    {"actor_obs": actor_obs, "depth_obs": depth_obs}
                )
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
                clip_done = (
                    getattr(cmd, "motion_end_reset", torch.zeros_like(dones))
                    .to(device)
                    .bool()
                    & ~failures
                )

                for i in range(num_skills):
                    m = cur_skill == i
                    if m.any():
                        s = stats[i]
                        s["steps"] += int(m.sum().item())
                        s["clip_completions"] += int((m & clip_done).sum().item())
                        s["timeouts"] += int((m & dones & time_outs).sum().item())
                        s["failures"] += int((m & failures).sum().item())
                        s["early_failures_le5"] += int((m & early_fail).sum().item())
                        s["reward_sum"] += float(rewards[m].sum().item())
                        s["ref_pos_err_sum"] += float(ref_pos_err[m].sum().item())

                ep_age = torch.where(dones | clip_done, torch.zeros_like(ep_age), ep_age)
                policy.reset(dones | clip_done)
                obs_dict = next_obs

                if (step + 1) % 300 == 0:
                    tot_fail = sum(s["failures"] for s in stats.values())
                    tot_ok = sum(
                        s["timeouts"] + s["clip_completions"] for s in stats.values()
                    )
                    logger.info(
                        f"[StudentPerSkill step {step + 1}/{args.max_eval_steps}] "
                        f"ok={tot_ok} fail={tot_fail}"
                    )

        summary_skills = {}
        total_steps = total_ok = total_fail = total_timeouts = total_clips = 0
        total_reward = total_ref_err = 0.0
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
                "mean_step_reward": s["reward_sum"] / max(s["steps"], 1),
                "mean_ref_pos_err_m": s["ref_pos_err_sum"] / max(s["steps"], 1),
            }
            total_steps += s["steps"]
            total_ok += ok
            total_fail += s["failures"]
            total_timeouts += s["timeouts"]
            total_clips += s["clip_completions"]
            total_reward += s["reward_sum"]
            total_ref_err += s["ref_pos_err_sum"]

        total_events = total_ok + total_fail
        total_ep = total_timeouts + total_fail
        report = {
            "checkpoint": str(ckpt_ref),
            "checkpoint_iter": ckpt_iter,
            "eval_registries": skill_labels,
            "num_envs": num_envs,
            "max_eval_steps": args.max_eval_steps,
            "num_variants": args.num_variants,
            "yaw_noise_rad": args.yaw_noise_rad,
            "disable_dr": args.disable_dr,
            "disable_obs_noise": args.disable_obs_noise,
            "raw_terrain": args.raw_terrain,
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
                "mean_step_reward": total_reward / max(total_steps, 1),
                "mean_ref_pos_err_m": total_ref_err / max(total_steps, 1),
            },
            "per_skill": summary_skills,
        }
        print("\n=== STUDENT 5-SKILL IN-DISTRIBUTION EVAL REPORT ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            logger.info(f"Saved student per-skill report to {out_path}")
        if video_tmp_ctx is not None:
            finalize_recorded_video(env, video_tmp_ctx.name, args.record_video)
    finally:
        if video_tmp_ctx is not None:
            video_tmp_ctx.cleanup()
        if simulation_app:
            close_simulation_app(simulation_app)


if __name__ == "__main__":
    main()
