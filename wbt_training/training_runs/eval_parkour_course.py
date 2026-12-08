"""Reference-free closed-loop parkour evaluation for distilled depth students.

Evaluates a distilled depth student checkpoint (stateless PHP baseline or
recurrent Stage 2B student) purely from onboard D435i depth + proprioception +
discrete ``vel_cmd``, with ZERO reference motion tracking and ZERO
``bad_tracking`` termination.

Supported modes:
- ``single_step_35``: PHP Sec. IV-B1 single 0.35 m step box (random approach + +-20 deg yaw)
- ``single_climb_76``: PHP Sec. IV-B1 single 0.76 m climb box (random approach + +-20 deg yaw)
- ``multi_course``: 4-obstacle continuous parkour course
  (0.35 m step -> 0.76 m climb -> 0.35 m step -> 0.76 m climb)

Usage::

    python -m wbt_training.training_runs.eval_parkour_course \\
        --checkpoint /abs/path/to/model_10000.pt \\
        --mode single_climb_76 --speed-mode low --num-envs 64 \\
        --output logs/eval_single_climb_76_low.json
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from holosoma.agents.modules.module_utils import setup_depth_student_teacher_module
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.config_types.randomization import RandomizationManagerCfg
from holosoma.config_types.terrain import MeshType
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.config_values.logger import disabled as disabled_logger
from holosoma.managers.observation.terms.wbt import robot_anchor_projected_gravity
from holosoma.utils.eval_utils import CheckpointConfig
from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment
from loguru import logger

from wbt_training.utils.checkpoint import (
    load_saved_experiment_config,
    resolve_checkpoint_reference,
)
from wbt_training.utils.isaacsim_clock import use_php_isaacsim
from wbt_training.utils.parkour_course import (
    COURSE_CONTROL_HZ,
    COURSE_DEPTH_LATENCY_FRAMES,
    COURSE_STANDING_Z_M,
    VEL_CMD_DIM,
    CourseBundle,
    CourseEvalCriteria,
    LaneEpisodeTracker,
    build_parkour_course,
    compute_lane_steering_cmd,
    course_episode_limit_s,
    write_standing_dummy_motion_npz,
)
from wbt_training.utils.video_helper import (
    ensure_recording_started,
    finalize_recorded_video,
    with_headless_video,
)


def _find_default_template_motion(repo_root: Path) -> Path:
    candidates = sorted(
        (repo_root / "data" / "motions-locomotion").glob("*_motion.npz")
    )
    if not candidates:
        candidates = sorted((repo_root / "data").glob("*/*_motion.npz"))
    if not candidates:
        raise FileNotFoundError(
            f"No template *_motion.npz found under {repo_root / 'data'}"
        )
    return candidates[0]


def _load_student_inference_policy(
    saved_cfg: Any,
    ckpt_path: str,
    actor_obs_dim: int,
    num_actions: int,
    device: str,
):
    """Instantiate and load only the student inference branch (depth + student [+ memory])."""
    loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(loaded, dict) or not isinstance(
        loaded.get("model_state_dict"), dict
    ):
        raise TypeError(f"{ckpt_path} is not a distillation checkpoint")
    state = loaded["model_state_dict"]

    policy = setup_depth_student_teacher_module(
        num_actor_obs=actor_obs_dim,
        num_teacher_obs=1,
        num_actions=num_actions,
        module_config=saved_cfg.algo.config.module,
        device=device,
        init_noise_std=saved_cfg.algo.config.init_noise_std,
        num_teachers=1,
    )

    student_state = {
        k[len("student.") :]: v for k, v in state.items() if k.startswith("student.")
    }
    backbone_state = {
        k[len("depth_backbone.") :]: v
        for k, v in state.items()
        if k.startswith("depth_backbone.")
    }
    if not student_state or not backbone_state:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} missing student.* or depth_backbone.* weights"
        )
    policy.student.load_state_dict(student_state, strict=True)
    policy.depth_backbone.load_state_dict(backbone_state, strict=True)
    policy.eval()
    return policy, int(loaded.get("iter", 0))


def _build_course_eval_config(
    saved_cfg: Any,
    course: CourseBundle,
    course_obj_path: str,
    course_mesh_npz_path: str,
    dummy_motion_npz_path: str,
    args: argparse.Namespace,
):
    """Build a reference-free IsaacSim ExperimentConfig for closed-loop course eval."""
    eval_cfg = saved_cfg.get_eval_config()

    # Keep only student-facing observation groups (actor_obs + depth_camera).
    actor_group = eval_cfg.observation.groups["actor_obs"]
    actor_group = dataclasses.replace(
        actor_group, enable_noise=args.enable_obs_noise
    )
    depth_group = eval_cfg.observation.groups["depth_camera"]
    depth_terms = {}
    for term_name, term_cfg in depth_group.terms.items():
        params = dict(term_cfg.params)
        if "terrain_mesh_vertices" in params and "terrain_mesh_faces" in params:
            params["terrain_mesh_vertices"] = course_mesh_npz_path
            params["terrain_mesh_faces"] = course_mesh_npz_path
        if term_name == "depth_cam" and not args.training_depth:
            params.update(latency_frame=COURSE_DEPTH_LATENCY_FRAMES, enable_holes=False)
            term_cfg = dataclasses.replace(
                term_cfg, func="wbt_training.utils.course_depth:CourseDepthImageObsTerm"
            )
        depth_terms[term_name] = dataclasses.replace(term_cfg, params=params)
    depth_group = dataclasses.replace(depth_group, terms=depth_terms)

    obs_cfg = ObservationManagerCfg(
        groups={"actor_obs": actor_group, "depth_camera": depth_group}
    )

    # Wire the minimal standing dummy motion so PhpMotionCommand initializes
    # torso_link anchor and vel_cmd without ever advancing/teleporting mid-run.
    mc_term = eval_cfg.command.setup_terms["motion_command"]
    mc_params = dict(mc_term.params)
    mc_cfg = mc_params["motion_config"]
    if isinstance(mc_cfg, dict):
        noise_cfg = mc_cfg.get("noise_to_initial_pose")
        if isinstance(noise_cfg, dict):
            noise_cfg = {**noise_cfg, "overall_noise_scale": 0.0}
        elif noise_cfg is not None:
            noise_cfg = dataclasses.replace(noise_cfg, overall_noise_scale=0.0)
        mc_cfg = {
            **mc_cfg,
            "motion_file": dummy_motion_npz_path,
            "resample_on_motion_end": False,
            "use_adaptive_timesteps_sampler": False,
            **({"noise_to_initial_pose": noise_cfg} if noise_cfg is not None else {}),
        }
    else:
        mc_cfg = dataclasses.replace(
            mc_cfg,
            motion_file=dummy_motion_npz_path,
            resample_on_motion_end=False,
            use_adaptive_timesteps_sampler=False,
            noise_to_initial_pose=dataclasses.replace(
                mc_cfg.noise_to_initial_pose, overall_noise_scale=0.0
            ),
        )
    mc_params["motion_config"] = mc_cfg
    mc_params["ppo_gate_enabled"] = False
    cmd_cfg = dataclasses.replace(
        eval_cfg.command,
        setup_terms={
            **eval_cfg.command.setup_terms,
            "motion_command": dataclasses.replace(mc_term, params=mc_params),
        },
    )

    # Replace tracking-based terminations with timeout only; physical falls are
    # tracked directly by our evaluator without resetting away from failure info.
    term_cfg = TerminationManagerCfg(
        terms={
            "timeout": TerminationTermCfg(
                func="holosoma.managers.termination.terms.common:timeout_exceeded",
                is_timeout=True,
            )
        }
    )

    rand_cfg = (
        eval_cfg.randomization
        if args.enable_dr
        else RandomizationManagerCfg(setup_terms={}, reset_terms={}, step_terms={})
    )

    # Drop only relax_termination (which targets the removed bad_tracking term)
    # while keeping average_episode_tracker required by WholeBodyTrackingManager.
    cur_cfg = eval_cfg.curriculum
    if cur_cfg is not None and "relax_termination" in cur_cfg.step_terms:
        cur_cfg = dataclasses.replace(
            cur_cfg,
            step_terms={
                k: v for k, v in cur_cfg.step_terms.items() if k != "relax_termination"
            },
        )

    cfg = dataclasses.replace(
        eval_cfg,
        logger=disabled_logger,
        training=dataclasses.replace(
            eval_cfg.training,
            num_envs=course.num_lanes,
            headless=args.headless,
            seed=args.seed,
            registry_name=None,
            preprocess_hook=None,
            preprocess_hook_kwargs="{}",
        ),
        simulator=dataclasses.replace(
            eval_cfg.simulator,
            config=dataclasses.replace(
                eval_cfg.simulator.config,
                sim=dataclasses.replace(
                    eval_cfg.simulator.config.sim,
                    max_episode_length_s=float(args.max_episode_s + 5.0),
                ),
            ),
        ),
        scene=dataclasses.replace(eval_cfg.scene, env_spacing=0.0),
        terrain=dataclasses.replace(
            eval_cfg.terrain,
            terrain_term=dataclasses.replace(
                eval_cfg.terrain.terrain_term,
                mesh_type=MeshType.LOAD_OBJ,
                obj_file_path=course_obj_path,
                num_rows=1,
                num_cols=1,
            ),
        ),
        command=cmd_cfg,
        observation=obs_cfg,
        curriculum=cur_cfg,
        termination=term_cfg,
        randomization=rand_cfg,
    )
    return use_php_isaacsim(cfg)


def _reset_robots_to_lanes(
    env: Any,
    course: CourseBundle,
    device: str,
    standing_z: float = COURSE_STANDING_Z_M,
) -> None:
    """Place every robot upright at its lane origin (0, lane_y, standing_z)."""
    num_envs = env.num_envs
    all_ids = torch.arange(num_envs, device=device, dtype=torch.long)
    origins = torch.as_tensor(course.env_origins(), device=device, dtype=torch.float32)

    env.simulator.dof_pos[all_ids] = env.default_dof_pos[all_ids]
    env.simulator.dof_vel[all_ids] = 0.0
    if hasattr(env.simulator, "dof_state") and env.simulator.dof_state is not None:
        env.simulator.dof_state[all_ids, :, 0] = env.default_dof_pos[all_ids]
        env.simulator.dof_state[all_ids, :, 1] = 0.0
    env.simulator.robot_root_states[all_ids, 0:2] = origins[:, 0:2]
    env.simulator.robot_root_states[all_ids, 2] = standing_z
    # Holosoma robot_root_states uses xyzw quaternion order -> [0, 0, 0, 1] is identity.
    env.simulator.robot_root_states[all_ids, 3:6] = 0.0
    env.simulator.robot_root_states[all_ids, 6] = 1.0
    env.simulator.robot_root_states[all_ids, 7:13] = 0.0
    env.simulator.set_actor_root_state_tensor_robots(all_ids, env.simulator.robot_root_states)
    env._refresh_envs_after_reset(all_ids)
    env.observation_manager.reset(all_ids)

    cmd = env.command_manager.get_state("motion_command")
    cmd.time_steps[:] = all_ids * 2


def _update_velocity_commands(
    env: Any,
    course: CourseBundle,
    *,
    enable_lane_steer: bool,
    device: str,
    elapsed_s: float = 0.0,
) -> None:
    """Write discrete 15D one-hot vel_cmd directly into both frames of each lane's dummy slot."""
    cmd = env.command_manager.get_state("motion_command")
    vel_table = cmd.motion._vel_cmd
    root_y = env.simulator.robot_root_states[:, 1].detach().cpu().tolist()
    slots = (torch.arange(env.num_envs, device=device, dtype=torch.long) * 2).tolist()
    vel_table.zero_()
    for i, (ry, slot) in enumerate(zip(root_y, slots)):
        code = compute_lane_steering_cmd(
            ry,
            course.lanes[i].origin_y,
            "high" if course.mode == "locomotion" and elapsed_s >= 5.0 else course.speed_mode,
            enable_lane_steer=enable_lane_steer,
        )
        # Fill both slot and slot+1 so env.step()'s time_steps+=1 always reads a valid vel_cmd.
        vel_table[slot, code] = 1.0
        if slot + 1 < vel_table.shape[0]:
            vel_table[slot + 1, code] = 1.0
    cmd.time_steps[:] = torch.arange(env.num_envs, device=device, dtype=torch.long) * 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Distilled student .pt checkpoint")
    parser.add_argument(
        "--mode",
        choices=("single_step_35", "single_step_36", "single_climb_58", "single_climb_76", "multi_course", "locomotion"),
        default="single_climb_76",
    )
    parser.add_argument("--speed-mode", choices=("low", "high"), default="low")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--yaw-max-deg", type=float, default=20.0)
    parser.add_argument("--yaw-deg", type=float, help="Set every obstacle to this exact yaw")
    parser.add_argument("--lane-id", type=int, help="Evaluate only this seeded lane ID")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--require-foot-contacts", action="store_true")
    parser.add_argument("--lane-spacing", type=float, default=6.0)
    parser.add_argument("--max-episode-s", type=float)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--fall-height-m", type=float, default=0.28)
    parser.add_argument("--lateral-limit-m", type=float, default=2.2)
    parser.add_argument(
        "--no-lane-steer",
        action="store_true",
        help="Send constant forward vel_cmd instead of discrete left_45/right_45 lane centering",
    )
    noise_flags = parser.add_mutually_exclusive_group()
    noise_flags.add_argument("--enable-obs-noise", action="store_true")
    noise_flags.add_argument("--disable-obs-noise", dest="enable_obs_noise", action="store_false")
    parser.set_defaults(enable_obs_noise=False)
    parser.add_argument("--training-depth", action="store_true", help="Use training depth augmentation")
    parser.add_argument(
        "--enable-dr",
        action="store_true",
        help="Keep domain randomization/pushes active during course eval",
    )
    parser.add_argument(
        "--template-motion",
        default="",
        help="Optional *_motion.npz for robot schema (auto-detected under PHP_new/data/)",
    )
    parser.add_argument(
        "--headless",
        type=lambda x: str(x).lower() not in ("0", "false", "no"),
        default=True,
    )
    parser.add_argument("--output", default="", help="Optional JSON report path")
    parser.add_argument(
        "--record-video",
        default="",
        help="Optional output .mp4 path for headless IsaacSim video capture of lane 0",
    )
    args = parser.parse_args()
    if args.repeats < 1 or (args.record_video and args.repeats != 1):
        parser.error("Repeats must be positive, and video recording takes one trial")
    if args.max_episode_s is None:
        args.max_episode_s = course_episode_limit_s(args.mode)
    # Prevent IsaacLab AppLauncher from parsing our CLI flags.
    sys.argv = [sys.argv[0]]

    repo_root = Path(__file__).resolve().parents[2]
    template_motion = (
        Path(args.template_motion)
        if args.template_motion
        else _find_default_template_motion(repo_root)
    )
    ckpt_ref = resolve_checkpoint_reference(args.checkpoint)
    ckpt_cfg = CheckpointConfig(checkpoint=ckpt_ref)
    saved_cfg, _ = load_saved_experiment_config(ckpt_cfg)

    course = build_parkour_course(
        mode=args.mode,
        num_lanes=args.num_envs,
        speed_mode=args.speed_mode,
        yaw_max_deg=args.yaw_max_deg,
        yaw_deg=args.yaw_deg,
        lane_id=args.lane_id,
        repeats=args.repeats if args.lane_id is not None else 1,
        seed=args.seed,
        lane_spacing=args.lane_spacing,
    )

    with tempfile.TemporaryDirectory(prefix="php_parkour_course_") as tmp_dir:
        tmp = Path(tmp_dir)
        course_obj_path = str(tmp / "course.obj")
        course_mesh_npz_path = str(tmp / "course_depth_mesh.npz")
        dummy_motion_npz_path = str(tmp / "standing_dummy_motion.npz")

        course.mesh.export(course_obj_path)
        np.savez(
            course_mesh_npz_path,
            vertices=np.asarray(course.mesh.vertices, dtype=np.float32),
            faces=np.asarray(course.mesh.faces, dtype=np.int64),
        )
        write_standing_dummy_motion_npz(
            str(template_motion),
            dummy_motion_npz_path,
            course.env_origins(),
        )

        cfg = _build_course_eval_config(
            saved_cfg,
            course,
            course_obj_path,
            course_mesh_npz_path,
            dummy_motion_npz_path,
            args,
        )
        video_scratch_dir = tmp / "video_scratch"
        if args.record_video:
            video_scratch_dir.mkdir(parents=True, exist_ok=True)
            cfg = with_headless_video(cfg, video_scratch_dir, width=1280, height=720)
        logger.info(
            f"[CourseEval] Built {args.mode} ({args.speed_mode}, {args.num_envs} lanes, "
            f"fixed_yaw={args.yaw_deg}, yaw_bound={args.yaw_max_deg}); booting IsaacSim..."
        )
        env, device, simulation_app = setup_simulation_environment(cfg)
        logger.info(f"[CourseEval] IsaacSim ready on {device}; loading student checkpoint...")

        try:
            trackers = []
            repeat_count = args.repeats if args.lane_id is None else 1
            for repeat in range(repeat_count):
                obs_dict = env.reset_all()
                _reset_robots_to_lanes(env, course, device)
                _update_velocity_commands(
                    env, course, enable_lane_steer=not args.no_lane_steer, device=device
                )
                obs_dict = env.observation_manager.compute()
                if args.record_video:
                    ensure_recording_started(env, restart=True)

                actor_obs_dim = int(obs_dict["actor_obs"].shape[-1])
                policy, ckpt_iter = _load_student_inference_policy(
                    saved_cfg,
                    str(ckpt_ref),
                    actor_obs_dim,
                    int(env.robot_config.actions_dim),
                    device,
                )
                policy.reset(None)

                dt = float(getattr(env, "dt", 0.02))
                if not np.isclose(dt, 1.0 / COURSE_CONTROL_HZ):
                    raise ValueError(f"Expected a {COURSE_CONTROL_HZ} Hz policy, got dt={dt}")
                max_steps = max(1, int(round(args.max_episode_s / dt)))
                num_envs = env.num_envs
                num_obs = len(course.lanes[0].obstacles)

                criteria = CourseEvalCriteria(
                    fall_height_m=float(args.fall_height_m),
                    lateral_limit_m=float(args.lateral_limit_m),
                )
                batch_trackers = [
                    LaneEpisodeTracker(
                        dataclasses.replace(
                            course.lanes[i],
                            lane_id=course.lanes[i].lane_id + repeat * args.num_envs,
                        ),
                        dt=dt,
                        criteria=criteria,
                        require_foot_contacts=args.require_foot_contacts,
                    )
                    for i in range(num_envs)
                ]

                feet = []
                if args.require_foot_contacts:
                    feet = [
                        env.robot_config.body_names.index(f"{side}_ankle_roll_link")
                        for side in ("left", "right")
                    ]

                with torch.no_grad():
                    for step in range(max_steps):
                        if not any(t.active for t in batch_trackers):
                            break

                        actor_obs = obs_dict["actor_obs"].to(device)
                        depth_entry = obs_dict["depth_camera"]
                        depth_obs = (
                            depth_entry["depth_cam"].to(device)
                            if isinstance(depth_entry, dict)
                            else depth_entry.to(device)
                        )
                        actions = policy.act_inference(
                            {"actor_obs": actor_obs, "depth_obs": depth_obs}
                        )
                        # Freeze finished/failed envs gently while stepping active lanes.
                        obs_dict, _, _, _ = env.step({"actions": actions})
                        _update_velocity_commands(
                            env,
                            course,
                            enable_lane_steer=not args.no_lane_steer,
                            device=device,
                            elapsed_s=(step + 1) * dt,
                        )
                        # Refresh actor_obs (proprio + live vel_cmd) without re-rendering depth_camera.
                        obs_dict["actor_obs"] = env.observation_manager.compute_group(
                            "actor_obs", modify_history=False
                        )

                        root_pos = env.simulator.robot_root_states[:, :3].detach().cpu().numpy()
                        # Clean (noise-free) projected gravity in torso anchor frame: upright ~ (0, 0, -1).
                        proj_grav = robot_anchor_projected_gravity(env).detach().cpu().numpy()

                        if feet:
                            foot_pos = env.simulator._rigid_body_pos[:, feet].detach().cpu().numpy().copy()
                            foot_pos[:, :, 2] -= 0.035
                            foot_supported = (
                                env.simulator.contact_forces[:, feet, 2] > 5.0
                            ).detach().cpu().numpy()

                        for i, tracker in enumerate(batch_trackers):
                            if not tracker.active:
                                continue
                            tracker.step(
                                step,
                                float(root_pos[i, 0]),
                                float(root_pos[i, 1]),
                                float(root_pos[i, 2]),
                                float(proj_grav[i, 0]),
                                float(proj_grav[i, 2]),
                                tuple(
                                    (side, *foot_pos[i, side])
                                    for side in range(2)
                                    if foot_supported[i, side]
                                ) if feet else (),
                            )

                        if (step + 1) % 200 == 0 or not any(t.active for t in batch_trackers):
                            n_act = sum(1 for t in batch_trackers if t.active)
                            n_ok = sum(1 for t in batch_trackers if t.succeeded)
                            n_fail = sum(1 for t in batch_trackers if t.failed)
                            mean_mx = float(np.mean([t.max_x for t in batch_trackers]))
                            logger.info(
                                f"[CourseEval trial {repeat + 1}/{repeat_count} step {step + 1}/{max_steps}] "
                                f"active={n_act} ok={n_ok} "
                                f"fail={n_fail} mean_max_x={mean_mx:.2f}m"
                            )

                trackers.extend(batch_trackers)
            num_envs = len(trackers)

            succeeded = np.array([t.succeeded for t in trackers], dtype=bool)
            failed = np.array([t.failed for t in trackers], dtype=bool)
            finish_steps = np.array(
                [t.finish_step if t.finish_step > 0 else max_steps for t in trackers],
                dtype=np.int64,
            )
            max_x = np.array([t.max_x for t in trackers], dtype=np.float64)
            mounted_obstacles = np.array(
                [t.mounted_obstacles for t in trackers], dtype=bool
            )
            passed_obstacles = np.array(
                [t.passed_obstacles for t in trackers], dtype=bool
            )
            zone_counts = dict(
                sorted(
                    collections.Counter(
                        t.failure_zone for t in trackers if t.failed and t.failure_zone
                    ).items()
                )
            )
            reason_counts = dict(
                sorted(
                    collections.Counter(
                        t.fail_reason for t in trackers if t.failed and t.fail_reason
                    ).items()
                )
            )
            timed_out = int((~succeeded & ~failed).sum())
            stage_mount_rates = {
                f"obs{k}_{course.lanes[0].obstacles[k].name}": float(
                    mounted_obstacles[:, k].mean()
                )
                for k in range(num_obs)
            }
            stage_pass_rates = {
                f"obs{k}_{course.lanes[0].obstacles[k].name}": float(
                    passed_obstacles[:, k].mean()
                )
                for k in range(num_obs)
            }
            summary = {
                "checkpoint": str(ckpt_ref),
                "checkpoint_iter": ckpt_iter,
                "mode": args.mode,
                "speed_mode": args.speed_mode,
                "num_envs": num_envs,
                "layout_count": args.num_envs,
                "repeats": args.repeats,
                "repeat_placement": "same_world_positions",
                "yaw_max_deg": args.yaw_max_deg,
                "yaw_deg": args.yaw_deg,
                "seed": args.seed,
                "winning_lanes": [t.lane.lane_id for t in trackers if t.succeeded],
                "lanes": [
                    {
                        "lane_id": t.lane.lane_id,
                        "succeeded": t.succeeded,
                        "failed": t.failed,
                        "time_s": round(t.finish_step * dt, 3) if t.finish_step > 0 else None,
                        "fail_reason": t.fail_reason,
                        "goal_x_m": round(t.lane.goal_x, 3),
                        "obstacles": [ob.layout(t.lane.origin_y) for ob in t.lane.obstacles],
                        "foot_contact_evidence": t.contact_evidence(),
                        "obstacles_passed": {
                            ob.name: passed
                            for ob, passed in zip(t.lane.obstacles, t.passed_obstacles)
                        },
                    }
                    for t in trackers
                ],
                "max_episode_s": args.max_episode_s,
                "enable_lane_steer": not args.no_lane_steer,
                "success_rate": float(succeeded.mean()),
                "succeeded": int(succeeded.sum()),
                "failed": int(failed.sum()),
                "timed_out": timed_out,
                "mean_max_x_m": float(max_x.mean()),
                "mean_finish_time_s": float(finish_steps[succeeded].mean() * dt) if succeeded.any() else None,
                "stage_mount_rates": stage_mount_rates,
                "stage_pass_rates": stage_pass_rates,
                "fail_reasons": reason_counts,
                "failure_zones": zone_counts,
            }
            print(json.dumps(summary, indent=2), flush=True)
            if args.output:
                out_path = Path(args.output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                logger.info(f"Saved parkour course report to {out_path}")
            if args.record_video and trackers[0].succeeded:
                if finalize_recorded_video(env, video_scratch_dir, args.record_video) is None:
                    raise RuntimeError("IsaacSim did not produce a video for the successful lane")
        except Exception:
            traceback.print_exc()
            sys.stderr.flush()
            raise
        finally:
            if simulation_app:
                close_simulation_app(simulation_app)


if __name__ == "__main__":
    main()
