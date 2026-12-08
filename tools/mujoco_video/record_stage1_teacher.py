"""Record native MuJoCo studio HD videos for the Stage 1 SuperMimic 5-skill teacher.

Runs the exact ``supermimic_parkour`` ``TrackingSim`` MuJoCo physics for each
skill and renders through the shared studio renderer (1280x720 @ 50fps, 45-deg
rear-side elevated panoramic tracking camera, color-coded 35cm/76cm obstacles).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

PHP_REPO_ROOT = Path(__file__).resolve().parents[2]
SUPERMIMIC_ROOT = PHP_REPO_ROOT / "supermimic_parkour"
for p in (str(PHP_REPO_ROOT), str(SUPERMIMIC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco
import numpy as np
import torch

from tools.mujoco_video.studio import (
    PanoramicChaseCamera,
    StudioBox,
    StudioVideoRenderer,
    build_studio_g1_model,
    draw_polyline,
    draw_reference_skeleton,
    resolve_skeleton_body_edges,
)

SKILL_OUTPUT_ORDER: list[tuple[str, str]] = [
    ("01_locomotion", "Locomotion"),
    ("02_low_step", "Low-Step"),
    ("03_high_step", "High-Step"),
    ("04_low_climb_76", "Low-Climb"),
    ("05_high_climb_76", "High-Climb"),
]


def _extract_active_boxes(terrain_row: np.ndarray) -> list[StudioBox]:
    """Convert ``motion.terrain[clip_id, variant]`` (max_boxes, 10) into StudioBoxes."""
    boxes: list[StudioBox] = []
    for idx in range(terrain_row.shape[0]):
        row = terrain_row[idx]
        pos = (float(row[0]), float(row[1]), float(row[2]))
        quat = (float(row[3]), float(row[4]), float(row[5]), float(row[6]))
        size = (float(row[7]), float(row[8]), float(row[9]))
        # Inactive mocap box slots are parked at z = -50 or have zero size.
        if pos[2] < -10.0 or min(size) <= 1e-3:
            continue
        boxes.append(StudioBox(name=f"box_{idx}", pos=pos, quat_wxyz=quat, size_xyz=size))
    return boxes


def _dominant_travel_yaw(root_positions: np.ndarray, init_quat_wxyz: np.ndarray) -> float:
    """Estimate dominant XY travel heading (radians) for standardized rear-45 camera."""
    disp = root_positions[-1, :2] - root_positions[0, :2]
    if float(np.linalg.norm(disp)) >= 0.40:
        return math.atan2(float(disp[1]), float(disp[0]))
    qw, qx, qy, qz = [float(v) for v in init_quat_wxyz]
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _pick_clip_for_skill(motion, skill_name: str, variant: int, explicit_id: int | None) -> int:
    if explicit_id is not None:
        return int(explicit_id)
    skill_idx = motion.skill_names.index(skill_name)
    candidates = [
        i
        for i in range(len(motion.paths))
        if int(motion.clip_skill[i]) == skill_idx
        and int(motion.variant_counts[i]) > variant
    ]
    if not candidates:
        raise ValueError(f"No clips found for skill '{skill_name}' with variant {variant}")
    # Prefer a clip of medium-full length (>= 200 frames) that actually has active boxes
    # for non-locomotion skills so the viewer clearly sees approach -> traversal -> landing.
    if skill_name != "Locomotion":
        for cid in candidates:
            boxes = _extract_active_boxes(motion.terrain[cid, variant].detach().cpu().numpy())
            if boxes and int(motion.clip_len[cid]) >= 180:
                return cid
        for cid in candidates:
            boxes = _extract_active_boxes(motion.terrain[cid, variant].detach().cpu().numpy())
            if boxes:
                return cid
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Stage 1 SuperMimic .pt checkpoint")
    parser.add_argument("--dataset-dir", required=True, help="PHP 5-skill dataset directory")
    parser.add_argument("--output-dir", required=True, help="Directory for output .mp4 and meta/")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skills", nargs="*", default=None, help="Subset of skill names to record")
    parser.add_argument("--motion-id", type=int, default=None, help="Explicit clip ID (single-skill mode)")
    parser.add_argument("--terrain-variant", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="Max 50Hz frames per video (0 = full clip without truncation)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-viz-overlay", action="store_true", help="Disable reference trajectory & skeleton overlay")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from supermimic_parkour.kinematics import G1Kinematics
    from supermimic_parkour.mdp import MAX_STEP_REWARD, MDP
    from supermimic_parkour.motion import MotionLib
    from supermimic_parkour.networks import (
        HEIGHT_SCAN_FORMAT,
        LEGACY_SCAN_FORMATS,
        SUPPORTED_FORMATS,
        TERRAIN_FIELD_FORMAT,
        load_policy,
    )
    from supermimic_parkour.robot import default_joint_pos_list
    from supermimic_parkour.simulation import TrackingSim

    out_dir = Path(args.output_dir)
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = ck["args"]
    if config.get("format") not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported SuperMimic checkpoint format: {config.get('format')}")

    motion = MotionLib(
        args.dataset_dir,
        args.device,
        config["max_clips_per_skill"],
        skills=config["skills"],
    )
    is_terrain_field = config["format"] == TERRAIN_FIELD_FORMAT
    mdp = MDP(
        G1Kinematics(args.device),
        motion,
        torch.tensor(default_joint_pos_list(), device=args.device),
        legacy_height_scan=config["format"] in LEGACY_SCAN_FORMATS,
        height_scan=config["format"] == HEIGHT_SCAN_FORMAT,
        terrain_field=is_terrain_field,
    )
    policy = load_policy(config, ck["pi"], args.device)
    goal_fn = (
        motion.legacy_goal
        if config["format"] == "php_supermimic_teacher_v2"
        else motion.goal
    )

    items = [
        (slug, sname)
        for slug, sname in SKILL_OUTPUT_ORDER
        if sname in motion.skill_names and (not args.skills or sname in args.skills)
    ]
    if not items:
        raise ValueError("No matching skills selected")

    with (
        torch.inference_mode(),
        TrackingSim(
            1,
            motion,
            mdp,
            device=args.device,
            eval_mode=True,
            ccd_iterations=config.get("ccd_iterations", 200),
        ) as env,
    ):
        env_idx = torch.tensor([0], device=args.device, dtype=torch.long)
        var_idx = torch.tensor([args.terrain_variant], device=args.device, dtype=torch.long)

        for slug, skill_name in items:
            out_mp4 = out_dir / f"{slug}.mp4"
            out_json = meta_dir / f"{slug}.json"
            if out_mp4.is_file() and out_mp4.stat().st_size > 0 and not args.force:
                print(f"[stage1-mj] SKIP existing: {out_mp4}", flush=True)
                continue

            # Try up to 5 clips of this skill if the first fails early (unless explicit motion_id).
            skill_idx = motion.skill_names.index(skill_name)
            if args.motion_id is not None:
                candidate_ids = [args.motion_id]
            else:
                primary = _pick_clip_for_skill(motion, skill_name, args.terrain_variant, None)
                others = [
                    i
                    for i in range(len(motion.paths))
                    if int(motion.clip_skill[i]) == skill_idx
                    and int(motion.variant_counts[i]) > args.terrain_variant
                    and i != primary
                ]
                candidate_ids = [primary] + others[:4]

            best_rollout = None
            for cid in candidate_ids:
                start_frame = motion.clip_start[cid : cid + 1]
                env.reset(env_idx, start_frame, var_idx)
                hist = env.observation()[:, None].repeat(1, config["hist"], 1)

                clip_steps = int(motion.clip_len[cid]) - 1
                limit = clip_steps if int(args.max_steps) <= 0 else min(clip_steps, int(args.max_steps))

                qpos_traj: list[np.ndarray] = []
                ref_qpos_traj: list[np.ndarray] = []
                total_return = 0.0
                origin = env.scene.env_origins[0].detach().cpu().numpy()

                def _capture_qpos() -> np.ndarray:
                    pose = env.robot.data.root_link_pose_w[0].detach().cpu().numpy()
                    q = env.robot.data.joint_pos[0].detach().cpu().numpy()
                    out = np.empty(7 + q.shape[0], dtype=np.float64)
                    out[0:3] = pose[0:3] - origin
                    out[3:7] = pose[3:7]
                    out[7:] = q
                    return out

                def _capture_ref_qpos() -> np.ndarray:
                    f_idx = int(env.f[0].item())
                    rp = motion.library.body_pos_w[f_idx, 0].detach().cpu().numpy()
                    rq = motion.library.body_quat_w[f_idx, 0].detach().cpu().numpy()
                    rj = motion.q[f_idx].detach().cpu().numpy()
                    out = np.empty(7 + rj.shape[0], dtype=np.float64)
                    out[0:3] = rp
                    out[3:7] = rq
                    out[7:] = rj
                    return out

                qpos_traj.append(_capture_qpos())
                ref_qpos_traj.append(_capture_ref_qpos())
                for _ in range(limit):
                    action = policy.act(hist, goal_fn(env.f, config["goal_frames"]))
                    out = env.step(action)
                    total_return += float(out["r"][0])
                    qpos_traj.append(_capture_qpos())
                    ref_qpos_traj.append(_capture_ref_qpos())
                    if bool(env.done_eval[0]):
                        break
                    obs = env.observation()
                    hist = torch.cat((hist[:, 1:], obs[:, None]), 1)

                failed = bool(env.failed_eval[0])
                norm_ret = total_return / max(1, clip_steps) / MAX_STEP_REWARD
                rollout = (cid, qpos_traj, ref_qpos_traj, failed, norm_ret, clip_steps)
                if best_rollout is None or (not failed and best_rollout[3]) or (
                    failed == best_rollout[3] and len(qpos_traj) > len(best_rollout[1])
                ):
                    best_rollout = rollout
                if not failed:
                    break

            assert best_rollout is not None
            cid, qpos_traj, ref_qpos_traj, failed, norm_ret, clip_steps = best_rollout
            qpos_arr = np.asarray(qpos_traj, dtype=np.float64)
            ref_qpos_arr = np.asarray(ref_qpos_traj, dtype=np.float64)
            # Also extract full reference pelvis trajectory of the clip for horizon context.
            c_start = int(motion.clip_start[cid].item())
            c_end = int(motion.clip_end[cid].item()) + 1
            full_ref_pelvis = motion.library.body_pos_w[c_start:c_end, 0].detach().cpu().numpy()
            boxes = _extract_active_boxes(motion.terrain[cid, args.terrain_variant].detach().cpu().numpy())
            travel_yaw = _dominant_travel_yaw(qpos_arr[:, 0:3], qpos_arr[0, 3:7])

            model = build_studio_g1_model(
                boxes,
                add_d435i_camera=False,
                width=args.width,
                height=args.height,
            )
            data = mujoco.MjData(model)
            ref_data = mujoco.MjData(model)
            skel_edges = resolve_skeleton_body_edges(model)
            pelvis_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
            cam = PanoramicChaseCamera(
                travel_yaw_rad=travel_yaw,
                distance=5.4,
                side_angle_deg=48.0,
                elevation_deg=-19.0,
                lead_forward_m=0.95,
            )

            with StudioVideoRenderer(model, out_mp4, width=args.width, height=args.height, fps=50) as rec:
                for step_i in range(qpos_arr.shape[0]):
                    data.qpos[:] = qpos_arr[step_i]
                    mujoco.mj_forward(model, data)
                    if step_i == 0:
                        cam.reset(data.qpos[0:3])
                    else:
                        cam.update(data.qpos[0:3])

                    overlay_fn = None
                    if not args.no_viz_overlay:
                        ref_data.qpos[:] = ref_qpos_arr[step_i]
                        mujoco.mj_forward(model, ref_data)
                        actual_trail = qpos_arr[: step_i + 1, 0:3]

                        def _draw_stage1_overlay(scene, _trail=actual_trail) -> None:
                            # Full clip reference pelvis curve (translucent cyan).
                            draw_polyline(scene, full_ref_pelvis, 0.011, (0.08, 0.85, 0.78, 0.55), stride=3)
                            # Actual robot pelvis trail so far (warm gold).
                            draw_polyline(scene, _trail, 0.013, (0.98, 0.72, 0.12, 0.90), stride=2)
                            # Real-time reference skeleton & pelvis anchor at current frame.
                            draw_reference_skeleton(scene, ref_data, skel_edges, pelvis_body_id=pelvis_body_id)

                        overlay_fn = _draw_stage1_overlay

                    rec.capture(data, cam.camera, overlay_fn=overlay_fn)

            meta = {
                "stage": "stage1_teacher_mujoco",
                "checkpoint": str(args.checkpoint),
                "skill": skill_name,
                "motion_id": int(cid),
                "clip_path": str(motion.paths[cid]),
                "terrain_variant": int(args.terrain_variant),
                "num_boxes": len(boxes),
                "frames": int(qpos_arr.shape[0]),
                "duration_s": round(qpos_arr.shape[0] / 50.0, 2),
                "clip_steps": int(clip_steps),
                "failed": bool(failed),
                "normalized_return": round(float(norm_ret), 4),
                "travel_yaw_deg": round(math.degrees(travel_yaw), 1),
                "video": str(out_mp4),
            }
            out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                f"[stage1-mj] Saved {out_mp4.name} | skill={skill_name} clip={cid} "
                f"frames={qpos_arr.shape[0]} ({qpos_arr.shape[0]/50:.2f}s) failed={failed} ret={norm_ret:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
