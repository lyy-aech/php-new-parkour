"""True MuJoCo Sim2Sim depth-student evaluator and HD studio video recorder.

Runs an exported PHP student ONNX pair (``depth_backbone.onnx`` +
``student.onnx``) inside real 500 Hz MuJoCo physics (``g1_29dof_halfspherehand``)
with a mounted RealSense D435i MuJoCo depth camera matching Holosoma's exact
sim2sim contract (106x60 -> crop [2:, 4:-4] -> clip [0.3, 3.0] -> bicubic
antialias resize 58x87 -> normalize to [-0.5, 0.5]).

Unified evaluation contract (100% shared with IsaacSim ``eval_parkour_course.py``):
- Identical procedural course lanes via ``wbt_training.utils.parkour_course.build_parkour_course``
  (same box dimensions, approach distances, inter-obstacle buffers, yaw_max_deg=20, seed=123)
- Identical initial stance height (``standing_z=0.78``) and zero artificial stand-wait
- Identical discrete lane steering via ``compute_lane_steering_cmd``
- Identical physics-verified traversal, posture, fall, and post-finish hold criteria
  via ``CourseEvalCriteria`` + ``LaneEpisodeTracker``
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

PHP_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(PHP_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(PHP_REPO_ROOT))

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from tools.mujoco_video.onnx_student import OnnxDepthStudentBundle
from tools.mujoco_video.studio import (
    COLOR_GOAL_LINE,
    COLOR_START_LINE,
    D435I_CAMERA_NAME,
    D435I_HEIGHT,
    D435I_WIDTH,
    PanoramicChaseCamera,
    StudioBox,
    StudioVideoRenderer,
    add_scene_box,
    add_scene_line,
    build_studio_g1_model,
    draw_d435i_frustum,
    draw_polyline,
    yaw_to_quat_wxyz,
)
from wbt_training.utils.parkour_course import (
    COURSE_CONTROL_HZ,
    COURSE_DEPTH_LATENCY_FRAMES,
    COURSE_STANDING_Z_M,
    VEL_CMD_DIM,
    CourseEvalCriteria,
    CourseMode,
    LaneCourseSpec,
    LaneEpisodeTracker,
    ObstacleBox,
    course_episode_limit_s,
    build_parkour_course,
    compute_lane_steering_cmd,
)


@dataclass(frozen=True)
class ScenarioSpec:
    slug: str
    title: str
    course_mode: CourseMode | None  # None for flat-ground locomotion showcase
    speed_mode: str  # "low", "high", or "low_to_high"
    max_duration_s: float
    flat_goal_x: float = 11.0
    camera_distance: float = 5.6
    camera_lead_m: float = 1.25


def default_scenario_specs() -> list[ScenarioSpec]:
    """Standard 5-skill + 2 continuous multi-obstacle scenarios aligned with IsaacSim eval."""
    return [
        ScenarioSpec(
            slug="01_locomotion",
            title="Locomotion (Flat Ground: Low -> High Speed)",
            course_mode=None,
            speed_mode="low_to_high",
            max_duration_s=course_episode_limit_s(None),
            flat_goal_x=11.0,
            camera_distance=5.2,
            camera_lead_m=1.0,
        ),
        ScenarioSpec(
            slug="02_low_step",
            title="Low-Step (35 cm Box, Low Speed)",
            course_mode="single_step_35",
            speed_mode="low",
            max_duration_s=course_episode_limit_s("single_step_35"),
        ),
        ScenarioSpec(
            slug="03_high_step",
            title="High-Step (35 cm Box, High Speed)",
            course_mode="single_step_35",
            speed_mode="high",
            max_duration_s=course_episode_limit_s("single_step_35"),
        ),
        ScenarioSpec(
            slug="04_low_climb_76",
            title="Low-Climb (76 cm Box, Low Speed)",
            course_mode="single_climb_76",
            speed_mode="low",
            max_duration_s=course_episode_limit_s("single_climb_76"),
        ),
        ScenarioSpec(
            slug="05_high_climb_76",
            title="High-Climb (76 cm Box, High Speed)",
            course_mode="single_climb_76",
            speed_mode="high",
            max_duration_s=course_episode_limit_s("single_climb_76"),
        ),
        ScenarioSpec(
            slug="06_multi_course_low",
            title="Multi-Obstacle Parkour (35->76->35->76 cm, Low Speed)",
            course_mode="multi_course",
            speed_mode="low",
            max_duration_s=course_episode_limit_s("multi_course"),
            camera_distance=6.0,
            camera_lead_m=1.40,
        ),
        ScenarioSpec(
            slug="07_multi_course_high",
            title="Multi-Obstacle Parkour (35->76->35->76 cm, High Speed)",
            course_mode="multi_course",
            speed_mode="high",
            max_duration_s=course_episode_limit_s("multi_course"),
            camera_distance=6.0,
            camera_lead_m=1.40,
        ),
    ]


def build_lanes_for_scenario(
    spec: ScenarioSpec,
    *,
    num_lanes: int,
    yaw_max_deg: float,
    yaw_deg: float | None,
    lane_id: int | None,
    repeats: int,
    lane_start: int,
    lane_stop: int | None,
    seed: int,
) -> list[LaneCourseSpec]:
    """Generate lane specs identical to IsaacSim ``eval_parkour_course.py`` (re-centered to y=0)."""
    if spec.course_mode is None:
        if lane_id not in (None, 0):
            raise ValueError("Flat locomotion only has lane 0")
        return [
            LaneCourseSpec(
                lane_id=0,
                origin_x=0.0,
                origin_y=0.0,
                obstacles=(),
                goal_x=float(spec.flat_goal_x),
            )
        ]

    course = build_parkour_course(
        spec.course_mode,
        num_lanes,
        speed_mode=spec.speed_mode,  # type: ignore[arg-type]
        yaw_max_deg=yaw_max_deg,
        yaw_deg=yaw_deg,
        lane_id=lane_id,
        repeats=repeats,
        lane_start=lane_start,
        lane_stop=lane_stop,
        seed=int(seed),
        build_mesh=False,
    )
    local_lanes: list[LaneCourseSpec] = []
    for lane in course.lanes:
        local_obs = tuple(
            ObstacleBox(
                name=ob.name,
                center_x=ob.center_x,
                center_y=ob.center_y - lane.origin_y,
                length_x=ob.length_x,
                width_y=ob.width_y,
                height_z=ob.height_z,
                yaw_rad=ob.yaw_rad,
            )
            for ob in lane.obstacles
        )
        local_lanes.append(
            LaneCourseSpec(
                lane_id=lane.lane_id,
                origin_x=0.0,
                origin_y=0.0,
                obstacles=local_obs,
                goal_x=lane.goal_x,
            )
        )
    return local_lanes


def _lane_to_studio_boxes(lane: LaneCourseSpec) -> tuple[StudioBox, ...]:
    return tuple(
        StudioBox(
            name=ob.name,
            pos=(ob.center_x, ob.center_y, 0.5 * ob.height_z),
            quat_wxyz=yaw_to_quat_wxyz(ob.yaw_rad),
            size_xyz=(ob.length_x, ob.width_y, ob.height_z),
        )
        for ob in lane.obstacles
    )


def preprocess_mujoco_d435i_depth(
    raw_depth_hw: np.ndarray,
    *,
    far_frustum: float,
    target_hw: tuple[int, int] = (58, 87),
    crop_top: int = 2,
    crop_left: int = 4,
    crop_right: int = 4,
    near_clip: float = 0.3,
    far_clip: float = 3.0,
    empty_threshold: float = 0.15,
) -> np.ndarray:
    """Exact mirror of ``ClassicBackend.render_cameras`` + ``DepthShmPlugin._resize_clip_normalize``."""
    depth = np.asarray(raw_depth_hw, dtype=np.float32)
    depth = np.where(depth >= far_frustum * 0.99, far_clip, depth)
    depth = np.nan_to_num(depth, nan=far_clip, posinf=far_clip, neginf=near_clip)

    right_end = -crop_right if crop_right > 0 else None
    depth = depth[crop_top:, crop_left:right_end]
    depth = np.clip(depth, near_clip, far_clip)

    if depth.shape != target_hw:
        t = torch.from_numpy(np.ascontiguousarray(depth))[None, None]
        t = F.interpolate(t, size=target_hw, mode="bicubic", align_corners=False, antialias=True)
        depth = t[0, 0].numpy()

    depth = np.minimum(depth, far_clip)
    depth = np.where(depth < empty_threshold, far_clip, depth)
    return ((depth - near_clip) / (far_clip - near_clip) - 0.5).astype(np.float32)


def run_and_record_lane(
    bundle: OnnxDepthStudentBundle,
    spec: ScenarioSpec,
    lane: LaneCourseSpec,
    out_mp4: Path | None,
    out_json: Path | None,
    *,
    width: int = 1280,
    height: int = 720,
    control_hz: int = COURSE_CONTROL_HZ,
    video_fps: int = COURSE_CONTROL_HZ,
    sim_hz: int = 500,
    depth_hz: float = 50.0,
    depth_latency_frames: int = COURSE_DEPTH_LATENCY_FRAMES,
    standing_z: float = COURSE_STANDING_Z_M,
    enable_lane_steer: bool = True,
    criteria: CourseEvalCriteria | None = None,
    viz_overlay: bool = True,
    require_foot_contacts: bool = True,
    record_video: bool = True,
) -> dict:
    """Run one closed-loop MuJoCo sim2sim lane under the exact IsaacSim eval contract."""
    if sim_hz % control_hz != 0:
        raise ValueError(f"sim_hz ({sim_hz}) must be divisible by control_hz ({control_hz})")
    if video_fps <= 0 or control_hz % video_fps:
        raise ValueError(f"video fps ({video_fps}) must divide the control rate ({control_hz})")
    video_interval = control_hz // video_fps
    substeps = sim_hz // control_hz
    dt_sim = 1.0 / sim_hz
    dt_ctrl = 1.0 / control_hz
    depth_every = max(1, int(round(control_hz / depth_hz)))
    eval_criteria = criteria if criteria is not None else CourseEvalCriteria()

    boxes = _lane_to_studio_boxes(lane)
    model = build_studio_g1_model(
        boxes,
        add_d435i_camera=True,
        timestep=dt_sim,
        width=width,
        height=height,
    )
    # Software rendering stays responsive with a smaller shadow map.
    if os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1":
        model.vis.quality.shadowsize = 512
        model.vis.quality.offsamples = 0
    data = mujoco.MjData(model)

    mj_joint_names = [
        model.joint(i).name
        for i in range(model.njnt)
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    if len(mj_joint_names) != len(bundle.joint_names):
        raise RuntimeError(
            f"DOF mismatch: MuJoCo has {len(mj_joint_names)}, ONNX has {len(bundle.joint_names)}"
        )
    real2model = [mj_joint_names.index(n) for n in bundle.joint_names]
    model2real = [bundle.joint_names.index(n) for n in mj_joint_names]

    default_q_robot = bundle.default_joint_pos[model2real].astype(np.float64)
    action_scale_robot = bundle.action_scale[model2real].astype(np.float64)
    kp_robot = bundle.kp[model2real].astype(np.float64)
    kd_robot = bundle.kd[model2real].astype(np.float64)
    ctrl_lo = model.actuator_ctrlrange[:, 0].astype(np.float64)
    ctrl_hi = model.actuator_ctrlrange[:, 1].astype(np.float64)

    anchor_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bundle.anchor_body_name)
    if anchor_body_id < 0:
        raise RuntimeError(f"Anchor body '{bundle.anchor_body_name}' not found in MuJoCo model")
    d435i_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, D435I_CAMERA_NAME)
    if d435i_cam_id < 0:
        raise RuntimeError(f"Camera '{D435I_CAMERA_NAME}' not found in MuJoCo model")

    # Initialize upright default stance matching IsaacSim _reset_robots_to_lanes (standing_z=0.78).
    data.qpos[0:3] = [lane.origin_x, lane.origin_y, float(standing_z)]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7 : 7 + len(mj_joint_names)] = default_q_robot
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    depth_renderer = mujoco.Renderer(model, height=D435I_HEIGHT, width=D435I_WIDTH)
    depth_renderer.enable_depth_rendering()
    depth_opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(depth_opt)
    depth_opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
    far_frustum = float(model.vis.map.zfar) * float(model.stat.extent)

    cam = PanoramicChaseCamera(
        travel_yaw_rad=0.0,
        distance=spec.camera_distance,
        side_angle_deg=48.0,
        elevation_deg=-19.0,
        lead_forward_m=spec.camera_lead_m,
    )
    cam.reset(data.qpos[0:3])

    obs_names = bundle.observation_names or [
        "actions",
        "base_ang_vel",
        "dof_pos",
        "dof_vel",
        "robot_anchor_projected_gravity",
        "velocity_command",
        "placeholder",
    ]

    last_action_model = np.zeros(len(mj_joint_names), dtype=np.float32)
    cached_depth_latent: np.ndarray | None = None
    last_norm_depth: np.ndarray | None = None
    depth_ring: deque[np.ndarray] = deque(maxlen=max(1, int(depth_latency_frames) + 1))
    pelvis_trail: list[np.ndarray] = []
    max_steps = int(round(spec.max_duration_s * control_hz))
    fail_tail_steps = int(round(0.5 * control_hz))

    tracker = LaneEpisodeTracker(
        lane, dt=dt_ctrl, criteria=eval_criteria, require_foot_contacts=require_foot_contacts
    )
    terrain_geoms = {model.geom(name).id for name in ("floor", *(box.name for box in boxes))}
    foot_side = {
        i: int(name.startswith("right_"))
        for i in range(model.ngeom)
        if (name := model.geom(i).name).startswith(("left_foot", "right_foot"))
        and name.endswith("_collision")
    }
    tail_countdown = -1
    total_frames = 0
    world_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    rec: StudioVideoRenderer | None = None
    try:
        if record_video:
            if out_mp4 is None:
                raise ValueError("out_mp4 is required when record_video=True")
            rec = StudioVideoRenderer(model, out_mp4, width=width, height=height, fps=video_fps)

        for step in range(max_steps):
            sim_t = step * dt_ctrl

            if cached_depth_latent is None or (step % depth_every == 0):
                depth_renderer.update_scene(data, camera=d435i_cam_id, scene_option=depth_opt)
                depth_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                raw_depth = depth_renderer.render()
                fresh_norm = preprocess_mujoco_d435i_depth(
                    raw_depth,
                    far_frustum=far_frustum,
                    target_hw=bundle.depth_hw,
                )
                if not depth_ring:
                    for _ in range(depth_ring.maxlen):
                        depth_ring.append(fresh_norm)
                else:
                    depth_ring.append(fresh_norm)
                last_norm_depth = depth_ring[0]
                cached_depth_latent = bundle.encode_depth(last_norm_depth)

            if rec is not None:
                pelvis_trail.append(data.qpos[0:3].copy())
                cam.update(data.qpos[0:3])
            if rec is not None and step % video_interval == 0:
                trail_arr = np.asarray(pelvis_trail, dtype=np.float64)

                def _draw_stage2_overlay(scene, _trail=trail_arr) -> None:
                    add_scene_box(scene, (0.0, 0.0, 0.002), (0.04, 1.2, 0.002), COLOR_START_LINE)
                    if lane.obstacles:
                        add_scene_box(
                            scene,
                            (lane.goal_x, 0.0, 0.003),
                            (0.06, 1.4, 0.003),
                            COLOR_GOAL_LINE,
                        )
                    if viz_overlay:
                        add_scene_line(
                            scene,
                            (0.0, 0.0, 0.015),
                            (lane.goal_x, 0.0, 0.015),
                            0.008,
                            (0.08, 0.85, 0.78, 0.50),
                        )
                        draw_polyline(scene, _trail, 0.013, (0.14, 0.88, 0.42, 0.90), stride=2)
                        draw_d435i_frustum(scene, data, d435i_cam_id)

                rec.capture(
                    data,
                    cam.camera,
                    overlay_fn=_draw_stage2_overlay,
                    depth_pip=last_norm_depth if viz_overlay else None,
                )

            # Build observations in exact ONNX metadata order.
            root_pos = data.qpos[0:3]
            base_ang_vel = data.qvel[3:6].astype(np.float32)
            dof_pos_rel_model = (data.qpos[7:36] - default_q_robot)[real2model].astype(np.float32)
            dof_vel_model = data.qvel[6:35][real2model].astype(np.float32)

            torso_rmat = data.xmat[anchor_body_id].reshape(3, 3)
            anchor_proj_grav = (torso_rmat.T @ world_down).astype(np.float32)

            active_speed = (
                ("low" if sim_t < 5.0 else "high")
                if spec.speed_mode == "low_to_high"
                else spec.speed_mode
            )
            cmd_idx = compute_lane_steering_cmd(
                float(root_pos[1]),
                lane.origin_y,
                active_speed,  # type: ignore[arg-type]
                enable_lane_steer=enable_lane_steer,
            )
            vel_cmd = np.zeros(VEL_CMD_DIM, dtype=np.float32)
            vel_cmd[cmd_idx] = 1.0

            term_map = {
                "actions": last_action_model,
                "base_ang_vel": base_ang_vel,
                "dof_pos": dof_pos_rel_model,
                "dof_vel": dof_vel_model,
                "robot_anchor_projected_gravity": anchor_proj_grav,
                "velocity_command": vel_cmd,
                "placeholder": cached_depth_latent,
            }
            obs_vec = np.concatenate([term_map[name] for name in obs_names], axis=0).astype(np.float32)

            action_model = bundle.act(obs_vec)
            last_action_model = action_model
            action_robot = action_model[model2real].astype(np.float64)
            target_q = default_q_robot + action_scale_robot * action_robot

            for _ in range(substeps):
                q = data.qpos[7:36]
                qd = data.qvel[6:35]
                tau = kp_robot * (target_q - q) - kd_robot * qd
                data.ctrl[:] = np.clip(tau, ctrl_lo, ctrl_hi)
                mujoco.mj_step(model, data)

            rx = float(data.qpos[0])
            ry = float(data.qpos[1])
            rz = float(data.qpos[2])
            torso_rmat_post = data.xmat[anchor_body_id].reshape(3, 3)
            grav_post = torso_rmat_post.T @ world_down
            grav_x = float(grav_post[0])
            grav_z = float(grav_post[2])

            if tracker.active:
                foot_contacts = []
                if require_foot_contacts:
                    for contact in data.contact:
                        if contact.geom1 in terrain_geoms:
                            side = foot_side.get(contact.geom2)
                        elif contact.geom2 in terrain_geoms:
                            side = foot_side.get(contact.geom1)
                        else:
                            continue
                        if side is not None and abs(contact.frame[2]) >= 0.7 and contact.dist <= 0.004:
                            foot_contacts.append((side, *contact.pos))
                tracker.step(step, rx, ry, rz, grav_x, grav_z, tuple(foot_contacts))
                if not tracker.active:
                    if tracker.succeeded or not record_video:
                        break
                    tail_countdown = fail_tail_steps
            elif tail_countdown >= 0:
                if tail_countdown == 0:
                    break
                tail_countdown -= 1

        total_frames = rec.num_frames if rec is not None else (step + 1)
    finally:
        if rec is not None:
            rec.close()
        try:
            depth_renderer.close()
        except Exception:
            pass

    finish_time_s = (
        round(tracker.finish_step * dt_ctrl, 2)
        if tracker.succeeded and tracker.finish_step > 0
        else None
    )
    meta = {
        "stage": "stage2a_student_mujoco_sim2sim",
        "onnx_bundle": str(bundle.bundle_dir),
        "scenario": spec.slug,
        "title": spec.title,
        "course_mode": spec.course_mode or "locomotion",
        "speed_mode": spec.speed_mode,
        "lane_id": int(lane.lane_id),
        "sim_hz": sim_hz,
        "control_hz": control_hz,
        "depth_hz": depth_hz,
        "depth_latency_frames": int(depth_latency_frames),
        "standing_z": float(standing_z),
        "enable_lane_steer": bool(enable_lane_steer),
        "frames": int(total_frames),
        "video_fps": video_fps if record_video else None,
        "duration_s": round(total_frames / video_fps if record_video else total_frames * dt_ctrl, 2),
        "succeeded": bool(tracker.succeeded),
        "failed": bool(tracker.failed),
        "fail_reason": tracker.fail_reason,
        "failure_zone": tracker.failure_zone,
        "finish_time_s": finish_time_s,
        "max_x_m": round(tracker.max_x, 3),
        "goal_x_m": round(lane.goal_x, 3),
        "obstacles": [ob.layout(lane.origin_y) for ob in lane.obstacles],
        "foot_contact_evidence": tracker.contact_evidence(),
        "obstacles_mounted": {
            ob.name: bool(tracker.mounted_obstacles[i]) for i, ob in enumerate(lane.obstacles)
        },
        "obstacles_passed": {
            ob.name: bool(tracker.passed_obstacles[i]) for i, ob in enumerate(lane.obstacles)
        },
        "video": str(out_mp4) if out_mp4 is not None else "",
    }
    if out_json is not None and record_video:
        out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-dir",
        required=True,
        help="Path to ONNX bundle dir containing depth_backbone.onnx & student.onnx (or matching .pt path)",
    )
    parser.add_argument("--output-dir", default="", help="Directory for output .mp4 and meta/ (required unless --eval-only)")
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional subset of scenario slugs (default: all 7 scenarios)",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--video-fps", type=int, default=COURSE_CONTROL_HZ)
    parser.add_argument("--depth-hz", type=float, default=50.0)
    parser.add_argument(
        "--depth-latency-frames",
        type=int,
        default=COURSE_DEPTH_LATENCY_FRAMES,
        help="Ring-buffer depth latency frames (3 @ 50Hz = 60ms, matches IsaacSim WarpDepthImageObsTerm)",
    )
    parser.add_argument(
        "--yaw-max-deg",
        type=float,
        default=20.0,
        help="Obstacle yaw randomization bound in degrees (default: 20.0, matches IsaacSim eval_parkour_course)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Deterministic lane RNG seed (default: 123, matches IsaacSim eval_parkour_course)",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=64,
        help="Number of build_parkour_course lanes to search (or evaluate in --eval-only mode)",
    )
    parser.add_argument("--yaw-deg", type=float, help="Set every obstacle to this exact yaw")
    parser.add_argument("--lane-id", type=int, help="Evaluate or record only this seeded lane ID")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--lane-start", type=int, default=0)
    parser.add_argument("--lane-stop", type=int)
    parser.add_argument("--keep-failures", action="store_true", help="Keep failed recordings for diagnosis")
    parser.add_argument("--no-lane-steer", action="store_true")
    parser.add_argument("--official", action="store_true", help="Use paper single-obstacle size and fixed speed settings")
    parser.add_argument("--max-episode-s", type=float, help="Override the episode horizon")
    parser.add_argument("--no-viz-overlay", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Benchmark all --max-attempts lanes without recording MP4s and print IsaacSim-aligned JSON report",
    )
    parser.add_argument("--eval-output", default="", help="Optional path to save --eval-only JSON report")
    args = parser.parse_args()
    if args.max_attempts < 1:
        parser.error("--max-attempts must be >= 1")
    if args.lane_id is not None and not 0 <= args.lane_id < args.max_attempts:
        parser.error("--lane-id must be in [0, --max-attempts)")
    if not args.eval_only and not args.output_dir:
        parser.error("--output-dir is required unless --eval-only is set")

    bundle = OnnxDepthStudentBundle.load(args.bundle_dir)
    specs = default_scenario_specs()
    if args.official:
        args.no_lane_steer = True
        specs = [
            ScenarioSpec(f"paper_{height}_{speed}", f"{height} cm, {speed}", mode, speed, 20.0)
            for height, mode in ((36, "single_step_36"), (58, "single_climb_58"), (76, "single_climb_76"))
            for speed in ("low", "high")
        ]
    if args.max_episode_s is not None:
        from dataclasses import replace
        specs = [replace(spec, max_duration_s=args.max_episode_s) for spec in specs]
    if args.scenarios:
        want = set(args.scenarios)
        specs = [s for s in specs if s.slug in want]
        if not specs:
            raise ValueError(f"No matching scenarios for {args.scenarios}")

    if args.eval_only:
        report: dict[str, dict] = {}
        for spec in specs:
            lanes = build_lanes_for_scenario(
                spec,
                num_lanes=args.max_attempts,
                yaw_max_deg=args.yaw_max_deg,
                yaw_deg=args.yaw_deg,
                lane_id=args.lane_id,
                repeats=args.repeats,
                lane_start=args.lane_start,
                lane_stop=args.lane_stop,
                seed=args.seed,
            )
            results = []
            for lane in lanes:
                res = run_and_record_lane(
                    bundle,
                    spec,
                    lane,
                    None,
                    None,
                    width=args.width,
                    height=args.height,
                    depth_hz=args.depth_hz,
                    depth_latency_frames=args.depth_latency_frames,
                    enable_lane_steer=not args.no_lane_steer,
                    viz_overlay=False,
                    require_foot_contacts=True,
                    record_video=False,
                )
                results.append(res)
            n = len(results)
            succ = [r for r in results if r["succeeded"]]
            fail = [r for r in results if r["failed"]]
            obs_names_list = [ob.name for ob in lanes[0].obstacles]
            mount_rates = {
                f"obs{k}_{name}": round(
                    sum(1 for r in results if r["obstacles_mounted"].get(name)) / n, 4
                )
                for k, name in enumerate(obs_names_list)
            }
            pass_rates = {
                f"obs{k}_{name}": round(
                    sum(1 for r in results if r["obstacles_passed"].get(name)) / n, 4
                )
                for k, name in enumerate(obs_names_list)
            }
            summary = {
                "bundle": str(bundle.bundle_dir),
                "scenario": spec.slug,
                "num_lanes": n,
                "layout_count": args.max_attempts,
                "repeats": args.repeats,
                "yaw_max_deg": args.yaw_max_deg,
                "yaw_deg": args.yaw_deg,
                "max_episode_s": spec.max_duration_s,
                "seed": args.seed,
                "success_rate": round(len(succ) / n, 4),
                "succeeded": len(succ),
                "failed": len(fail),
                "timed_out": n - len(succ) - len(fail),
                "mean_max_x_m": round(float(np.mean([r["max_x_m"] for r in results])), 3),
                "mean_finish_time_s": (
                    round(float(np.mean([r["finish_time_s"] for r in succ])), 2)
                    if succ
                    else None
                ),
                "stage_mount_rates": mount_rates,
                "stage_pass_rates": pass_rates,
                "fail_reasons": dict(
                    sorted(collections.Counter(r["fail_reason"] for r in fail if r["fail_reason"]).items())
                ),
                "failure_zones": dict(
                    sorted(collections.Counter(r["failure_zone"] for r in fail if r["failure_zone"]).items())
                ),
                "winning_lanes": [r["lane_id"] for r in succ],
                "lanes": results,
            }
            report[spec.slug] = summary
            print(
                f"[stage2-mj-eval] {spec.slug:22s} | succ={len(succ):2d}/{n} ({100*len(succ)/n:5.1f}%) | "
                f"mount={mount_rates} | pass={pass_rates} | reasons={summary['fail_reasons']}",
                flush=True,
            )
        if args.eval_output:
            p = Path(args.eval_output)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return

    out_dir = Path(args.output_dir)
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        out_mp4 = out_dir / f"{spec.slug}.mp4"
        out_json = meta_dir / f"{spec.slug}.json"
        if out_mp4.is_file() and out_mp4.stat().st_size > 0 and not args.force:
            print(f"[stage2-mj] SKIP existing: {out_mp4}", flush=True)
            continue

        lanes = build_lanes_for_scenario(
            spec,
            num_lanes=args.max_attempts,
            yaw_max_deg=args.yaw_max_deg,
            yaw_deg=args.yaw_deg,
            lane_id=args.lane_id,
            repeats=args.repeats,
            lane_start=args.lane_start,
            lane_stop=args.lane_stop,
            seed=args.seed,
        )
        chosen_lane = lanes[0]
        attempts_tried = 1
        if len(lanes) > 1 or not args.keep_failures:
            best_key = (-1, -1, -1, -1.0)
            for idx, cand_lane in enumerate(lanes):
                probe = run_and_record_lane(
                    bundle,
                    spec,
                    cand_lane,
                    None,
                    None,
                    width=args.width,
                    height=args.height,
                    depth_hz=args.depth_hz,
                    depth_latency_frames=args.depth_latency_frames,
                    enable_lane_steer=not args.no_lane_steer,
                    viz_overlay=False,
                    require_foot_contacts=True,
                    record_video=False,
                )
                n_pass = sum(1 for v in probe["obstacles_passed"].values() if v)
                n_mount = sum(1 for v in probe["obstacles_mounted"].values() if v)
                key = (1 if probe["succeeded"] else 0, n_pass, n_mount, float(probe["max_x_m"]))
                attempts_tried = idx + 1
                if key > best_key:
                    best_key = key
                    chosen_lane = cand_lane
                if probe["succeeded"]:
                    print(
                        f"[stage2-mj] {spec.slug}: found TRUE SUCCESS on lane {cand_lane.lane_id} "
                        f"({attempts_tried}/{len(lanes)}, yaw={args.yaw_deg if args.yaw_deg is not None else f'±{args.yaw_max_deg:g}'}deg, "
                        f"t={probe['finish_time_s']}s, max_x={probe['max_x_m']:.2f}m); rendering HD video...",
                        flush=True,
                    )
                    break
            else:
                if not args.keep_failures:
                    print(f"[stage2-mj] {spec.slug}: no complete success in {len(lanes)} lanes", flush=True)
                    continue
                print(
                    f"[stage2-mj] {spec.slug}: no strict full success in {len(lanes)} lanes "
                    f"(yaw<=±{args.yaw_max_deg:g}deg); rendering best lane {chosen_lane.lane_id} "
                    f"(passed={best_key[1]}, mounted={best_key[2]}, max_x={best_key[3]:.2f}m)...",
                    flush=True,
                )

        pending_mp4 = out_mp4.with_suffix(".pending.mp4")
        meta = run_and_record_lane(
            bundle,
            spec,
            chosen_lane,
            pending_mp4,
            None,
            video_fps=args.video_fps,
            width=args.width,
            height=args.height,
            depth_hz=args.depth_hz,
            depth_latency_frames=args.depth_latency_frames,
            enable_lane_steer=not args.no_lane_steer,
            viz_overlay=not args.no_viz_overlay,
            require_foot_contacts=True,
            record_video=True,
        )
        meta["attempts_tried"] = attempts_tried
        meta["yaw_max_deg"] = args.yaw_max_deg
        meta["seed"] = args.seed
        meta["yaw_deg"] = args.yaw_deg
        meta["max_episode_s"] = spec.max_duration_s
        if not meta["succeeded"] and not args.keep_failures:
            pending_mp4.unlink(missing_ok=True)
            print(f"[stage2-mj] {spec.slug}: recording did not reproduce the successful evaluation", flush=True)
            continue
        pending_mp4.replace(out_mp4)
        meta["video"] = str(out_mp4)
        out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        status = (
            "SUCCESS"
            if meta["succeeded"]
            else (f"FAIL({meta['fail_reason']})" if meta["failed"] else "TIMEOUT")
        )
        print(
            f"[stage2-mj] Saved {out_mp4.name} | {status} (lane {chosen_lane.lane_id}, tried {attempts_tried}) | "
            f"max_x={meta['max_x_m']:.2f}/{meta['goal_x_m']:.2f}m | dur={meta['duration_s']:.2f}s | "
            f"mounted={meta['obstacles_mounted']} | passed={meta['obstacles_passed']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
