"""Reference-free parkour course generator and diagnostic evaluator utilities.

Builds procedural single-obstacle (PHP paper Section IV-B1) and multi-obstacle
continuous parkour courses as trimesh/OBJ terrains, plus a minimal standing
dummy motion NPZ so IsaacSim/Holosoma can instantiate the exact D435i Warp
depth camera and G1 robot without any reference motion tracking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

CourseMode = Literal["single_step_35", "single_step_36", "single_climb_58", "single_climb_76", "multi_course", "locomotion"]
SpeedMode = Literal["low", "high"]

COURSE_DEPTH_LATENCY_FRAMES = 3
COURSE_STANDING_Z_M = 0.78
COURSE_CONTROL_HZ = 50


def course_episode_limit_s(mode: CourseMode | None) -> float:
    if mode in (None, "locomotion"):
        return 10.0
    return 45.0 if mode == "multi_course" else 20.0

# Discrete 15-dim one-hot velocity_command indices matching PhpMotionCommand
# and holosoma_inference.policies.depth_distillation.DepthDistillationPolicy.
VEL_CMD_DIM = 15
VEL_CMD_CODES: dict[SpeedMode, dict[str, int]] = {
    "low": {
        "stand": 0,
        "forward": 1,
        "left_45": 2,
        "left_90": 3,
        "right_45": 4,
        "right_90": 5,
    },
    "high": {
        "stand": 0,
        "forward": 6,
        "left_45": 7,
        "left_90": 8,
        "right_45": 9,
        "right_90": 10,
    },
}


@dataclass(frozen=True)
class ObstacleBox:
    """Single grounded parkour box placed inside one evaluation lane."""

    name: str
    center_x: float
    center_y: float
    length_x: float
    width_y: float
    height_z: float
    yaw_rad: float

    def layout(self, origin_y: float) -> dict[str, float | str]:
        return {
            "name": self.name,
            "center_x_m": self.center_x,
            "center_y_m": self.center_y - origin_y,
            "length_m": self.length_x,
            "width_m": self.width_y,
            "height_m": self.height_z,
            "yaw_deg": math.degrees(self.yaw_rad),
        }

    @property
    def near_x(self) -> float:
        half_x = 0.5 * (
            abs(self.length_x * math.cos(self.yaw_rad))
            + abs(self.width_y * math.sin(self.yaw_rad))
        )
        return self.center_x - half_x

    @property
    def far_x(self) -> float:
        half_x = 0.5 * (
            abs(self.length_x * math.cos(self.yaw_rad))
            + abs(self.width_y * math.sin(self.yaw_rad))
        )
        return self.center_x + half_x


@dataclass(frozen=True)
class LaneCourseSpec:
    """Complete obstacle sequence and goal threshold for one parallel lane."""

    lane_id: int
    origin_x: float
    origin_y: float
    obstacles: tuple[ObstacleBox, ...]
    goal_x: float


@dataclass
class CourseBundle:
    """Combined multi-lane terrain mesh and per-lane metadata."""

    mode: CourseMode
    speed_mode: SpeedMode
    lane_spacing: float
    lanes: tuple[LaneCourseSpec, ...]
    mesh: Any = None

    @property
    def num_lanes(self) -> int:
        return len(self.lanes)

    def env_origins(self) -> np.ndarray:
        return np.array(
            [[lane.origin_x, lane.origin_y, 0.0] for lane in self.lanes],
            dtype=np.float32,
        )


def _make_box_mesh(
    center_xyz: tuple[float, float, float],
    size_xyz: tuple[float, float, float],
    yaw_rad: float = 0.0,
) -> Any:
    import trimesh

    box = trimesh.creation.box(extents=size_xyz)
    tf = np.eye(4, dtype=np.float64)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    tf[0, 0], tf[0, 1] = c, -s
    tf[1, 0], tf[1, 1] = s, c
    tf[0, 3], tf[1, 3], tf[2, 3] = center_xyz
    box.apply_transform(tf)
    return box


def build_parkour_course(
    mode: CourseMode,
    num_lanes: int,
    *,
    speed_mode: SpeedMode = "low",
    yaw_max_deg: float = 20.0,
    yaw_deg: float | None = None,
    lane_id: int | None = None,
    repeats: int = 1,
    lane_start: int = 0,
    lane_stop: int | None = None,
    seed: int = 123,
    lane_spacing: float = 6.0,
    goal_margin_m: float = 1.5,
    build_mesh: bool = True,
) -> CourseBundle:
    """Build a multi-lane reference-free parkour course mesh.

    Parameters
    ----------
    mode:
        - ``single_step_35``: single 0.35 m step box (PHP Sec. IV-B1 setup)
        - ``single_climb_76``: single 0.76 m climb box (PHP Sec. IV-B1 setup)
        - ``multi_course``: 4-obstacle continuous course
          (0.35 m step -> 0.76 m climb -> 0.35 m step -> 0.76 m climb)
    num_lanes:
        Number of parallel lanes (matches ``num_envs``).
    speed_mode:
        ``"low"`` (~1.0 m/s, initial approach 1.5..3.0 m) or
        ``"high"`` (~2.0 m/s, initial approach 3.0..4.5 m).
    yaw_max_deg:
        Symmetric obstacle yaw randomization bound in degrees (paper default: 20).
    yaw_deg:
        Exact obstacle yaw in degrees, when supplied.
    lane_id:
        If supplied, select only that seeded lane and place it at world Y=0.
    seed:
        Deterministic RNG seed for lane layouts.
    lane_spacing:
        Lateral spacing (meters) between parallel lanes along Y.
    goal_margin_m:
        Extra forward distance past the final obstacle required for success (paper: 1.5 m).
    """
    if num_lanes < 1:
        raise ValueError(f"num_lanes must be >= 1, got {num_lanes}")
    if yaw_max_deg < 0.0 or yaw_max_deg > 45.0:
        raise ValueError(f"yaw_max_deg must be in [0, 45], got {yaw_max_deg}")
    if yaw_deg is not None and not -45.0 <= yaw_deg <= 45.0:
        raise ValueError(f"yaw_deg must be in [-45, 45], got {yaw_deg}")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    total = num_lanes * repeats
    stop = total if lane_stop is None else lane_stop
    if lane_id is not None:
        lane_start, stop = lane_id, lane_id + 1
    if not 0 <= lane_start < stop <= total:
        raise ValueError(f"Invalid lane range [{lane_start}, {stop}) for {total} trials")
    if speed_mode not in ("low", "high"):
        raise ValueError(f"Unknown speed_mode: {speed_mode!r}")

    rng = np.random.default_rng(seed)
    yaw_max_rad = math.radians(yaw_max_deg)
    fixed_yaw_rad = math.radians(yaw_deg) if yaw_deg is not None else None

    def sample_yaw() -> float:
        sampled = float(rng.uniform(-yaw_max_rad, yaw_max_rad))
        return sampled if fixed_yaw_rad is None else fixed_yaw_rad

    approach_lo, approach_hi = (1.5, 3.0) if speed_mode == "low" else (3.0, 4.5)

    lanes: list[LaneCourseSpec] = []
    meshes: list[trimesh.Trimesh] = []
    max_x_extent = 0.0
    layouts = []

    for i in range(num_lanes):
        origin_y = 0.0
        obstacles: list[ObstacleBox] = []

        single_boxes = {
            "single_step_35": ("step_35", 0.80, 0.35),
            "single_step_36": ("step_36", 0.80, 0.36),
            "single_climb_58": ("climb_58", 1.20, 0.58),
            "single_climb_76": ("climb_76", 1.20, 0.76),
        }
        if mode == "locomotion":
            pass
        elif mode in single_boxes:
            name, length_x, height_z = single_boxes[mode]
            approach = float(rng.uniform(approach_lo, approach_hi))
            yaw = sample_yaw()
            obstacles.append(ObstacleBox(
                name=name,
                center_x=approach + 0.5 * length_x,
                center_y=origin_y,
                length_x=length_x,
                width_y=1.50,
                height_z=height_z,
                yaw_rad=yaw,
            ))
        elif mode == "multi_course":
            # 4-obstacle continuous parkour chain with randomized Locomotion buffers.
            stage_defs = (
                ("step_1_35", 0.80, 1.50, 0.35),
                ("climb_2_76", 1.20, 1.50, 0.76),
                ("step_3_35", 0.80, 1.50, 0.35),
                ("climb_4_76", 1.20, 1.50, 0.76),
            )
            cursor_x = 0.0
            buffer_lo, buffer_hi = (2.2, 3.2) if speed_mode == "low" else (2.8, 3.8)
            for idx, (name, length_x, width_y, height_z) in enumerate(stage_defs):
                gap = (
                    float(rng.uniform(approach_lo, approach_hi))
                    if idx == 0
                    else float(rng.uniform(buffer_lo, buffer_hi))
                )
                yaw = sample_yaw()
                half_x = 0.5 * (
                    abs(length_x * math.cos(yaw)) + abs(width_y * math.sin(yaw))
                )
                center_x = cursor_x + gap + half_x
                ob = ObstacleBox(
                    name=name,
                    center_x=center_x,
                    center_y=origin_y,
                    length_x=length_x,
                    width_y=width_y,
                    height_z=height_z,
                    yaw_rad=yaw,
                )
                obstacles.append(ob)
                cursor_x = ob.far_x
        else:
            raise ValueError(f"Unknown course mode: {mode!r}")

        layouts.append(tuple(obstacles))

    for i in range(lane_start, stop):
        origin_y = float(len(lanes) * lane_spacing)
        obstacles = tuple(replace(ob, center_y=origin_y) for ob in layouts[i % num_lanes])
        if build_mesh:
            for ob in obstacles:
                meshes.append(
                    _make_box_mesh(
                        (ob.center_x, ob.center_y, 0.5 * ob.height_z),
                        (ob.length_x, ob.width_y, ob.height_z),
                        yaw_rad=ob.yaw_rad,
                    )
                )

        goal_x = obstacles[-1].far_x + goal_margin_m if obstacles else 11.0
        max_x_extent = max(max_x_extent, goal_x)
        lanes.append(
            LaneCourseSpec(
                lane_id=i,
                origin_x=0.0,
                origin_y=origin_y,
                obstacles=tuple(obstacles),
                goal_x=goal_x,
            )
        )

    combined: Any = None
    if build_mesh:
        import trimesh

        # Ground floor slab spanning all lanes with generous margin on every side.
        x_min, x_max = -4.0, max_x_extent + 6.0
        y_min, y_max = -lane_spacing, len(lanes) * lane_spacing
        floor = _make_box_mesh(
            (0.5 * (x_min + x_max), 0.5 * (y_min + y_max), -0.05),
            (x_max - x_min, y_max - y_min, 0.10),
            yaw_rad=0.0,
        )
        meshes.append(floor)
        combined = trimesh.util.concatenate(meshes)
    return CourseBundle(
        mode=mode,
        speed_mode=speed_mode,
        lane_spacing=lane_spacing,
        lanes=tuple(lanes),
        mesh=combined,
    )


@dataclass(frozen=True)
class CourseEvalCriteria:
    """Single source of truth for closed-loop parkour evaluation across IsaacSim & MuJoCo.

    Thresholds are grounded in the 296 real PHP reference motions:
    - 35 cm steps: pelvis_z peak ~1.12 m, torso grav_z <= -0.79, grav_x >= -0.13
    - 76 cm climbs: pelvis_z peak ~1.54 m, torso grav_z <= +0.14, grav_x >= -0.13,
      tilt (> -0.35) duration <= 1.98 s (low) / 1.24 s (high)
    """

    fall_height_m: float = 0.28
    lateral_limit_m: float = 2.2
    inverted_grav_z: float = 0.55
    tilt_grav_z: float = -0.35
    max_tilt_s: float = 3.0
    backward_instant_grav_x: float = -0.75
    backward_sustained_grav_x: float = -0.55
    backward_sustained_s: float = 0.20
    step_mount_clearance_m: float = 0.50
    step_mount_max_grav_z: float = -0.50
    climb_mount_clearance_m: float = 0.48
    climb_mount_max_grav_z: float = -0.35
    mount_x_margin_m: float = 0.15
    pass_far_margin_m: float = 0.30
    pass_min_z_m: float = 0.48
    pass_max_grav_z: float = -0.50
    goal_min_z_m: float = 0.50
    goal_max_grav_z: float = -0.50
    post_finish_hold_s: float = 0.50
    post_finish_min_z_m: float = 0.45
    post_finish_max_grav_z: float = -0.45
    post_finish_min_grav_x: float = -0.45


@dataclass
class LaneEpisodeTracker:
    """Per-lane closed-loop state tracker enforcing genuine obstacle traversal & posture."""

    lane: LaneCourseSpec
    dt: float = 0.02
    criteria: CourseEvalCriteria = field(default_factory=CourseEvalCriteria)
    active: bool = True
    succeeded: bool = False
    failed: bool = False
    fail_reason: str = ""
    failure_zone: str = ""
    goal_crossed: bool = False
    finish_step: int = -1
    max_x: float = 0.0
    mounted_obstacles: list[bool] = field(init=False)
    passed_obstacles: list[bool] = field(init=False)
    tilt_steps: int = 0
    backward_steps: int = 0
    post_hold_remaining: int = 0
    require_foot_contacts: bool = False
    top_contact_step: list[int | None] = field(init=False)
    landing_step: list[int | None] = field(init=False)
    landed_feet: list[set[int]] = field(init=False)

    def __post_init__(self) -> None:
        n = len(self.lane.obstacles)
        self.top_contact_step = [None] * n
        self.landing_step = [None] * n
        self.landed_feet = [set() for _ in range(n)]
        self.mounted_obstacles = [False] * n
        self.passed_obstacles = [False] * n
        self._tilt_limit = max(1, int(round(self.criteria.max_tilt_s / self.dt)))
        self._backward_limit = max(
            1, int(round(self.criteria.backward_sustained_s / self.dt))
        )
        self._post_hold_steps = max(
            0, int(round(self.criteria.post_finish_hold_s / self.dt))
        )

    def contact_evidence(self) -> dict[str, dict[str, float | None]]:
        return {
            ob.name: {
                "top_contact_s": None if top is None else round(top * self.dt, 3),
                "both_feet_landed_s": None if landed is None else round(landed * self.dt, 3),
            }
            for ob, top, landed in zip(self.lane.obstacles, self.top_contact_step, self.landing_step)
        }

    def _fail(self, reason: str, step_idx: int, rx: float, ry: float) -> None:
        self.active = False
        self.failed = True
        self.succeeded = False
        self.fail_reason = reason
        self.finish_step = step_idx + 1
        self.failure_zone = classify_failure_zone(
            rx, ry, self.lane, lateral_limit=self.criteria.lateral_limit_m
        )

    def step(
        self,
        step_idx: int,
        rx: float,
        ry: float,
        rz: float,
        grav_x: float,
        grav_z: float,
        foot_contacts: tuple[tuple[int, float, float, float], ...] = (),
    ) -> None:
        """Advance one control tick using torso-anchor projected gravity (grav_x, grav_z)."""
        if not self.active:
            return
        if rx > self.max_x:
            self.max_x = rx

        c = self.criteria
        if self.goal_crossed:
            if (
                rz < c.post_finish_min_z_m
                or grav_z > c.post_finish_max_grav_z
                or grav_x < c.post_finish_min_grav_x
                or abs(ry - self.lane.origin_y) > c.lateral_limit_m
            ):
                self._fail("post_finish_fall", step_idx, rx, ry)
                return
            self.post_hold_remaining -= 1
            if self.post_hold_remaining <= 0:
                self.active = False
                self.succeeded = True
            return

        for k, ob in enumerate(self.lane.obstacles):
            if self.passed_obstacles[k]:
                continue
            cos_y, sin_y = math.cos(ob.yaw_rad), math.sin(ob.yaw_rad)
            for side, fx, fy, fz in foot_contacts:
                dx, dy = fx - ob.center_x, fy - ob.center_y
                box_x, box_y = cos_y * dx + sin_y * dy, -sin_y * dx + cos_y * dy
                if (
                    abs(box_x) <= 0.5 * ob.length_x + 0.05
                    and abs(box_y) <= 0.5 * ob.width_y + 0.05
                    and abs(fz - ob.height_z) <= 0.06
                ):
                    if self.top_contact_step[k] is None:
                        self.top_contact_step[k] = step_idx + 1
                if (
                    self.top_contact_step[k] is not None
                    and fx >= ob.far_x
                    and abs(fy - ob.center_y) <= 0.5 * ob.width_y + 0.35
                    and abs(fz) <= 0.08
                ):
                    self.landed_feet[k].add(side)
                    if len(self.landed_feet[k]) == 2 and self.landing_step[k] is None:
                        self.landing_step[k] = step_idx + 1

            if not self.mounted_obstacles[k]:
                dx, dy = rx - ob.center_x, ry - ob.center_y
                x_loc, y_loc = cos_y * dx + sin_y * dy, -sin_y * dx + cos_y * dy
                clearance, max_grav_z = (
                    (c.climb_mount_clearance_m, c.climb_mount_max_grav_z)
                    if ob.height_z >= 0.55
                    else (c.step_mount_clearance_m, c.step_mount_max_grav_z)
                )
                self.mounted_obstacles[k] = (
                    abs(x_loc) <= 0.5 * ob.length_x + c.mount_x_margin_m
                    and abs(y_loc) <= 0.5 * ob.width_y
                    and rz >= ob.height_z + clearance
                    and grav_z <= max_grav_z
                )

            if rx >= ob.far_x + c.pass_far_margin_m:
                mounted = (
                    self.top_contact_step[k] is not None
                    if self.require_foot_contacts
                    else self.mounted_obstacles[k]
                )
                if not mounted:
                    self._fail(f"bypassed_obs{k}_{ob.name}", step_idx, rx, ry)
                    return
                landed = not self.require_foot_contacts or self.landing_step[k] is not None
                if landed and rz >= c.pass_min_z_m and grav_z <= c.pass_max_grav_z:
                    self.mounted_obstacles[k] = True
                    self.passed_obstacles[k] = True

        # 2. Posture & fall checks (identical in IsaacSim and MuJoCo, zero debounce loopholes).
        self.tilt_steps = self.tilt_steps + 1 if grav_z > c.tilt_grav_z else 0
        self.backward_steps = (
            self.backward_steps + 1 if grav_x < c.backward_sustained_grav_x else 0
        )

        if rz < c.fall_height_m:
            self._fail("pelvis_low", step_idx, rx, ry)
            return
        if grav_z > c.inverted_grav_z:
            self._fail("inverted", step_idx, rx, ry)
            return
        if grav_x < c.backward_instant_grav_x or self.backward_steps >= self._backward_limit:
            self._fail("backward_fall", step_idx, rx, ry)
            return
        if self.tilt_steps >= self._tilt_limit:
            self._fail("prolonged_tilt", step_idx, rx, ry)
            return
        if abs(ry - self.lane.origin_y) > c.lateral_limit_m:
            self._fail("lateral_drift", step_idx, rx, ry)
            return

        # 3. Goal line crossing (requires ALL obstacles genuinely mounted & cleared).
        if (
            rx >= self.lane.goal_x
            and rz >= c.goal_min_z_m
            and grav_z <= c.goal_max_grav_z
            and all(self.passed_obstacles)
        ):
            self.goal_crossed = True
            self.finish_step = step_idx + 1
            if self._post_hold_steps == 0:
                self.active = False
                self.succeeded = True
            else:
                self.post_hold_remaining = self._post_hold_steps


def classify_failure_zone(
    robot_x: float,
    robot_y: float,
    lane: LaneCourseSpec,
    *,
    lateral_limit: float = 2.0,
    blind_zone_m: float = 0.90,
) -> str:
    """Attribute a fall or out-of-bounds failure to a diagnostic course zone.

    Zones help separate perception blind-zone failures (0..0.90 m before wall),
    climbing/pull-up failures (on/against obstacle), landing recovery failures
    (0..1.0 m past far edge), and flat-ground approach / lateral drift.
    """
    if abs(robot_y - lane.origin_y) > lateral_limit:
        return "lateral_drift"
    for idx, ob in enumerate(lane.obstacles):
        if robot_x < ob.near_x - blind_zone_m:
            return f"obs{idx}_{ob.name}:approach"
        if robot_x < ob.near_x:
            return f"obs{idx}_{ob.name}:wall_blind_zone"
        if robot_x <= ob.far_x:
            return f"obs{idx}_{ob.name}:on_obstacle"
        if robot_x <= ob.far_x + 1.0:
            return f"obs{idx}_{ob.name}:landing_recovery"
    return "post_final_obstacle"


def compute_lane_steering_cmd(
    robot_y: float,
    lane_y: float,
    speed_mode: SpeedMode,
    *,
    enable_lane_steer: bool = True,
    deadband_m: float = 0.55,
    sharp_turn_m: float = 1.25,
) -> int:
    """Choose the discrete 15D velocity_command index to keep robot centered in lane.

    Mirrors a human joystick operator steering the robot down a straight course
    using only discrete direction commands (never skill labels).
    """
    codes = VEL_CMD_CODES[speed_mode]
    if not enable_lane_steer:
        return codes["forward"]
    dy = robot_y - lane_y
    if dy > sharp_turn_m:
        return codes["right_90"]
    if dy > deadband_m:
        return codes["right_45"]
    if dy < -sharp_turn_m:
        return codes["left_90"]
    if dy < -deadband_m:
        return codes["left_45"]
    return codes["forward"]


def write_standing_dummy_motion_npz(
    template_motion_npz: str,
    out_path: str,
    env_origins: np.ndarray,
    *,
    num_frames: int = 2,
    standing_z: float = 0.78,
) -> str:
    """Create a minimal standing-pose motion NPZ matching the robot schema.

    Used solely so Holosoma's ``WholeBodyTrackingManager`` / ``PhpMotionCommand``
    initializes the robot in a clean upright standing pose at each lane's
    ``env_origins`` while ``eval_parkour_course.py`` drives the student purely
    with onboard depth + discrete ``vel_cmd`` (zero reference tracking).
    """
    with np.load(template_motion_npz, allow_pickle=False) as src:
        num_envs = int(env_origins.shape[0])
        total_frames = num_envs * num_frames

        # Take frame 0 (standing start pose in PHP motions) as the neutral template.
        jpos0 = np.asarray(src["joint_pos"][0], dtype=np.float32)
        jvel0 = np.zeros_like(jpos0, dtype=np.float32)
        bpos0 = np.asarray(src["body_pos_w"][0], dtype=np.float32).copy()
        bquat0 = np.asarray(src["body_quat_w"][0], dtype=np.float32)
        blvel0 = np.zeros_like(bpos0, dtype=np.float32)
        bavel0 = np.zeros_like(bpos0, dtype=np.float32)

        # Recenter template XY to (0, 0) and pelvis Z to standing_z.
        root_xy = bpos0[0, :2].copy()
        bpos0[:, :2] -= root_xy
        dz = standing_z - float(bpos0[0, 2])
        bpos0[:, 2] += dz
        if jpos0.shape[0] >= 7 and len(src["joint_names"]) == jpos0.shape[0] - 7:
            jpos0 = jpos0.copy()
            jpos0[:2] = 0.0
            jpos0[2] = standing_z

        body_pos = np.empty((total_frames, *bpos0.shape), dtype=np.float32)
        for i in range(num_envs):
            s0, s1 = i * num_frames, (i + 1) * num_frames
            body_pos[s0:s1] = bpos0[None, :, :] + env_origins[i][None, None, :]

        out_data: dict[str, np.ndarray] = {
            "fps": np.asarray(src["fps"]),
            "joint_names": np.asarray(src["joint_names"]),
            "body_names": np.asarray(src["body_names"]),
            "joint_pos": np.broadcast_to(jpos0, (total_frames, *jpos0.shape)).copy(),
            "joint_vel": np.broadcast_to(jvel0, (total_frames, *jvel0.shape)).copy(),
            "body_pos_w": body_pos,
            "body_quat_w": np.broadcast_to(bquat0, (total_frames, *bquat0.shape)).copy(),
            "body_lin_vel_w": np.broadcast_to(blvel0, (total_frames, *blvel0.shape)).copy(),
            "body_ang_vel_w": np.broadcast_to(bavel0, (total_frames, *bavel0.shape)).copy(),
            "vel_cmd": np.zeros((total_frames, VEL_CMD_DIM), dtype=np.float32),
            "motion_ends": np.zeros((total_frames,), dtype=np.bool_),
            "motion_idxs": np.zeros((total_frames,), dtype=np.int64),
        }
        out_data["vel_cmd"][:, 0] = 1.0
        for i in range(num_envs):
            out_data["motion_ends"][(i + 1) * num_frames - 1] = True

    np.savez(out_path, **out_data)
    return out_path
