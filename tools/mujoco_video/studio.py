"""Unified MuJoCo studio scene builder, panoramic chase camera, and HD H.264 writer.

All stages (Stage 1 SuperMimic teacher & Stage 2A depth student sim2sim) share
this studio look and standardized 45-degree rear-side elevated panoramic
tracking camera so visual comparisons are consistent and publication-ready.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# Ensure headless EGL is active before importing mujoco when no display is set.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

PHP_REPO_ROOT = Path(__file__).resolve().parents[2]
HOLOSOMA_G1_XML = (
    PHP_REPO_ROOT
    / "thirdparty"
    / "holosoma"
    / "src"
    / "holosoma"
    / "holosoma"
    / "data"
    / "robots"
    / "g1"
    / "g1_29dof_halfspherehand.xml"
)

# Color-coded parkour obstacles: instant visual distinction between 35cm steps
# and 76cm climbs against the cool light-gray studio checkerboard floor.
COLOR_STEP_35 = (0.24, 0.54, 0.78, 1.0)    # crisp architectural steel-blue
COLOR_CLIMB_76 = (0.85, 0.45, 0.22, 1.0)   # warm terracotta / amber-orange
COLOR_GOAL_LINE = (0.20, 0.72, 0.38, 0.85) # clean emerald finish line
COLOR_START_LINE = (0.35, 0.42, 0.50, 0.6) # subtle slate start line

# Exact RealSense D435i mount on torso_link matching Holosoma's
# `holosoma.config_values.wbt.g1.sensor.d435i_front_depth_camera`.
D435I_CAMERA_NAME = "d435i_front_depth"
D435I_BODY_NAME = "torso_link"
D435I_POS = (0.01, 0.01, 0.44)
D435I_QUAT_WXYZ = (0.60290764, 0.37585401, -0.362958, -0.60290764)
D435I_WIDTH = 106
D435I_HEIGHT = 60
D435I_FOVY_DEG = 58.5953
D435I_CROP_TOP = 2
D435I_CROP_LEFT = 4
D435I_CROP_RIGHT = 4
D435I_NEAR_CLIP = 0.30
D435I_FAR_CLIP = 3.00

# Canonical G1 skeleton links for clean semi-transparent reference pose overlay.
G1_SKELETON_EDGES: tuple[tuple[str, str], ...] = (
    ("pelvis", "torso_link"),
    ("pelvis", "left_hip_pitch_link"),
    ("left_hip_pitch_link", "left_knee_link"),
    ("left_knee_link", "left_ankle_roll_link"),
    ("pelvis", "right_hip_pitch_link"),
    ("right_hip_pitch_link", "right_knee_link"),
    ("right_knee_link", "right_ankle_roll_link"),
    ("torso_link", "left_shoulder_pitch_link"),
    ("left_shoulder_pitch_link", "left_elbow_link"),
    ("left_elbow_link", "left_wrist_yaw_link"),
    ("torso_link", "right_shoulder_pitch_link"),
    ("right_shoulder_pitch_link", "right_elbow_link"),
    ("right_elbow_link", "right_wrist_yaw_link"),
)


def add_scene_line(
    scene: mujoco.MjvScene,
    p0: Sequence[float] | np.ndarray,
    p1: Sequence[float] | np.ndarray,
    radius: float,
    rgba: Sequence[float],
) -> None:
    """Append a thin visual capsule connecting ``p0`` and ``p1`` to ``scene``."""
    if scene.ngeom >= scene.maxgeom:
        return
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    if float(np.linalg.norm(b - a)) < 1e-6:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, float(radius), a, b)
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def add_scene_sphere(
    scene: mujoco.MjvScene,
    pos: Sequence[float] | np.ndarray,
    radius: float,
    rgba: Sequence[float],
) -> None:
    """Append a visual sphere marker to ``scene``."""
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([float(radius), 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def add_scene_box(
    scene: mujoco.MjvScene,
    pos: Sequence[float] | np.ndarray,
    half_size: Sequence[float] | np.ndarray,
    rgba: Sequence[float],
) -> None:
    """Append a shadowless decorative box marker (e.g., start/finish strip) to ``scene``."""
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_BOX,
        np.asarray(half_size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def draw_polyline(
    scene: mujoco.MjvScene,
    points: np.ndarray,
    radius: float,
    rgba: Sequence[float],
    *,
    stride: int = 2,
) -> None:
    """Draw a 3D trajectory polyline ``(N, 3)`` using thin capsule segments."""
    n = int(points.shape[0])
    if n < 2:
        return
    idxs = list(range(0, n, max(1, int(stride))))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    for i in range(len(idxs) - 1):
        add_scene_line(scene, points[idxs[i]], points[idxs[i + 1]], radius, rgba)


def resolve_skeleton_body_edges(model: mujoco.MjModel) -> list[tuple[int, int]]:
    """Resolve ``G1_SKELETON_EDGES`` into ``(parent_body_id, child_body_id)`` pairs."""
    edges: list[tuple[int, int]] = []
    for a, b in G1_SKELETON_EDGES:
        ia = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, a)
        ib = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
        if ia >= 0 and ib >= 0:
            edges.append((ia, ib))
    return edges


def draw_reference_skeleton(
    scene: mujoco.MjvScene,
    ref_data: mujoco.MjData,
    body_edges: Sequence[tuple[int, int]],
    *,
    pelvis_body_id: int = 1,
    rgba: tuple[float, float, float, float] = (0.08, 0.85, 0.78, 0.65),
) -> None:
    """Draw a clean semi-transparent cyan reference skeleton and pelvis marker."""
    for ia, ib in body_edges:
        add_scene_line(scene, ref_data.xpos[ia], ref_data.xpos[ib], 0.018, rgba)
    # Highlight reference pelvis & end-effectors for instant pose-lag diagnosis.
    add_scene_sphere(scene, ref_data.xpos[pelvis_body_id], 0.045, (0.05, 0.95, 0.85, 0.85))
    seen: set[int] = set()
    for _, ib in body_edges:
        if ib not in seen:
            add_scene_sphere(scene, ref_data.xpos[ib], 0.024, rgba)
            seen.add(ib)


def draw_d435i_frustum(
    scene: mujoco.MjvScene,
    data: mujoco.MjData,
    cam_id: int,
    *,
    near_m: float = D435I_NEAR_CLIP,
    far_m: float = D435I_FAR_CLIP,
    width: int = D435I_WIDTH,
    height: int = D435I_HEIGHT,
    fovy_deg: float = D435I_FOVY_DEG,
    crop_top: int = D435I_CROP_TOP,
    crop_left: int = D435I_CROP_LEFT,
    crop_right: int = D435I_CROP_RIGHT,
) -> None:
    """Visualize the exact cropped RealSense D435i effective viewing frustum.

    - Coral-red rectangle at ``near_m`` (0.30 m): highlights the near blind zone
      where walls/boxes clip out of depth sensing.
    - Bright gold rectangle at ``far_m`` (3.00 m): shows the exact far range & FOV.
    - Four translucent frustum rays connecting camera origin -> near -> far.
    """
    cam_pos = data.cam_xpos[cam_id]
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3)

    fy = (0.5 * height) / math.tan(0.5 * math.radians(fovy_deg))
    cx = 0.5 * width
    cy = 0.5 * height
    # MuJoCo camera frame: +X right, +Y up, -Z forward.
    x_min = (crop_left - cx) / fy
    x_max = ((width - crop_right) - cx) / fy
    y_max = (cy - crop_top) / fy
    y_min = (cy - height) / fy

    rays_cam = [
        np.array([x_min, y_max, -1.0], dtype=np.float64),  # top-left
        np.array([x_max, y_max, -1.0], dtype=np.float64),  # top-right
        np.array([x_max, y_min, -1.0], dtype=np.float64),  # bottom-right
        np.array([x_min, y_min, -1.0], dtype=np.float64),  # bottom-left
    ]
    near_pts = [cam_pos + cam_rot @ (r * near_m) for r in rays_cam]
    far_pts = [cam_pos + cam_rot @ (r * far_m) for r in rays_cam]

    # Origin marker on torso D435i mount.
    add_scene_sphere(scene, cam_pos, 0.022, (1.0, 0.85, 0.15, 0.95))

    # Frustum rays: coral-red inside the blind zone (< 0.30m), gold across [0.30m, 3.0m].
    for i in range(4):
        add_scene_line(scene, cam_pos, near_pts[i], 0.005, (0.96, 0.24, 0.26, 0.65))
        add_scene_line(scene, near_pts[i], far_pts[i], 0.006, (0.98, 0.80, 0.14, 0.50))

    # Near blind-zone plane (0.30m) in coral-red, far range plane (3.00m) in gold.
    for i in range(4):
        j = (i + 1) % 4
        add_scene_line(scene, near_pts[i], near_pts[j], 0.007, (0.96, 0.22, 0.25, 0.90))
        add_scene_line(scene, far_pts[i], far_pts[j], 0.009, (0.98, 0.82, 0.16, 0.72))


def _depth_to_inferno_rgb(norm_depth_hw: np.ndarray) -> np.ndarray:
    """Convert normalized depth ``[-0.5, +0.5]`` (near->far) to high-contrast RGB.

    Near surfaces (0.3 m -> -0.5) map to bright yellow-white so close obstacles
    and blind-zone contact stand out immediately; far surfaces (3.0 m -> +0.5)
    map to deep indigo-purple.
    """
    # Invert so close = 1.0 (bright), far = 0.0 (dark).
    t = np.clip(0.5 - np.asarray(norm_depth_hw, dtype=np.float32), 0.0, 1.0)
    # 5-stop piecewise linear inferno-like palette.
    stops = np.array([0.0, 0.25, 0.55, 0.82, 1.0], dtype=np.float32)
    r_vals = np.array([18.0, 87.0, 188.0, 246.0, 252.0], dtype=np.float32)
    g_vals = np.array([15.0, 16.0, 55.0, 140.0, 250.0], dtype=np.float32)
    b_vals = np.array([48.0, 110.0, 84.0, 32.0, 168.0], dtype=np.float32)
    flat = t.ravel()
    r = np.interp(flat, stops, r_vals)
    g = np.interp(flat, stops, g_vals)
    b = np.interp(flat, stops, b_vals)
    return np.stack([r, g, b], axis=-1).reshape(*t.shape, 3).astype(np.uint8)


def compose_depth_pip(
    rgb_frame: np.ndarray,
    norm_depth_hw: np.ndarray,
    *,
    scale: int = 3,
    margin: int = 18,
    border: int = 3,
) -> np.ndarray:
    """Overlay the student's live 58x87 D435i depth view in the top-right corner."""
    out = rgb_frame.copy()
    depth_rgb = _depth_to_inferno_rgb(norm_depth_hw)
    # Crisp pixel-preserving nearest upsample so actual 58x87 resolution is honest.
    pip = np.repeat(np.repeat(depth_rgb, scale, axis=0), scale, axis=1)
    ph, pw = pip.shape[:2]
    H, W = out.shape[:2]

    y0 = margin
    x0 = W - margin - pw
    if y0 < border or x0 < border or y0 + ph + border > H:
        return out

    # Subtle dark frame border + bright 1px accent outline.
    out[y0 - border : y0 + ph + border, x0 - border : x0 + pw + border] = (28, 32, 40)
    out[y0 - 1 : y0 + ph + 1, x0 - 1 : x0 + pw + 1] = (245, 208, 52)
    out[y0 : y0 + ph, x0 : x0 + pw] = pip
    return out


@dataclass(frozen=True)
class StudioBox:
    """Single grounded or arbitrary-pose 3D obstacle box for MuJoCo scenes."""

    name: str
    pos: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    size_xyz: tuple[float, float, float]  # full extents (lx, ly, lz)
    rgba: tuple[float, float, float, float] | None = None

    @property
    def half_size(self) -> tuple[float, float, float]:
        return (self.size_xyz[0] * 0.5, self.size_xyz[1] * 0.5, self.size_xyz[2] * 0.5)

    @property
    def resolved_rgba(self) -> tuple[float, float, float, float]:
        if self.rgba is not None:
            return self.rgba
        # Classify by top surface elevation: < 0.55m -> 35cm step, >= 0.55m -> 76cm climb.
        top_z = self.pos[2] + 0.5 * self.size_xyz[2]
        return COLOR_CLIMB_76 if top_z >= 0.55 else COLOR_STEP_35


def yaw_to_quat_wxyz(yaw_rad: float) -> tuple[float, float, float, float]:
    """Return unit quaternion (w, x, y, z) for pure Z-axis yaw rotation."""
    half = 0.5 * float(yaw_rad)
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def build_studio_g1_model(
    boxes: Sequence[StudioBox] = (),
    *,
    add_d435i_camera: bool = False,
    timestep: float = 0.002,
    width: int = 1280,
    height: int = 720,
) -> mujoco.MjModel:
    """Compile Holosoma's G1 half-sphere-hand XML inside a bright MuJoCo studio.

    Features:
    - Soft skybox gradient + warm-white/cool-gray 1 m metric checkerboard floor
    - Key directional light (shadows) + soft fill light + crisp 4x MSAA framebuffer
    - Color-coded obstacle boxes with realistic friction & contact bitmasks
    - Optional mounted RealSense D435i camera on ``torso_link`` (for Stage 2A sim2sim)
    """
    if not HOLOSOMA_G1_XML.is_file():
        raise FileNotFoundError(f"G1 MJCF not found: {HOLOSOMA_G1_XML}")

    spec = mujoco.MjSpec.from_file(str(HOLOSOMA_G1_XML))
    spec.option.timestep = float(timestep)

    # Framebuffer & visual quality settings.
    spec.visual.global_.offwidth = max(int(width), 1280)
    spec.visual.global_.offheight = max(int(height), 720)
    spec.visual.global_.fovy = 48.0
    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.offsamples = 4
    spec.visual.headlight.ambient = [0.26, 0.28, 0.30]
    spec.visual.headlight.diffuse = [0.26, 0.27, 0.29]
    spec.visual.headlight.specular = [0.08, 0.08, 0.08]
    # Keep horizon clean without heavy fog hiding distant obstacles.
    spec.visual.rgba.fog = [0.84, 0.89, 0.95, 1.0]
    spec.visual.map.fogstart = 35.0
    spec.visual.map.fogend = 95.0

    # Studio skybox and clean metric checkerboard ground texture (tuned to avoid glare).
    spec.add_texture(
        name="studio_skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.84, 0.89, 0.96],
        rgb2=[0.44, 0.58, 0.76],
        width=512,
        height=3072,
    )
    spec.add_texture(
        name="studio_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.78, 0.81, 0.85],
        rgb2=[0.69, 0.73, 0.78],
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=[0.56, 0.61, 0.67],
        width=512,
        height=512,
    )
    floor_mat = spec.add_material(name="studio_floor_mat")
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "studio_grid"
    floor_mat.texuniform = True
    floor_mat.texrepeat = [1.0, 1.0]
    floor_mat.reflectance = 0.03
    floor_mat.shininess = 0.08
    floor_mat.specular = 0.04

    # Clean matte-satin box material so faces and edges read clearly under shadows.
    box_mat = spec.add_material(name="studio_box_mat")
    box_mat.reflectance = 0.0
    box_mat.shininess = 0.20
    box_mat.specular = 0.14

    # Dual studio lights: balanced key sun + cool opposite fill.
    spec.worldbody.add_light(
        name="studio_key",
        pos=[3.0, -5.0, 10.0],
        dir=[-0.25, 0.42, -0.87],
        diffuse=[0.66, 0.66, 0.64],
        specular=[0.18, 0.18, 0.18],
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="studio_fill",
        pos=[-5.0, 6.0, 7.0],
        dir=[0.45, -0.50, -0.74],
        diffuse=[0.22, 0.25, 0.30],
        specular=[0.04, 0.04, 0.05],
        castshadow=False,
    )

    # Named "floor" to match <contact><pair geom2="floor"> in g1_29dof_halfspherehand.xml.
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        material="studio_floor_mat",
        contype=1,
        conaffinity=1,
        condim=3,
        friction=[0.7, 0.005, 0.001],
        solref=[0.001, 1.0],
        solimp=[0.99, 0.99, 0.01, 0.5, 2.0],
        group=0,
    )

    # Obstacles (collide with robot AND visible to both depth camera and studio RGB).
    # Visual start/finish strips are drawn as mjCAT_DECOR overlays in StudioVideoRenderer
    # instead of worldbody geoms so model.stat.extent and depth z-buffer precision stay pure.
    for idx, box in enumerate(boxes):
        hx, hy, hz = box.half_size
        if hx <= 1e-4 or hy <= 1e-4 or hz <= 1e-4:
            continue
        spec.worldbody.add_geom(
            name=box.name or f"obstacle_{idx}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=list(box.pos),
            quat=list(box.quat_wxyz),
            size=[hx, hy, hz],
            rgba=list(box.resolved_rgba),
            material="studio_box_mat",
            contype=1,
            conaffinity=1,
            condim=3,
            friction=[0.7, 0.005, 0.001],
            solref=[0.001, 1.0],
            solimp=[0.99, 0.99, 0.01, 0.5, 2.0],
            group=0,
        )

    # Optional mounted D435i depth camera on torso_link (for Stage 2A sim2sim).
    if add_d435i_camera:
        torso_body = spec.body(D435I_BODY_NAME)
        if torso_body is None:
            raise RuntimeError(f"Body '{D435I_BODY_NAME}' not found in {HOLOSOMA_G1_XML}")
        torso_body.add_camera(
            name=D435I_CAMERA_NAME,
            pos=list(D435I_POS),
            quat=list(D435I_QUAT_WXYZ),
            fovy=D435I_FOVY_DEG,
            resolution=[D435I_WIDTH, D435I_HEIGHT],
        )

    model = spec.compile()
    # Set permissive clipping planes so neither close depth hits (0.1 m) nor
    # far studio panoramas (60 m) get clipped by MuJoCo's global frustum.
    extent = max(float(model.stat.extent), 1.0)
    model.vis.map.znear = 0.08 / extent
    model.vis.map.zfar = 60.0 / extent
    return model


class PanoramicChaseCamera:
    """Standardized 45-degree rear-side elevated panoramic tracking camera.

    In MuJoCo's free-camera convention, the camera sits at:
        eye = lookat + distance * (-cos(el)*cos(az), -cos(el)*sin(az), -sin(el))
    So when the robot travels along heading ``travel_yaw`` (radians, 0 = +X):
    - ``azimuth_deg = deg(travel_yaw) + side_angle_deg`` (e.g. +45 deg places the
      camera behind-and-to-the-right of the robot, looking forward-left at 45 deg
      across the robot toward the upcoming obstacle and landing zone).
    - ``elevation_deg = -22 deg`` places the camera smoothly above the scene so
      both 35 cm step heights and 76 cm climb heights read clearly in 3D.
    """

    def __init__(
        self,
        *,
        travel_yaw_rad: float = 0.0,
        distance: float = 5.6,
        side_angle_deg: float = 48.0,
        elevation_deg: float = -19.0,
        lead_forward_m: float = 1.15,
        lookat_z: float = 0.68,
        smoothing: float = 0.90,
    ) -> None:
        self.travel_yaw_rad = float(travel_yaw_rad)
        self.distance = float(distance)
        self.side_angle_deg = float(side_angle_deg)
        self.elevation_deg = float(elevation_deg)
        self.lead_forward_m = float(lead_forward_m)
        self.lookat_z = float(lookat_z)
        self.smoothing = float(smoothing)

        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = self.distance
        self.camera.azimuth = math.degrees(self.travel_yaw_rad) + self.side_angle_deg
        self.camera.elevation = self.elevation_deg
        self._smooth_lookat: np.ndarray | None = None

    def reset(self, root_pos: Sequence[float]) -> None:
        self._smooth_lookat = self._target_lookat(root_pos)
        self.camera.lookat[:] = self._smooth_lookat

    def _target_lookat(self, root_pos: Sequence[float]) -> np.ndarray:
        c = math.cos(self.travel_yaw_rad)
        s = math.sin(self.travel_yaw_rad)
        lx = float(root_pos[0]) + self.lead_forward_m * c
        ly = float(root_pos[1]) + self.lead_forward_m * s
        # Gently follow vertical climb elevation without bouncing on footsteps.
        lz = max(self.lookat_z, float(root_pos[2]) - 0.08)
        return np.array([lx, ly, lz], dtype=np.float64)

    def update(self, root_pos: Sequence[float]) -> mujoco.MjvCamera:
        target = self._target_lookat(root_pos)
        if self._smooth_lookat is None:
            self._smooth_lookat = target
        else:
            a = self.smoothing
            self._smooth_lookat = a * self._smooth_lookat + (1.0 - a) * target
        self.camera.lookat[:] = self._smooth_lookat
        return self.camera


class StudioVideoRenderer:
    """Offscreen 1280x720 MuJoCo renderer + streaming H.264 MP4 encoder."""

    def __init__(
        self,
        model: mujoco.MjModel,
        out_mp4: str | Path,
        *,
        width: int = 1280,
        height: int = 720,
        fps: int = 50,
        crf: int = 18,
    ) -> None:
        self.model = model
        self.out_mp4 = Path(out_mp4)
        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.crf = int(crf)

        self._renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self._opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(self._opt)
        # Group 0: floor + boxes, Group 1: G1 body visual meshes, Group 2: G1 head,
        # Group 3: collision capsules (hidden!), Group 4: subtle start/goal strips.
        self._opt.geomgroup[:] = [1, 1, 1, 0, 1, 0]
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = False

        self._proc: subprocess.Popen | None = None
        self._frames = 0
        self._start_encoder()

    def _start_encoder(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found in PATH; required for H.264 MP4 encoding")
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(self.crf),
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(self.out_mp4),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def render_rgb(
        self,
        data: mujoco.MjData,
        camera: mujoco.MjvCamera,
        *,
        overlay_fn=None,
        depth_pip: np.ndarray | None = None,
    ) -> np.ndarray:
        self._renderer.update_scene(data, camera=camera, scene_option=self._opt)
        if overlay_fn is not None:
            overlay_fn(self._renderer.scene)
        frame = self._renderer.render()
        if depth_pip is not None:
            frame = compose_depth_pip(frame, depth_pip)
        return frame

    def capture(
        self,
        data: mujoco.MjData,
        camera: mujoco.MjvCamera,
        *,
        overlay_fn=None,
        depth_pip: np.ndarray | None = None,
    ) -> np.ndarray:
        frame = self.render_rgb(
            data, camera, overlay_fn=overlay_fn, depth_pip=depth_pip
        )
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Video encoder is not running")
        self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self._frames += 1
        return frame

    @property
    def num_frames(self) -> int:
        return self._frames

    def close(self) -> int:
        try:
            self._renderer.close()
        except Exception:
            pass
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            rc = self._proc.wait()
            self._proc = None
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with status {rc} writing {self.out_mp4}")
        return self._frames

    def __enter__(self) -> StudioVideoRenderer:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
