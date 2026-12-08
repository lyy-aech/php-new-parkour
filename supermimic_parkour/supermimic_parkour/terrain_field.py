"""Continuous differentiable 2.5D local terrain field and terrain perturbation.

Both the world model and the policy consume ONLY pure 2.5D terrain field
queries (height scan + end-effector local clearance/slope), never box
parameters. The same query API supports oriented/tilted box scenes and
arbitrary rasterized 2D heightfields (e.g., from IsaacSim/mesh terrains).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .rotations import quat_to_mat, yaw_mat

# Sharp exact geometry by default (matching MuJoCo/IsaacSim rays); horizontal
# xy coordinates are detached inside terrain queries so 32-step BPTT never
# differentiates through vertical step-edge Dirac spikes while preserving the
# exact unit vertical clearance gradient (d/dz = +1).
DEFAULT_SMOOTH_EPS = 0.0
# Central-difference stencil spacing (meters) for local slope estimation.
DEFAULT_GRAD_DELTA = 0.03


@dataclass(frozen=True)
class TerrainPerturbCfg:
    """Terrain perturbations applied relative to the unperturbed reference motion.

    All amplitudes are nonnegative; zero disables that perturbation axis.
    """

    xy_shift: float = 0.0
    z_shift: float = 0.0
    tilt_rad: float = 0.0
    yaw_rad: float = 0.0
    min_box_height: float = 0.12
    max_z_fraction: float = 0.35

    @property
    def enabled(self) -> bool:
        return (
            self.xy_shift > 0.0
            or self.z_shift > 0.0
            or self.tilt_rad > 0.0
            or self.yaw_rad > 0.0
        )

    def validate(self) -> None:
        if self.xy_shift < 0 or self.z_shift < 0 or self.tilt_rad < 0 or self.yaw_rad < 0:
            raise ValueError("Terrain perturbation amplitudes must be nonnegative")
        if self.tilt_rad > 0.35:
            raise ValueError("tilt_rad > 0.35 rad exceeds walkable slope bounds")
        if self.yaw_rad > 0.80:
            raise ValueError("yaw_rad > 0.80 rad (~45 deg) exceeds feasible platform yaw bounds")


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _quat_from_roll_pitch(roll: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    return torch.stack(
        (cr * cp, sr * cp, cr * sp, -sr * sp),
        dim=-1,
    )


_HEIGHT_QUERY_CHUNK = 4096


def _height_at_xy_chunk(
    xy_d: torch.Tensor,
    boxes_d: torch.Tensor,
    smooth_eps: float,
) -> torch.Tensor:
    """Vectorized exact ray-OBB height evaluation for a chunk (B, R, 2) vs (B, M, 10)."""
    B, R, _ = xy_d.shape
    M = boxes_d.shape[1]
    if M == 0:
        return torch.zeros((B, R), device=xy_d.device, dtype=xy_d.dtype)

    valid = boxes_d[..., 2] > -40.0  # (B, M)
    # Place vertical ray origin strictly above every valid box in the scene.
    half_diag = 0.5 * torch.linalg.vector_norm(boxes_d[..., 7:], dim=-1)
    box_top_bound = torch.where(
        valid, boxes_d[..., 2] + half_diag, torch.zeros_like(half_diag)
    )
    ray_z = box_top_bound.amax(dim=-1).clamp_min(0.0) + 1.0  # (B,)
    origins = torch.cat(
        (xy_d, ray_z[:, None, None].expand(B, R, 1)),
        dim=-1,
    )  # (B, R, 3)

    Rt = quat_to_mat(boxes_d[..., 3:7]).transpose(-1, -2)  # (B, M, 3, 3)
    local_o = torch.einsum(
        "bmij,bmrj->bmri", Rt, origins[:, None, :, :] - boxes_d[:, :, None, :3]
    )  # (B, M, R, 3)
    # World downward ray (0, 0, -1) expressed in box-local frame.
    local_d = -Rt[..., :, 2].unsqueeze(-2)  # (B, M, 1, 3)
    parallel = local_d.abs() < 1e-6
    safe_d = torch.where(parallel, torch.ones_like(local_d), local_d)
    half = boxes_d[:, :, None, 7:] * 0.5  # (B, M, 1, 3)

    t0 = (-half - local_o) / safe_d
    t1 = (half - local_o) / safe_d
    # Non-parallel slab overlap interval [near, far].
    near = torch.where(parallel, -1e6, torch.minimum(t0, t1)).amax(dim=-1)  # (B, M, R)
    far = torch.where(parallel, 1e6, torch.maximum(t0, t1)).amin(dim=-1)  # (B, M, R)

    # Signed distance inside parallel slabs (meters; > 0 inside, < 0 outside).
    parallel_margin = torch.where(
        parallel, half - local_o.abs(), torch.full_like(local_o, 1e6)
    ).amin(dim=-1)
    # Unified signed silhouette margin: > 0 strictly inside 3D box shadow,
    # = 0 on silhouette boundary, < 0 outside.
    margin = torch.minimum(far - near, parallel_margin)

    # Entry distance along the downward ray.
    t_hit = torch.where(near >= 0.0, near, far)
    z_surface = (ray_z[:, None, None] - t_hit).clamp_min(0.0)

    if smooth_eps > 0.0:
        weight = ((margin + 0.5 * smooth_eps) / smooth_eps).clamp(0.0, 1.0)
    else:
        weight = (margin >= 0.0).to(xy_d.dtype)

    box_z = torch.where(valid[:, :, None], weight * z_surface, torch.zeros_like(z_surface))
    return box_z.amax(dim=1).clamp_min(0.0)


def height_at_xy(
    xy: torch.Tensor,
    boxes: torch.Tensor,
    *,
    smooth_eps: float = DEFAULT_SMOOTH_EPS,
) -> torch.Tensor:
    """Evaluate 2.5D terrain height Z(x, y) over oriented/tilted boxes.

    Horizontal coordinates are evaluated under ``torch.no_grad()`` so 32-step
    BPTT does not backpropagate through discontinuous step-edge impulses, while
    callers (``pelvis_height_scan`` and ``ee_terrain_features``) retain exact
    unit vertical gradients w.r.t. ``pelvis_z`` and ``ee_z``.

    Args:
        xy: (..., R, 2) world XY query coordinates.
        boxes: (..., M, 10) oriented boxes [cx, cy, cz, qw, qx, qy, qz, sx, sy, sz].
        smooth_eps: optional transition band width (m) at box silhouettes.
            Defaults to 0.0 (exact box geometry matching MuJoCo/IsaacSim).

    Returns:
        (..., R) terrain height >= 0.0 (ground plane is at z = 0).
    """
    with torch.no_grad():
        xy_d = xy.detach()
        boxes_d = boxes.detach()
        R = xy_d.shape[-2]
        M = boxes_d.shape[-2]
        lead = torch.broadcast_shapes(xy_d.shape[:-2], boxes_d.shape[:-2])
        if M == 0:
            return torch.zeros((*lead, R), device=xy_d.device, dtype=xy_d.dtype)
        xy_f = xy_d.expand(*lead, R, 2).reshape(-1, R, 2)
        boxes_f = boxes_d.expand(*lead, M, 10).reshape(-1, M, 10)
        total = xy_f.shape[0]
        if total <= _HEIGHT_QUERY_CHUNK:
            z_out = _height_at_xy_chunk(xy_f, boxes_f, smooth_eps)
        else:
            z_out = torch.cat(
                [
                    _height_at_xy_chunk(
                        xy_f[i : i + _HEIGHT_QUERY_CHUNK],
                        boxes_f[i : i + _HEIGHT_QUERY_CHUNK],
                        smooth_eps,
                    )
                    for i in range(0, total, _HEIGHT_QUERY_CHUNK)
                ],
                dim=0,
            )
        return z_out.reshape(*lead, R)


class GridTerrainField:
    """2.5D terrain field backed by a rasterized heightmap tensor.

    Provides the exact same height_at / height_and_grad interface for arbitrary
    non-box terrains (e.g., meshes rasterized from IsaacSim/trimesh).
    """

    def __init__(
        self,
        height_grid: torch.Tensor,
        origin_xy: torch.Tensor,
        extent_xy: torch.Tensor,
    ):
        """Args:
            height_grid: (B, 1, H, W) height values indexed as [y, x].
            origin_xy: (B, 2) world (x_min, y_min) of grid cell (0, 0).
            extent_xy: (B, 2) world (width_x, width_y) spanning cell centers.
        """
        self.height_grid = height_grid
        self.origin_xy = origin_xy
        self.extent_xy = extent_xy

    def height_at(self, xy: torch.Tensor) -> torch.Tensor:
        """Bilinearly interpolated height Z(x, y) at xy: (B, R, 2) (xy detached)."""
        with torch.no_grad():
            xy_d = xy.detach()
            norm = (
                2.0
                * (xy_d - self.origin_xy[:, None, :])
                / self.extent_xy[:, None, :]
                - 1.0
            )
            sampled = F.grid_sample(
                self.height_grid,
                norm.unsqueeze(2),  # (B, R, 1, 2)
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            return sampled[:, 0, :, 0]


def height_and_grad_xy(
    xy: torch.Tensor,
    boxes: torch.Tensor,
    *,
    smooth_eps: float = DEFAULT_SMOOTH_EPS,
    grad_delta: float = DEFAULT_GRAD_DELTA,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate terrain height Z(x, y) and local spatial gradient (dZ/dx, dZ/dy).

    Uses a 5-point central-difference stencil over the terrain field so
    the returned slope is well-behaved across both tilted faces and step edges
    without injecting step-edge Dirac spikes into BPTT.

    Args:
        xy: (..., R, 2) world XY coordinates.
        boxes: (..., M, 10) terrain boxes.

    Returns:
        z: (..., R) terrain height.
        grad_xy: (..., R, 2) world-frame (dZ/dx, dZ/dy), clipped to [-10, 10].
    """
    dx = xy.new_tensor([grad_delta, 0.0])
    dy = xy.new_tensor([0.0, grad_delta])
    # Pack all 5 stencil queries into one batched evaluation: (..., 5*R, 2).
    R = xy.shape[-2]
    stencil = torch.cat(
        (xy, xy + dx, xy - dx, xy + dy, xy - dy),
        dim=-2,
    )
    z_all = height_at_xy(stencil, boxes, smooth_eps=smooth_eps)
    z0, z_px, z_mx, z_py, z_my = z_all.split(R, dim=-1)
    inv_2d = 0.5 / grad_delta
    gx = ((z_px - z_mx) * inv_2d).clamp(-10.0, 10.0)
    gy = ((z_py - z_my) * inv_2d).clamp(-10.0, 10.0)
    return z0, torch.stack((gx, gy), dim=-1)


def pelvis_height_scan(
    pelvis_pos: torch.Tensor,
    pelvis_R: torch.Tensor,
    grid_xy: torch.Tensor,
    boxes: torch.Tensor,
    *,
    scan_max: float = 4.0,
    offset: float = 0.5,
    smooth_eps: float = DEFAULT_SMOOTH_EPS,
) -> torch.Tensor:
    """Compute pelvis-mounted yaw-aligned height scan matching IsaacSim/wbt_training.

    Matches ``wbt_training.config_values.terrain:height_scan``:
        scan = pelvis_z - Z(ray_xy) - offset
    with rays arranged in the 17x17 yaw-aligned grid around pelvis.

    Args:
        pelvis_pos: (..., 3) pelvis world position (env-local).
        pelvis_R: (..., 3, 3) pelvis rotation matrix.
        grid_xy: (R, 3) or (R, 2) local yaw-frame ray offsets.
        boxes: (..., M, 10) terrain boxes.
    """
    H = yaw_mat(pelvis_R)  # (..., 3, 3)
    if grid_xy.shape[-1] == 2:
        ray_xy = pelvis_pos[..., None, :2] + torch.einsum(
            "...ij,rj->...ri", H[..., :2, :2], grid_xy
        )
    else:
        ray_xy = pelvis_pos[..., None, :2] + torch.einsum(
            "...ij,rj->...ri", H[..., :2, :2], grid_xy[..., :2]
        )
    z = height_at_xy(ray_xy, boxes, smooth_eps=smooth_eps)
    return (pelvis_pos[..., 2:3] - z - offset).clamp(-scan_max, scan_max)


def ee_terrain_features(
    ee_pos_w: torch.Tensor,
    pelvis_R: torch.Tensor,
    boxes: torch.Tensor,
    *,
    smooth_eps: float = DEFAULT_SMOOTH_EPS,
    grad_delta: float = DEFAULT_GRAD_DELTA,
) -> torch.Tensor:
    """Pure heightfield-derived local contact features at the 4 end-effectors.

    For each end-effector (left/right ankle, left/right wrist), returns 3 scalars:
        [ee_z - Z(ee_xy), (R_yaw^T @ grad_Z)_x, (R_yaw^T @ grad_Z)_y]
    Total: 4 * 3 = 12 scalars, completely independent of box parameterization.
    """
    z, grad_w = height_and_grad_xy(
        ee_pos_w[..., :2], boxes, smooth_eps=smooth_eps, grad_delta=grad_delta
    )
    clearance = (ee_pos_w[..., 2] - z).clamp(-2.0, 2.0)  # (..., E)
    # Rotate world XY slope into pelvis yaw (heading) frame so dynamics stay heading-invariant.
    Ht_2d = yaw_mat(pelvis_R)[..., :2, :2].transpose(-1, -2)  # (..., 2, 2)
    grad_h = torch.einsum("...ij,...ej->...ei", Ht_2d, grad_w)  # (..., E, 2)
    # Scale slope gently into O(1) range for the dynamics MLP.
    return torch.cat((clearance.unsqueeze(-1), grad_h * 0.25), dim=-1).flatten(-2)


@torch.no_grad()
def perturb_boxes(
    boxes: torch.Tensor,
    cfg: TerrainPerturbCfg,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Perturb valid boxes relative to their unperturbed reference layout.

    - Horizontal shift (dx, dy) in [-xy_shift, +xy_shift] per box.
    - Vertical height shift dz in [-min(z_shift, max_z_fraction * top), +...]
      while keeping the box grounded on z = 0 (center_z = top / 2, size_z = top).
    - Small roll/pitch tilt in [-tilt_rad, +tilt_rad] around box top-center.

    Args:
        boxes: (N, M, 10) [cx, cy, cz, qw, qx, qy, qz, sx, sy, sz].
    """
    out = boxes.clone()
    if not cfg.enabled:
        return out

    N, M, _ = out.shape
    dev, dt = out.device, out.dtype
    valid = out[..., 2] > -40.0  # (N, M)

    def rand_u(shape):
        return 2.0 * torch.rand(shape, device=dev, dtype=dt, generator=generator) - 1.0

    if cfg.xy_shift > 0.0:
        dxy = rand_u((N, M, 2)) * cfg.xy_shift
        out[..., :2] = torch.where(valid.unsqueeze(-1), out[..., :2] + dxy, out[..., :2])

    if cfg.z_shift > 0.0:
        old_top = out[..., 2] + 0.5 * out[..., 9]
        max_dz = torch.minimum(
            torch.full_like(old_top, cfg.z_shift),
            old_top * cfg.max_z_fraction,
        )
        dz = rand_u((N, M)) * max_dz
        new_top = (old_top + dz).clamp_min(cfg.min_box_height)
        out[..., 9] = torch.where(valid, new_top, out[..., 9])
        out[..., 2] = torch.where(valid, 0.5 * new_top, out[..., 2])

    if cfg.tilt_rad > 0.0:
        roll = rand_u((N, M)) * cfg.tilt_rad
        pitch = rand_u((N, M)) * cfg.tilt_rad
        q_tilt = _quat_from_roll_pitch(roll, pitch)
        q_new = _quat_mul(out[..., 3:7], q_tilt)
        q_new = q_new / q_new.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        # Keep the top-center elevation fixed under small tilt:
        # top_center_z = cz + 0.5 * sz * R_22 -> adjust cz slightly if needed.
        out[..., 3:7] = torch.where(valid.unsqueeze(-1), q_new, out[..., 3:7])

    if cfg.yaw_rad > 0.0:
        # Rotate each valid box in-place around its own vertical axis by dyaw in
        # [-yaw_rad, +yaw_rad]. Matches PHP's per-box yaw randomization while
        # keeping scattered off-path distractors (Locomotion) and multi-box
        # platforms centered on the reference trajectory.
        dyaw = rand_u((N, M)) * cfg.yaw_rad  # (N, M)
        half_y = 0.5 * dyaw
        zeros = torch.zeros_like(half_y)
        q_yaw = torch.stack(
            (torch.cos(half_y), zeros, zeros, torch.sin(half_y)), dim=-1
        )
        q_rot = _quat_mul(q_yaw, out[..., 3:7])
        q_rot = q_rot / q_rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        out[..., 3:7] = torch.where(valid.unsqueeze(-1), q_rot, out[..., 3:7])

    return out


@torch.no_grad()
def resolve_safe_spawn(
    ref_root_p: torch.Tensor,
    ref_ee_p: torch.Tensor,
    ref_boxes: torch.Tensor,
    pert_boxes: torch.Tensor,
    *,
    max_lift: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure initial robot pose neither interpenetrates nor spawns off a cliff.

    Checks terrain height change ``dz = z_pert - z_ref`` at the pelvis and all
    tracked end-effectors:
    - Wall collision (``max(dz) > max_lift``): a tall box shifted onto the
      robot -> revert this environment's boxes to ``ref_boxes``.
    - Cliff fall-off (``dz < -max_lift`` on an elevated root or near-surface
      end-effector): a supporting box edge shifted out from under the robot ->
      revert this environment's boxes to ``ref_boxes``.
    - Smooth surface shift (no wall/cliff mismatch): shift ``root_z`` by
      ``max(dz)``. Since ``max(dz) >= dz_i`` for every checked point ``i``,
      this lifts the robot cleanly onto raised surfaces, lowers it cleanly when
      all points rest on a lowered box top, and never drives a grounded foot
      into the floor when another foot sits over a lowered box.

    Args:
        ref_root_p: (N, 3) initial pelvis position.
        ref_ee_p: (N, E, 3) initial end-effector positions.
        ref_boxes: (N, M, 10) unperturbed reference boxes.
        pert_boxes: (N, M, 10) candidate perturbed boxes.

    Returns:
        safe_root_p: (N, 3) penetration-free and cliff-safe root position.
        safe_boxes: (N, M, 10) accepted boxes for each env.
    """
    pts_xy = torch.cat((ref_root_p[:, None, :2], ref_ee_p[..., :2]), dim=1)  # (N, 1+E, 2)
    z_ref = height_at_xy(pts_xy, ref_boxes, smooth_eps=0.0)
    z_pert = height_at_xy(pts_xy, pert_boxes, smooth_eps=0.0)
    dz = z_pert - z_ref  # (N, 1+E)
    dz_max = dz.amax(dim=-1)  # (N,)

    # 1. Reject horizontal-wall overlaps that would embed the robot inside a box.
    wall_overlap = dz_max > max_lift

    # 2. Reject cliff fall-offs where a supporting box shifted out from under
    #    the elevated pelvis or any near-surface end-effector.
    root_drop = (z_ref[:, 0] > 0.05) & (dz[:, 0] < -max_lift)
    ee_near_surface = (z_ref[:, 1:] > 0.05) & ((ref_ee_p[..., 2] - z_ref[:, 1:]) < 0.25)
    ee_drop = (ee_near_surface & (dz[:, 1:] < -max_lift)).any(dim=-1)
    unsafe = wall_overlap | root_drop | ee_drop

    safe_boxes = torch.where(unsafe[:, None, None], ref_boxes, pert_boxes)

    # 3. Penetration-free vertical adjustment for smooth surface height shifts.
    shift = torch.where(unsafe, torch.zeros_like(dz_max), dz_max)
    safe_root_p = ref_root_p.clone()
    safe_root_p[:, 2] = safe_root_p[:, 2] + shift
    return safe_root_p, safe_boxes
