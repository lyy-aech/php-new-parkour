"""Native bridge from a SuperMimic v6 terrain-field teacher into Holosoma/IsaacSim.

Keeps ``wbt_training`` independent of ``mjlab`` and ``supermimic_parkour`` by
reconstructing the exact pure-PyTorch v6 ``Policy`` architecture (``HeightScanEncoder``
+ goal encoder + history decoder) and validating ``strict=True`` state-dict parity.

The runtime adapter :class:`SuperMimicTeacherAdapter`:
- Resolves the 9 single-frame observation terms by name from ``env.observation_manager``
  and gathers them into SuperMimic's exact 449-dim column layout.
- Maintains a per-env ``hist=10`` ring buffer (filled with frame 0 on episode reset,
  oldest frame first, newest frame at ``[:, -1]``).
- Slices ``K=10`` clip-clamped future reference frames from ``MotionCommand.motion``
  (converting Holosoma ``xyzw`` root quaternions to SuperMimic ``wxyz``) to build the
  exact 680-dim ``goal`` vector.
- Preserves PHP's ``which_motion < 0`` expert-lost zeroing convention so
  ``PhpDistillationPPO`` masks lost-expert rows identically to multi-MLP teachers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from wbt_training.config_values.robot_config import G1_29DOF_JOINT_NAMES

TERRAIN_FIELD_FORMAT = "php_supermimic_teacher_v6_terrain_field"
NUM_JOINTS = 29
BASE_OBS_DIM = 160
SCAN_GRID_SIDE = 17
SCAN_DIM = SCAN_GRID_SIDE * SCAN_GRID_SIDE
OBS_DIM = BASE_OBS_DIM + SCAN_DIM  # 449
GOAL_FRAME_DIM = 68
DEFAULT_HIST = 10
DEFAULT_GOAL_FRAMES = 10
DEFAULT_Z_DIM = 32
DEFAULT_SCAN_EMBED_DIM = 64
DEFAULT_POLICY_HIDDEN = (2048, 1024, 512, 256)
ACTION_CLAMP = 20.0
SCAN_CLAMP = 4.0

# Exact single-frame actor observation order expected by SuperMimic v6:
# (holosoma_term_name, expected_width)
SUPERMIMIC_ACTOR_TERMS: tuple[tuple[str, int], ...] = (
    ("motion_command", 58),
    ("motion_ref_pos_b", 3),
    ("motion_ref_ori_b", 6),
    ("base_lin_vel", 3),
    ("base_ang_vel", 3),
    ("dof_pos", 29),
    ("dof_vel", 29),
    ("actions", 29),
    ("height_scan", SCAN_DIM),
)


def _quat_to_mat_wxyz(q: torch.Tensor) -> torch.Tensor:
    """Convert wxyz quaternions (..., 4) to rotation matrices (..., 3, 3)."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def _yaw_mat(R: torch.Tensor) -> torch.Tensor:
    """Heading (yaw-only) rotation matrix extracted from R's projected x axis."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack(
        (c, -s, zero, s, c, zero, zero, zero, one),
        dim=-1,
    ).reshape(R.shape[:-2] + (3, 3))


def _observation_scale() -> torch.Tensor:
    """Fixed per-feature scale matching ``supermimic_parkour.networks.observation_scale(449)``."""
    return torch.cat(
        (
            torch.ones(29),
            torch.full((29,), 0.2),
            torch.ones(9),
            torch.ones(3),
            torch.full((3,), 0.5),
            torch.ones(29),
            torch.full((29,), 0.2),
            torch.ones(29),
            torch.ones(SCAN_DIM),
        )
    )


def _goal_scale(goal_frames: int) -> torch.Tensor:
    """Fixed per-feature scale matching ``supermimic_parkour.networks.goal_scale``."""
    return torch.cat(
        (
            torch.ones(29),
            torch.full((29,), 0.2),
            torch.ones(3),
            torch.full((3,), 0.5),
            torch.ones(4),
        )
    ).repeat(goal_frames)


class _SiLUMLP(nn.Module):
    """Exact state-dict layout of ``supermimic_parkour.core.dynamics.MLP``."""

    def __init__(self, in_dim: int, hidden: tuple[int, ...], out_dim: int):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(nn.SiLU())
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SuperMimicHeightScanEncoder(nn.Module):
    """Exact replica of ``supermimic_parkour.networks.HeightScanEncoder``."""

    SCAN_CENTER = 0.25
    SCAN_SCALE = 0.4

    def __init__(self, embed_dim: int = DEFAULT_SCAN_EMBED_DIM):
        super().__init__()
        self.embed_dim = embed_dim
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.proj = nn.Linear(32 * 3 * 3, embed_dim)

    def forward(self, scan: torch.Tensor) -> torch.Tensor:
        lead = scan.shape[:-1]
        grid = (
            (scan.clamp(-SCAN_CLAMP, SCAN_CLAMP) - self.SCAN_CENTER) / self.SCAN_SCALE
        ).reshape(-1, 1, SCAN_GRID_SIDE, SCAN_GRID_SIDE)
        feat = self.conv(grid).flatten(1)
        return self.proj(feat).reshape(*lead, self.embed_dim)


class SuperMimicV6Policy(nn.Module):
    """Exact replica of ``supermimic_parkour.networks.Policy`` for v6 terrain-field."""

    def __init__(
        self,
        *,
        obs_dim: int = OBS_DIM,
        goal_frames: int = DEFAULT_GOAL_FRAMES,
        hist: int = DEFAULT_HIST,
        z_dim: int = DEFAULT_Z_DIM,
        hidden: tuple[int, ...] = DEFAULT_POLICY_HIDDEN,
        scan_embed_dim: int = DEFAULT_SCAN_EMBED_DIM,
    ):
        super().__init__()
        if obs_dim != OBS_DIM:
            raise ValueError(f"SuperMimicV6Policy requires obs_dim={OBS_DIM}, got {obs_dim}")
        if scan_embed_dim <= 0:
            raise ValueError(f"SuperMimicV6Policy requires scan_embed_dim > 0, got {scan_embed_dim}")
        self.obs_dim = obs_dim
        self.base_obs_dim = BASE_OBS_DIM
        self.goal_frames = goal_frames
        self.goal_dim = GOAL_FRAME_DIM * goal_frames
        self.hist = hist
        self.z_dim = z_dim
        self.hidden = tuple(hidden)
        self.scan_embed_dim = scan_embed_dim

        self.enc = _SiLUMLP(self.goal_dim, self.hidden, z_dim)
        self.scan_enc = SuperMimicHeightScanEncoder(embed_dim=scan_embed_dim)
        dec_in = z_dim + self.base_obs_dim * hist + scan_embed_dim
        self.dec = _SiLUMLP(dec_in, self.hidden, NUM_JOINTS)
        self.register_buffer("obs_scale", _observation_scale())
        self.register_buffer("goal_scale", _goal_scale(goal_frames))

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.enc(goal * self.goal_scale))
        base = (
            obs_hist[..., : self.base_obs_dim] * self.obs_scale[: self.base_obs_dim]
        ).flatten(-2)
        scan_feat = self.scan_enc(obs_hist[..., -1, self.base_obs_dim :])
        return self.dec(torch.cat((z, base, scan_feat), dim=-1))

    @torch.no_grad()
    def act(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return self(obs_hist, goal).clamp(-ACTION_CLAMP, ACTION_CLAMP)


def build_supermimic_v6_policy_from_checkpoint(
    ckpt: dict[str, Any],
    device: str | torch.device,
) -> tuple[SuperMimicV6Policy, dict[str, Any]]:
    """Validate and load a frozen SuperMimic v6 terrain-field checkpoint."""
    if not isinstance(ckpt, dict) or "args" not in ckpt or "pi" not in ckpt:
        raise ValueError(
            "SuperMimic checkpoint must be a dict containing 'args' and 'pi' state_dict"
        )
    cfg = ckpt["args"]
    fmt = cfg.get("format")
    if fmt != TERRAIN_FIELD_FORMAT:
        raise ValueError(
            f"Unsupported SuperMimic teacher format {fmt!r}; expected {TERRAIN_FIELD_FORMAT!r}"
        )
    if int(cfg["obs_dim"]) != OBS_DIM:
        raise ValueError(
            f"Expected obs_dim={OBS_DIM} in SuperMimic v6 checkpoint, got {cfg['obs_dim']}"
        )
    policy = SuperMimicV6Policy(
        obs_dim=int(cfg["obs_dim"]),
        goal_frames=int(cfg["goal_frames"]),
        hist=int(cfg["hist"]),
        z_dim=int(cfg.get("z_dim", DEFAULT_Z_DIM)),
        hidden=tuple(int(h) for h in cfg["policy_hidden"]),
        scan_embed_dim=int(cfg.get("scan_embed_dim", DEFAULT_SCAN_EMBED_DIM)),
    )
    policy.load_state_dict(ckpt["pi"], strict=True)
    policy.to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    return policy, cfg


def load_supermimic_v6_checkpoint(
    path: str,
    device: str | torch.device,
) -> tuple[SuperMimicV6Policy, dict[str, Any]]:
    """Load a SuperMimic v6 `.pt` checkpoint from disk."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return build_supermimic_v6_policy_from_checkpoint(ckpt, device)


@dataclass(frozen=True)
class ObservationLayout:
    """Resolved column layout inside a concatenated Holosoma observation group."""

    total_dim: int
    gather_indices: torch.Tensor  # [449] LongTensor selecting SuperMimic actor order
    routing_column: int | None  # optional scalar column for ``which_motion``


def resolve_supermimic_obs_layout(
    env: Any,
    group_name: str,
    *,
    require_routing: bool,
    device: str | torch.device,
) -> ObservationLayout:
    """Resolve SuperMimic's 9 actor terms (and optional ``which_motion``) by name."""
    obs_manager = env.observation_manager
    group_cfg = obs_manager.cfg.groups.get(group_name)
    if group_cfg is None:
        raise ValueError(f"Observation group {group_name!r} not found in observation_manager")
    if not group_cfg.concatenate:
        raise ValueError(f"Observation group {group_name!r} must have concatenate=True")
    if max(1, group_cfg.history_length) != 1:
        raise ValueError(
            f"Observation group {group_name!r} must have history_length=1 "
            "(SuperMimicTeacherAdapter maintains its own hist=10 buffer)"
        )

    order = sorted(group_cfg.terms)
    spans: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name in order:
        width = int(
            obs_manager._compute_term(group_name, name, group_cfg.terms[name]).shape[1]
        )
        spans[name] = (cursor, cursor + width)
        cursor += width

    gather_chunks: list[torch.Tensor] = []
    for term_name, expected_width in SUPERMIMIC_ACTOR_TERMS:
        if term_name not in spans:
            raise ValueError(
                f"Observation group {group_name!r} is missing required term {term_name!r}. "
                f"Present terms: {order}"
            )
        start, end = spans[term_name]
        actual_width = end - start
        if actual_width != expected_width:
            raise ValueError(
                f"Term {term_name!r} in {group_name!r} has width {actual_width}, "
                f"expected {expected_width}"
            )
        gather_chunks.append(torch.arange(start, end, dtype=torch.long, device=device))

    routing_col: int | None = None
    if "which_motion" in spans:
        r_start, r_end = spans["which_motion"]
        if r_end - r_start != 1:
            raise ValueError(
                f"'which_motion' must have width 1, got {r_end - r_start}"
            )
        routing_col = r_start
    elif require_routing:
        raise ValueError(
            f"Observation group {group_name!r} has no 'which_motion' term; present: {order}"
        )

    return ObservationLayout(
        total_dim=cursor,
        gather_indices=torch.cat(gather_chunks, dim=0),
        routing_column=routing_col,
    )


def precompute_clip_ends(motion_ends: torch.Tensor) -> torch.Tensor:
    """Map every frame index ``t`` in ``[0, T)`` to its clip's inclusive last frame."""
    if motion_ends.ndim != 1 or motion_ends.numel() == 0:
        raise ValueError(f"motion_ends must be a nonempty 1D bool tensor, got {tuple(motion_ends.shape)}")
    ends = motion_ends.bool().clone()
    ends[-1] = True
    end_indices = torch.nonzero(ends, as_tuple=False).squeeze(-1)
    T = ends.shape[0]
    pos = torch.searchsorted(end_indices, torch.arange(T, device=ends.device), right=False)
    return end_indices[pos.clamp(max=end_indices.shape[0] - 1)]


def compute_supermimic_goal_from_motion(
    motion: Any,
    time_steps: torch.Tensor,
    clip_end_for_frame: torch.Tensor,
    default_dof_pos: torch.Tensor,
    *,
    goal_frames: int,
    root_body_raw_idx: int = 0,
) -> torch.Tensor:
    """Compute SuperMimic's exact ``68 * goal_frames`` future goal tensor from Holosoma ``MotionLoader``.

    Holosoma stores ``motion._body_quat_w`` in ``xyzw`` order, whereas SuperMimic
    uses ``wxyz``; we explicitly permute ``[3, 0, 1, 2]`` before building ``R``.
    """
    device = time_steps.device
    num_envs = time_steps.shape[0]
    ts = time_steps.long().clamp(0, clip_end_for_frame.shape[0] - 1)
    offsets = torch.arange(goal_frames, device=device, dtype=torch.long)
    frames = torch.minimum(ts[:, None] + offsets[None, :], clip_end_for_frame[ts][:, None])
    flat = frames.reshape(-1)

    q = motion.get_joint_pos(flat) - default_dof_pos.view(1, -1)
    qd = motion.get_joint_vel(flat)
    root_p = motion._body_pos_w[flat, root_body_raw_idx]
    root_q_xyzw = motion._body_quat_w[flat, root_body_raw_idx]
    root_q_wxyz = root_q_xyzw[:, [3, 0, 1, 2]]
    root_v = motion._body_lin_vel_w[flat, root_body_raw_idx]
    root_w = motion._body_ang_vel_w[flat, root_body_raw_idx]

    R = _quat_to_mat_wxyz(root_q_wxyz)
    gravity = -R[:, 2, :]
    root_w_local = torch.bmm(R.transpose(1, 2), root_w.unsqueeze(-1)).squeeze(-1)
    velocity_h = torch.bmm(_yaw_mat(R).transpose(1, 2), root_v.unsqueeze(-1)).squeeze(-1)
    root_z = root_p[:, 2:3]

    return torch.cat(
        (q, qd, gravity, root_w_local, velocity_h, root_z),
        dim=-1,
    ).reshape(num_envs, goal_frames * GOAL_FRAME_DIM)


class SuperMimicTeacherAdapter:
    """Stateful per-env adapter wiring Holosoma ``env`` observations/motion to ``SuperMimicV6Policy``."""

    def __init__(
        self,
        env: Any,
        *,
        group_name: str = "teacher_obs",
        require_routing: bool = True,
        hist: int = DEFAULT_HIST,
        goal_frames: int = DEFAULT_GOAL_FRAMES,
        device: str | torch.device | None = None,
    ):
        self.env = env
        self.group_name = group_name
        self.hist = hist
        self.goal_frames = goal_frames
        self.device = torch.device(device if device is not None else env.device)

        dof_names = list(env.robot_config.dof_names)
        if dof_names != G1_29DOF_JOINT_NAMES:
            raise ValueError(
                "Holosoma robot DOF ordering does not match G1_29DOF_JOINT_NAMES required by SuperMimic"
            )
        if env.robot_config.body_names[0] != "pelvis":
            raise ValueError(
                f"Expected robot_config.body_names[0] == 'pelvis', got {env.robot_config.body_names[0]!r}"
            )

        cmd = env.command_manager.get_state("motion_command")
        if cmd is None:
            raise RuntimeError("SuperMimicTeacherAdapter requires a 'motion_command' command term")
        ref_bodies = list(cmd.motion_cfg.body_name_ref)
        if ref_bodies != ["torso_link"]:
            raise ValueError(
                f"SuperMimic v6 expects torso_link anchor (body_name_ref=['torso_link']), got {ref_bodies}"
            )
        self.cmd = cmd
        self.root_body_raw_idx = int(cmd.motion._body_indexes[0].item())
        self.clip_end_for_frame = precompute_clip_ends(cmd.motion.motion_ends).to(self.device)
        self.default_dof_pos = env.default_dof_pos[0].to(self.device).clone()

        self.layout = resolve_supermimic_obs_layout(
            env,
            group_name,
            require_routing=require_routing,
            device=self.device,
        )

        self.num_envs = int(env.num_envs)
        self._obs_hist = torch.zeros(
            self.num_envs, self.hist, OBS_DIM, device=self.device, dtype=torch.float32
        )
        self._needs_init = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self._prev_time_steps = torch.full(
            (self.num_envs,), -2, device=self.device, dtype=torch.long
        )

    def sync_policy_dims(self, policy: SuperMimicV6Policy) -> None:
        """Resize the history buffer if the loaded checkpoint uses a non-default hist/goal_frames."""
        self.goal_frames = policy.goal_frames
        if policy.hist != self.hist:
            self.hist = policy.hist
            self._obs_hist = torch.zeros(
                self.num_envs, self.hist, OBS_DIM, device=self.device, dtype=torch.float32
            )
            self._needs_init.fill_(True)
            self._prev_time_steps.fill_(-2)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        """Mark terminated/reset environments to re-seed their history buffer on next step."""
        if dones is None:
            self._needs_init.fill_(True)
            self._prev_time_steps.fill_(-2)
            return
        mask = dones.to(device=self.device, dtype=torch.bool).view(-1)
        if mask.shape[0] != self.num_envs:
            raise ValueError(
                f"reset(dones) expected {self.num_envs} entries, got {mask.shape[0]}"
            )
        self._needs_init |= mask
        self._prev_time_steps = torch.where(
            mask, torch.full_like(self._prev_time_steps, -2), self._prev_time_steps
        )

    @torch.no_grad()
    def extract_frame_and_routing(
        self, group_obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Reorder ``group_obs`` into SuperMimic's 449-dim frame and optional routing column."""
        if group_obs.ndim != 2 or group_obs.shape[1] != self.layout.total_dim:
            raise ValueError(
                f"Expected {self.group_name} shape [N, {self.layout.total_dim}], "
                f"got {tuple(group_obs.shape)}"
            )
        frame = group_obs.index_select(1, self.layout.gather_indices).clone()
        # Match SuperMimic's pelvis_height_scan clamping and guard against RayCaster miss infinities.
        scan = frame[:, BASE_OBS_DIM:]
        frame[:, BASE_OBS_DIM:] = torch.nan_to_num(
            scan, nan=SCAN_CLAMP, posinf=SCAN_CLAMP, neginf=-SCAN_CLAMP
        ).clamp(-SCAN_CLAMP, SCAN_CLAMP)
        routing = (
            group_obs[:, self.layout.routing_column]
            if self.layout.routing_column is not None
            else None
        )
        return frame, routing

    @torch.no_grad()
    def act(self, policy: SuperMimicV6Policy, group_obs: torch.Tensor) -> torch.Tensor:
        """Update per-env observation history, compute future goal, and query the teacher."""
        frame, routing = self.extract_frame_and_routing(group_obs)
        if frame.shape[0] != self.num_envs:
            raise ValueError(
                f"Expected batch size {self.num_envs}, got {frame.shape[0]}"
            )

        # Detect BeyondMimic-style mid-episode clip-end teleports (resample_on_motion_end)
        # and any external env resets where time_steps did not advance by +1.
        cur_ts = self.cmd.time_steps.to(device=self.device, dtype=torch.long)
        motion_end_reset = getattr(self.cmd, "motion_end_reset", None)
        if motion_end_reset is not None:
            self._needs_init |= motion_end_reset.to(device=self.device, dtype=torch.bool).view(-1)
        self._needs_init |= cur_ts != (self._prev_time_steps + 1)

        if self._needs_init.any():
            init_ids = self._needs_init
            self._obs_hist[init_ids] = frame[init_ids, None, :].expand(-1, self.hist, -1)
            cont_ids = ~init_ids
            if cont_ids.any():
                self._obs_hist[cont_ids] = torch.cat(
                    (self._obs_hist[cont_ids, 1:], frame[cont_ids, None, :]), dim=1
                )
            self._needs_init.zero_()
        else:
            self._obs_hist = torch.cat((self._obs_hist[:, 1:], frame[:, None, :]), dim=1)
        self._prev_time_steps.copy_(cur_ts)

        goal = compute_supermimic_goal_from_motion(
            self.cmd.motion,
            cur_ts,
            self.clip_end_for_frame,
            self.default_dof_pos,
            goal_frames=self.goal_frames,
            root_body_raw_idx=self.root_body_raw_idx,
        )
        actions = policy.act(self._obs_hist, goal)

        if routing is not None:
            expert_lost = routing < 0.0
            if expert_lost.any():
                actions = torch.where(
                    expert_lost[:, None], torch.zeros_like(actions), actions
                )
        return actions
