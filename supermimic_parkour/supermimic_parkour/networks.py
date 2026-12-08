"""Revised SuperMimic networks with PHP teacher observations and terrain context.

Algorithm primitives come from core/ (SuperMimic-Reproduced). PHP keeps its
matrix/world-angular-velocity interface for FK; the learned dynamics use the
upstream quaternion/body-angular-velocity state and fixed scales internally.
"""

from __future__ import annotations

import torch
from torch import nn

from .core.dynamics import MLP, DynamicsMLP
from .core.state_spec import StateSpec, StateSpecCfg
from .mdp import EE_TERRAIN_DIM, NUM_J, XI_DIM, terrain_features
from .rotations import mat_to_quat, quat_to_mat

FORMAT = "php_supermimic_teacher_v4"
HEIGHT_SCAN_FORMAT = "php_supermimic_teacher_v5_height_scan"
TERRAIN_FIELD_FORMAT = "php_supermimic_teacher_v6_terrain_field"
LEGACY_SCAN_FORMATS = ("php_supermimic_teacher_v3", "php_supermimic_teacher_v2")
SUPPORTED_FORMATS = (
    FORMAT,
    HEIGHT_SCAN_FORMAT,
    TERRAIN_FIELD_FORMAT,
    *LEGACY_SCAN_FORMATS,
)
GOAL_FRAME_DIM = 68
SCAN_GRID_SIDE = 17
SCAN_DIM = SCAN_GRID_SIDE * SCAN_GRID_SIDE
DEFAULT_SCAN_EMBED_DIM = 64
AMP_DTYPE: torch.dtype | None = None


def run_mlp(net, x):
    if AMP_DTYPE is None or x.device.type != "cuda":
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class HeightScanEncoder(nn.Module):
    """Lightweight 2D spatial encoder for the 17x17 local height scan."""

    # Nominal flat standing scan value (pelvis_z ~0.75 - offset 0.50) and spread.
    SCAN_CENTER = 0.25
    SCAN_SCALE = 0.4

    def __init__(self, embed_dim: int = DEFAULT_SCAN_EMBED_DIM):
        super().__init__()
        self.embed_dim = embed_dim
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 17 -> 9
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 9 -> 5
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),  # 5 -> 3
            nn.SiLU(),
        )
        self.proj = nn.Linear(32 * 3 * 3, embed_dim)
        # Kaiming weights with zero biases + centered input normalization yield
        # O(1) features on obstacles without LayerNorm erasing uniform vertical
        # offsets or amplifying flat-ground backward gradients.
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, scan: torch.Tensor) -> torch.Tensor:
        lead = scan.shape[:-1]
        grid = (
            (scan.clamp(-4.0, 4.0) - self.SCAN_CENTER) / self.SCAN_SCALE
        ).reshape(-1, 1, SCAN_GRID_SIDE, SCAN_GRID_SIDE)
        feat = self.conv(grid).flatten(1)
        return self.proj(feat).reshape(*lead, self.embed_dim)


def to_model_state(S):
    p, R, v, w, q, qd = S
    w_body = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
    return torch.cat((p, mat_to_quat(R), q, v, w_body, qd), -1)


def from_model_state(s):
    p, quat, q, v, w_body, qd = StateSpec.split(s)
    R = quat_to_mat(quat)
    return p, R, v, (R @ w_body.unsqueeze(-1)).squeeze(-1), q, qd


class WorldModel(nn.Module):
    def __init__(
        self,
        terrain_dim=0,
        hidden=(2048, 2048, 2048),
        termination_thresholds=(0.5, 0.8, 0.5),
        *,
        height_scan_dim=0,
        terrain_field=False,
        scan_embed_dim=DEFAULT_SCAN_EMBED_DIM,
        ee_terrain_dim=EE_TERRAIN_DIM,
    ):
        super().__init__()
        modes = sum((bool(terrain_dim), bool(height_scan_dim), bool(terrain_field)))
        if modes > 1:
            raise ValueError(
                "Choose at most one of box geometry, raw height scan, or terrain field"
            )
        self.height_scan_dim = height_scan_dim
        self.terrain_field = terrain_field
        self.ee_terrain_dim = ee_terrain_dim if terrain_field else 0
        self.spec = StateSpec(StateSpecCfg(), "cpu")
        if terrain_field:
            self.scan_enc = HeightScanEncoder(embed_dim=scan_embed_dim)
            extra_dim = scan_embed_dim + ee_terrain_dim
        else:
            self.scan_enc = None
            extra_dim = terrain_dim + height_scan_dim
        self.dynamics = DynamicsMLP(xi_dim=XI_DIM + extra_dim, hidden=hidden)
        # PHP terminates on anchor position, anchor tilt and end-effector error.
        # Extend upstream's 2-feature head to these 3 teacher criteria.
        self.term_head = MLP(6, (64, 64), 1)
        self.register_buffer("term_scale", 1 / torch.tensor(termination_thresholds))

    @property
    def net(self):
        return self.dynamics.mlp.net

    def inputs(self, S, a, xi_n, *, height_scan=None, ee_terrain=None):
        if self.terrain_field:
            if xi_n.shape[-1] != XI_DIM:
                raise ValueError(
                    "The terrain-field world model accepts only physical context (no boxes)"
                )
            if height_scan is None or height_scan.shape[-1] != SCAN_DIM:
                raise ValueError("Expected a 17x17 local height scan for the world model")
            if ee_terrain is None or ee_terrain.shape[-1] != self.ee_terrain_dim:
                raise ValueError(
                    "Expected end-effector local terrain features for the world model"
                )
            scan_feat = run_mlp(self.scan_enc, height_scan)
            terrain = torch.cat((scan_feat, ee_terrain), dim=-1)
        elif self.height_scan_dim:
            if xi_n.shape[-1] != XI_DIM:
                raise ValueError(
                    "The height-scan world model accepts only physical context"
                )
            if height_scan is None or height_scan.shape[-1] != self.height_scan_dim:
                raise ValueError("Expected a local height scan for the world model")
            terrain = height_scan
        else:
            if height_scan is not None or ee_terrain is not None:
                raise ValueError("The box-conditioned world model expects box geometry")
            terrain = terrain_features(S, xi_n)
        return torch.cat(
            (self.spec.canonical(to_model_state(S)), a, xi_n[..., :XI_DIM], terrain),
            -1,
        )

    def step(self, S, a, xi_n, *, height_scan=None, ee_terrain=None):
        s = to_model_state(S)
        inputs = self.inputs(
            S, a, xi_n, height_scan=height_scan, ee_terrain=ee_terrain
        )
        delta = run_mlp(self.dynamics.mlp, inputs)
        return from_model_state(self.spec.integrate(s, delta))

    def termination_logits(self, errors):
        x = torch.stack(errors, -1) * self.term_scale
        return run_mlp(self.term_head, torch.cat((x, x.abs()), -1)).squeeze(-1)

    def state_error(self, S_hat, S):
        return self.spec.error_vector(to_model_state(S_hat), to_model_state(S))


def observation_scale(obs_dim, *, critic=False):
    """Fixed scales for PHP observation terms, including the optional scan."""
    base_dim = 286 if critic else 160
    if obs_dim not in (base_dim, base_dim + SCAN_DIM):
        raise ValueError(f"Unexpected PHP observation width: {obs_dim}")
    parts = [torch.ones(29), torch.full((29,), 0.2), torch.ones(9)]
    if critic:
        parts.append(torch.ones(126))  # tracked body positions / 6D rotations
    parts += [
        torch.ones(3),
        torch.full((3,), 0.5),
        torch.ones(29),
        torch.full((29,), 0.2),
        torch.ones(29),
    ]
    if obs_dim == base_dim + SCAN_DIM:
        parts.append(torch.ones(SCAN_DIM))
    return torch.cat(parts)


def goal_scale(goal_dim):
    if goal_dim % GOAL_FRAME_DIM:
        raise ValueError("Goals must contain complete 68-dimensional frames")
    return torch.cat(
        (
            torch.ones(29),
            torch.full((29,), 0.2),
            torch.ones(3),
            torch.full((3,), 0.5),
            torch.ones(4),
        )
    ).repeat(goal_dim // 68)


class Policy(nn.Module):
    """SiLU motion encoder + shared decoder, fixed scales, tanh 32D latent."""

    def __init__(
        self,
        obs_dim,
        goal_dim,
        hist=10,
        z_dim=32,
        hidden=(2048, 1024, 512, 256),
        *,
        scan_embed_dim: int = 0,
    ):
        super().__init__()
        self.hist = hist
        self.scan_embed_dim = scan_embed_dim
        self.enc = MLP(goal_dim, tuple(hidden), z_dim)
        if scan_embed_dim > 0:
            if obs_dim != 160 + SCAN_DIM:
                raise ValueError(
                    f"Spatial scan encoder requires obs_dim={160 + SCAN_DIM}, got {obs_dim}"
                )
            self.base_obs_dim = 160
            self.scan_enc = HeightScanEncoder(embed_dim=scan_embed_dim)
            # Encode only the current (newest) height scan; terrain is static so
            # duplicating 10 scans adds 10x BPTT activation memory without new info.
            dec_in = z_dim + self.base_obs_dim * hist + scan_embed_dim
        else:
            self.base_obs_dim = obs_dim
            self.scan_enc = None
            dec_in = z_dim + obs_dim * hist
        self.dec = MLP(dec_in, tuple(hidden), NUM_J, last_gain=0.01)
        self.register_buffer("obs_scale", observation_scale(obs_dim))
        self.register_buffer("goal_scale", goal_scale(goal_dim))

    def forward(self, obs_hist, goal):
        z = torch.tanh(run_mlp(self.enc, goal * self.goal_scale))
        # Keep the PHP history layout (oldest frame first) in collect and imagine.
        if self.scan_enc is not None:
            base = (
                obs_hist[..., : self.base_obs_dim] * self.obs_scale[: self.base_obs_dim]
            ).flatten(-2)
            scan_feat = run_mlp(self.scan_enc, obs_hist[..., -1, self.base_obs_dim :])
            return run_mlp(self.dec, torch.cat((z, base, scan_feat), -1))
        encoded_hist = (obs_hist * self.obs_scale).flatten(-2)
        return run_mlp(self.dec, torch.cat((z, encoded_hist), -1))

    def load_without_height_scan(self, state_dict):
        """Preserve the weights for each frame when inserting scan inputs."""
        if self.scan_enc is not None:
            raise ValueError(
                "load_without_height_scan is not supported for CNN-encoded terrain-field policies"
            )
        state_dict = dict(state_dict)
        old_dim = state_dict["obs_scale"].numel()
        new_dim = self.obs_scale.numel()
        old_weight = state_dict["dec.net.0.weight"]
        new_weight = torch.zeros_like(self.dec.net[0].weight)
        latent_dim = new_weight.shape[1] - new_dim * self.hist
        new_weight[:, :latent_dim].copy_(old_weight[:, :latent_dim])
        new_frames = new_weight[:, latent_dim:].unflatten(1, (self.hist, new_dim))
        old_frames = old_weight[:, latent_dim:].unflatten(1, (self.hist, old_dim))
        new_frames[..., :old_dim].copy_(old_frames)
        state_dict["dec.net.0.weight"] = new_weight
        state_dict["obs_scale"] = self.obs_scale
        self.load_state_dict(state_dict)

    def act(self, obs_hist, goal, noise_std=0.0):
        action = self(obs_hist, goal)
        if noise_std:
            action = action + noise_std * torch.randn_like(action)
        return action.clamp(-20.0, 20.0)


class Critic(nn.Module):
    def __init__(
        self,
        in_dim,
        hidden=(256, 128),
        *,
        obs_dim=286,
        scan_embed_dim: int = 0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.scan_embed_dim = scan_embed_dim
        goal_dim = in_dim - obs_dim
        if scan_embed_dim > 0:
            if obs_dim != 286 + SCAN_DIM:
                raise ValueError(
                    f"Spatial scan encoder requires critic obs_dim={286 + SCAN_DIM}, got {obs_dim}"
                )
            self.base_obs_dim = 286
            self.scan_enc = HeightScanEncoder(embed_dim=scan_embed_dim)
            net_in = self.base_obs_dim + scan_embed_dim + goal_dim
        else:
            self.base_obs_dim = obs_dim
            self.scan_enc = None
            net_in = in_dim
        self.net = MLP(net_in, tuple(hidden), 1)
        self.register_buffer(
            "scale",
            torch.cat((observation_scale(obs_dim, critic=True), goal_scale(goal_dim))),
        )

    def load_without_height_scan(self, state_dict, goal_dim):
        if self.scan_enc is not None:
            raise ValueError(
                "load_without_height_scan is not supported for CNN-encoded terrain-field critics"
            )
        state_dict = dict(state_dict)
        old_weight = state_dict["net.net.0.weight"]
        new_weight = torch.zeros_like(self.net.net[0].weight)
        old_obs_dim = old_weight.shape[1] - goal_dim
        new_weight[:, :old_obs_dim].copy_(old_weight[:, :old_obs_dim])
        new_weight[:, -goal_dim:].copy_(old_weight[:, -goal_dim:])
        state_dict["net.net.0.weight"] = new_weight
        state_dict["scale"] = self.scale
        self.load_state_dict(state_dict)

    def forward(self, x):
        if self.scan_enc is not None:
            base = x[..., : self.base_obs_dim] * self.scale[: self.base_obs_dim]
            scan = x[..., self.base_obs_dim : self.obs_dim]
            goal = x[..., self.obs_dim :] * self.scale[self.obs_dim :]
            scan_feat = run_mlp(self.scan_enc, scan)
            inp = torch.cat((base, scan_feat, goal), dim=-1)
            return run_mlp(self.net, inp).squeeze(-1)
        return run_mlp(self.net, x * self.scale).squeeze(-1)


def load_policy(config, state_dict, device):
    """Load current and historical teacher policy formats."""
    version = config.get("format")
    if version == TERRAIN_FIELD_FORMAT:
        expected_dim = 160 + SCAN_DIM
        if config["obs_dim"] != expected_dim:
            raise ValueError(f"Checkpoint {version} requires obs_dim={expected_dim}")
        policy = Policy(
            config["obs_dim"],
            68 * config["goal_frames"],
            hist=config["hist"],
            hidden=tuple(config["policy_hidden"]),
            scan_embed_dim=config.get("scan_embed_dim", DEFAULT_SCAN_EMBED_DIM),
        )
    elif version in (FORMAT, HEIGHT_SCAN_FORMAT, "php_supermimic_teacher_v3"):
        expected_dim = 160 if version == FORMAT else 160 + SCAN_DIM
        if config["obs_dim"] != expected_dim:
            raise ValueError(f"Checkpoint {version} requires obs_dim={expected_dim}")
        policy = Policy(
            config["obs_dim"],
            68 * config["goal_frames"],
            hist=config["hist"],
            hidden=tuple(config["policy_hidden"]),
        )
    elif version == "php_supermimic_teacher_v2":
        from .legacy_networks import Policy as LegacyPolicy

        policy = LegacyPolicy(
            config["obs_dim"], 73 * config["goal_frames"], hist=config["hist"]
        )
    else:
        raise ValueError(f"Unsupported PHP SuperMimic checkpoint format: {version}")
    policy.to(device).load_state_dict(state_dict)
    return policy.eval()
