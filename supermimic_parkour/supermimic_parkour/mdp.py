"""PHP observations/terminations with the original SuperMimic tracking reward.

Only the world model receives raw geometry/context. Actor and critic reproduce
PHP's single-frame observation terms in their original order.
"""

from __future__ import annotations

import torch
from mjlab.sensor import GridPatternCfg
from .motion import CONTROL_DT
from .rotations import mat_to_6d, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat
from .dataset import BODY_NAMES
from .teacher import php_teacher_env_cfg
from .terrain_field import (
    ee_terrain_features as _ee_terrain_features,
    height_at_xy,
    pelvis_height_scan,
)

STATE_DIM = 71
XI_DIM = 33
NUM_J = 29
EE_TERRAIN_DIM = 12
REWARD_DEFINITION = "supermimic_tracking_v1"
# Match unitree/supermimic_mjlab/envs/mdp/rewards.py, independently of PHP teachers.
TRACKING_REWARDS = {
    "motion_global_root_pos": (0.5, 0.3),
    "motion_global_root_ori": (0.5, 0.4),
    "motion_body_pos": (1.0, 0.3),
    "motion_body_ori": (1.0, 0.4),
    "motion_body_lin_vel": (1.0, 1.0),
    "motion_body_ang_vel": (1.0, 3.14),
}
MAX_STEP_REWARD = sum(weight for weight, _ in TRACKING_REWARDS.values()) * CONTROL_DT
ACTOR_TERMS = (
    "command",
    "motion_anchor_pos_b",
    "motion_anchor_ori_b",
    "base_lin_vel",
    "base_ang_vel",
    "joint_pos",
    "joint_vel",
    "actions",
)
CRITIC_TERMS = (
    "command",
    "motion_anchor_pos_b",
    "motion_anchor_ori_b",
    "body_pos",
    "body_ori",
    "base_lin_vel",
    "base_ang_vel",
    "joint_pos",
    "joint_vel",
    "actions",
)


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    return (
        x[..., 0:3],
        quat_to_mat(x[..., 3:7]),
        x[..., 7:10],
        x[..., 10:13],
        x[..., 13:42],
        x[..., 42:71],
    )


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        -1,
    )


INV_DIM = 1 + 6 + 3 + 3 + 29 + 29


def elevated_height_observation(env):
    """Compute the same terrain samples from the simulator and imagined states."""
    command = env.command
    return env.mdp.height_scan(
        command.robot_anchor_pos_w - env.scene.env_origins,
        quat_to_mat(command.robot_anchor_quat_w),
        env.xi,
    )


def pelvis_height_observation(env):
    """Pelvis-mounted yaw-aligned height scan matching IsaacSim/wbt_training."""
    pose = env.robot.data.root_link_pose_w
    return env.mdp.height_scan(
        pose[:, :3] - env.scene.env_origins,
        quat_to_mat(pose[:, 3:7]),
        env.xi,
    )


def pelvis_lin_vel_observation(env):
    """Pelvis body-frame linear velocity matching Holosoma/wbt_training."""
    pose = env.robot.data.root_link_pose_w
    vel = env.robot.data.root_link_vel_w[:, :3]
    Rt = quat_to_mat(pose[:, 3:7]).transpose(-1, -2)
    return (Rt @ vel.unsqueeze(-1)).squeeze(-1)


def pelvis_ang_vel_observation(env):
    """Pelvis body-frame angular velocity matching Holosoma/wbt_training."""
    pose = env.robot.data.root_link_pose_w
    vel = env.robot.data.root_link_vel_w[:, 3:]
    Rt = quat_to_mat(pose[:, 3:7]).transpose(-1, -2)
    return (Rt @ vel.unsqueeze(-1)).squeeze(-1)


class MDP:
    def __init__(
        self,
        kin,
        motion,
        default_q,
        *,
        legacy_height_scan=False,
        height_scan=False,
        terrain_field=False,
    ):
        self.kin, self.motion, self.default_q = kin, motion, default_q
        if sum((bool(legacy_height_scan), bool(height_scan), bool(terrain_field))) > 1:
            raise ValueError(
                "Choose at most one of legacy_height_scan, height_scan, or terrain_field"
            )
        self.terrain_field = terrain_field
        self.use_height_scan = legacy_height_scan or height_scan or terrain_field
        self.elevated_height_scan = height_scan
        self.actor_terms = ACTOR_TERMS + (
            ("height_scan",) if self.use_height_scan else ()
        )
        self.critic_terms = CRITIC_TERMS + (
            ("height_scan",) if self.use_height_scan else ()
        )
        self.teacher_cfg = cfg = php_teacher_env_cfg(motion.skill_names[0])
        # This is a fresh config: change only SuperMimic, not the PHP PPO teachers.
        cfg.rewards = {
            name: cfg.rewards[name]
            for name in (*TRACKING_REWARDS, "action_rate_l2", "joint_limit")
        }
        for name, (weight, std) in TRACKING_REWARDS.items():
            cfg.rewards[name].weight = weight
            cfg.rewards[name].params["std"] = std
        cfg.rewards["action_rate_l2"].weight = -0.1
        cfg.rewards["joint_limit"].weight = -2.0
        cfg.scene.sensors = tuple(
            sensor for sensor in cfg.scene.sensors if sensor.name != "undesired_contact"
        )
        if not self.use_height_scan:
            for group in ("actor", "critic"):
                cfg.observations[group].terms.pop("height_scan", None)
            cfg.scene.sensors = tuple(
                sensor for sensor in cfg.scene.sensors if sensor.name != "terrain_scan"
            )
        if tuple(cfg.observations["actor"].terms) != self.actor_terms:
            raise ValueError(
                "PHP teacher actor terms changed; update the differentiable adapter"
            )
        if tuple(cfg.observations["critic"].terms) != self.critic_terms:
            raise ValueError(
                "PHP teacher critic terms changed; update the differentiable adapter"
            )
        self.anchor = BODY_NAMES.index(cfg.commands["motion"].anchor_body_name)
        self.ee = [
            BODY_NAMES.index(n)
            for n in cfg.terminations["ee_body_pos"].params["body_names"]
        ]
        widths = (58, 3, 6, 3, 3, 29, 29, 29)
        if self.use_height_scan:
            scan = next(s for s in cfg.scene.sensors if s.name == "terrain_scan")
            if (
                not isinstance(scan.pattern, GridPatternCfg)
                or scan.ray_alignment != "yaw"
            ):
                raise ValueError("Expected the PHP yaw-aligned grid height scan")
            self.grid, _ = scan.pattern.generate_rays(None, str(default_q.device))
            self.scan_max = scan.max_distance
            self.scan_offset = (
                cfg.observations["actor"].terms["height_scan"].params["offset"]
            )
            widths += (len(self.grid),)
            if self.elevated_height_scan or self.terrain_field:
                # Sample directly from the differentiable terrain field in simulation
                # and imagination so both paths are bit-for-bit aligned.
                scan_fn = (
                    pelvis_height_observation
                    if self.terrain_field
                    else elevated_height_observation
                )
                for group in ("actor", "critic"):
                    term = cfg.observations[group].terms["height_scan"]
                    term.func = scan_fn
                    term.params = {}
                cfg.scene.sensors = tuple(
                    sensor
                    for sensor in cfg.scene.sensors
                    if sensor.name != "terrain_scan"
                )
        if self.terrain_field:
            # Align base velocities to the pelvis link frame used by Holosoma/IsaacSim.
            for group in ("actor", "critic"):
                cfg.observations[group].terms["base_lin_vel"].func = (
                    pelvis_lin_vel_observation
                )
                cfg.observations[group].terms["base_lin_vel"].params = {}
                cfg.observations[group].terms["base_ang_vel"].func = (
                    pelvis_ang_vel_observation
                )
                cfg.observations[group].terms["base_ang_vel"].params = {}
        self.obs_dim = sum(widths)
        self.critic_dim = self.obs_dim + len(BODY_NAMES) * 9
        self.obs_slices = {}
        noise = []
        start = 0
        for name, width in zip(self.actor_terms, widths):
            self.obs_slices[name] = slice(start, start + width)
            start += width
            term_noise = cfg.observations["actor"].terms[name].noise
            extent = 0.0 if term_noise is None else term_noise.n_max
            if term_noise is not None and term_noise.n_min != -extent:
                raise ValueError("Expected symmetric uniform teacher observation noise")
            noise.append(torch.full((width,), extent, device=default_q.device))
        self.obs_noise = torch.cat(noise)
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        factor = cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor
        self.soft_lo, self.soft_hi = mid - factor * half, mid + factor * half

    def _features(self, S, a_prev, xi, f):
        p, R, v, w, q, qd = S
        bp, bR, _, _ = self.kin.forward(*S)
        ap, aR = bp[..., self.anchor, :], bR[..., self.anchor, :, :]
        At = aR.transpose(-1, -2)
        if self.terrain_field:
            # Pelvis link body-frame velocities matching Holosoma/IsaacSim.
            Rt = R.transpose(-1, -2)
            lin_vel = (Rt @ v.unsqueeze(-1)).squeeze(-1)
            ang_vel = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        else:
            # MuJoCo velocimeter is at imu_in_pelvis, not at the link origin.
            lever = (R @ self.kin.imu_pos.unsqueeze(-1)).squeeze(-1)
            sensor_Rt = (R @ self.kin.imu_R).transpose(-1, -2)
            lin_vel = (
                sensor_Rt @ (v + torch.cross(w, lever, dim=-1)).unsqueeze(-1)
            ).squeeze(-1)
            ang_vel = (sensor_Rt @ w.unsqueeze(-1)).squeeze(-1)
        features = {
            "command": torch.cat((self.motion.q[f], self.motion.qd[f]), -1),
            "motion_anchor_pos_b": (
                At @ (self.motion.body_p[f, self.anchor] - ap).unsqueeze(-1)
            ).squeeze(-1),
            "motion_anchor_ori_b": mat_to_6d(At @ self.motion.body_R[f, self.anchor]),
            "body_pos": (At.unsqueeze(-3) @ (bp - ap.unsqueeze(-2)).unsqueeze(-1))
            .squeeze(-1)
            .flatten(-2),
            "body_ori": mat_to_6d(At.unsqueeze(-3) @ bR).flatten(-2),
            "base_lin_vel": lin_vel,
            "base_ang_vel": ang_vel,
            "joint_pos": q - self.default_q,
            "joint_vel": qd,
            "actions": a_prev,
        }
        if self.use_height_scan:
            if self.terrain_field:
                features["height_scan"] = self.height_scan(p, R, xi)
            else:
                features["height_scan"] = self.height_scan(ap, aR, xi)
        return features

    def obs(self, S, a_prev, xi, f):
        features = self._features(S, a_prev, xi, f)
        # Teacher actor observes encoder-biased positions; critic uses true positions.
        features["joint_pos"] = features["joint_pos"] + xi[..., 1:30]
        return torch.cat([features[name] for name in self.actor_terms], -1)

    def critic_features(self, S, a_prev, xi, f):
        features = self._features(S, a_prev, xi, f)
        return torch.cat([features[name] for name in self.critic_terms], -1)

    def add_noise(self, obs):
        return obs + (2 * torch.rand_like(obs) - 1) * self.obs_noise

    def height_scan_from_state(self, S, context):
        if self.terrain_field:
            p, R = S[:2]
            return self.height_scan(p, R, context)
        positions, rotations, _, _ = self.kin.forward(*S)
        return self.height_scan(
            positions[..., self.anchor, :], rotations[..., self.anchor, :, :], context
        )

    def ee_terrain_from_state(self, S, context):
        """Pure non-box 12D local contact clearance + slope at the 4 end-effectors."""
        _, R = S[:2]
        boxes = context[..., XI_DIM:].reshape(*context.shape[:-1], -1, 10)
        bp, _, _, _ = self.kin.forward(*S)
        return _ee_terrain_features(bp[..., self.ee, :], R, boxes)

    def wm_terrain_inputs(self, S, context):
        """Pure non-box terrain-field inputs for the differentiable world model.

        Returns:
            height_scan: (..., 289) pelvis-mounted yaw-aligned local height scan.
            ee_terrain: (..., 12) heading-frame clearance + local slope at the 4 end-effectors.
        """
        p, R = S[:2]
        boxes = context[..., XI_DIM:].reshape(*context.shape[:-1], -1, 10)
        scan = pelvis_height_scan(
            p, R, self.grid, boxes, scan_max=self.scan_max, offset=self.scan_offset
        )
        bp, _, _, _ = self.kin.forward(*S)
        ee_feat = _ee_terrain_features(bp[..., self.ee, :], R, boxes)
        return scan, ee_feat

    def height_scan(self, frame_pos, frame_R, context):
        """Downward terrain height scan relative to ``frame_pos`` (yaw-aligned).

        In ``terrain_field`` mode, evaluates the continuous differentiable 2.5D
        terrain field mounted on the pelvis (matching IsaacSim/wbt_training).
        """
        boxes = context[..., XI_DIM:].reshape(*context.shape[:-1], -1, 10)
        if self.terrain_field:
            return pelvis_height_scan(
                frame_pos,
                frame_R,
                self.grid,
                boxes,
                scan_max=self.scan_max,
                offset=self.scan_offset,
            )
        origins = frame_pos.unsqueeze(-2) + torch.einsum(
            "...ij,rj->...ri", yaw_mat(frame_R), self.grid
        )
        lift = 0.0
        if self.elevated_height_scan:
            # Raise the ray origin above every box, including when the torso is
            # below a tall platform. Report heights relative to the torso.
            scene_top_bound = (
                boxes[..., 2] + 0.5 * torch.linalg.vector_norm(boxes[..., 7:], dim=-1)
            ).amax(dim=-1).clamp_min(0.0)
            lift = (scene_top_bound + 0.05 - frame_pos[..., 2]).clamp_min(0.0)
            lift = lift.unsqueeze(-1)
            zero = torch.zeros_like(lift)
            origins = origins + torch.cat((zero, zero, lift), dim=-1).unsqueeze(-2)
        max_distance = self.scan_max + lift
        # The plane is at z=0; negative distances are misses.
        distances = torch.where(
            origins[..., 2] >= 0, origins[..., 2], max_distance + 1
        )
        for i in range(boxes.shape[-2]):
            box = boxes[..., i, :]
            Rt = quat_to_mat(box[..., 3:7]).transpose(-1, -2)
            local_o = torch.einsum(
                "...ij,...rj->...ri", Rt, origins - box[..., None, :3]
            )
            local_d = -Rt[..., :, 2].unsqueeze(-2)
            parallel = local_d.abs() < 1e-8
            safe_d = torch.where(parallel, torch.ones_like(local_d), local_d)
            half = box[..., None, 7:] / 2
            t0, t1 = (-half - local_o) / safe_d, (half - local_o) / safe_d
            # Finite sentinels avoid NaN gradients in masked parallel slabs.
            near = torch.where(parallel, -1e6, torch.minimum(t0, t1)).amax(-1)
            far = torch.where(parallel, 1e6, torch.maximum(t0, t1)).amin(-1)
            outside = (parallel & (local_o.abs() > half)).any(-1)
            hit = (far >= near) & (far >= 0) & ~outside & (box[..., 2:3] > -40)
            distance = torch.where(near >= 0, near, far)
            distances = torch.minimum(
                distances, torch.where(hit, distance, max_distance + 1)
            )
        return torch.where(
            distances <= max_distance, distances - lift - self.scan_offset, self.scan_max
        )

    def _tracking(self, S, f, context=None):
        bp, bR, bv, bw = self.kin.forward(*S)
        ap, aR = bp[..., self.anchor, :], bR[..., self.anchor, :, :]
        rp_raw = self.motion.body_p[f, self.anchor]
        rR = self.motion.body_R[f, self.anchor]
        if self.terrain_field and context is not None:
            # Terrain-height-consistent target adjustment: when both the robot's
            # current terrain and the reference terrain are elevated, adapt the
            # target anchor z by the local surface delta (detached to prevent
            # reward hacking via horizontal drift). Policy observations remain
            # strictly unperturbed so height_scan is the sole terrain signal.
            boxes = context[..., XI_DIM:].reshape(*context.shape[:-1], -1, 10)
            z_cur = height_at_xy(
                ap[..., :2].detach().unsqueeze(-2), boxes, smooth_eps=0.0
            ).squeeze(-1)
            z_ref = self.motion.ref_anchor_terrain_z[f]
            both_elevated = (z_cur > 0.05) & (z_ref > 0.05)
            dz = torch.where(
                both_elevated,
                (z_cur - z_ref).clamp(-0.25, 0.25),
                torch.zeros_like(z_cur),
            )
            rp = torch.cat((rp_raw[..., :2], rp_raw[..., 2:3] + dz.unsqueeze(-1)), -1)
        else:
            rp = rp_raw
        dR = yaw_mat(aR @ rR.transpose(-1, -2))
        anchor = torch.cat((ap[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + (
            dR.unsqueeze(-3) @ (self.motion.body_p[f] - rp_raw.unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
        ref_bR = dR.unsqueeze(-3) @ self.motion.body_R[f]
        return bp, bR, bv, bw, ap, aR, rp, rR, ref_bp, ref_bR

    def reward(self, S, f, a, a_prev, terms=False, context=None):
        """Original SuperMimic reward; actions exclude execution exploration noise."""
        bp, bR, bv, bw, ap, aR, rp, rR, ref_bp, ref_bR = self._tracking(
            S, f, context=context
        )
        errors = {
            "motion_global_root_pos": (rp - ap).square().sum(-1),
            "motion_global_root_ori": rot_angle_sq(rR, aR),
            "motion_body_pos": (ref_bp - bp).square().sum(-1).mean(-1),
            "motion_body_ori": rot_angle_sq(ref_bR, bR).mean(-1),
            "motion_body_lin_vel": (self.motion.body_v[f] - bv)
            .square()
            .sum(-1)
            .mean(-1),
            "motion_body_ang_vel": (self.motion.body_w[f] - bw)
            .square()
            .sum(-1)
            .mean(-1),
        }
        components = {}
        for name, error in errors.items():
            cfg = self.teacher_cfg.rewards[name]
            components[name] = cfg.weight * torch.exp(-error / cfg.params["std"] ** 2)
        q = S[4]
        components["action_rate_l2"] = self.teacher_cfg.rewards[
            "action_rate_l2"
        ].weight * (a - a_prev).square().sum(-1)
        components["joint_limit"] = self.teacher_cfg.rewards["joint_limit"].weight * (
            torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)
        ).sum(-1)
        reward = sum(components.values()) * CONTROL_DT
        return (reward, components) if terms else reward

    def termination_errors(self, S, f, context=None):
        bp, _, _, _, ap, aR, rp, rR, ref_bp, _ = self._tracking(S, f, context=context)
        return (
            torch.linalg.vector_norm(rp - ap, dim=-1),
            (rR[..., 2, 2] - aR[..., 2, 2]).abs(),
            torch.linalg.vector_norm(
                ref_bp[..., self.ee, :] - bp[..., self.ee, :], dim=-1
            ).amax(-1),
        )

    def termination(self, S, f, context=None):
        errors = self.termination_errors(S, f, context=context)
        thresholds = [
            self.teacher_cfg.terminations[n].params["threshold"]
            for n in ("anchor_pos", "anchor_ori", "ee_body_pos")
        ]
        failed = torch.stack(
            [error > threshold for error, threshold in zip(errors, thresholds)]
        ).any(0)
        return failed | ~torch.isfinite(flatten_state(S)).all(-1)

    def soft_termination(self, S, f, context=None):
        errors = self.termination_errors(S, f, context=context)
        thresholds = [
            self.teacher_cfg.terminations[n].params["threshold"]
            for n in ("anchor_pos", "anchor_ori", "ee_body_pos")
        ]
        survival = torch.ones_like(errors[0])
        for error, threshold, temperature in zip(
            errors, thresholds, (0.02, 0.04, 0.02)
        ):
            survival = survival * torch.sigmoid((threshold - error) / temperature)
        return 1 - survival


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        (
            (xi[..., :1] - 0.75) / 0.45,
            xi[..., 1:30] / 0.01,
            xi[..., 30:33] / 0.05,
            xi[..., 33:],
        ),
        -1,
    )


def terrain_features(S, context):
    """Yaw-local oriented boxes, recomputed at every imagined state.

    Context stores world poses and full dimensions, never a frozen height scan.
    Padded slots are zero with a validity bit, keeping the feature dimension fixed.
    """
    p, R = S[:2]
    boxes = context[..., XI_DIM:].reshape(*context.shape[:-1], -1, 10)
    valid = (boxes[..., 2:3] > -40).to(context.dtype)
    Ht = yaw_mat(R).transpose(-1, -2).unsqueeze(-3)
    delta = (Ht @ (boxes[..., :3] - p.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    orientation = mat_to_6d(Ht @ quat_to_mat(boxes[..., 3:7]))
    return torch.cat(
        (delta * valid, orientation * valid, boxes[..., 7:] * valid, valid), -1
    ).flatten(-2)
