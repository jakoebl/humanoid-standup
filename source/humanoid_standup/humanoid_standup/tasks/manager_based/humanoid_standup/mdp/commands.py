from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING, NamedTuple

from ..constants import JOINT_NAMES
from ..motion_data import load_motion
from .collisionchecker import CollisionChecker

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


class ResetPoses(NamedTuple):
    """Root positions, root orientations and joint positions of a batch of reset poses."""

    root_pos: torch.Tensor
    root_quat: torch.Tensor
    joint_pos: torch.Tensor


def first_true_per_row(mask, count):
    """Mask (rows, columns) keeping only the first count true entries of each row."""
    return mask & (mask.cumsum(1) <= count)


class MotionLoader:
    def __init__(self, motion_file, body_indexes, joint_names, body_names, fps, device="cpu"):
        data = load_motion(motion_file, joint_names, body_names, fps)
        self.paths = (str(motion_file),)
        self.fps = data["fps"]
        for key in ("joint_pos", "joint_vel"):
            setattr(self, key, torch.tensor(data[key], dtype=torch.float32, device=device))
        for key in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
            setattr(self, "_" + key, torch.tensor(data[key], dtype=torch.float32, device=device))
        self._body_indexes = body_indexes
        self.time_step_total = self.joint_pos.shape[0]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        self.joint_indexes = self.robot.find_joints(JOINT_NAMES, preserve_order=True)[0]
        self.full_range_joint_indexes = self.robot.find_joints(self.cfg.full_range_joint_names)[0]
        self.motion = self._load_motion(env)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        self.bin_count = int(self.motion.time_step_total // (1 / (env.cfg.decimation * env.cfg.sim.dt))) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel = self.kernel / self.kernel.sum()

        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

    def _load_motion(self, env):
        return MotionLoader(
            self.cfg.motion_file, self.body_indexes, self.robot.joint_names, self.robot.body_names,
            fps=1 / env.step_dt, device=self.device,
        )



    def _adaptive_sampling(self, env_ids: Sequence[int]):
        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            current_bin_index = torch.clamp(
                (self.time_steps * self.bin_count) // max(self.motion.time_step_total, 1), 0, self.bin_count - 1
            )
            fail_bins = current_bin_index[env_ids][episode_failed]
            self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

        # Sample
        sampling_probabilities = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0),
            (0, self.cfg.adaptive_kernel_size - 1),  # Non-causal kernel
            mode="replicate",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)

        sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

        sampled_bins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)

        self.time_steps[env_ids] = (
            (sampled_bins + sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device))
            / self.bin_count
            * (self.motion.time_step_total - 1)
        ).long()

        # Metrics
        H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        H_norm = H / math.log(self.bin_count) if self.bin_count > 1 else H * 0
        pmax, imax = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = imax.float() / self.bin_count

    def _sample_frames(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        if self.cfg.sampling_mode == "start":
            self.time_steps[env_ids] = 0
        elif self.cfg.sampling_mode == "uniform":
            self.time_steps[env_ids] = torch.randint(self.motion.time_step_total, (len(env_ids),), device=self.device)
        else:
            self._adaptive_sampling(env_ids)

    def _update_command(self):
        self.time_steps += 1
        done_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
        self._resample_command(done_ids)

        self.update_relative_body_poses()
        self.bin_failed_count = (
            self.cfg.adaptive_alpha * self._current_bin_failed + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
        )
        self._current_bin_failed.zero_()

    def _resample_command(self, env_ids: Sequence[int]):
        """Spawn each environment in the first valid noisy candidate around its reference pose.

        Candidates are checked in batched forward kinematics and only the chosen pose is written to the simulator.
        Environments without a valid candidate after all rounds spawn in the noise-free reference pose.
        """
        if len(env_ids) == 0:
            return
        self._sample_frames(env_ids)
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        reference_poses = self._reference_reset_poses(env_ids)
        reset_velocities = self._sample_reset_velocities(env_ids)
        spawn_poses = self._select_spawn_poses(env_ids, reference_poses)
        self._write_reset_states(env_ids, spawn_poses, reset_velocities)
        self.update_relative_body_poses()

    def _reset_collision_checker(self):
        """Collision checker for reset poses, created on first use."""
        if not hasattr(self, "_collision_checker"):
            self._collision_checker = CollisionChecker(
                self.robot, self._env.scene.env_origins, self.cfg.reset_penetration_tolerance,
                min_foot_distance=self.cfg.reset_min_foot_distance,
            )
        return self._collision_checker

    def _reference_reset_poses(self, env_ids):
        """Noise-free root pose and joint positions of the sampled reference frames."""
        return ResetPoses(self.body_pos_w[env_ids, 0], self.body_quat_w[env_ids, 0],
                          self.motion.joint_pos[self.time_steps[env_ids]])

    def _sample_reset_velocities(self, env_ids):
        """Reference root linear and angular velocities plus uniform noise from velocity_range."""
        ranges = torch.tensor([self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in POSE_KEYS], device=self.device)
        reference_velocities = torch.cat([self.body_lin_vel_w[env_ids, 0], self.body_ang_vel_w[env_ids, 0]], dim=-1)
        return reference_velocities + sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)

    def _select_spawn_poses(self, env_ids, reference_poses):
        """First accepted candidate per environment; each round retries unresolved environments with more candidates."""
        checker = self._reset_collision_checker()
        reference_overlap = checker.overlap_depths(*checker.body_poses(*reference_poses))
        allowed_overlap = reference_overlap + self.cfg.reset_overlap_tolerance
        joint_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        spawn_poses = ResetPoses(*(values.clone() for values in reference_poses))
        unresolved = torch.arange(len(env_ids), device=self.device)
        for round_index in range(self.cfg.reset_rounds):
            round_growth = self.cfg.reset_candidate_growth**round_index
            candidates_per_env = self.cfg.reset_candidates * round_growth
            candidate_batch_index = unresolved.repeat_interleave(candidates_per_env)
            candidates = self._sample_reset_candidates(reference_poses, joint_limits, candidate_batch_index)
            accepted = self._accepted_candidates(
                candidates, env_ids[candidate_batch_index], allowed_overlap[candidate_batch_index],
                candidates_per_env, self.cfg.reset_overlap_checks * round_growth,
            )
            resolved = accepted.any(1)
            first_accepted = torch.nonzero(resolved)[:, 0] * candidates_per_env + accepted[resolved].int().argmax(1)
            for spawn_values, candidate_values in zip(spawn_poses, candidates):
                spawn_values[unresolved[resolved]] = candidate_values[first_accepted]
            unresolved = unresolved[~resolved]
            if not len(unresolved):
                break
        return spawn_poses

    def _sample_reset_candidates(self, reference_poses, joint_limits, candidate_batch_index):
        """One noisy pose per entry of candidate_batch_index around its reference pose, within joint limits.

        Joints in full_range_joint_names ignore the reference and are drawn uniformly between their joint limits.
        """
        root_pos, root_quat = self._sample_reset_root_pose(
            candidate_batch_index, reference_poses.root_pos, reference_poses.root_quat
        )
        joint_pos = reference_poses.joint_pos[candidate_batch_index].clone()
        joint_pos[:, self.joint_indexes] += sample_uniform(
            *self.cfg.joint_position_range, (len(candidate_batch_index), len(self.joint_indexes)), self.device
        )
        limits = joint_limits[candidate_batch_index]
        joint_pos = torch.clip(joint_pos, limits[:, :, 0], limits[:, :, 1])
        full_range_limits = limits[:, self.full_range_joint_indexes]
        joint_pos[:, self.full_range_joint_indexes] = sample_uniform(
            full_range_limits[:, :, 0], full_range_limits[:, :, 1], full_range_limits.shape[:2], self.device
        )
        return ResetPoses(root_pos, root_quat, joint_pos)

    def _accepted_candidates(
        self, candidates, candidate_env_ids, allowed_overlap, candidates_per_env, overlap_checks_per_env
    ):
        """Mask (environments, candidates_per_env) of candidates passing the floor checks within the allowed overlap.

        Consecutive candidates belong to the same environment; only the first overlap_checks_per_env candidates of an
        environment that pass the floor checks get the more expensive overlap check.
        """
        checker = self._reset_collision_checker()
        body_positions, body_rotations = checker.body_poses(*candidates)
        above_floor = checker.passes_floor_checks(body_positions, candidate_env_ids).view(-1, candidates_per_env)
        overlap_checked = torch.nonzero(first_true_per_row(above_floor, overlap_checks_per_env).flatten())[:, 0]
        overlap = checker.overlap_depths(body_positions[overlap_checked], body_rotations[overlap_checked])
        accepted = torch.zeros(len(candidate_env_ids), dtype=torch.bool, device=self.device)
        accepted[overlap_checked] = (overlap <= allowed_overlap[overlap_checked]).all(1)
        return accepted.view(-1, candidates_per_env)

    def _write_reset_states(self, env_ids, spawn_poses, reset_velocities):
        """Write spawn poses with reference joint velocities; refresh body transforms without stepping physics."""
        reference_joint_vel = self.motion.joint_vel[self.time_steps[env_ids]]
        self.robot.write_joint_state_to_sim(spawn_poses.joint_pos, reference_joint_vel, env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([spawn_poses.root_pos, spawn_poses.root_quat, reset_velocities], dim=-1), env_ids=env_ids)
        self.robot.reset(env_ids)
        self._env.sim.physics_sim_view.update_articulations_kinematic()
        self.robot.update(self._env.physics_dt)

    def _sample_reset_root_pose(self, env_ids, reference_pos, reference_ori):
        """Reference root pose with independent uniform position and orientation offsets from pose_range."""
        ranges = torch.tensor([self.cfg.pose_range.get(key, (0.0, 0.0)) for key in POSE_KEYS], device=self.device)
        noise = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        delta = quat_from_euler_xyz(noise[:, 3], noise[:, 4], noise[:, 5])
        return reference_pos[env_ids] + noise[:, :3], quat_mul(delta, reference_ori[env_ids])

    def update_relative_body_poses(self):
        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)


    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.time_steps][:, self.joint_indexes]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.time_steps][:, self.joint_indexes]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos[:, self.joint_indexes]

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel[:, self.joint_indexes]

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w[:, self.robot_anchor_body_index]

    def _update_metrics(self):
        errors = {
            "error_anchor_pos": torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1),
            "error_anchor_rot": quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w),
            "error_anchor_lin_vel": torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1),
            "error_anchor_ang_vel": torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1),
            "error_body_pos": torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(dim=-1),
            "error_body_rot": quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(dim=-1),
            "error_body_lin_vel": torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(dim=-1),
            "error_body_ang_vel": torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(dim=-1),
            "error_joint_pos": torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1),
            "error_joint_vel": torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1),
        }
        # Running mean over the episode
        steps = self._env.episode_length_buf + 1
        for name, error in errors.items():
            self.metrics[name] += (error - self.metrics[name]) / steps


@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration for the motion command."""

    class_type: type = MotionCommand

    asset_name: str = MISSING

    motion_file: str = MISSING
    anchor_body_name: str = MISSING
    body_names: list[str] = MISSING

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}

    joint_position_range: tuple[float, float] = (-0.52, 0.52)
    full_range_joint_names: list[str] = []
    """Joint expressions spawned uniformly within their joint limits instead of around the reference."""

    # Accept contact, but reject penetration deeper than numerical tolerance.
    reset_penetration_tolerance: float = 1e-4
    # Minimum 3D distance between ankle-roll links during reset (meters).
    reset_min_foot_distance: float = 0.1
    reset_overlap_tolerance: float = 0.005
    """Reject reset candidates whose collider hulls penetrate each other this much deeper than the reference (m)."""
    reset_candidates: int = 16
    """Noisy candidates per resetting environment in the first round."""
    reset_overlap_checks: int = 4
    """Floor-valid candidates per environment whose hull overlap is checked in the first round."""
    reset_candidate_growth: int = 4
    """Each further round retries the remaining environments with this many times more candidates and checks."""
    reset_rounds: int = 4

    sampling_mode: str = "adaptive"

    adaptive_kernel_size: int = 1
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
