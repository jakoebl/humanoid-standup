"""Independent per-environment clip selection with per-clip adaptive sampling."""

import math
from pathlib import Path

import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_inv, quat_mul, yaw_quat

from .commands import MotionCommand, MotionCommandCfg, MotionLoader
from ..motion_data import resolve_motion_files


class MotionLibrary(MotionLoader):
    """Pack validated clips into contiguous storage without joining their timelines."""

    def __init__(self, paths, body_indexes, joint_names, body_names, fps, device):
        clips = [MotionLoader(path, body_indexes, joint_names, body_names, fps, device) for path in paths]
        self.paths = tuple(str(path) for path in paths)
        self.fps = fps
        self._body_indexes = body_indexes
        self.lengths = torch.tensor([clip.time_step_total for clip in clips], device=device)
        self.offsets = self.lengths.cumsum(0) - self.lengths
        self.time_step_total = int(self.lengths.sum())
        for field in ("joint_pos", "joint_vel", "_body_pos_w", "_body_quat_w", "_body_lin_vel_w", "_body_ang_vel_w"):
            setattr(self, field, torch.cat([getattr(clip, field) for clip in clips]))




class MulticlipMotionCommand(MotionCommand):
    """Reuse tracking/reset mechanics while selecting clips uniformly at each reset."""

    def _load_motion(self, env):
        return MotionLibrary(
            resolve_motion_files(self.cfg.motion_directory, self.cfg.motion_files, self.cfg.motion_file),
            self.body_indexes, self.robot.joint_names, self.robot.body_names, 1 / env.step_dt, self.device,
        )

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        if cfg.play_clip_index is not None and not 0 <= cfg.play_clip_index < len(self.motion.paths):
            raise ValueError("play_clip_index is outside the motion library.")
        # Histograms remain independent: difficult frames never change clip selection odds.
        self.clip_bin_counts = [int(length // self.motion.fps) + 1 for length in self.motion.lengths.tolist()]
        self.failed_bins = [torch.zeros(count, device=self.device) for count in self.clip_bin_counts]
        self.pending_failures = [torch.zeros_like(counts) for counts in self.failed_bins]
        self.metrics["clip_id"] = torch.zeros(self.num_envs, device=self.device)
        self.clip_names = [Path(path).stem for path in self.motion.paths]
        self.clip_lie_down = torch.tensor([name.startswith("lie_down") for name in self.clip_names], device=self.device)
        clip_indexes = {name: index for index, name in enumerate(self.clip_names)}
        self.lie_down_end_steps = torch.full((len(self.clip_names),), -1, dtype=torch.long, device=self.device)
        for stand_up, lie_down in cfg.lie_down_end_spawns.items():
            if stand_up in clip_indexes and lie_down in clip_indexes:
                lie_down_index = clip_indexes[lie_down]
                self.lie_down_end_steps[clip_indexes[stand_up]] = (
                    self.motion.offsets[lie_down_index] + self.motion.lengths[lie_down_index] - 1)
        self.reference_steps_after_spawn = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)

    def reset(self, env_ids=None):
        clip_ids = self.clip_ids[env_ids]

        manager = self._env.termination_manager
        terminations = {f"termination_{name}": manager.get_term(name)[env_ids].float() for name in manager.active_terms}
        errors = {name: metric[env_ids] for name, metric in self.metrics.items() if name.startswith("error_")}
        # Written to the log directly (returned metrics get a Metrics/motion/ prefix) so each clip gets its own
        # TensorBoard section. Per-episode values, not means: the logger averages over episodes, empty clips add nothing.
        for clip_id, clip in enumerate(self.clip_names):
            for name, value in (terminations | errors).items():
                self._env.extras["log"][f"Metrics_{clip}/{name}"] = value[clip_ids == clip_id]
        return super().reset(env_ids) | errors

    @property
    def local_frames(self):
        return self.time_steps - self.motion.offsets[self.clip_ids]

    def _sample_frames(self, env_ids):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if self.cfg.sampling_mode == "adaptive":
            self._record_failures(env_ids)
        if self.cfg.play_clip_index is None:
            self.clip_ids[env_ids] = torch.randint(len(self.motion.paths), (len(env_ids),), device=self.device)
        else:
            self.clip_ids[env_ids] = self.cfg.play_clip_index
        for clip_id, count in enumerate(self.clip_bin_counts):
            selected = env_ids[self.clip_ids[env_ids] == clip_id]
            if not len(selected):
                continue
            length = int(self.motion.lengths[clip_id])
            if self.cfg.sampling_mode == "start":
                frames = torch.zeros(len(selected), dtype=torch.long, device=self.device)
            elif self.cfg.sampling_mode == "uniform":
                frames = torch.randint(length, (len(selected),), device=self.device)
            elif self.cfg.sampling_mode == "adaptive":
                probabilities = self.failed_bins[clip_id] + self.cfg.adaptive_uniform_ratio / count
                padded = torch.nn.functional.pad(probabilities[None, None], (0, len(self.kernel) - 1), mode="replicate")
                probabilities = torch.nn.functional.conv1d(padded, self.kernel[None, None]).flatten()
                probabilities /= probabilities.sum()
                bins = torch.multinomial(probabilities, len(selected), replacement=True)
                frames = ((bins + torch.rand(len(selected), device=self.device)) / count * (length - 1)).long()
                entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
                normalized_entropy = entropy / math.log(count) if count > 1 else 0
                self.metrics["sampling_entropy"][selected] = normalized_entropy
                maximum, index = probabilities.max(0)
                self.metrics["sampling_top1_prob"][selected] = maximum
                self.metrics["sampling_top1_bin"][selected] = index.float() / count
            else:
                raise ValueError(f"Unknown sampling mode: {self.cfg.sampling_mode}")
            self.time_steps[selected] = self.motion.offsets[clip_id] + frames
        self._sample_lie_down_end_spawns(env_ids)
        self.metrics["clip_id"][env_ids] = self.clip_ids[env_ids].float()

    def _sample_lie_down_end_spawns(self, env_ids):
        """Spawn some stand-up episodes in the final pose of a lie-down clip, tracking the stand-up clip from its start."""
        spawn_steps = self.lie_down_end_steps[self.clip_ids[env_ids]]
        chosen = (spawn_steps >= 0) & (torch.rand(len(env_ids), device=self.device)
                                       < self.cfg.lie_down_end_spawn_probability)
        spawned = env_ids[chosen]
        self.reference_steps_after_spawn[spawned] = self.motion.offsets[self.clip_ids[spawned]]
        self.time_steps[spawned] = spawn_steps[chosen]

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        spawned = torch.where(self.reference_steps_after_spawn >= 0)[0]
        self._align_spawns_with_reference_start(spawned)
        self.time_steps[spawned] = self.reference_steps_after_spawn[spawned]
        self.reference_steps_after_spawn[spawned] = -1
        self.update_relative_body_poses()

    def _align_spawns_with_reference_start(self, spawned):
        """Move and yaw the spawned robots so their anchor starts where the stand-up reference anchor starts."""
        anchor = self.motion_anchor_body_index
        spawn_steps = self.time_steps[spawned]
        reference_steps = self.reference_steps_after_spawn[spawned]
        spawn_anchor_pos = self.motion.body_pos_w[spawn_steps, anchor]
        reference_anchor_pos = self.motion.body_pos_w[reference_steps, anchor]
        yaw = yaw_quat(quat_mul(self.motion.body_quat_w[reference_steps, anchor],
                                quat_inv(self.motion.body_quat_w[spawn_steps, anchor])))
        origins = self._env.scene.env_origins[spawned]
        root_state = self.robot.data.root_state_w[spawned].clone()
        pivot = origins + spawn_anchor_pos
        target = pivot.clone()
        target[:, :2] = origins[:, :2] + reference_anchor_pos[:, :2]
        root_state[:, :3] = target + quat_apply(yaw, root_state[:, :3] - pivot)
        root_state[:, 3:7] = quat_mul(yaw, root_state[:, 3:7])
        root_state[:, 7:10] = quat_apply(yaw, root_state[:, 7:10])
        root_state[:, 10:13] = quat_apply(yaw, root_state[:, 10:13])
        self.robot.write_root_state_to_sim(root_state, env_ids=spawned)
        self.robot.reset(spawned)
        self._env.sim.physics_sim_view.update_articulations_kinematic()
        self.robot.update(self._env.physics_dt)

    def _record_failures(self, env_ids):
        failed = env_ids[self._env.termination_manager.terminated[env_ids]]
        for clip_id, count in enumerate(self.clip_bin_counts):
            selected = failed[self.clip_ids[failed] == clip_id]
            bins = (self.local_frames[selected] * count // self.motion.lengths[clip_id]).clamp(0, count - 1)
            self.pending_failures[clip_id] += torch.bincount(bins, minlength=count)

    def _update_command(self):
        self.time_steps += 1
        ends = self.motion.offsets[self.clip_ids] + self.motion.lengths[self.clip_ids]
        if self.cfg.hold_final_frame:
            # Evaluation can keep simulating after the reference ends without resetting the robot.
            self.time_steps = torch.minimum(self.time_steps, ends - 1)
        else:
            self._resample_command(torch.where(self.time_steps >= ends)[0])
        self.update_relative_body_poses()
        for counts, pending in zip(self.failed_bins, self.pending_failures):
            counts.lerp_(pending, self.cfg.adaptive_alpha)
            pending.zero_()


@configclass
class MulticlipMotionCommandCfg(MotionCommandCfg):
    class_type: type = MulticlipMotionCommand
    motion_directory: str = ""
    motion_files: list[str] = []
    play_clip_index: int | None = None
    hold_final_frame: bool = False
    lie_down_end_spawns: dict[str, str] = {}
    """Stand-up clip name -> lie-down clip name whose final frame can replace the stand-up start pose."""
    lie_down_end_spawn_probability: float = 0.0
    """Fraction of resets of a mapped stand-up clip that spawn in the lie-down end pose."""
