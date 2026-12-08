from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase


class AssistForceCurriculum(ManagerTermBase):
    """Lower the helper-force scale by ``step`` every ``update_interval`` env steps
    (1200 = 50 iterations of 24 steps) if, for every motion clip, at least ``timeout_threshold``
    of that clip's episodes that ended in the window ended by time-out."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._command = env.command_manager.get_term("motion")
        clip_count = len(self._command.motion.paths)
        self._timeouts_per_clip = torch.zeros(clip_count, device=env.device)
        self._resets_per_clip = torch.zeros(clip_count, device=env.device)
        self._last_update = 0

    def __call__(self, env, env_ids, step, timeout_threshold, term_name="assist_force", min_scale=0.0,
                 update_interval=240):
        term_cfg = env.event_manager.get_term_cfg(term_name)

        if env.common_step_counter > 0:
            self._count_episode_ends(env, env_ids)

        time_for_update: bool = env.common_step_counter - self._last_update >= update_interval

        if time_for_update:
            if self._all_clips_above_threshold(timeout_threshold):
                term_cfg.params["scale"] = max(term_cfg.params["scale"] - step, min_scale)
                env.event_manager.set_term_cfg(term_name, term_cfg)
            self._timeouts_per_clip.zero_()
            self._resets_per_clip.zero_()
            self._last_update = env.common_step_counter
        return term_cfg.params["scale"]

    def _count_episode_ends(self, env, env_ids):
        """Accumulate per-clip counts of ended episodes and of those that ended by time-out."""
        clip_count = len(self._resets_per_clip)
        clip_ids = self._command.clip_ids[env_ids]
        timed_out = env.termination_manager.time_outs[env_ids]
        self._resets_per_clip += torch.bincount(clip_ids, minlength=clip_count)
        self._timeouts_per_clip += torch.bincount(clip_ids[timed_out], minlength=clip_count)

    def _all_clips_above_threshold(self, timeout_threshold) -> bool:
        """Whether every clip's time-out fraction in the current window reaches ``timeout_threshold``."""
        return bool((self._timeouts_per_clip >= timeout_threshold * self._resets_per_clip).all())
