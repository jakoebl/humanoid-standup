"""Check reset floor checks and the batched reset candidate selection in Isaac Sim's Python environment."""

from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from humanoid_standup.tasks.manager_based.humanoid_standup.mdp.collisionchecker import CollisionChecker
from humanoid_standup.tasks.manager_based.humanoid_standup.mdp.commands import MotionCommand


RESET_METHODS = (
    "_reset_collision_checker", "_reference_reset_poses", "_sample_reset_velocities", "_select_spawn_poses",
    "_sample_reset_candidates", "_accepted_candidates", "_write_reset_states", "_sample_reset_root_pose",
)


class ResetCandidateTest(unittest.TestCase):
    def command(self, floor_results, overlap_results):
        """Three environments with distinct reference joints and a checker that returns the given results in order."""
        count = 3
        checker = SimpleNamespace(
            body_poses=Mock(side_effect=lambda pos, quat, joints: (torch.zeros(len(pos), 1, 3),
                                                                   torch.zeros(len(pos), 1, 3, 3))),
            passes_floor_checks=Mock(side_effect=floor_results),
            overlap_depths=Mock(side_effect=[torch.zeros(count, 1)] + overlap_results),
        )
        robot = SimpleNamespace(
            data=SimpleNamespace(soft_joint_pos_limits=torch.tensor([[[-10.0, 10.0]] * 2] * count)),
            write_joint_state_to_sim=Mock(), write_root_state_to_sim=Mock(), reset=Mock(), update=Mock())
        command = SimpleNamespace(
            device="cpu", num_envs=count, robot=robot, joint_indexes=[0, 1], full_range_joint_indexes=[],
            cfg=SimpleNamespace(pose_range={}, velocity_range={}, joint_position_range=(-0.3, 0.3),
                                reset_overlap_tolerance=0.5, reset_candidates=2, reset_overlap_checks=1,
                                reset_candidate_growth=2, reset_rounds=2),
            body_pos_w=torch.zeros(count, 1, 3), body_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]] * count),
            body_lin_vel_w=torch.zeros(count, 1, 3), body_ang_vel_w=torch.zeros(count, 1, 3),
            motion=SimpleNamespace(joint_pos=torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
                                   joint_vel=torch.zeros(count, 2)),
            time_steps=torch.arange(count),
            _env=SimpleNamespace(
                sim=SimpleNamespace(physics_sim_view=SimpleNamespace(update_articulations_kinematic=Mock())),
                physics_dt=0.005,
            ),
            _sample_frames=Mock(), update_relative_body_poses=Mock(), _collision_checker=checker,
        )
        for name in RESET_METHODS:
            setattr(command, name, MethodType(getattr(MotionCommand, name), command))
        return command

    def test_first_valid_candidate_is_spawned_and_exhausted_envs_keep_reference(self):
        """Round 1, two candidates each: env 0 passes both checks with candidate 1, env 1's only overlap-checked
        candidate overlaps, env 2 fails the floor. Round 2 retries envs 1 and 2 with four candidates; nothing passes."""
        floor = [torch.tensor([False, True, True, True, False, False]), torch.zeros(8, dtype=torch.bool)]
        overlap = [torch.tensor([[0.0], [1.0]]), torch.zeros(0, 1)]
        command = self.command(floor, overlap)
        MotionCommand._resample_command(command, torch.tensor([0, 1, 2]))
        checker = command._collision_checker
        self.assertEqual([len(call.args[0]) for call in checker.body_poses.call_args_list], [3, 6, 8])
        self.assertEqual(checker.passes_floor_checks.call_args_list[1].args[1].tolist(), [1, 1, 1, 1, 2, 2, 2, 2])
        self.assertEqual([len(call.args[0]) for call in checker.overlap_depths.call_args_list], [3, 2, 0])
        joints = command.robot.write_joint_state_to_sim.call_args.args[0]
        self.assertTrue(torch.all((joints[0] - 1.0).abs() <= 0.3) and not torch.equal(joints[0], torch.ones(2)))
        self.assertTrue(torch.equal(joints[1:], command.motion.joint_pos[1:]))
        command.robot.write_joint_state_to_sim.assert_called_once()
        command.update_relative_body_poses.assert_called_once()

    def test_empty_reset_is_noop(self):
        command = self.command([], [])
        MotionCommand._resample_command(command, torch.tensor([], dtype=torch.long))
        command._sample_frames.assert_not_called()
        command.robot.write_joint_state_to_sim.assert_not_called()


class FloorCheckTest(unittest.TestCase):
    def checker(self, floor, min_foot_distance, point_ids):
        checker = object.__new__(CollisionChecker)
        checker.floor_heights = floor
        checker.tolerance = 1e-4
        checker.min_foot_distance = min_foot_distance
        checker.point_ids = torch.tensor(point_ids)
        return checker

    def test_point_floor_checks_cover_all_eight_points_and_environment_heights(self):
        """Each environment has a different point below its floor; the last one is valid."""
        floor = torch.arange(9, dtype=torch.float32)
        positions = torch.zeros(9, 8, 3)
        positions[:, :, 2] = floor[:, None]
        positions[:, 1, 0] = 1.0
        for index in range(8):
            positions[index, index, 2] -= 0.01
        checker = self.checker(floor, 0.0, list(range(8)))
        self.assertEqual(checker.passes_floor_checks(positions, torch.arange(9)).tolist(), [False] * 8 + [True])
        self.assertEqual(checker.passes_floor_checks(positions[[8, 3]], torch.tensor([8, 3])).tolist(), [True, False])
        positions[0, 0, 2] = -0.00005
        self.assertTrue(checker.passes_floor_checks(positions[:1], torch.tensor([0])).item())

    def test_foot_distance_rejects_close_feet_and_allows_threshold_and_vertical_separation(self):
        """Horizontal and vertical foot separation, plus an independent floor failure."""
        positions = torch.tensor([[[0.0, 0.0, 1.0], [0.09, 0.0, 1.0]],
                                  [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]],
                                  [[0.0, 0.0, 1.0], [0.2, 0.0, 1.0]],
                                  [[0.0, 0.0, 1.0], [0.0, 0.0, 1.11]],
                                  [[0.0, 0.0, -0.1], [0.2, 0.0, -0.1]]])
        checker = self.checker(torch.zeros(5), 0.1, [0, 1])
        passes = checker.passes_floor_checks(positions, torch.arange(5)).tolist()
        self.assertEqual(passes, [False, True, True, True, False])
        checker.min_foot_distance = 0.0
        passes = checker.passes_floor_checks(positions, torch.arange(5)).tolist()
        self.assertEqual(passes, [True, True, True, True, False])


if __name__ == '__main__':
    unittest.main()
