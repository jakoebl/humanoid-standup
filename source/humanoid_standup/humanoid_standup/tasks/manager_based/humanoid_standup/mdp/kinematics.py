"""Batched forward kinematics of the robot, built from the revolute joints of its USD prim."""

from typing import NamedTuple

import torch
from isaaclab.utils.math import matrix_from_quat
from pxr import Usd, UsdPhysics

AXIS_INDEXES = {"X": 0, "Y": 1, "Z": 2}


class RevoluteJoint(NamedTuple):
    """A revolute joint with its frame on the parent body and on the child body (homogeneous, float64)."""

    parent_body: str
    name: str
    axis_index: int
    frame_on_parent: torch.Tensor
    frame_on_child: torch.Tensor


def homogeneous_transform(position, rotation):
    matrix = torch.eye(4, dtype=torch.float64)
    quaternion = (rotation.GetReal(), *rotation.GetImaginary())
    matrix[:3, :3] = matrix_from_quat(torch.tensor(quaternion, dtype=torch.float64))
    matrix[:3, 3] = torch.tensor(tuple(position), dtype=torch.float64)
    return matrix


def revolute_joints_by_child(robot_prim):
    joints = {}
    for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(prim)
            joints[joint.GetBody1Rel().GetTargets()[0].name] = RevoluteJoint(
                joint.GetBody0Rel().GetTargets()[0].name, prim.GetName(), AXIS_INDEXES[joint.GetAxisAttr().Get()],
                homogeneous_transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                homogeneous_transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()))
    return joints


def axis_rotation_terms(axis_index):
    """Homogeneous matrices (cosine, sine, constant) with rotation(q) = cos(q) cosine + sin(q) sine + constant."""
    axis = torch.zeros(3, dtype=torch.float64)
    axis[axis_index] = 1.0
    cosine, sine, constant = (torch.zeros(4, 4, dtype=torch.float64) for _ in range(3))
    axis_outer_product = torch.outer(axis, axis)
    cosine[:3, :3] = torch.eye(3, dtype=torch.float64) - axis_outer_product
    sine[:3, :3] = torch.linalg.cross(axis.expand(3, 3), torch.eye(3, dtype=torch.float64)).T
    constant[:3, :3] = axis_outer_product
    constant[3, 3] = 1.0
    return cosine, sine, constant


def child_from_parent_terms(joint):
    """Terms of the child body's transform in the parent body's frame, as a function of the joint angle."""
    child_frame_inverse = torch.linalg.inv(joint.frame_on_child)
    return [joint.frame_on_parent @ term @ child_frame_inverse for term in axis_rotation_terms(joint.axis_index)]


def tree_depths(body_names, joints):
    depths = {body_names[0]: 0}
    for child in body_names[1:]:
        depths[child] = depths[joints[child].parent_body] + 1
    return depths


class ForwardKinematics:
    """Body poses from root pose and joint positions, for bodies ordered breadth-first as PhysX orders them.

    A joint's transform is cos(q) * cosine + sin(q) * sine + constant, with the joint frames folded into the three
    matrices, so each tree level costs one gather and one matrix product.
    """

    def __init__(self, robot, robot_prim):
        joints = revolute_joints_by_child(robot_prim)
        children = robot.body_names[1:]
        terms = [child_from_parent_terms(joints[child]) for child in children]
        self.cosine, self.sine, self.constant = (torch.stack(term).float().to(robot.device) for term in zip(*terms))
        self.joint_of_child = torch.tensor([robot.joint_names.index(joints[child].name) for child in children],
                                           device=robot.device)
        self.levels = self._tree_levels(robot, joints)
        self.body_count = len(robot.body_names)

    @staticmethod
    def _tree_levels(robot, joints):
        """(first body, end body, parent body indexes) per tree level below the root.

        Each level must be a contiguous range of body indexes.
        """
        depths = tree_depths(robot.body_names, joints)
        levels = []
        for depth in range(1, max(depths.values()) + 1):
            members = [index for index, name in enumerate(robot.body_names) if depths[name] == depth]
            if members != list(range(members[0], members[-1] + 1)):
                raise ValueError("Bodies are not ordered breadth-first.")
            parents = [robot.body_names.index(joints[robot.body_names[index]].parent_body) for index in members]
            levels.append((members[0], members[-1] + 1, torch.tensor(parents, device=robot.device)))
        return levels

    def __call__(self, root_pos, root_quat, joint_pos):
        """Body positions (N, bodies, 3) and rotation matrices (N, bodies, 3, 3) for N root poses and joint vectors."""
        angles = joint_pos[:, self.joint_of_child, None, None]
        child_from_parent = torch.cos(angles) * self.cosine + torch.sin(angles) * self.sine + self.constant
        transforms = torch.zeros(len(root_pos), self.body_count, 4, 4, device=root_pos.device)
        transforms[:, 0, :3, :3] = matrix_from_quat(root_quat)
        transforms[:, 0, :3, 3] = root_pos
        transforms[:, 0, 3, 3] = 1.0
        for first_body, end_body, parents in self.levels:
            level_from_parent = child_from_parent[:, first_body - 1:end_body - 1]
            transforms[:, first_body:end_body] = transforms[:, parents] @ level_from_parent
        return transforms[..., :3, 3], transforms[..., :3, :3]
