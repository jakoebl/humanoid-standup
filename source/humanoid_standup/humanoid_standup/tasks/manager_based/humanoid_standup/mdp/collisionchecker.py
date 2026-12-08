"""Reset pose checks on forward-kinematics body poses: floor, foot separation, and self-overlap of collider hulls."""

import isaaclab.sim as sim_utils
import numpy as np
import torch
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

from .kinematics import ForwardKinematics

FLOOR_CHECK_BODY_NAMES = [
    "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
    "left_knee_link", "right_knee_link", "left_elbow_link", "right_elbow_link",
]
HULL_VERTEX_LIMIT = 64
PAIRS_PER_CHUNK = 4096
UNUSED_PLANE = np.array([[0.0, 0.0, 0.0, -1e9]])


def farthest_point_subset(points, count):
    """count points, each chosen greedily as farthest from those already chosen, starting at the highest point."""
    chosen = [int(np.argmax(points[:, 2]))]
    distance_to_chosen = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < count:
        chosen.append(int(np.argmax(distance_to_chosen)))
        distance_to_chosen = np.minimum(distance_to_chosen, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return points[chosen]


def owning_body(prim):
    while not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        prim = prim.GetParent()
    return prim


def collider_points_in_body_frame(collider, body, transform_cache):
    collider_to_body = np.array(transform_cache.GetLocalToWorldTransform(collider)
                                * transform_cache.GetLocalToWorldTransform(body).GetInverse()).T
    points = np.array(UsdGeom.Mesh(collider).GetPointsAttr().Get(), dtype=np.float64)
    return points @ collider_to_body[:3, :3].T + collider_to_body[:3, 3]


def limited_convex_hull(points):
    """Convex hull of points reduced to at most HULL_VERTEX_LIMIT vertices, as PhysX cooks convex colliders."""
    vertices = points[ConvexHull(points).vertices]
    if len(vertices) > HULL_VERTEX_LIMIT:
        vertices = farthest_point_subset(vertices, HULL_VERTEX_LIMIT)
    return ConvexHull(vertices)


def collider_hulls(robot_prim):
    """Body name, hull vertices and hull planes (body frame) of every mesh collider of the robot."""
    transform_cache = UsdGeom.XformCache()
    hulls = []
    for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh):
            body = owning_body(prim)
            hull = limited_convex_hull(collider_points_in_body_frame(prim, body, transform_cache))
            hulls.append((body.GetName(), hull.points[hull.vertices], hull.equations))
    return hulls


def jointed_body_pairs(robot_prim):
    """Pairs of body names connected directly by a joint; PhysX does not collide these."""
    pairs = set()
    for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            targets = [joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()]
            if all(targets):
                pairs.add(frozenset(target[0].name for target in targets))
    return pairs


def padded_to_length(array, length, padding_row):
    return np.concatenate([array, np.repeat(padding_row, length - len(array), 0)])


def points_in_frame(points, frame_position, frame_rotation):
    """World points (N, P, 3) expressed in frames with positions (N, 3) and rotations (N, 3, 3)."""
    return (points - frame_position[:, None]) @ frame_rotation


class CollisionChecker:
    """Checks candidate reset poses without the simulator.

    Floor: eight link origins (feet, wrists, knees, elbows) must not be below the environment floor, and the feet must
    stay apart. Self-overlap: for every pair of collider hulls on bodies that PhysX lets collide (different bodies not
    directly jointed), the depth of the deepest vertex of one hull inside the other.
    """

    def __init__(self, robot, env_origins, tolerance, min_foot_distance):
        robot_prim = sim_utils.find_first_matching_prim(robot.cfg.prim_path)
        self.kinematics = ForwardKinematics(robot, robot_prim)
        self.floor_heights = env_origins[:, 2]
        self.tolerance = tolerance
        self.min_foot_distance = min_foot_distance
        point_ids = robot.find_bodies(FLOOR_CHECK_BODY_NAMES, preserve_order=True)[0]
        self.point_ids = torch.tensor(point_ids, device=robot.device)
        self._load_hulls(robot, robot_prim)

    def _load_hulls(self, robot, robot_prim):
        hulls = collider_hulls(robot_prim)
        body_names = [body_name for body_name, _, _ in hulls]
        vertex_count = max(len(vertices) for _, vertices, _ in hulls)
        plane_count = max(len(planes) for _, _, planes in hulls)
        vertices = np.stack([padded_to_length(vertices, vertex_count, vertices[:1]) for _, vertices, _ in hulls])
        planes = np.stack([padded_to_length(planes, plane_count, UNUSED_PLANE) for _, _, planes in hulls])
        self.hull_bodies = torch.tensor([robot.body_names.index(name) for name in body_names], device=robot.device)
        self.vertices = torch.tensor(vertices, dtype=torch.float32, device=robot.device)
        self.planes = torch.tensor(planes, dtype=torch.float32, device=robot.device)
        self.centers = self.vertices.mean(1)
        self.radii = torch.linalg.vector_norm(self.vertices - self.centers[:, None], dim=-1).amax(1)
        jointed = jointed_body_pairs(robot_prim)
        collidable_pairs = [
            (first, second) for first in range(len(hulls)) for second in range(first + 1, len(hulls))
            if body_names[first] != body_names[second]
            and frozenset((body_names[first], body_names[second])) not in jointed
        ]
        self.pairs = torch.tensor(collidable_pairs, dtype=torch.long, device=robot.device)
        self.bounding_reach = self.radii[self.pairs[:, 0]] + self.radii[self.pairs[:, 1]]

    def body_poses(self, root_pos, root_quat, joint_pos):
        return self.kinematics(root_pos, root_quat, joint_pos)

    def passes_floor_checks(self, body_positions, env_ids):
        """Whether each pose (N, bodies, 3) of environments env_ids (N,) keeps its points above floor and feet apart."""
        points = body_positions[:, self.point_ids]
        above_floor = (points[:, :, 2] >= self.floor_heights[env_ids, None] - self.tolerance).all(1)
        foot_distance = torch.linalg.vector_norm(points[:, 0] - points[:, 1], dim=-1)
        return above_floor & (foot_distance >= self.min_foot_distance)

    def overlap_depths(self, body_positions, body_rotations):
        """Penetration depth (m) per pose and hull pair.

        Takes body positions (N, bodies, 3) and rotation matrices (N, bodies, 3, 3).
        """
        hull_positions = body_positions[:, self.hull_bodies]
        hull_rotations = body_rotations[:, self.hull_bodies]
        pose_indices, pair_indices = self._nearby_pairs(hull_positions, hull_rotations)
        depths = torch.zeros(len(body_positions), len(self.pairs), device=body_positions.device)
        for start in range(0, len(pose_indices), PAIRS_PER_CHUNK):
            chunk = slice(start, start + PAIRS_PER_CHUNK)
            depths[pose_indices[chunk], pair_indices[chunk]] = self._pair_depths(
                hull_positions, hull_rotations, pose_indices[chunk], pair_indices[chunk])
        return depths

    def _both_orders(self, pose_indices, pair_indices):
        """Pose, probing hull and probed hull indices of each pair in both orders: all first orders, then all second."""
        first, second = self.pairs[pair_indices, 0], self.pairs[pair_indices, 1]
        return pose_indices.repeat(2), torch.cat([first, second]), torch.cat([second, first])

    def _plane_distances(self, hulls, local_points):
        """Signed distances (N, P, planes) of points (N, P, 3), in each hull's frame, to that hull's face planes."""
        planes = self.planes[hulls]
        return local_points @ planes[..., :3].transpose(1, 2) + planes[:, None, :, 3]

    def _nearby_pairs(self, hull_positions, hull_rotations):
        """Pose and pair indices whose bounding spheres overlap and each reach into the other hull's planes."""
        centers = hull_positions + (hull_rotations @ self.centers[:, :, None])[..., 0]
        center_distance = torch.linalg.vector_norm(centers[:, self.pairs[:, 0]] - centers[:, self.pairs[:, 1]], dim=-1)
        pose_indices, pair_indices = torch.nonzero(center_distance < self.bounding_reach, as_tuple=True)
        poses, probing, probed = self._both_orders(pose_indices, pair_indices)
        probing_center = points_in_frame(centers[poses, probing][:, None], hull_positions[poses, probed],
                                         hull_rotations[poses, probed])
        sphere_reaches_hull = self._plane_distances(probed, probing_center).amax(-1)[:, 0] < self.radii[probing]
        reaching_both_ways = sphere_reaches_hull.view(2, -1).all(0)
        return pose_indices[reaching_both_ways], pair_indices[reaching_both_ways]

    def _pair_depths(self, hull_positions, hull_rotations, pose_indices, pair_indices):
        """Deepest vertex of either hull inside the other, per (pose, pair)."""
        poses, probing, probed = self._both_orders(pose_indices, pair_indices)
        probing_vertices = (hull_positions[poses, probing][:, None]
                            + self.vertices[probing] @ hull_rotations[poses, probing].transpose(1, 2))
        local_vertices = points_in_frame(probing_vertices, hull_positions[poses, probed], hull_rotations[poses, probed])
        vertex_depths = (-self._plane_distances(probed, local_vertices).amax(-1)).clamp_min(0.0)
        return vertex_depths.amax(-1).view(2, -1).amax(0)
