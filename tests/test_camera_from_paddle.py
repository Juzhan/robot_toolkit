"""Joint camera and paddle calibration recovers both from rendered views of the paddle."""

import json
from pathlib import Path

import numpy as np

from robot_toolkit.core.mathutils import pose_to_matrix, rotvec_to_matrix
from robot_toolkit.examples.ur5_camera_from_paddle import OFFSETS, blade_frame, measure_face, solve
from robot_toolkit.robot.ur_rtde import UrRtdeConfig, UrRtdeRobot

ROOT = Path(__file__).resolve().parents[1]
HOME = np.array([0.415212, -1.851929, 2.159545, -3.603379, -1.540765, -0.055202])


def _json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def _render(K, T_camera_blade, radius=0.0785, thickness=0.006):
    """Red disc with a red side edge above a brown background: RGB and depth (m, 1 mm noise)."""
    v, u = np.mgrid[0:480, 0:640]
    rays = np.dstack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((480, 640))])
    rgb, depth = np.full((480, 640, 3), (120, 90, 50), np.uint8), np.full((480, 640), 1.2)
    for drop in np.linspace(thickness, 0, 13):                      # the top layer is drawn last
        origin = T_camera_blade[:3, 3] - drop * T_camera_blade[:3, 2]
        t = (origin @ T_camera_blade[:3, 2]) / (rays @ T_camera_blade[:3, 2])
        hit = np.linalg.norm(rays * t[..., None] - origin, axis=-1) < radius
        rgb[hit], depth[hit] = (200, 40, 50), t[hit]
    return rgb, depth + np.random.default_rng(0).normal(0, 0.001, depth.shape)


def test_a_moved_and_rotated_camera_is_recovered():
    options = _json('configs/tasks/ur5e_agent.json')['robot']['options']
    robot = UrRtdeRobot(UrRtdeConfig(urdf_path=options['urdf_path'], tcp_offset=options['tcp_offset']), mock=False)
    deploy = _json('configs/policy/ur5e_pingpong_ext_low.json')
    camera = _json('configs/calibration/ur5e_collect_cameras.json')['cameras']['external_camera']
    K, stored = np.array(camera['intrinsics']), np.array(camera['base_camera'])
    mount = np.array(deploy['T_tcp_blade'])
    true_mount = mount.copy()
    true_mount[:3, :3] = mount[:3, :3] @ rotvec_to_matrix([0.05, -0.03, 0.0])
    true_mount[:3, 3] += [0.006, -0.004, 0.005]
    true_camera = stored.copy()
    true_camera[:3, :3] = stored[:3, :3] @ rotvec_to_matrix([-0.12, 0.06, 0.05])
    true_camera[:3, 3] += [0.05, -0.03, 0.04]
    poses = [pose_to_matrix(robot.forward_kinematics(HOME + offset)) for offset in OFFSETS]
    faces = [measure_face(*_render(K, np.linalg.inv(true_camera) @ pose @ true_mount), K) for pose in poses]
    T, centre, normal, position, angle = solve([f[0] for f in faces], [f[1] for f in faces], poses, stored, mount)
    assert position.max() < 0.003 and np.degrees(angle.max()) < 0.5
    blade = blade_frame(centre, normal)
    for pose in poses:                              # what the runner uses: the blade as the camera sees it
        seen = np.linalg.inv(T) @ pose @ blade
        real = np.linalg.inv(true_camera) @ pose @ true_mount
        assert np.linalg.norm(seen[:3, 3] - real[:3, 3]) < 0.003
        assert seen[:3, 2] @ real[:3, 2] > np.cos(np.radians(0.5))
    assert blade[:3, 2] @ true_mount[:3, 2] > np.cos(np.radians(0.7))       # and level in the world
    assert np.linalg.norm(T[:3, 3] - true_camera[:3, 3]) < 0.01
