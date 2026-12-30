"""The estimator's contact plane on a UR must be the blade the station measures."""

import json
from pathlib import Path

import numpy as np
import pytest

from robot_toolkit.core.mathutils import pose_to_matrix
from robot_toolkit.policy.ball import view_angle_deg
from robot_toolkit.policy.kinematics import SerialChain
from robot_toolkit.policy.toolspace import ToolSpaceEkfController
from robot_toolkit.robot.ur_rtde import UrRtdeConfig, UrRtdeRobot

ROOT = Path(__file__).resolve().parents[1]
# HOME of the levelled UR5 bundles (paddle.py, 2026-12-29).
HOME = np.array([0.415212, -1.915129, 1.955545, -3.336179, -1.540765, -0.055202])


def _json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


@pytest.fixture
def blade():
    """``q -> T_world_blade`` from the station's kinematics and the deployed paddle mount."""
    options = _json('configs/tasks/ur5e_agent.json')['robot']['options']
    robot = UrRtdeRobot(UrRtdeConfig(urdf_path=options['urdf_path'], tcp_offset=options['tcp_offset']), mock=False)
    mount = np.array(_json('configs/policy/ur5e_pingpong_ext_low.json')['T_tcp_blade'])
    return lambda q: pose_to_matrix(robot.forward_kinematics(q)) @ mount


def test_a_ur_takes_the_blade_pose_from_the_station(blade):
    mount = np.array(_json('configs/policy/ur5e_pingpong_ext_low.json')['T_tcp_blade'])
    controller = ToolSpaceEkfController.__new__(ToolSpaceEkfController)
    controller.n, controller.T_control_blade = 6, mount
    controller.chain_link6 = SerialChain([([0, 0, 0.1], [1, 0, 0, 0], [0, 0, 1])] * 6, None, dtype=float)
    controller.station_blade_pose, controller.R_level = True, None
    state = {'q': HOME.tolist(), 'T_world_control': (blade(HOME) @ np.linalg.inv(mount)).tolist()}
    position, (w, x, y, z) = controller.blade_pose(state)
    np.testing.assert_allclose(position, blade(HOME)[:3, 3], atol=1e-9)
    normal_z = blade(HOME)[2, 2]
    assert normal_z > 0.99 and 1 - 2 * (x * x + y * y) == pytest.approx(normal_z, abs=1e-6)      # face up


def test_the_low_home_is_level_and_inside_the_external_image(blade):
    deploy = _json('configs/policy/ur5e_pingpong_ext_low.json')
    camera = _json('configs/calibration/ur5e_collect_cameras.json')['cameras']['external_camera']
    T_blade = blade(HOME + deploy['home_shift_rad'])
    up = np.array(deploy['up_world']) / np.linalg.norm(deploy['up_world'])   # gravity, not the base's z
    assert T_blade[:3, 2] @ up > np.cos(np.radians(0.5))
    T = np.linalg.inv(np.array(deploy['camera_extrinsics_adjust']) @ np.array(camera['base_camera'])) @ T_blade
    assert view_angle_deg(T) < deploy['max_view_angle_deg'] - 5
    for angle in np.linspace(0, 2 * np.pi, 12):                          # the ball anywhere on the face
        u, v, depth = np.array(camera['intrinsics']) @ (
            T @ [0.075 * np.cos(angle), 0.075 * np.sin(angle), 0.02, 1])[:3]
        assert 20 < u / depth < 620 and 20 < v / depth < 460


def test_a_tilted_base_is_levelled_for_the_estimator_and_home(blade):
    from robot_toolkit.examples.ur5_camera_from_paddle import level_shift
    from robot_toolkit.policy.runner import level_rotation

    deploy = _json('configs/policy/ur5e_pingpong_ext_low.json')
    up, mount = np.array(deploy['up_world']), np.array(deploy['T_tcp_blade'])
    up = up / np.linalg.norm(up)
    R = level_rotation(up)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-4)
    np.testing.assert_allclose(R @ up, [0, 0, 1], atol=1e-4)
    start = np.array([0, 0.0632, 0.204, -0.2672, 0, 0])
    home = HOME + level_shift(blade, HOME, start, up)
    assert blade(home)[2, 3] == pytest.approx(blade(HOME + start)[2, 3], abs=0.002)
    controller = ToolSpaceEkfController.__new__(ToolSpaceEkfController)
    controller.n, controller.T_control_blade = 6, mount
    controller.station_blade_pose, controller.R_level = True, R
    _, (w, x, y, z) = controller.blade_pose({'T_world_control': (blade(home) @ np.linalg.inv(mount)).tolist()})
    assert 1 - 2 * (x * x + y * y) == pytest.approx(1.0, abs=1e-5)       # gravity straight into the face


def test_levelling_by_hand_records_the_pose_and_finds_the_moved_paddle(blade):
    import time

    from robot_toolkit.examples.ur5_camera_from_paddle import level_here, mount_for_level
    from robot_toolkit.policy.runner import DeployConfig, load_geometry

    from .test_camera_from_paddle import _render

    deploy = DeployConfig.load(ROOT / 'configs/policy/ur5e_pingpong_ext_low.json')
    geometry = load_geometry(deploy, 6)
    q = HOME + deploy.home_shift_rad + [0, 0, 0, 0.02, 0, 0.03]
    pose = blade(q) @ np.linalg.inv(geometry.T_tcp_blade)
    # The hand that levelled the paddle also slid it 14 mm in the jaws.
    real = mount_for_level(pose, geometry.T_tcp_blade[:3, 3] + [0.004, 0.012, -0.006], deploy.up_world)
    camera = geometry.adjust @ geometry.T_camera_blade
    rgb, _ = _render(geometry.K, np.linalg.inv(camera) @ pose @ real, radius=0.077)

    class Station:
        def read(self):
            return {'q': q.tolist(), 'T_world_control': pose.tolist()}

        def call(self, method, *args, **kwargs):
            return {deploy.camera: {'rgb': rgb, 't': time.perf_counter(), 'T_world_optical': geometry.T_camera_blade}}

    data = level_here(Station(), deploy, geometry, HOME)
    np.testing.assert_allclose(HOME + data['home_shift_rad'], q, atol=1e-4)
    assert (pose @ np.array(data['T_tcp_blade']))[:3, 2] @ deploy.up_world == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(np.array(data['T_tcp_blade'])[:3, 3], real[:3, 3], atol=0.003)
