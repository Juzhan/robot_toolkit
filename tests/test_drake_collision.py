import json
from pathlib import Path

import numpy as np
import pytest

from robot_toolkit.core.collision import UrdfChain, build_collision_guard
from robot_toolkit.errors import ConfigurationError, SafetyViolation

pytest.importorskip('pydrake')

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / 'assets' / 'piperx_assets' / 'assets' / 'piper_x.urdf'
LIMITS = ([-2.618, 0., -2.967, -1.553, -1.553, -2.967], [2.618, 3.142, 0., 1.553, 1.553, 2.967])
HOME = [-0.0586, 0.5261, -1.0381, 1.2926, -0.0363, -0.2477]
# Measured on the real arm: an open finger pressed into link2 next to the base.
PRESSED = [-1.058, 0.41, -0.457, 1.437, -0.408, -1.205]
GRASP = [-1.192, 0.919, -0.109, 0.409, -0.791, -1.216]
OPEN = {'gripper_joint1': 0.038, 'gripper_joint2': -0.038}


def guard(**config):
    return build_collision_guard({'backend': 'drake', 'fixed_joints': OPEN, **config},
                                 joint_limits=LIMITS)


def test_self_collision_on_the_link_meshes():
    checked = guard(self_collision={'margin_m': 0.003})
    with pytest.raises(SafetyViolation, match='same arm'):
        checked.check_position(PRESSED)
    checked.check_position(HOME)
    checked.check_position(GRASP)
    with pytest.raises(SafetyViolation):
        checked.check_path(HOME, PRESSED)
    assert checked.checks_self_collision
    # Links joined directly or through a weld (link5 / gripper_base on link6) are skipped.
    assert ('gripper_base', 'link5') in checked.ignored_pairs
    guard().check_position(PRESSED)        # without self_collision only obstacles count


def test_obstacles_respect_margin_and_ignored_links():
    link4 = UrdfChain(URDF).link_poses(HOME)['link4'][:3, 3]
    sphere = {'type': 'sphere', 'name': 'ball', 'center': link4.tolist(), 'radius': 0.01}
    with pytest.raises(SafetyViolation, match='ball'):
        guard(obstacles=[sphere]).check_position(HOME)
    guard(obstacles=[{**sphere, 'ignore_links': ['link3', 'link4', 'link5']}]).check_position(HOME)
    table = {'type': 'plane', 'name': 'table', 'point': [0, 0, -0.0065], 'normal': [0, 0, 1],
             'ignore_links': ['link1', 'gripper_base', 'gripper_link1', 'gripper_link2']}
    on_table = guard(obstacles=[table])
    on_table.check_position(HOME)
    # Folding the shoulder forward drives the forearm through the table.
    with pytest.raises(SafetyViolation, match='table'):
        on_table.check_position([0., 2.6, -0.3, 0., 0., 0.])


def test_unsupported_settings_fail_loudly(tmp_path):
    with pytest.raises(ConfigurationError):
        build_collision_guard({'backend': 'drake', 'padding_m': 0.01})
    with pytest.raises(ConfigurationError):
        build_collision_guard({'backend': 'octree'})
    with pytest.raises(SafetyViolation):
        guard().set_dynamic([object()])


def test_ascii_stl_meshes_are_converted(tmp_path):
    from robot_toolkit.core.drake_collision import _read_stl
    path = tmp_path / 'tri.stl'
    path.write_text('solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n'
                    'vertex 0 1 0\nendloop\nendfacet\nendsolid t\n')
    assert np.allclose(_read_stl(path), [[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])


def test_the_piper_agent_profile_uses_the_drake_backend():
    from robot_toolkit.core.drake_collision import DrakeCollisionGuard
    from robot_toolkit.runtime.profiles import build_robot
    config = json.loads((ROOT / 'configs' / 'tasks' / 'piper_agent.json').read_text())
    robot = build_robot(config['robot'], mock=True)
    assert isinstance(robot.collision, DrakeCollisionGuard)
    with pytest.raises(SafetyViolation, match='same arm'):
        robot.collision.check_position(PRESSED)
    robot.collision.check_position(HOME)
    assert robot.describe()['safety']['self_collision_check'] is True


def test_the_planner_band_keeps_obstacles_away_but_not_close_running_links():
    from robot_toolkit.control.joint_planner import PlanningFailed, RRTConnectPlanner
    checked = guard(self_collision={'margin_m': 0.003})
    planner = RRTConnectPlanner(checked, *LIMITS, clearance_m=0.01, seed=0)
    # The shoulder always runs a few mm over the base; a 1 cm band must not forbid it.
    assert len(planner.plan(HOME, GRASP)) > 1
    with pytest.raises(PlanningFailed, match='same arm'):
        planner.plan(HOME, PRESSED)


def test_a_wrist_camera_rides_on_its_link_without_hiding_the_link_pairs():
    camera = {'link': 'link6', 'camera': 'wrist_camera',
              'camera_calibration': str(ROOT / 'configs' / 'calibration' / 'piper_x_wrist_d435.json')}
    from robot_toolkit.core.drake_collision import attached_box
    _, mount, _ = attached_box(camera)
    centre = (UrdfChain(URDF).link_poses(HOME)['link6'] @ mount)[:3, 3]
    ball = {'type': 'sphere', 'name': 'ball', 'center': centre.tolist(), 'radius': 0.005}
    with pytest.raises(SafetyViolation, match='link6 attachment is .* from ball'):
        guard(attached=[camera], obstacles=[ball]).check_position(HOME)
    checked = guard(attached=[camera], self_collision={'margin_m': 0.003})
    assert ('link4', 'link6') not in checked.ignored_pairs
    checked.check_position(HOME)
    with pytest.raises(ConfigurationError):
        guard(attached=[{'link': 'link6', 'camera': 'none', 'camera_calibration': camera['camera_calibration']}])


def test_threshold_query_matches_full_distances_on_all_path_samples():
    table = {'type': 'plane', 'name': 'table', 'point': [0, 0, -.0065], 'normal': [0, 0, 1],
             'ignore_links': ['link1', 'gripper_base', 'gripper_link1', 'gripper_link2']}
    checked = guard(self_collision={'margin_m': .003}, obstacles=[table])
    rng = np.random.default_rng(12)
    for reserve in (0., .01, .04):
        for q in [HOME, GRASP, PRESSED, *rng.uniform(*LIMITS, size=(32, 6))]:
            end = np.array(q) + rng.uniform(-.04, .04, 6)
            samples, _ = checked._path(q, end)
            unsafe = np.any(checked.clearances(samples, reserve) < checked.margin_m + reserve)
            if unsafe:
                with pytest.raises(SafetyViolation):
                    checked.check_path(q, end, reserve)
            else:
                checked.check_path(q, end, reserve)
