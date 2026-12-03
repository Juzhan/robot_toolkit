import json
from pathlib import Path

import numpy as np
import pytest

from robot_toolkit.control.joint_planner import PlanningFailed, RRTConnectPlanner
from robot_toolkit.control.trajectory import TrajectoryLimits
from robot_toolkit.core.collision import UrdfChain, build_collision_guard

pytest.importorskip('pydrake')

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / 'assets' / 'piperx_assets' / 'assets' / 'piper_x.urdf'
LIMITS = (np.array([-2.618, 0., -2.967, -1.553, -1.553, -2.967]),
          np.array([2.618, 3.142, 0., 1.553, 1.553, 2.967]))
JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
START = np.array([-1.2, 1.2, -0.8, 0., 0.3, 0.])
GOAL = np.array([1.2, 1.2, -0.8, 0., 0.3, 0.])
SLOW = TrajectoryLimits(velocity=0.6, acceleration=2.0, jerk=20.0)


def piper_obstacles():
    config = json.loads((ROOT / 'configs' / 'tasks' / 'piper_agent.json').read_text())
    return config['robot']['limits']['obstacles']


def test_trajectory_optimization_goes_around_an_obstacle_and_is_guard_checked():
    from robot_toolkit.control.drake_planner import DrakeTrajectoryPlanner, make_joint_planner
    config = piper_obstacles()
    # A box where the straight sweep passes, clear of both ends.
    box = {'type': 'box', 'name': 'box', 'center': [0.2, 0., 0.337], 'size': [0.05, 0.05, 0.05]}
    guard = build_collision_guard({**config, 'obstacles': config['obstacles'] + [box]},
                                  joint_limits=LIMITS)
    planner = make_joint_planner(guard, *LIMITS, limits=SLOW, dt=0.01)
    assert isinstance(planner, DrakeTrajectoryPlanner)
    samples = planner.plan(START, GOAL)
    assert planner.last['planner'] == 'drake'
    assert np.allclose(samples[0], START) and np.allclose(samples[-1], GOAL, atol=1e-6)
    for a, b in zip(samples[:-1], samples[1:]):
        guard.check_path(a, b)
    detour = RRTConnectPlanner(guard, *LIMITS, limits=SLOW, dt=0.01, seed=0).plan(START, GOAL)
    assert len(samples) <= len(detour)        # never slower than the sampled detour
    with pytest.raises(PlanningFailed, match='same arm'):
        planner.plan(START, np.array([-1.058, 0.41, -0.457, 1.437, -0.408, -1.205]))


def test_sphere_guards_keep_the_rrt_planner():
    from robot_toolkit.control.drake_planner import make_joint_planner
    guard = build_collision_guard({'obstacles': []})
    assert isinstance(make_joint_planner(guard, *LIMITS), RRTConnectPlanner)


def test_drake_ik_follows_the_seed_and_refuses_unreachable_poses():
    from robot_toolkit.core.mathutils import matrix_to_rotvec
    from robot_toolkit.robot.drake_ik import DrakeIK
    ik = DrakeIK(URDF, joint_names=JOINTS)
    q = np.array([0.3, 1.0, -0.9, 0.2, 0.4, -0.3])
    pose = UrdfChain(URDF).link_poses(q)['link6']
    target = np.r_[pose[:3, 3], matrix_to_rotvec(pose[:3, :3])]
    solved = np.asarray(ik.solve(target, seed=q + 0.05))
    assert solved.shape == (6,) and np.max(np.abs(solved - q)) < 0.1
    assert len(ik.solve(np.r_[2., 0., 0., 0., 0., 0.], seed=q)) == 0


def test_the_piper_agent_profile_uses_drake_ik():
    from robot_toolkit.robot.drake_ik import DrakeIK
    from robot_toolkit.runtime.profiles import build_robot
    config = json.loads((ROOT / 'configs' / 'tasks' / 'piper_agent.json').read_text())
    robot = build_robot(config['robot'], mock=True)
    assert isinstance(robot.inner._ik_solver, DrakeIK)
