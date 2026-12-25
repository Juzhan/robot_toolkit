import time

import numpy as np
import pytest

from robot_toolkit.agent import Rejected
from robot_toolkit.core.mathutils import matrix_to_pose, pose_to_matrix
from robot_toolkit.errors import ConfigurationError, RobotUnavailable

from .station_support import make_station as _station


def _shifted(T, dx):
    target = T.copy()
    target[0, 3] += dx
    return target


def test_capture_checks_freshness_only_for_requested_cameras(monkeypatch):
    from dataclasses import replace

    station = _station()
    try:
        wrist = station.cameras['wrist']
        stale = replace(wrist.snapshot(), t=time.perf_counter() - 10)
        monkeypatch.setattr(wrist, 'snapshot', lambda: stale)
        assert list(station.capture(['scene'])) == ['scene']
        assert list(station.capture_fresh(['scene'], warmup=1)) == ['scene']
        with pytest.raises(RobotUnavailable, match='wrist'):
            station.capture()
        with pytest.raises(RobotUnavailable, match='wrist'):
            station.capture_fresh(['wrist'], timeout_s=0)
        with pytest.raises(Rejected, match='unknown cameras'):
            station.capture_fresh(['bad'])
    finally:
        station.close()


def test_state_is_the_control_point_in_world():
    station = _station()
    state = station.read()
    np.testing.assert_allclose(state.T_world_control[:3, 3], [1.3, 2.0, 0.3])
    assert state.gripper == pytest.approx(1.0) and state.gripper_measured
    station.close()


def test_move_pose_completes_and_confirms_stillness():
    station = _station()
    target = _shifted(station.read().T_world_control, 0.03)
    receipt = station.move_pose(target, gripper=0.0)
    assert receipt.accepted and receipt.outcome == 'completed'
    assert receipt.stop_confirmed is True and not receipt.requires_operator
    np.testing.assert_allclose(receipt.state.T_world_control[:3, 3], [1.33, 2.0, 0.3], atol=1e-3)
    assert station.gripper.state().target == pytest.approx(0.0)
    station.close()


def test_receipts_say_where_the_arm_stopped_relative_to_the_target(monkeypatch):
    from dataclasses import replace

    station = _station()
    target = _shifted(station.read().T_world_control, 0.03)
    real = station.read

    def held_up():
        # The arm ends 7 mm above the commanded point, as when the gripper rests on a block.
        state = real()
        pose = state.T_world_control.copy()
        pose[2, 3] += 0.007
        return replace(state, T_world_control=pose)

    monkeypatch.setattr(station, 'read', held_up)
    receipt = station.move_pose(target)
    np.testing.assert_allclose(receipt.diagnostics['position_offset_m'], [0., 0., 0.007], atol=1e-3)
    station.close()


def test_long_move_runs_in_one_command():
    station = _station()
    receipt = station.move_pose(_shifted(station.read().T_world_control, 0.2))
    assert receipt.accepted and receipt.outcome == 'completed'
    np.testing.assert_allclose(receipt.state.T_world_control[:3, 3], [1.5, 2.0, 0.3], atol=1e-3)
    station.close()


def test_ik_branch_switch_and_read_only_are_refused_before_sending(monkeypatch):
    station = _station()
    before = station.read().q
    solve = station.robot.inverse_kinematics

    def flips(pose, seed=None):
        joints = np.asarray(solve(pose, seed=seed), float)
        if joints[0] > 0.35:
            joints[3] += np.pi
        return joints

    monkeypatch.setattr(station.robot, 'inverse_kinematics', flips)
    with pytest.raises(Rejected, match='branch'):
        station.move_pose(_shifted(station.read().T_world_control, 0.1))
    np.testing.assert_allclose(station.read().q, before)
    station.close()
    observer = _station(execute=False)
    with pytest.raises(Rejected):
        observer.hold(gripper=0.5)
    observer.close()


def test_capture_applies_world_base_and_keeps_uncalibrated_views_unclaimed():
    station = _station()
    frames = station.capture()
    np.testing.assert_allclose(frames['scene'].T_world_optical[:3, 3], [1.5, 2.0, 1.0])
    assert frames['scene'].depth_m is not None and frames['scene'].calibration_source == 'eye_to_hand'
    assert frames['wrist'].T_world_optical is None and frames['wrist'].calibration_source == 'uncalibrated'
    station.close()


def test_capture_uses_calibrated_intrinsics_and_rectifies_distortion():
    import cv2

    station = _station()
    calibration = station.calibrations['scene']
    calibration.intrinsics = np.array([[30.0, 0.0, 17.0], [0.0, 30.0, 11.0], [0.0, 0.0, 1.0]])
    plain = station.capture()['scene']
    np.testing.assert_allclose(plain.K, calibration.intrinsics)

    calibration.distortion = np.array([0.3, 0.0, 0.0, 0.0, 0.0])
    raw = station.cameras.snapshot(strict=True)['scene']
    frame = station.capture()['scene']
    np.testing.assert_allclose(frame.K, calibration.intrinsics)
    expected = cv2.undistort(np.asarray(raw.rgb, np.uint8), calibration.intrinsics, calibration.distortion)
    assert frame.rgb.shape == expected.shape and frame.depth_m.shape == frame.rgb.shape[:2]
    assert np.abs(frame.rgb.astype(int) - expected.astype(int)).max() <= 1
    station.close()


def test_a_stream_stopped_at_a_still_measured_pose_is_partial_and_keeps_the_station_usable(monkeypatch):
    station = _station()
    real = station._stream

    def lagged(path, *rest):
        return {**real(path[:1]), 'ok': False, 'reason': 'tracking_error: 0.4 rad', 'servo_commands': 5}

    monkeypatch.setattr(station, '_stream', lagged)
    receipt = station.move_pose(_shifted(station.read().T_world_control, 0.01))
    assert receipt.outcome == 'partial' and receipt.stop_confirmed is True
    assert not receipt.accepted and not receipt.requires_operator and station.blocked is None
    monkeypatch.setattr(station, '_stream', real)
    assert station.move_pose(_shifted(station.read().T_world_control, 0.01)).accepted
    station.close()


def test_unknown_outcome_blocks_motion_until_operator_clears(monkeypatch):
    station = _station()
    real = station._stream

    def timed_out(path, *rest):
        return {**real(path[:1]), 'ok': False, 'reason': 'timeout', 'servo_commands': 5}

    monkeypatch.setattr(station, '_stream', timed_out)
    monkeypatch.setattr(station, 'stationary', lambda: None)    # stillness not confirmed
    receipt = station.move_pose(_shifted(station.read().T_world_control, 0.01))
    assert receipt.outcome == 'unknown' and receipt.requires_operator and not receipt.accepted
    monkeypatch.setattr(station, '_stream', real)
    monkeypatch.undo()
    refused = station.move_pose(_shifted(station.read().T_world_control, 0.01))
    assert refused.outcome == 'none' and refused.requires_operator and refused.reason == 'operator_recovery_required'
    station.clear_block()
    assert station.move_pose(_shifted(station.read().T_world_control, 0.01)).accepted
    station.close()


def test_home_needs_a_configured_pose_and_a_collision_model():
    home = [0.32, 0.0, 0.3, 0.0, 0.0, 0.0]
    station = _station(home_joints_rad=home)
    assert station.describe()['home_joints_rad'] == home
    before = station.read().q.copy()
    with pytest.raises(Rejected, match='collision-free plan'):
        station.home(gripper=1.0)
    np.testing.assert_allclose(station.read().q, before)
    station.close()

    unset = _station()
    assert unset.describe()['home_joints_rad'] is None
    with pytest.raises(Rejected, match='no home pose'):
        unset.home()
    unset.close()
    with pytest.raises(ConfigurationError, match='home_joints_rad'):
        _station(home_joints_rad=[0.3, 0.0])


def test_home_is_planned_around_obstacles_from_wherever_the_arm_stopped():
    from robot_toolkit.agent import AgentOptions, Station
    from robot_toolkit.core.collision import CollisionGuard
    from robot_toolkit.runtime.profiles import build_robot
    from robot_toolkit.runtime.robot_platform import RobotPlatform

    start = np.array([0.588, 1.52, -0.97, 0.978, -0.068, 0.074])
    home = np.array([-0.804, 1.655, -1.107, 0.777, 0.096, 0.074])
    robot = build_robot('piper_x', mock=True)
    robot.collision = CollisionGuard.from_config({'obstacles': [
        {'type': 'plane', 'point': [0, 0, 0], 'normal': [0, 0, 1], 'ignore_links': ['link1']},
        {'type': 'box', 'name': 'box', 'center': [.30, -.05, .09], 'size': [.1, .1, .18]}]})
    assert robot.collision.safe_fraction(start, home, .01) < 1       # interpolation would hit it
    robot.connect()
    robot.inner._mock_robot._q = start.copy()
    robot.inner._mock_robot._fk = lambda q: np.zeros(6)
    station = Station(RobotPlatform(robot), AgentOptions(move_options={'speed': 1.0, 'accel': 3.0},
                                                         home_joints_rad=home.tolist()),
                      physical=False).open(execute=True)
    streamed = []
    real = station._stream
    station._stream = lambda path, *rest: (streamed.append(path), real(path, *rest))[1]
    prepared = []
    real_prepare = robot.prepare_motion
    robot.prepare_motion = lambda: (prepared.append(True), real_prepare())[1]
    station._prepared = True                 # an earlier motion, then a manual drag
    receipt = station.home()
    assert receipt.accepted, receipt.reason
    assert prepared == [True]                # homing re-asserts control first
    assert robot.collision.clearances(streamed[0]).min() >= robot.collision.margin_m
    np.testing.assert_allclose(streamed[0][-1], home, atol=1e-9)
    station.close()


def test_control_offset_maps_targets_back_to_the_backend_tcp():
    offset = np.eye(4)
    offset[2, 3] = 0.1
    station = _station(T_tcp_control=offset.tolist())
    state = station.read()
    np.testing.assert_allclose(state.T_world_control[:3, 3], [1.3, 2.0, 0.4])
    receipt = station.move_pose(_shifted(state.T_world_control, 0.02))
    assert receipt.accepted
    np.testing.assert_allclose(matrix_to_pose(pose_to_matrix(station.robot.state().tcp))[:3], [0.32, 0.0, 0.3],
                               atol=1e-3)
    station.close()


def test_one_target_is_planned_around_obstacles_at_the_station_profile():
    from robot_toolkit.agent import AgentOptions, Station
    from robot_toolkit.core.collision import CollisionGuard
    from robot_toolkit.runtime.profiles import build_robot
    from robot_toolkit.runtime.robot_platform import RobotPlatform

    start = np.array([0.588, 1.52, -0.97, 0.978, -0.068, 0.074])
    goal = np.array([-0.804, 1.655, -1.107, 0.777, 0.096, 0.074])
    robot = build_robot('piper_x', mock=True)
    robot.collision = CollisionGuard.from_config({'obstacles': [
        {'type': 'plane', 'point': [0, 0, 0], 'normal': [0, 0, 1], 'ignore_links': ['link1']},
        {'type': 'box', 'name': 'box', 'center': [.30, -.05, .09], 'size': [.1, .1, .18]}]})
    assert robot.collision.safe_fraction(start, goal, .01) < 1       # the direct move hits it
    robot.connect()
    robot.inner._mock_robot._q = start.copy()
    robot.inner._mock_robot._fk = lambda q: np.zeros(6)      # read() needs a TCP; unused here
    station = Station(RobotPlatform(robot), AgentOptions(move_options={'speed': 1.0, 'accel': 3.0}),
                      physical=False).open(execute=True)
    streamed = []
    real = station._stream
    station._stream = lambda path, *rest: (streamed.append(path), real(path, *rest))[1]
    receipt = station.move_joints(goal)
    assert receipt.accepted, receipt.reason
    path = streamed[0]
    assert robot.collision.clearances(path).min() >= robot.collision.margin_m
    assert np.max(np.abs(np.diff(path, axis=0))) / 0.01 <= 1.0 + 1e-6
    station.close()


def test_joint_margin_is_configured_per_station():
    from robot_toolkit.agent import AgentOptions, Station
    from robot_toolkit.runtime.profiles import build_robot
    from robot_toolkit.runtime.robot_platform import RobotPlatform

    def station(margin):
        robot = build_robot('piper_x', mock=True)
        robot.connect()
        return Station(RobotPlatform(robot), AgentOptions(joint_margin_rad=margin), physical=False)

    limits = station(0.0).joint_limits()
    upper = limits['upper']
    start = 0.5 * (limits['lower'] + upper)         # mid-range, clear of every margin
    near = start.copy()
    near[1] = upper[1] - 0.05                       # 0.05 rad short of the joint-2 limit
    tight, loose = station(0.09), station(0.0)
    assert tight.joint_limits()['margin_rad'] == 0.09
    with pytest.raises(Rejected, match='within 0.09 rad of joint 2'):
        tight.check_joint_path([start, near])
    loose.check_joint_path([start, near])
    with pytest.raises(ConfigurationError, match='joint_margin_rad'):
        station(-0.1)


def test_a_rest_pose_just_past_a_limit_moves_back_in_and_farther_is_refused():
    from robot_toolkit.agent import AgentOptions, Station
    from robot_toolkit.runtime.profiles import build_robot
    from robot_toolkit.runtime.robot_platform import RobotPlatform

    robot = build_robot('piper_x', mock=True)
    robot.connect()
    station = Station(RobotPlatform(robot), AgentOptions(move_options={'speed': 1.0, 'accel': 3.0}),
                      physical=False).open(execute=True)
    limits = station.joint_limits()
    middle = 0.5 * (limits['lower'] + limits['upper'])
    rest = middle.copy()
    rest[1], rest[2] = limits['lower'][1] - 0.009, limits['upper'][2] + 0.021   # the folded Piper
    robot.inner._mock_robot._q = rest.copy()
    robot.inner._mock_robot._fk = lambda q: np.zeros(6)
    goal = rest.copy()
    goal[1], goal[2] = limits['lower'][1] + 0.3, limits['upper'][2] - 0.3
    streamed = []
    real = station._stream
    station._stream = lambda path, *rest_: (streamed.append(path), real(path, *rest_))[1]
    receipt = station.move_joints(goal)
    assert receipt.accepted and receipt.outcome == 'completed'
    path = streamed[0]
    assert np.all(path >= limits['lower'] - 1e-9) and np.all(path <= limits['upper'] + 1e-9)
    robot.inner._mock_robot._q = middle + np.eye(6)[1] * (limits['lower'][1] - middle[1] - 0.2)
    with pytest.raises(Rejected, match='joint 2 rests 0.200 rad outside'):
        station.move_joints(goal)
    station.close()


def test_servo_follows_the_newest_target_at_a_capped_speed_and_holds_without_targets():
    station = _station()
    start = station.read().q.copy()
    report = station.servo_start(rate_hz=100.0, max_speed_rad_s=0.5, hold_timeout_s=0.2)
    assert report['active'] and report['max_speed_rad_s'] == pytest.approx(0.5)
    with pytest.raises(Rejected, match='servo session'):
        station.move_pose(_shifted(station.read().T_world_control, 0.01))
    target = start.copy()
    target[0] += 0.05
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        state = station.servo_target(joints=target)
        if abs(state['q'][0] - target[0]) < 2e-3:
            break
        time.sleep(0.01)
    assert state['q'][0] == pytest.approx(target[0], abs=2e-3)
    far = target.copy()
    far[0] += 0.2
    station.servo_target(joints=far)          # one target, then silence: the stream holds
    time.sleep(0.5)
    held = station.read().q[0]
    assert held < far[0] - 0.05 and station._servo.holding
    result = station.servo_stop()
    assert result['reason'] == 'stopped' and result['stop_confirmed'] is True and result['targets'] >= 2
    assert station.move_pose(_shifted(station.read().T_world_control, 0.01)).accepted
    station.close()


def test_servo_refuses_pose_targets_when_the_backend_cannot_solve_mid_stream():
    """UR CB3 blocks a getInverseKinematics issued mid-stream for ~300 s; refuse instead."""
    station = _station()
    inner = getattr(station.robot, 'inner', station.robot)
    inner.ik_while_streaming = False
    station.servo_start(rate_hz=50.0, max_speed_rad_s=0.5)
    try:
        with pytest.raises(Rejected, match='cannot solve IK while servo is streaming'):
            station.servo_target(T_world_control=station.read().T_world_control)
    finally:
        station.servo_stop()
    station.close()


def test_servo_speed_may_exceed_the_move_profile_up_to_the_robot_limit():
    from types import SimpleNamespace

    station = _station()
    station.robot.guard = SimpleNamespace(limits=SimpleNamespace(max_velocity=np.full(6, 2.5)))
    assert station.speed < 2.0
    assert station.servo_start(rate_hz=100.0, max_speed_rad_s=2.0)['max_speed_rad_s'] == pytest.approx(2.0)
    station.servo_stop()
    assert station.servo_start(rate_hz=100.0, max_speed_rad_s=2.9)['max_speed_rad_s'] == pytest.approx(2.5)
    station.servo_stop()
    assert station.servo_start(rate_hz=100.0)['max_speed_rad_s'] == pytest.approx(station.speed)
    station.servo_stop()
    station.close()


def test_direct_servo_response_is_session_scoped_and_acceleration_limited():
    station = _station()
    sent, modes = [], []
    servo_j = station.robot.servo_j
    station.robot.servo_j = lambda q, dt: (sent.append(np.asarray(q, float).copy()), servo_j(q, dt))[1]
    with pytest.raises(Rejected, match='no direct servo response'):
        station.servo_start(rate_hz=100.0, response='direct', max_accel_rad_s2=10.0)
    station.robot.set_servo_response = modes.append
    with pytest.raises(Rejected, match='needs max_accel'):
        station.servo_start(rate_hz=100.0, response='direct')
    start = station.read().q.copy()
    report = station.servo_start(rate_hz=100.0, max_speed_rad_s=0.5, response='direct', max_accel_rad_s2=5.0,
                                 hold_timeout_s=2.0)
    assert report['response'] == 'direct' and modes == ['direct']
    target = start.copy()
    target[0] += 0.1
    station.servo_target(joints=target)
    time.sleep(0.6)
    result = station.servo_stop()
    assert modes == ['direct', 'planned'] and result['reason'] == 'stopped'
    path = np.array([q[0] for q in sent]) - start[0]
    velocity = np.diff(path) / 0.01
    assert np.max(np.abs(np.diff(velocity))) / 0.01 <= 5.0 * 1.05     # acceleration cap
    assert np.max(np.abs(velocity)) <= 0.5 + 1e-9                    # speed cap
    assert path.max() <= 0.1 + 1e-6 and path[-1] == pytest.approx(0.1, abs=2e-3)   # no overshoot
    station.close()


def test_stereo_pair_reports_the_left_frame_age():
    station = _station()
    now = time.perf_counter()
    image = np.zeros((4, 4), np.uint8)
    station.cameras['wrist'].stereo_pair = lambda: (
        image, image, {'baseline_m': 0.05}, {'frame_number': 7, 'host_time': now - 0.01, 'capture_t': now - 0.04})
    frame = station.stereo_pair('wrist')['frame']
    assert frame['frame_number'] == 7
    assert 0.04 <= frame['age_s'] < 1.0 and 0.01 <= frame['received_age_s'] < frame['age_s']
    station.cameras['wrist'].stereo_pair = lambda: (
        image, image, {'baseline_m': 0.05}, {'frame_number': 8, 'host_time': now, 'capture_t': None})
    assert station.stereo_pair('wrist')['frame']['age_s'] is None
    station.close()


def test_sparse_servo_targets_are_interpolated_instead_of_dash_and_stop():
    station = _station()
    sent = []
    servo_j = station.robot.servo_j
    station.robot.servo_j = lambda q, dt: (sent.append(np.asarray(q, float).copy()), servo_j(q, dt))[1]
    start = station.read().q.copy()
    station.servo_start(rate_hz=100.0, max_speed_rad_s=1.0, hold_timeout_s=0.2)
    for index in range(1, 11):                 # 10 Hz targets, 0.01 rad apart: 0.1 rad/s
        target = start.copy()
        target[0] += 0.01 * index
        station.servo_target(joints=target)
        time.sleep(0.1)
    station.servo_stop()
    steps = np.abs(np.diff([q[0] for q in sent]))
    moving = steps[20:80]                      # the middle of the motion
    # Interpolated: every tick advances about 1 mrad; dash-and-stop would idle most ticks.
    assert np.mean(moving > 2e-4) > 0.8 and moving.max() < 3e-3
    station.close()


def test_an_abandoned_servo_session_is_released_by_the_next_command():
    station = _station()
    station.servo_start(rate_hz=100.0, hold_timeout_s=0.05)
    station.servo_target(joints=station.read().q)   # then the client goes away
    time.sleep(0.3)
    report = station.servo_start(rate_hz=100.0)      # a new client takes over
    assert report['active']
    station.servo_target(joints=station.read().q)    # actively streaming: other motion is refused
    with pytest.raises(Rejected, match='streaming targets'):
        station.move_pose(_shifted(station.read().T_world_control, 0.01))
    station.servo_stop()
    assert station.move_pose(_shifted(station.read().T_world_control, 0.01)).accepted
    station.close()


def test_idle_settling_opens_an_empty_grip_and_backs_off_a_contact_once():
    station = _station(idle={'after_s': 5.0})
    here = station.read().T_world_control[:3, 3].copy()
    assert station.move_pose(station.read().T_world_control, gripper=0.0).accepted   # closes on nothing
    station._contact_block = {'direction': np.array([1.0, 0.0, 0.0]), 'at': here}
    now = station.last_command_at
    assert station._settle_idle(now + 1.0) == []                                       # not idle yet
    actions = station._settle_idle(now + 6.0)
    assert [(a['action'], a['ok']) for a in actions] == [('relieve_contact', True), ('open_empty_gripper', True)]
    np.testing.assert_allclose(station.read().T_world_control[:3, 3], here - [0.02, 0, 0], atol=1e-3)
    assert station.gripper_command == pytest.approx(1.0) and station._contact_block is None
    assert station._settle_idle(station.last_command_at + 6.0) == []                   # settled: nothing to do
    station.close()


def test_idle_settling_leaves_a_held_object_and_read_only_or_blocked_stations_alone():
    station = _station(idle={'after_s': 5.0})
    station.move_pose(station.read().T_world_control, gripper=0.0)
    station.gripper._width = station.gripper._target = 0.03                           # holding a block
    assert station._settle_idle(station.last_command_at + 6.0) == []
    station.gripper._width = station.gripper._target = 0.0
    station.blocked = 'operator'
    assert station._settle_idle(station.last_command_at + 6.0) == []
    station.close()
    with pytest.raises(ConfigurationError, match='agent.idle'):
        _station(idle={'after': 5})


def test_idle_keeper_yields_to_a_call_in_progress():
    import threading

    from robot_toolkit.agent.remote import IdleKeeper

    station = _station(idle={'after_s': 0.01})
    station.move_pose(station.read().T_world_control, gripper=0.0)
    time.sleep(0.02)
    lock = threading.RLock()
    keeper = IdleKeeper(station, lock)
    held = threading.Event()
    release = threading.Event()
    other = threading.Thread(target=lambda: (lock.acquire(), held.set(), release.wait(), lock.release()))
    other.start()
    held.wait()
    assert keeper.tick() == []                     # a client call holds the station
    release.set()
    other.join()
    assert [a['action'] for a in keeper.tick()] == ['open_empty_gripper']
    station.close()


def test_camera_roles_come_from_calibration_or_configuration():
    station = _station()
    assert station.camera_for('scene') == 'scene'                  # the only calibrated scene camera
    with pytest.raises(Rejected, match='no calibrated wrist camera'):
        station.camera_for('wrist')                                # 'wrist' has no hand-eye calibration
    assert station.describe()['camera_roles'] == {'scene': 'scene', 'wrist': None}
    station.close()
    station = _station(camera_roles={'wrist': 'wrist'})
    assert station.camera_for('wrist') == 'wrist'
    station.close()
    with pytest.raises(ConfigurationError, match='camera_roles'):
        _station(camera_roles={'wrist': 'wrist_camera'})            # not a configured camera


def test_jacobian_matches_forward_kinematics_differences():
    """One RPC must give the control-point Jacobian a vision client integrates with."""
    station = _station()
    q = np.array([0.3, 0.0, 0.3, 0.0, 0.0, 0.0])
    J = station.jacobian(q)
    assert J.shape == (6, 6)
    # this mock station maps joints 1:1 to the TCP pose, so the Jacobian is identity
    np.testing.assert_allclose(J, np.eye(6), atol=1e-4)
    delta = 1e-4 * np.array([1.0, -1.0, 0.5, -0.5, 0.3, -0.3])
    predicted = station.control_pose(q)[:3, 3] + J[:3] @ delta
    np.testing.assert_allclose(predicted, station.control_pose(q + delta)[:3, 3], atol=1e-7)
    station.close()


def test_jacobian_rejects_bad_arguments():
    station = _station()
    with pytest.raises(Rejected):
        station.jacobian([0.0, 0.0])
    with pytest.raises(Rejected):
        station.jacobian(np.zeros(6), step_rad=0.0)
    station.close()


def test_camera_extrinsics_serves_the_stored_calibration():
    station = _station()
    entry = station.camera_extrinsics('scene')
    np.testing.assert_allclose(entry['intrinsics'], np.diag([100.0, 100.0, 1.0]))
    np.testing.assert_allclose(entry['base_camera'][:3, 3], [0.5, 0.0, 1.0])
    with pytest.raises(Rejected):
        station.camera_extrinsics('nope')
    with pytest.raises(Rejected):
        station.camera_extrinsics('wrist')          # no calibration stored for it
    station.close()
