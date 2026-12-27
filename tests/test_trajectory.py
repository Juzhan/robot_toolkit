"""Exact trajectory playback and the shared servo stream (no hardware)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from robot_toolkit.control import (ServoStream, StreamAbort, StreamLimits, TrajectoryLimits,
                                   check_trajectory, min_jerk, retime, run_trajectory,
                                   trajectory_peaks)
from robot_toolkit.core.conventions import RobotSpec
from robot_toolkit.robot import MockRobot
from robot_toolkit.robot.base import RobotState


def test_min_jerk_respects_peak_speed_and_acceleration():
    dt = 0.008
    start, goal = np.zeros(6), np.array([0.6, -0.3, 0.0, 0.1, 0.0, 0.0])
    q = min_jerk(start, goal, dt, speed=0.5, accel=1.0)
    np.testing.assert_allclose(q[0], start)
    np.testing.assert_allclose(q[-1], goal)
    peaks = trajectory_peaks(q, dt)
    assert peaks['velocity'].max() <= 0.5 + 1e-3
    assert peaks['acceleration'].max() <= 1.0 + 1e-2
    # Joints are synchronized: every joint is the same fraction of the way.
    fraction = q[:, 0] / 0.6
    np.testing.assert_allclose(q[:, 1], -0.3 * fraction, atol=1e-12)
    assert len(min_jerk(goal, goal, dt, speed=0.5)) == 1
    with pytest.raises(ValueError):
        min_jerk(start, goal, dt, speed=0.0)


def test_check_trajectory_names_every_violation():
    dt = 0.01
    q = np.zeros((50, 2))
    q[25:, 0] = 0.1  # a 10 rad/s step
    with pytest.raises(ValueError, match='velocity') as error:
        check_trajectory(q, dt, TrajectoryLimits(velocity=1.0, acceleration=5.0),
                         upper=[0.05, 1.0])
    assert 'acceleration' in str(error.value)
    assert 'upper joint limit' in str(error.value)
    with pytest.raises(ValueError, match='NaN'):
        check_trajectory(np.full((3, 2), np.nan), dt)
    peaks = check_trajectory(min_jerk([0.0, 0.0], [0.2, 0.0], dt, 0.5), dt)
    assert peaks['velocity'][0] <= 0.5 + 1e-3


def test_retime_follows_planner_frames_within_all_limits():
    # Frames of a curved planned path; straight segments between them would
    # change velocity abruptly at every frame.
    u = np.linspace(0.0, 1.0, 21)
    knots = np.stack([0.8 * u, 0.4 * np.sin(np.pi * u), -0.3 * u ** 2], axis=1)
    dt = 0.01
    limits = TrajectoryLimits(velocity=1.0, acceleration=1.2, jerk=8.0)
    q = retime(knots, dt, limits)
    check_trajectory(q, dt, limits)
    np.testing.assert_allclose(q[0], knots[0], atol=1e-12)
    np.testing.assert_allclose(q[-1], knots[-1], atol=1e-12)
    # Rest to rest, and every frame lies on the path.
    np.testing.assert_allclose(q[1] - q[0], 0.0, atol=1e-5)
    np.testing.assert_allclose(q[-1] - q[-2], 0.0, atol=1e-5)
    gaps = [np.min(np.max(np.abs(q - knot), axis=1)) for knot in knots]
    assert max(gaps) < 2e-3
    assert len(retime(knots[:1], dt, limits)) == 1


def test_run_trajectory_tracks_every_sample_exactly():
    robot = MockRobot(RobotSpec.generic(6), max_velocity=5.0)
    dt = 0.008
    q = min_jerk(np.zeros(6), np.full(6, 0.3), dt, speed=0.6)
    seen = []
    result = run_trajectory(robot, q, dt, limits=TrajectoryLimits(velocity=0.7),
                            realtime=False, on_command=seen.append)
    assert result.ok and result.reason == 'reached', result.as_dict()
    assert result.phase == 'tracking'
    # The first len(q) commands are the samples themselves, unfiltered.
    np.testing.assert_allclose(np.asarray(robot.commands[:len(q)]), q)
    assert [sample['index'] for sample in seen[:3]] == [0, 1, 2]
    assert result.final_error <= 0.02
    assert result.stream['servo_commands'] >= len(q)


def test_run_trajectory_refuses_before_commanding():
    robot = MockRobot(RobotSpec.generic(6), max_velocity=5.0)
    dt = 0.008
    far = min_jerk(np.full(6, 0.2), np.full(6, 0.4), dt, speed=0.5)
    with pytest.raises(ValueError, match='starts'):
        run_trajectory(robot, far, dt, realtime=False)
    fast = min_jerk(np.zeros(6), np.full(6, 0.4), dt, speed=2.0)
    with pytest.raises(ValueError, match='trajectory rejected'):
        run_trajectory(robot, fast, dt, limits=TrajectoryLimits(velocity=1.0),
                       realtime=False)
    assert robot.commands == []


def test_run_trajectory_aborts_and_stops():
    robot = MockRobot(RobotSpec.generic(6), max_velocity=5.0)
    stops = []
    robot.stop_motion = lambda *unused: stops.append(True)
    abort = threading.Event()
    abort.set()
    q = min_jerk(np.zeros(6), np.full(6, 0.3), 0.008, speed=0.5)
    result = run_trajectory(robot, q, 0.008, realtime=False, abort_event=abort)
    assert not result.ok and result.reason == 'aborted'
    assert stops == [True]


def test_run_trajectory_reports_tracking_failure():
    # A slow arm cannot follow: the stream must stop on the tracking limit
    # rather than keep streaming a path the robot is not on.
    robot = MockRobot(RobotSpec.generic(6), max_velocity=0.05)
    q = min_jerk(np.zeros(6), np.full(6, 0.6), 0.008, speed=0.8)
    result = run_trajectory(robot, q, 0.008, realtime=False,
                            stream_limits=StreamLimits(max_tracking_error=0.1))
    assert not result.ok
    assert result.reason == 'tracking_error'
    assert result.stream['max_tracking_error'] > 0.1


def test_servo_stream_rejects_virtual_time_and_stale_state_on_hardware():
    state = RobotState(t=1.0, q=np.zeros(6), protective_stop=False)
    hardware = SimpleNamespace(state=lambda: state, servo_j=lambda q, dt: True)
    with pytest.raises(ValueError, match='virtual time'):
        ServoStream(hardware, 0.008, realtime=False)
    stream = ServoStream(hardware, 0.008, limits=StreamLimits(stale_state_s=0.0))
    stream.preflight()
    stream.begin()
    stream.measure()
    stream._began += 0.01  # the robot clock has not moved since
    with pytest.raises(StreamAbort, match='stale_robot_state'):
        stream.measure()



def test_cartesian_cruise_preserves_joint_limits_and_constant_middle_speed():
    angle = np.linspace(0, 2 * np.pi, 97)
    # First two axes trace a circle, third joint changes speed along it.
    knots = np.column_stack([.04*np.cos(angle), .04*np.sin(angle), .2*np.sin(angle)])
    limits = TrajectoryLimits(.3, .6, 6.)
    q = retime(knots, .01, limits, segment_lengths=np.ones(96))
    check_trajectory(q, .01, limits)
    np.testing.assert_allclose(q[[0, -1]], knots[[0, -1]], atol=1e-12)
    speeds = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) / .01
    middle = speeds[len(q)*3//10:len(q)*7//10]
    assert np.ptp(middle) < .001 * middle.mean()
    assert max(speeds[0], speeds[-1]) < .001 * middle.mean()


def test_cartesian_timing_validates_lengths_and_preserves_zero_travel_ik_adjustment():
    knots = np.array([[0.], [.001], [.02]])
    for lengths in ([1.], [1., -1.], [np.nan, 1.]):
        with pytest.raises(ValueError, match='length'):
            retime(knots, .01, TrajectoryLimits(), segment_lengths=lengths)
    path = retime(knots, .01, TrajectoryLimits(), segment_lengths=[0., .02])
    np.testing.assert_allclose(path[[0, -1]], knots[[0, -1]])


def test_servo_summary_uses_dispatch_clock_and_rejects_stale_dispatch(monkeypatch):
    from robot_toolkit.control import stream as module

    hardware = SimpleNamespace(servo_j=lambda q, dt: True, last_servo_dispatch_at=1.002)
    clock = [1.]
    monkeypatch.setattr(module, 'time', SimpleNamespace(perf_counter=lambda: clock[0]))
    stream = ServoStream(hardware, .01)
    assert stream.send([0]) == 1.002
    clock[0] = 1.009
    hardware.last_servo_dispatch_at = 1.012
    assert stream.send([0]) == 1.012
    clock[0] = 1.020
    with pytest.raises(StreamAbort, match='dispatch'):
        stream.send([0])
    summary = stream.summary()
    assert summary['servo_commands'] == 2
    assert summary['actual_send_hz'] == pytest.approx(100)
    assert summary['send_timing_source'] == 'sdk_call'


def test_cruise_uses_same_joint_path_and_limits_on_wrist_motion():
    start = np.array([-.075, .202, -.167, .645, -.18, 0.])
    goal = np.array([-.075, 1.417, -1.184, 1.275, -.011, -.073])
    knots = np.linspace(start, goal, 16)
    limits = TrajectoryLimits(.16, .3, 1., prefer_cruise=True)
    q = retime(knots, .01, limits)
    check_trajectory(q, .01, limits)
    assert len(q) < len(retime(knots, .01, TrajectoryLimits(.16, .3, 1.)))
    fraction = (q[:, 1] - start[1]) / (goal[1] - start[1])
    np.testing.assert_allclose(q, start + fraction[:, None] * (goal - start), atol=1e-12)
    np.testing.assert_allclose(q[[0, -1]], [start, goal], atol=1e-12)
    assert np.min(np.diff(fraction)) >= 0
    assert np.ptp(np.diff(fraction)[len(q)//3:2*len(q)//3]) < 1e-10


@pytest.mark.parametrize('distance,accel', [(.002, .3), (1., None)])
def test_cruise_preserves_short_or_unbounded_ramps(distance, accel):
    knots = np.array([[0.], [distance]])
    old = retime(knots, .01, TrajectoryLimits(.16, accel))
    new = retime(knots, .01, TrajectoryLimits(.16, accel, prefer_cruise=True))
    np.testing.assert_array_equal(old, new)


def test_cruise_checks_all_axes_on_curved_six_joint_path():
    t = np.linspace(0, 2*np.pi, 97)
    knots = np.array([f(t)*a for f, a in [(np.cos, .13), (np.sin, .14), (np.sin, -.16),
                                            (np.cos, .02), (np.sin, .02), (np.cos, -.12)]]).T
    limits = TrajectoryLimits([.14]*6, [.3]*6, [1.]*6, prefer_cruise=True)
    q = retime(knots, .01, limits, segment_lengths=np.ones(96))
    check_trajectory(q, .01, limits)
    np.testing.assert_allclose(q[[0, -1]], knots[[0, -1]], atol=1e-12)
    assert np.all(np.ptp(q, axis=0) > .03)


def test_servo_summary_identifies_long_gap():
    stream = ServoStream(SimpleNamespace(), .01)
    assert stream.summary()['longest_gap_before_index'] is None
    stream.sends = [1., 1.01, 1.064, 1.074]
    report = stream.summary()
    assert report['send_gaps_over_1_5_periods'] == 1
    assert report['longest_gap_before_index'] == 2


def test_paced_backend_prepares_variable_cost_checks_before_dispatch(monkeypatch):
    from robot_toolkit.control import stream as module

    clock = [1.]
    def dispatch(q, dt):
        clock[0] += q[0]
        robot.last_servo_ready_at = clock[0]
        clock[0] = max(clock[0], robot.last_servo_dispatch_at + .01)
        robot.last_servo_dispatch_at = clock[0]
        return True

    robot = SimpleNamespace(servo_j=dispatch, last_servo_dispatch_at=0.,
                            config=SimpleNamespace(command_hz=100))
    monkeypatch.setattr(module, 'time', SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(module, 'wait_until', lambda t: clock.__setitem__(0, max(t, clock[0])))
    stream = ServoStream(robot, .01)
    for cost in [.002, .003, .004, .005, .006, .007, .002, .007]:
        stream.begin()
        stream.send([cost])
        stream.wait()
    np.testing.assert_allclose(np.diff(stream.sends), .01, atol=1e-10)
    assert clock[0] >= stream.sends[-1] + .002 - 1e-10


def test_slowdown_keeps_normalized_cruise_profile():
    angle = np.linspace(0, 2 * np.pi, 97)
    q = .19 * np.column_stack((np.sin(angle), np.cos(angle)))
    limits = TrajectoryLimits(3., 6., prefer_cruise=True)
    lengths = np.ones(len(q) - 1)
    fast = retime(q, .007, limits, segment_lengths=lengths)
    slow = retime(q, .007, limits, segment_lengths=lengths, slowdown=9)
    assert len(slow) == 9 * (len(fast) - 1) + 1
    np.testing.assert_allclose(slow[::9], fast, atol=1e-12)
    check_trajectory(slow, .007, TrajectoryLimits(3 / 9, 6 / 81))
    for invalid in (True, .5, 0, -1):
        with pytest.raises(ValueError, match='slowdown'):
            retime(q, .007, limits, slowdown=invalid)
