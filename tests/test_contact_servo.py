"""Contact detection without gravity modelling (UR signal), and during servo sessions."""

import time
from dataclasses import replace

import numpy as np
import pytest

from robot_toolkit.agent import Rejected
from robot_toolkit.calibrate.contact import fit
from robot_toolkit.control.contact import ContactModel, ContactMonitor
from robot_toolkit.robot.base import RobotState
from robot_toolkit.robot.ur_rtde import UrRtdeConfig, UrRtdeRobot

from .station_support import make_station

NAMES = [f'j{i}' for i in range(6)]


def _model():
    return ContactModel(None, NAMES, np.zeros((6, 4)), np.full(6, 2.0), signal='external_effort')


def _station_against_a_wall(monkeypatch, wall_ahead=0.05, stiffness=200.0):
    """A station whose x axis (joint 0) loads joint 0 once it is past a wall."""
    station = make_station()
    station.contact_model = _model()
    inner = station.robot.state
    wall = float(inner().tcp[0]) + wall_ahead

    def pressing():
        state = inner()
        load = [stiffness * max(0.0, float(state.tcp[0]) - wall), 0, 0, 0, 0, 0]
        return replace(state, extra={'external_effort_nm': load})

    monkeypatch.setattr(station.robot, 'state', pressing)
    return station, wall


def _jog(station, dx, *, step=0.002, count=200):
    """Stream small x steps from where the arm is; returns the refusal that ended them."""
    q = np.asarray(station.read().q, float)
    for _ in range(count):
        q = q + [np.sign(dx) * step, 0, 0, 0, 0, 0]
        try:
            station.servo_target(joints=q)
        except Rejected as exc:
            return str(exc)
        time.sleep(0.01)
        if abs(q[0] - station.read().q[0]) > 0.5:
            raise AssertionError('the stream does not follow')
    return None


def test_ur_reports_the_torque_beyond_the_controllers_own_model():
    class Receive:
        def __getattr__(self, name):
            return {'getActualCurrent': lambda: [1.0, -2.0, 0, 0, 0, 0.5],
                    'getTargetCurrent': lambda: [0.5, -2.5, 0, 0, 0, 0.5],
                    'isProtectiveStopped': lambda: False,
                    'getTimestamp': lambda: 1.0}.get(name, lambda: [0.0] * 6)

    robot = UrRtdeRobot(UrRtdeConfig(joint_torque_per_amp=[10, 10, 10, 9, 9, 9]), mock=False)
    robot.receive = Receive()
    assert robot.state().extra['external_effort_nm'] == [5.0, 5.0, 0.0, 0.0, 0.0, 0.0]


def test_a_planned_move_stops_on_the_ur_signal(monkeypatch):
    station, wall = _station_against_a_wall(monkeypatch)
    target = station.read().T_world_control.copy()
    target[0, 3] += 0.2
    receipt = station.move_pose(target)
    assert receipt.reason == 'contact_detected' and receipt.diagnostics['contact']['joint'] == 'j0'
    assert station.read().q[0] < wall + 0.05
    station.close()


def test_jogging_stops_on_contact_and_only_allows_backing_off(monkeypatch):
    station, wall = _station_against_a_wall(monkeypatch)
    assert station.servo_start(max_speed_rad_s=0.5)['contact_stop'] is True
    assert 'contact_detected' in _jog(station, +1)
    report = station.servo_stop()
    assert report['reason'] == 'contact_detected' and report['contact']['joint'] == 'j0'
    assert report['blocked'] is None                       # an ordinary touch needs no recovery
    depth = station.read().q[0]
    assert wall < depth < wall + 0.05
    assert station.contact_status()['blocked_direction'][0] == pytest.approx(1.0, abs=0.01)

    for _ in range(3):                                     # re-arming does not let it press on
        station.servo_start(max_speed_rad_s=0.5)
        assert 'contact_in_path' in _jog(station, +1)
        station.servo_stop()
    assert station.read().q[0] < depth + 0.004

    station.servo_start(max_speed_rad_s=0.5)
    assert _jog(station, -1, count=30) is None
    station.servo_stop()
    assert station.contact_status()['blocked_direction'] is None
    station.close()


def test_a_dynamic_stream_can_opt_out(monkeypatch):
    station, wall = _station_against_a_wall(monkeypatch, wall_ahead=0.01)
    assert station.servo_start(max_speed_rad_s=0.5, contact_stop=False)['contact_stop'] is False
    assert _jog(station, +1, count=40) is None
    assert station.read().q[0] > wall + 0.02
    station.servo_stop()
    station.contact_model = None
    with pytest.raises(Rejected, match='contact_calibration'):
        station.servo_start(contact_stop=True)
    station.close()


def test_rests_follow_drift_but_not_a_press_in_small_steps():
    class Arm:
        def __init__(self):
            self.q, self.load = np.zeros(6), 0.0

        def state(self):
            return RobotState(q=self.q.copy(), qd=np.zeros(6),
                              extra={'external_effort_nm': [self.load, 0, 0, 0, 0, 0]})

    def rest(load):
        arm.q = arm.q + 0.01
        arm.load = load
        time.sleep(0.12)

    arm, hits = Arm(), []
    ContactMonitor.REST_S, saved = 0.05, ContactMonitor.REST_S
    try:
        with ContactMonitor(_model(), arm, hits.append, rate_hz=200, follow_rests=True):
            for load in (0.8, 1.6, 0.8, -0.8, -1.6):       # friction offsets that differ between rests
                rest(load)
            assert hits == []
            for load in np.arange(0.0, 6.0, 0.8):          # each step alone is below the threshold
                rest(load)
                if hits:
                    break
            assert hits and arm.load < 5.0                 # two thresholds and a step
    finally:
        ContactMonitor.REST_S = saved


def test_ur_samples_fit_without_a_urdf(tmp_path):
    rng = np.random.default_rng(0)
    qd = rng.uniform(-0.5, 0.5, (400, 6))
    qd[::10] = 0
    effort = 1.5 * np.tanh(qd / 0.02) + 2.0 * qd + 0.3 + rng.normal(0, 0.05, qd.shape)
    np.savez(tmp_path / 's.npz', t=np.arange(400) * 0.02, q=rng.uniform(-1, 1, (400, 6)), qd=qd, effort=effort,
             signal='external_effort', joint_names=NAMES)
    fit(tmp_path / 's.npz', tmp_path / 'c.json')
    model = ContactModel.load(tmp_path / 'c.json')
    assert model.signal == 'external_effort' and model.urdf is None and model.joint_names == NAMES
    assert model.parameters[0] == pytest.approx([0, 1.5, 2.0, 0.3], abs=0.1)
    assert np.all(model.thresholds < 0.5)


def test_per_session_contact_override_clamps_and_restores(monkeypatch):
    station, wall = _station_against_a_wall(monkeypatch)
    station._contact_policy_max_nm = np.array([3.5, 6.0, 5.0, 2.5, 1.5, 1.5])
    base = station.contact_model.thresholds.copy()
    requested = [9.0, 6.0, 5.0, 2.5, 1.5, 1.5]
    expected = [3.5, 6.0, 5.0, 2.5, 1.5, 1.5]
    report = station.servo_start(max_speed_rad_s=0.5, contact_min_threshold_nm=requested)
    assert report['contact_stop'] is True
    assert report['contact_thresholds_nm'] == pytest.approx(expected)
    assert station.contact_status()['thresholds_nm'] == pytest.approx(expected)
    assert station._servo_contact.model is not station.contact_model
    np.testing.assert_allclose(station.contact_model.thresholds, base)
    stopped = station.servo_stop()
    assert stopped['contact_thresholds_nm'] == pytest.approx(expected)
    np.testing.assert_allclose(station.contact_model.thresholds, base)

    # Default session afterwards uses the station's original thresholds again.
    default = station.servo_start(max_speed_rad_s=0.5)
    assert default['contact_thresholds_nm'] == pytest.approx(base.tolist())
    assert station._servo_contact.model is station.contact_model
    assert station.contact_status()['thresholds_nm'] == pytest.approx(base.tolist())
    station.servo_stop()
    station.close()


def test_policy_override_raises_the_stop_line_for_that_session(monkeypatch):
    station, wall = _station_against_a_wall(monkeypatch, wall_ahead=0.01, stiffness=200.0)
    station._contact_policy_max_nm = np.full(6, 4.0)
    station.servo_start(max_speed_rad_s=0.5, contact_min_threshold_nm=[3.0] * 6)
    assert 'contact_detected' in _jog(station, +1)
    x_stop = float(station.robot.state().tcp[0])
    # Default 2.0 N·m would stop at wall + 0.010; the 3.0 N·m override goes clearly beyond it.
    assert 200.0 * (x_stop - wall) > 2.4
    station.servo_stop()
    np.testing.assert_allclose(station.contact_model.thresholds, 2.0)
    station.close()


def test_policy_override_needs_limits_and_a_watched_session(monkeypatch):
    station, _ = _station_against_a_wall(monkeypatch)
    with pytest.raises(Rejected, match='policy_max_threshold_nm'):
        station.servo_start(contact_min_threshold_nm=[2.0] * 6)
    station._contact_policy_max_nm = np.full(6, 3.0)
    with pytest.raises(Rejected, match='non-negative number per joint'):
        station.servo_start(contact_min_threshold_nm=[2.0] * 5)
    with pytest.raises(Rejected, match='non-negative number per joint'):
        station.servo_start(contact_min_threshold_nm=[-1.0] + [2.0] * 5)
    with pytest.raises(Rejected, match='watched'):
        station.servo_start(contact_stop=False, contact_min_threshold_nm=[2.0] * 6)
    station.close()
