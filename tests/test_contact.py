from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('pydrake')

from robot_toolkit.control.contact import (AccelerationEstimator, ContactModel,  # noqa: E402
                                           ContactMonitor, offline_acceleration)

URDF = Path(__file__).resolve().parents[1] / 'assets' / 'piperx_assets' / 'assets' / 'piper_x.urdf'
JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
FIXED = {'gripper_joint1': 0.038, 'gripper_joint2': -0.038}
PADDLE = [{'link': 'link6', 'mass_kg': 0.09, 'com_m': [0.0, -0.004, 0.22]}]
HOME_Q = np.array([-0.04766494, 0.53199381, -0.32789501, -0.19456931, -0.1070585, 0.0954346])


def _fast_trajectory(rate=100.0, duration=1.4, start=0.15, burst=0.6, frequency=1.5,
                     amplitudes=(0.15, 0.12, 0.10, 0.12, 0.15, 0.20)):
    """Smooth rest -> fast sinusoid burst -> rest, with exact qd/qdd."""
    t = np.arange(0.0, duration, 1.0 / rate)
    s = np.clip((t - start) / burst, 0.0, 1.0)
    envelope = s ** 3 * (10.0 - 15.0 * s + 6.0 * s * s)
    d1 = 30.0 * s * s * (1.0 - s) ** 2 / burst
    d2 = 60.0 * s * (1.0 - s) * (1.0 - 2.0 * s) / (burst * burst)
    omega = 2.0 * np.pi * frequency
    phase = (omega * (t - start))[:, None] + np.arange(6)[None, :] * 0.3
    amp = np.asarray(amplitudes, float)
    signal = amp[None, :] * np.sin(phase)
    first = amp[None, :] * omega * np.cos(phase)
    second = -amp[None, :] * omega * omega * np.sin(phase)
    q = HOME_Q[None, :] + envelope[:, None] * signal
    qd = d1[:, None] * signal + envelope[:, None] * first
    qdd = (d2[:, None] * signal + 2.0 * d1[:, None] * first + envelope[:, None] * second)
    return t, q, qd, qdd


def _synthetic_effort(model, q, qd, qdd, truth, rng=None, noise=0.0):
    torques = np.array([model.dynamics_torque(a, b, c) for a, b, c in zip(q, qd, qdd)])
    effort = np.einsum('njk,jk->nj', model._regressors(torques, qd), truth)
    if rng is not None and noise:
        effort = effort + rng.normal(0.0, noise, effort.shape)
    return effort


def _free_motion(model, truth, rng, count=400):
    q = rng.uniform([-1, 0.3, -1.5, -1, -1, -1], [1, 1.5, -0.3, 1, 1, 1], (count, 6))
    qd = rng.uniform(-0.5, 0.5, (count, 6))
    qd[::10] = 0.                                  # each motion starts from rest
    effort = np.array([np.einsum('jk,jk->j', model._regressors(model.gravity(a), b), truth)
                       for a, b in zip(q, qd)]) + rng.normal(0, 0.02, (count, 6))
    return q, qd, effort


def test_fit_recovers_the_model_and_flags_only_unexplained_torque():
    rng = np.random.default_rng(0)
    model = ContactModel(URDF, JOINTS)
    # The real arm is ~12 % heavier than its URDF (a camera), with friction and offsets.
    truth = np.tile([1.12, 0.15, 0.3, 0.05], (6, 1))
    q, qd, effort = _free_motion(model, truth, rng)
    report = model.fit(q, qd, effort)
    assert report['joint3']['k'] == pytest.approx(1.12, abs=0.02)
    assert all(row['residual_rms_nm'] < 0.03 for row in report.values())
    assert model.check(q[1], qd[1], effort[1]) is None
    rest = model.residual(q[0], qd[0], effort[0])
    pushed = effort[1].copy()
    pushed[2] += 1.0                               # something holds the elbow back by 1 N·m
    hit = model.check(q[1], qd[1], pushed, baseline=rest)
    assert hit['joint'] == 'joint3' and hit['residual_nm'] == pytest.approx(1.0, abs=0.1)


def test_a_saved_model_reloads(tmp_path):
    rng = np.random.default_rng(1)
    model = ContactModel(URDF, JOINTS)
    model.fit(*_free_motion(model, np.tile([1., 0.1, 0.2, 0.], (6, 1)), rng))
    path = tmp_path / 'contact.json'
    import json
    path.write_text(json.dumps(model.to_dict()))
    again = ContactModel.load(path)
    q = np.array([0.2, 0.9, -0.8, 0.1, 0.2, 0.])
    np.testing.assert_allclose(again.predict(q, np.zeros(6)), model.predict(q, np.zeros(6)), atol=1e-4)
    np.testing.assert_allclose(again.thresholds, model.thresholds, atol=1e-4)


def test_the_station_stops_a_motion_that_meets_resistance(monkeypatch):
    from .station_support import make_station

    station = make_station()
    rng = np.random.default_rng(2)
    model = ContactModel(URDF, JOINTS)
    model.fit(*_free_motion(model, np.tile([1., 0., 0., 0.], (6, 1)), rng))
    station.contact_model = model
    inner = station.robot.state
    calls = {'n': 0}

    def with_torque():
        state = inner()
        calls['n'] += 1
        effort = model.predict(state.q, np.zeros(6))
        if calls['n'] > 20:                      # the gripper reaches an obstacle
            effort[1] += 3.0
        return replace(state, effort=effort)

    monkeypatch.setattr(station.robot, 'state', with_torque)
    target = station.read().T_world_control.copy()
    target[0, 3] += 0.2
    receipt = station.move_pose(target)
    assert not receipt.accepted and receipt.reason == 'contact_detected'
    assert receipt.diagnostics['contact']['joint'] == 'joint2'
    assert receipt.diagnostics['contact']['stopped'] is True
    station.close()


def test_the_fit_command_writes_a_loadable_calibration(tmp_path):
    from robot_toolkit.cli import main

    rng = np.random.default_rng(3)
    model = ContactModel(URDF, JOINTS)
    q, qd, effort = _free_motion(model, np.tile([1.05, 0.1, 0.2, 0.02], (6, 1)), rng)
    samples = tmp_path / 'samples.npz'
    np.savez(samples, t=np.arange(len(q)) * 0.02, q=q, qd=qd, effort=effort)
    out = tmp_path / 'contact.json'
    assert main(['calib-contact', 'fit', str(samples), '--out', str(out), '--fixed', 'gripper_joint1=0.038']) == 0
    loaded = ContactModel.load(out)
    assert loaded.fixed_joints == {'gripper_joint1': 0.038}
    assert loaded.check(q[5], qd[5], effort[5], baseline=loaded.residual(q[0], qd[0], effort[0])) is None


def test_an_arm_resting_where_the_model_is_off_can_still_move(monkeypatch):
    # run3: a constant 1 N·m model offset at rest stopped every motion before it began.
    from .station_support import make_station

    station = make_station()
    rng = np.random.default_rng(4)
    model = ContactModel(URDF, JOINTS)
    model.fit(*_free_motion(model, np.tile([1., 0., 0., 0.], (6, 1)), rng))
    station.contact_model = model
    inner = station.robot.state

    def offset():
        state = inner()
        effort = model.predict(state.q, np.zeros(6))
        effort[3] += 5 * model.thresholds[3]
        return replace(state, effort=effort)

    monkeypatch.setattr(station.robot, 'state', offset)
    target = station.read().T_world_control.copy()
    target[0, 3] += 0.05
    receipt = station.move_pose(target)
    assert receipt.reason != 'contact_detected'
    station.close()


def test_leaving_a_contact_the_motion_started_in_does_not_trip():
    rng = np.random.default_rng(5)
    model = ContactModel(URDF, JOINTS)
    q, qd, effort = _free_motion(model, np.tile([1., 0., 0., 0.], (6, 1)), rng)
    model.fit(q, qd, effort)
    pressing = effort[1].copy()
    pressing[2] += 5 * model.thresholds[2]           # the fingers rest on the table
    start = model.residual(q[1], qd[1], pressing)
    assert model.check(q[1], qd[1], effort[1], baseline=start) is None          # lifting off
    harder = pressing.copy()
    harder[2] += 2 * model.thresholds[2]
    assert model.check(q[1], qd[1], harder, baseline=start)['joint'] == 'joint3'  # pushing on


def test_contact_options_relax_the_fitted_thresholds(tmp_path):
    import json
    from robot_toolkit.agent.options import AgentOptions
    from robot_toolkit.agent.station import Station
    from robot_toolkit.errors import ConfigurationError
    from .station_support import make_station

    rng = np.random.default_rng(6)
    model = ContactModel(URDF, JOINTS)
    model.fit(*_free_motion(model, np.tile([1., 0., 0., 0.], (6, 1)), rng))
    path = tmp_path / 'contact.json'
    path.write_text(json.dumps(model.to_dict()))
    base = make_station()

    def build(options):
        return Station(base.platform, AgentOptions(contact_calibration=str(path), contact_options=options))

    relaxed = build({'scale': 2.0, 'min_threshold_nm': 0.6, 'consecutive': 5})
    np.testing.assert_allclose(relaxed.contact_model.thresholds,
                               np.maximum(2 * model.thresholds, 0.6), atol=1e-3)
    assert relaxed._contact_watch().consecutive == 5
    assert relaxed._contact_policy_max_nm is None
    capped = build({'scale': 2.0, 'min_threshold_nm': 0.6, 'consecutive': 5,
                    'policy_max_threshold_nm': [1.5] * 6})
    np.testing.assert_allclose(capped._contact_policy_max_nm, [1.5] * 6)
    with pytest.raises(ConfigurationError):
        build({'policy_max_threshold_nm': [1.5] * 5})
    with pytest.raises(ConfigurationError):
        build({'policy_max_threshold_nm': [-1.0] + [1.5] * 5})
    with pytest.raises(ConfigurationError):
        build({'sensitivity': 1})
    base.close()


def test_a_motion_reports_pressure_below_the_stop_line(monkeypatch):
    from .station_support import make_station

    station = make_station()
    rng = np.random.default_rng(7)
    model = ContactModel(URDF, JOINTS)
    model.fit(*_free_motion(model, np.tile([1., 0., 0., 0.], (6, 1)), rng))
    station.contact_model = model
    inner = station.robot.state
    calls = {'n': 0}

    def leaning():
        state = inner()
        calls['n'] += 1
        effort = model.predict(state.q, np.zeros(6))
        if calls['n'] > 10:                       # pushing at 60 % of the stop line
            effort[1] += 0.6 * model.thresholds[1]
        return replace(state, effort=effort)

    monkeypatch.setattr(station.robot, 'state', leaning)
    target = station.read().T_world_control.copy()
    target[0, 3] += 0.2
    receipt = station.move_pose(target)
    assert receipt.reason != 'contact_detected'
    pressure = receipt.diagnostics['contact']
    assert pressure['joint'] == 'joint2' and pressure['stopped'] is False
    assert pressure['ratio'] == pytest.approx(0.6, abs=0.05)
    station.close()


def test_repeated_motions_cannot_push_harder_after_a_contact_stop(monkeypatch):
    # run_hard3: each retry restarted from the pressing state and pushed one threshold further.
    from .station_support import make_station

    station = make_station()
    rng = np.random.default_rng(8)
    model = ContactModel(URDF, JOINTS)
    model.fit(*_free_motion(model, np.tile([1., 0., 0., 0.], (6, 1)), rng))
    station.contact_model = model
    inner = station.robot.state
    start = station.read().T_world_control.copy()
    wall = float(inner().tcp[0]) + 0.05
    stiffness = model.thresholds[2] / 0.01           # one threshold per centimetre into the wall

    def pressing():
        state = inner()
        effort = model.predict(state.q, np.zeros(6))
        effort[2] += stiffness * max(0., float(state.tcp[0]) - wall)
        return replace(state, effort=effort)

    monkeypatch.setattr(station.robot, 'state', pressing)

    def move(dx):
        target = start.copy()
        target[0, 3] += dx
        receipt = station.move_pose(target)
        return receipt, float(inner().tcp[0]) - wall

    first, depth = move(0.2)
    assert first.reason == 'contact_detected' and depth > 0.005
    from robot_toolkit.agent import Rejected
    for _ in range(8):                                # a client retrying the same push (run_hard3)
        with pytest.raises(Rejected, match='contact_in_path'):
            move(0.25)
    assert float(inner().tcp[0]) - wall == pytest.approx(depth, abs=1e-4)   # refused: no deeper
    back, _ = move(0.0)                               # backing off the wall is allowed
    assert back.reason != 'contact_detected'
    station.close()


def test_reload_applies_live_options_and_rejects_a_bad_edit(tmp_path):
    import json
    from robot_toolkit.agent.station import Station
    from robot_toolkit.errors import ConfigurationError

    root = Path(__file__).resolve().parents[1] / 'configs' / 'tasks' / 'piper_agent.json'
    config = json.loads(root.read_text())
    calibration = Path(__file__).resolve().parents[1] / 'configs' / 'calibration'
    config['agent']['contact_calibration'] = str(calibration / 'piper_x_contact.json')
    config['agent']['calibration_paths'] = [str(calibration / 'piper_x_wrist_d435.json')]
    camera = config['robot']['limits']['obstacles']['attached'][0]
    camera['camera_calibration'] = str(calibration / 'piper_x_wrist_d435.json')
    path = tmp_path / 'task.json'
    path.write_text(json.dumps(config))
    station = Station.from_task(str(path), mock=True)
    before = station.contact_model.thresholds.copy()

    config['agent']['contact_options']['scale'] = 2.0
    config['agent']['position_tolerance_m'] = 0.008
    config['agent']['recording'] = {}                  # recorder threads: restart only
    path.write_text(json.dumps(config))
    report = station.reload_options()
    assert set(report['applied']) == {'contact_options', 'position_tolerance_m'}
    assert report['needs_restart'] == ['recording']
    assert station.options.position_tolerance_m == 0.008
    assert np.all(station.contact_model.thresholds >= before)

    config['agent']['move_options'] = {'speed': -1.0}
    path.write_text(json.dumps(config))
    with pytest.raises(ConfigurationError):
        station.reload_options()
    assert station.speed > 0 and station.options.move_options != {'speed': -1.0}
    station.close()


def test_rnea_model_matches_gravity_at_rest_and_payload_adds_load():
    rnea = ContactModel(URDF, JOINTS, fixed_joints=FIXED, dynamics='rnea')
    gravity = ContactModel(URDF, JOINTS, fixed_joints=FIXED)
    zero = np.zeros(6)
    np.testing.assert_allclose(rnea.dynamics_torque(HOME_Q, zero, zero), gravity.gravity(HOME_Q),
                               atol=1e-9)
    loaded = ContactModel(URDF, JOINTS, fixed_joints=FIXED, dynamics='rnea', payload=PADDLE)
    change = loaded.gravity(HOME_Q) - rnea.gravity(HOME_Q)
    assert np.linalg.norm(change) > 0.1               # 0.09 kg paddle at 0.22 m on link6
    with pytest.raises(ValueError):
        ContactModel(URDF, JOINTS, dynamics='rnea', payload=[{'link': 'link6', 'mass_kg': -1.0}])
    with pytest.raises(ValueError):
        ContactModel(URDF, JOINTS, dynamics='unknown')


def test_rnea_fit_removes_inertial_torque_on_fast_motion():
    _, q, qd, qdd = _fast_trajectory()
    truth = np.tile([1.1, 0.15, 0.3, 0.05], (6, 1))
    rnea = ContactModel(URDF, JOINTS, fixed_joints=FIXED, dynamics='rnea', payload=PADDLE)
    rng = np.random.default_rng(10)
    effort = _synthetic_effort(rnea, q, qd, qdd, truth, rng, 0.02)
    report = rnea.fit(q, qd, effort, qdd=qdd)
    assert all(row['residual_rms_nm'] < 0.03 for row in report.values())
    assert report['joint3']['k'] == pytest.approx(1.1, abs=0.05)
    residuals = np.array([rnea.residual(a, b, c, d) for a, b, c, d in zip(q, qd, effort, qdd)])
    assert np.max(np.abs(residuals)) < 0.12

    # The quasi-static model cannot explain the inertial torque of the same fast motion.
    gravity = ContactModel(URDF, JOINTS, fixed_joints=FIXED, payload=PADDLE)
    gravity.fit(q, qd, effort)
    static_residuals = np.array([gravity.residual(a, b, c) for a, b, c in zip(q, qd, effort)])
    assert np.max(np.abs(static_residuals)) > 1.0
    assert np.sqrt(np.mean(static_residuals ** 2)) > 5 * np.sqrt(np.mean(residuals ** 2))


def test_acceleration_estimator_tracks_fast_motion_with_bounded_lag():
    peak = 0.15 * (2 * np.pi * 1.5) ** 2
    for rate in (100.0, 70.0):
        t = np.arange(0.0, 1.2, 1.0 / rate)
        omega = 2 * np.pi * 1.5
        q = HOME_Q[None, :] + (0.15 * np.sin(omega * t))[:, None] * np.ones(6)
        qdd = (-0.15 * omega * omega * np.sin(omega * t))[:, None] * np.ones(6)
        estimator = AccelerationEstimator(window_s=0.05)
        estimates = np.array([estimator.update(a, b) for a, b in zip(t, q)])
        start = int(0.2 * rate)
        error = np.sqrt(np.mean((estimates[start:, 2] - qdd[start:, 2]) ** 2))
        assert error < 0.25 * peak
        assert np.max(np.abs(estimates[start:, 2])) <= 1.1 * peak
        assert 0.02 <= estimator.lag_s() <= 0.03
        np.testing.assert_allclose(estimator.update(t[-1], q[-1]), estimates[-1])  # duplicate t
        np.testing.assert_allclose(estimator.update(t[-1] + 1.0, q[-1]), 0.0, atol=1e-9)
        centred = offline_acceleration(t, q, window_s=0.05)
        error = np.sqrt(np.mean((centred[start:-5, 2] - qdd[start:-5, 2]) ** 2))
        assert error < 0.1 * peak


class _TrajectoryArm:
    """Replays pre-generated (t, q, qd, effort) samples as a robot state stream."""

    def __init__(self, samples):
        self.samples, self.index = samples, 0

    def state(self):
        from robot_toolkit.robot.base import RobotState
        sample = self.samples[min(self.index, len(self.samples) - 1)]
        self.index += 1
        return RobotState(t=float(sample['t']), q=sample['q'], qd=sample['qd'], effort=sample['effort'])


def test_contact_monitor_does_not_false_stop_fast_motion_with_rnea():
    import time as _time

    t, q, qd, qdd = _fast_trajectory(duration=1.4)
    truth = np.tile([1.1, 0.15, 0.3, 0.05], (6, 1))
    true_model = ContactModel(URDF, JOINTS, fixed_joints=FIXED, dynamics='rnea')
    effort = _synthetic_effort(true_model, q, qd, qdd, truth)
    thresholds = np.array([2.5, 4.5, 3.5, 1.0, 0.6, 0.6])
    rnea = ContactModel(URDF, JOINTS, fixed_joints=FIXED, dynamics='rnea',
                        parameters=truth, thresholds=thresholds)
    gravity = ContactModel(URDF, JOINTS, fixed_joints=FIXED,
                           parameters=truth, thresholds=thresholds)

    # Offline: the same causal estimator the monitor uses.
    estimator = AccelerationEstimator(window_s=0.05)
    rnea_residuals, gravity_residuals = [], []
    for ti, qi, qdi, ei in zip(t, q, qd, effort):
        rnea_residuals.append(rnea.residual(qi, qdi, ei, estimator.update(ti, qi)))
        gravity_residuals.append(gravity.residual(qi, qdi, ei))
    rnea_residuals = np.array(rnea_residuals)
    gravity_residuals = np.array(gravity_residuals)
    base_r = rnea_residuals[0]
    base_g = gravity_residuals[0]
    rnea_ratio = np.maximum(np.abs(rnea_residuals) - np.abs(base_r), 0.0) / thresholds
    gravity_ratio = np.maximum(np.abs(gravity_residuals) - np.abs(base_g), 0.0) / thresholds
    assert rnea_ratio.max() < 0.8
    assert gravity_ratio.max() > 1.0

    samples = [{'t': float(ti), 'q': qi, 'qd': qdi, 'effort': ei}
               for ti, qi, qdi, ei in zip(t, q, qd, effort)]
    arm = _TrajectoryArm(samples)
    hits = []
    with ContactMonitor(rnea, arm, hits.append, rate_hz=1000, consecutive=3,
                        accel_filter={'window_s': 0.05}) as monitor:
        deadline = _time.monotonic() + 2.0
        while arm.index < len(samples) - 5 and _time.monotonic() < deadline:
            _time.sleep(0.002)
        _time.sleep(0.02)
        peak = monitor.peak
    assert hits == []
    assert peak is not None and peak['ratio'] < 1.0


def test_contact_options_select_rnea_payload_and_accel_filter(tmp_path):
    import json

    from robot_toolkit.agent.options import AgentOptions
    from robot_toolkit.agent.station import Station
    from robot_toolkit.errors import ConfigurationError
    from .station_support import make_station

    rng = np.random.default_rng(11)
    model = ContactModel(URDF, JOINTS, fixed_joints=FIXED)
    model.fit(*_free_motion(model, np.tile([1., 0., 0., 0.], (6, 1)), rng))
    path = tmp_path / 'contact.json'
    path.write_text(json.dumps(model.to_dict()))
    base = make_station()

    def build(options):
        return Station(base.platform, AgentOptions(contact_calibration=str(path), contact_options=options))

    station = build({'dynamics': 'rnea', 'payload': PADDLE,
                     'accel_filter': {'window_s': 0.04, 'cutoff_hz': 8.0}})
    assert station.contact_model.dynamics == 'rnea'
    assert station.contact_model.payload[0]['mass_kg'] == pytest.approx(0.09)
    monitor = station._contact_watch()
    assert monitor._accel is not None
    assert monitor._accel.window_s == pytest.approx(0.04)
    assert monitor._accel.cutoff_hz == pytest.approx(8.0)
    assert station.contact_status()['dynamics'] == 'rnea'
    default = build({})
    assert default.contact_model.dynamics == 'gravity'
    assert default._contact_watch()._accel is None
    for bad in ({'dynamics': 'inertial'},
                {'accel_filter': {'window_s': 0.0}},
                {'accel_filter': {'foo': 1}},
                {'payload': [{'link': 'missing_link', 'mass_kg': 0.1}]},
                {'payload': [{'link': 'link6', 'mass_kg': -1.0}]}):
        with pytest.raises(ConfigurationError):
            build(bad)
    station.close()
    default.close()
    base.close()


def test_rnea_calibration_reloads_and_cli_fits_with_payload(tmp_path):
    import json

    t, q, qd, qdd = _fast_trajectory(rate=100.0, duration=1.4)
    truth = np.tile([1.1, 0.15, 0.3, 0.05], (6, 1))
    rnea = ContactModel(URDF, JOINTS, fixed_joints=FIXED, dynamics='rnea', payload=PADDLE)
    effort = _synthetic_effort(rnea, q, qd, qdd, truth, np.random.default_rng(12), 0.01)
    report = rnea.fit(q, qd, effort, qdd=qdd)
    assert all(row['residual_rms_nm'] < 0.03 for row in report.values())
    path = tmp_path / 'contact_rnea.json'
    path.write_text(json.dumps(rnea.to_dict()))
    again = ContactModel.load(path)
    assert again.dynamics == 'rnea' and again.payload == rnea.payload
    probe = (q[40], qd[40], qdd[40])
    np.testing.assert_allclose(again.predict(*probe), rnea.predict(*probe), atol=1e-4)

    samples = tmp_path / 'samples.npz'
    np.savez(samples, t=t, q=q, qd=qd, effort=effort)
    out = tmp_path / 'fit.json'
    from robot_toolkit.cli import main
    assert main(['calib-contact', 'fit', str(samples), '--out', str(out), '--dynamics', 'rnea',
                 '--payload', json.dumps(PADDLE[0]),
                 '--fixed', 'gripper_joint1=0.038', 'gripper_joint2=-0.038']) == 0
    loaded = ContactModel.load(out)
    assert loaded.dynamics == 'rnea' and loaded.payload[0]['mass_kg'] == pytest.approx(0.09)
    residuals = np.array([loaded.residual(a, b, c, d) for a, b, c, d in zip(q, qd, effort, qdd)])
    assert np.sqrt(np.mean(residuals[10:-10] ** 2)) < 0.1
