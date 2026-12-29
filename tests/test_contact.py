from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('pydrake')

from robot_toolkit.control.contact import ContactModel  # noqa: E402

URDF = Path(__file__).resolve().parents[1] / 'assets' / 'piperx_assets' / 'assets' / 'piper_x.urdf'
JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']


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
