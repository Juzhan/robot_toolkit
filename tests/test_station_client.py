"""The standalone station client (stdlib + NumPy) against a served mock station."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from robot_toolkit.agent.remote import build_server

from .station_support import make_station

SOURCE = Path(__file__).resolve().parents[1] / 'agent' / 'station_client.py'


@pytest.fixture
def client():
    spec = importlib.util.spec_from_file_location('standalone_station_client', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    station = make_station()
    server = build_server(station, 'token')
    host, port = server.start('127.0.0.1', 0)
    remote = module.StationClient(f'http://{host}:{port}', token='token')
    yield module, remote, station
    remote.close()
    server.stop()
    station.close()


def test_the_file_needs_no_robot_toolkit_import():
    text = SOURCE.read_text(encoding='utf-8')
    assert not [line for line in text.splitlines()
                if line.startswith(('import ', 'from ')) and 'robot_toolkit' in line]


def test_standalone_client_observes_moves_and_reuses_one_connection(client):
    module, remote, _ = client
    assert remote.describe()['cameras']
    state = remote.read()
    connection = remote._connection
    frames = remote.capture(['scene'])
    assert frames['scene']['rgb'].dtype == np.uint8 and frames['scene']['depth_m'].dtype == np.float32
    assert remote._connection is connection                   # kept alive across calls
    target = np.asarray(state['T_world_control'], float).copy()
    target[0, 3] += 0.02
    receipt = remote.move_pose(target, gripper=0.0)
    assert receipt['accepted'] and receipt['outcome'] == 'completed'
    with pytest.raises(module.StationError) as refused:
        remote.servo_target(joints=state['q'])
    assert refused.value.kind == 'Rejected'
    remote.servo_start(rate_hz=50.0, max_speed_rad_s=0.5)
    sample = remote.servo_target(joints=remote.read()['q'])
    assert set(sample) >= {'q', 'position_m', 'tracking_rad', 'holding', 'active'} and sample['active']
    assert remote.servo_stop()['reason'] == 'stopped'
    assert 'predicates' in remote.task('catalogue')


def test_precomputed_path_timing_is_per_call(client):
    module, remote, station = client
    q = remote.read()['q']
    path = np.stack([q + .01, q + .02])
    with pytest.raises(module.StationError, match='length'):
        remote.move_joints(path, segment_lengths=[.01])
    np.testing.assert_allclose(station.read().q, q)
    assert remote.move_joints(path, segment_lengths=[.01, .01])['accepted']
    assert remote.move_joints(q)['accepted']


def test_axis_sync_is_opt_in_and_rechecks_adjusted_path(client, monkeypatch):
    from robot_toolkit.errors import SafetyViolation
    module, remote, station = client
    q = remote.read()['q']
    target = q + .02
    with pytest.raises(module.StationError, match='unavailable'):
        remote.move_joints(target, axis_sync=True)
    calls = []
    def adjust(path, dt, speed, accel):
        calls.append(path.copy())
        altered = path.copy()
        altered[1, 0] = 1000.
        return altered

    def guard(start, end):
        if end[0] > 1.:
            raise SafetyViolation('workspace limit')

    monkeypatch.setattr(station.robot, 'check_workspace_path', guard, raising=False)
    monkeypatch.setattr(station.robot, 'synchronize_joint_path', adjust, raising=False)
    with pytest.raises(module.StationError, match='limit'):
        remote.move_joints(target, axis_sync=True)
    np.testing.assert_allclose(station.read().q, q)
    assert remote.move_joints(target)['accepted'] and len(calls) == 1


def test_axis_sync_receipt_is_scoped_to_one_motion(client, monkeypatch):
    from robot_toolkit.robot.agx_piper import piper_axis_sync
    _, remote, station = client
    monkeypatch.setattr(station.robot, 'synchronize_joint_path', piper_axis_sync, raising=False)
    start = remote.read()['q']
    goal = start + np.array([0., .15, .075, .01, -.02, .005])
    result = remote.move_joints(goal, speed=.25, accel=.5, axis_sync=True)
    assert result['outcome'] == 'completed'
    assert max(result['diagnostics']['axis_sync_max_offset_rad']) > 0
    result = remote.move_joints(start, speed=.25, accel=.5)
    assert 'axis_sync_max_offset_rad' not in result['diagnostics']


def test_axis_sync_automatic_and_explicit_opt_out(client, monkeypatch):
    _, remote, station = client
    robot = station.robot
    monkeypatch.setattr(robot, 'prefers_axis_sync', True, raising=False)
    monkeypatch.setattr(robot, 'station_axis_sync', True, raising=False)
    monkeypatch.setattr(robot, 'collision', object(), raising=False)
    monkeypatch.setattr(robot, 'synchronize_joint_path', lambda q, *args: q + .002 * np.sin(np.linspace(0, np.pi, len(q)))[:, None], raising=False)
    start = remote.read()['q']
    target = start + [.02, .05, 0, 0, 0, 0]
    def move(goal, **kw):
        here = remote.read()['q']
        return remote.move_joints([(goal + here) / 2, goal], **kw)['diagnostics']

    assert move(target)['axis_sync_period_s'] == .01
    assert 'axis_sync_period_s' not in move(start, axis_sync=False)
    assert 'axis_sync_period_s' not in move(start + [.02, 0, 0, 0, 0, 0])

    def unavailable(*args):
        raise ValueError('outside calibration')

    monkeypatch.setattr(robot, 'synchronize_joint_path', unavailable)
    assert move(target + [.01, 0, 0, 0, 0, 0])['axis_sync_skipped'] == 'outside calibration'


def test_scaled_path_uses_existing_checks_and_never_speeds_up(client):
    module, remote, station = client
    start = remote.read()['q']
    path = [start + .01, start]
    for value in (0, -1, 17, .5, True):
        with pytest.raises(module.StationError, match='slowdown'):
            remote.move_joints(path, slowdown=value)
    with pytest.raises(module.StationError, match='multi-waypoint'):
        remote.move_joints(start, slowdown=3)
    normal = remote.move_joints(path)['diagnostics']
    scaled = remote.move_joints(path, slowdown=3)['diagnostics']
    assert scaled['slowdown'] == 3
    assert scaled['execution']['samples'] == 3 * (normal['execution']['samples'] - 1) + 1


def test_servo_start_forwards_contact_threshold_override_and_restores(client):
    _, remote, station = client
    from robot_toolkit.control.contact import ContactModel

    station.contact_model = ContactModel(None, [f'j{i}' for i in range(6)], np.zeros((6, 4)),
                                         np.full(6, 2.0), signal='external_effort')
    station._contact_policy_max_nm = np.array([3.0, 4.0, 5.0, 2.5, 1.5, 1.5])
    expected = [3.0, 4.0, 5.0, 2.5, 1.5, 1.5]
    report = remote.servo_start(max_speed_rad_s=0.5,
                                contact_min_threshold_nm=[9.0, 4.0, 5.0, 2.5, 1.5, 1.5])
    assert report['contact_thresholds_nm'] == pytest.approx(expected)
    stopped = remote.servo_stop()
    assert stopped['contact_thresholds_nm'] == pytest.approx(expected)
    np.testing.assert_allclose(station.contact_model.thresholds, 2.0)
