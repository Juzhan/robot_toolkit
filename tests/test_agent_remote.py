import dataclasses
import threading
import time

import numpy as np
import pytest

from robot_toolkit.agent import Rejected, RemoteStation, Station
from robot_toolkit.agent.remote import build_server
from robot_toolkit.agent_rpc.client import RpcError, make_client

from .station_support import make_station

TOKEN = 'test-token'


@pytest.fixture
def served():
    station = make_station()
    server = build_server(station, TOKEN)
    host, port = server.start('127.0.0.1', 0)
    remote = RemoteStation(f'http://{host}:{port}', token=TOKEN).open(execute=True)
    yield station, remote, f'http://{host}:{port}'
    remote.close()
    server.stop()
    station.close()


def test_remote_station_matches_local_calls(served):
    station, remote, _ = served
    state = remote.read()
    np.testing.assert_allclose(state.T_world_control, station.read().T_world_control)
    assert remote.cameras.names == ('scene', 'wrist')
    frames = remote.capture()
    assert frames['scene'].rgb.shape == (24, 32, 3) and frames['scene'].depth_m.dtype == np.float32
    np.testing.assert_allclose(frames['scene'].T_world_optical, station.capture()['scene'].T_world_optical)
    target = state.T_world_control.copy()
    target[0, 3] += 0.05
    receipt = remote.move_pose(target, gripper=0.0)
    assert receipt.accepted and receipt.outcome == 'completed'
    np.testing.assert_allclose(receipt.state.T_world_control[:3, 3], target[:3, 3], atol=1e-3)
    assert remote.options.T_world_base == station.options.T_world_base


def test_refusals_keep_their_type_and_wrong_token_is_refused(served, monkeypatch):
    station, remote, url = served
    monkeypatch.setattr(station.robot, 'inverse_kinematics', lambda pose, seed=None: None)
    with pytest.raises(Rejected):
        remote.move_pose(remote.read().T_world_control)
    with pytest.raises(RpcError, match='token'):
        make_client(url, token='wrong').call('station.read')


def test_stop_interrupts_a_move_in_progress(served, monkeypatch):
    station, remote, _ = served
    real = station._stream

    def slow(path, *rest):
        result = real(path[:1])
        deadline = time.monotonic() + 5.0
        while not station._abort.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        return {**result, 'ok': False, 'reason': 'aborted', 'servo_commands': 5}

    monkeypatch.setattr(station, '_stream', slow)
    target = remote.read().T_world_control.copy()
    target[0, 3] += 0.02
    result = {}
    worker = threading.Thread(target=lambda: result.update(receipt=remote.move_pose(target)))
    worker.start()
    time.sleep(0.2)
    started = time.monotonic()
    remote.stop()
    worker.join(timeout=5.0)
    assert time.monotonic() - started < 3.0
    receipt = result['receipt']
    assert receipt.outcome == 'partial' and receipt.stop_confirmed and not receipt.requires_operator


def test_nudge_uses_the_served_station(served, monkeypatch, capsys):
    from robot_toolkit.cli import main

    station, _, url = served
    start = station.read().T_world_control.copy()
    monkeypatch.setenv('ROBOT_STATION_TOKEN', TOKEN)
    assert main(['nudge', 'ur5e_agent', '3', '0', '0', '--station-url', url]) == 2
    assert main(['nudge', 'ur5e_agent', '3', '0', '0', '--station-url', url, '--yes']) == 0
    assert 'outcome=completed' in capsys.readouterr().out
    assert station.read().T_world_control[0, 3] - start[0, 3] == pytest.approx(0.03, abs=1e-3)
    monkeypatch.setenv('ROBOT_STATION_URL', url)
    assert main(['nudge', 'ur5e_agent', '0', '0', '0', '--yes']) == 0
    monkeypatch.setenv('ROBOT_STATION_URL', 'http://0.0.0.0:' + url.rsplit(':', 1)[1])
    assert main(['nudge', 'ur5e_agent', '0', '0', '0', '--yes']) == 0
    assert main(['nudge', 'ur5e_agent', '0', '0', '1', '--mock']) != 0


def test_planning_primitives_work_over_http(served):
    station, remote, _ = served
    limits = remote.joint_limits()
    assert set(limits) == {'lower', 'upper', 'margin_rad'}
    q = remote.read().q
    pose = remote.control_pose(q)
    np.testing.assert_allclose(pose[:3, 3], station.control_pose(q)[:3, 3])
    solved = remote.solve(pose, seed=q)
    np.testing.assert_allclose(solved, q, atol=1e-6)
    assert remote.check_joint_path([q, solved])['samples'] == 2
    receipt = remote.move_joints(np.stack([q + 0.01, q + 0.02]))
    assert receipt.accepted
    np.testing.assert_allclose(remote.read().q, q + 0.02, atol=0.02)
    receipt = remote.move_joints(solved)
    assert receipt.accepted
    assert remote.prepare() is True


def test_station_refuses_a_speed_above_the_robot_limit(served):
    from robot_toolkit.errors import ConfigurationError
    from robot_toolkit.robot import SafeRobot
    from robot_toolkit.runtime.robot_platform import RobotPlatform
    from robot_toolkit.safety.limits import JointLimits, SafetyGuard

    station, _, _ = served
    safe = SafeRobot(station.robot, SafetyGuard(JointLimits.symmetric(6, max_velocity=1.5)))
    options = dataclasses.replace(station.options, move_options={'speed': 2.0, 'accel': 1.0})
    with pytest.raises(ConfigurationError, match='max_velocity'):
        Station(RobotPlatform(safe), options)
    options = dataclasses.replace(station.options, move_options={'speed': 1.5, 'accel': 1.0})
    assert Station(RobotPlatform(safe), options).speed == 1.5


def test_remote_station_exposes_the_local_station_surface(served):
    missing = {name for name in dir(Station) if not name.startswith('_')
               and callable(getattr(Station, name))
               and not isinstance(Station.__dict__.get(name), classmethod)
               and not hasattr(RemoteStation, name)}
    assert missing == set(), f'RemoteStation lacks {sorted(missing)}'


def test_velocity_rpc_is_supported_by_both_clients(served):
    from robot_toolkit.agent.station_client import StationClient, StationError

    station, remote, url = served
    for client in (remote, StationClient(url, token=TOKEN)):
        try:
            result = client.servo_start(mode='velocity', max_accel_rad_s2=4., max_jerk_rad_s3=30.)
            assert result['mode'] == 'velocity'
            token = station._servo.observe(time.perf_counter() - .001)
            assert client.servo_velocity(np.zeros(6), token)['active']
            with pytest.raises((Rejected, StationError), match='consumed'):
                client.servo_velocity(np.zeros(6), token)
            with pytest.raises((Rejected, StationError), match='eye-in-hand'):
                client.servo_observe('scene')
        finally:
            assert client.servo_stop()['stop_confirmed']
            if client is not remote:
                client.close()


def test_capture_fresh_waits_for_a_new_frame(served):
    _, remote, _ = served
    first = remote.capture_fresh(['scene'], timeout_s=2.0)
    second = remote.capture_fresh(['scene'], timeout_s=2.0)
    assert second['scene'].t != first['scene'].t
    assert second['scene'].depth_m.dtype == np.float32
    warmed = remote.capture_fresh(['scene'], timeout_s=2.0, warmup=2)
    assert warmed['scene'].rgb.shape == (24, 32, 3)


def test_tasks_are_named_or_inline_and_the_catalogue_is_served(served):
    _, _, url = served
    client = make_client(url, token=TOKEN)
    catalogue = client.call('task.catalogue')
    assert 'in' in catalogue['predicates'] and 'red' in catalogue['objects']
    named = client.call('task.scene_task', args=('stack_red_on_green',))
    assert named['identity'] == 'stack_red_on_green' and named['goal'] == {'on': ['red', 'green']}
    inline = {'instruction': 'red near blue', 'objects': {'red': {'query': 'red cube'},
                                                         'blue': {'query': 'blue cube'}},
              'goal': {'near': ['red', 'blue', 0.06]}}
    assert client.call('task.scene_task', args=(inline,))['identity'].startswith('inline-')
    with pytest.raises(RpcError, match='undeclared'):
        client.call('task.scene_task', args=({**inline, 'goal': {'on': ['red', 'green']}},))
    client.close()


def test_station_check_reports_a_ready_station_and_a_blocked_one(served, monkeypatch, capsys):
    from argparse import Namespace

    from robot_toolkit.cli import cmd_station_check

    station, _, url = served
    monkeypatch.setenv('ROBOT_STATION_TOKEN', TOKEN)
    before = station.read().q.copy()
    assert cmd_station_check(Namespace(task=None, url=url)) == 0
    assert '4/4 ready' in capsys.readouterr().out
    station.blocked = 'operator'
    assert cmd_station_check(Namespace(task=None, url=url)) == 1
    assert 'blocked=operator' in capsys.readouterr().out
    np.testing.assert_allclose(station.read().q, before)          # the check moved nothing


def test_remote_station_resolves_camera_roles_like_the_local_one(served):
    station, remote, _ = served
    assert remote.camera_for('scene') == station.camera_for('scene') == 'scene'
    with pytest.raises(Rejected):
        remote.camera_for('wrist')
