"""Pipelined actions, straight-line and relative moves, per-command speed and batch reachability."""

import time

import numpy as np
import pytest

from robot_toolkit.agent import Rejected, RemoteStation
from robot_toolkit.agent.remote import build_server

from .station_support import make_station

TOKEN = 'test-token'


def shifted(T, dx=0.0, dy=0.0, dz=0.0):
    T = np.array(T, float)
    T[:3, 3] += [dx, dy, dz]
    return T


def wait_for(station, kind='action', count=1, timeout=10.0):
    deadline, events = time.monotonic() + timeout, []
    while time.monotonic() < deadline:
        events = [event for event in station.actions.events(0, timeout=0.5)['events'] if event['type'] == kind]
        if len(events) >= count:
            return events
    raise AssertionError(f'expected {count} {kind} events, got {events}')


def recorded_commands(station):
    sent = []
    servo_j = station.robot.servo_j
    station.robot.servo_j = lambda q, dt: (sent.append(np.asarray(q, float).copy()), servo_j(q, dt))[1]
    return sent


def test_move_line_keeps_the_control_point_on_the_segment():
    station = make_station()
    sent = recorded_commands(station)
    start = station.read().T_world_control
    goal = shifted(start, 0.06, 0.03, -0.02)
    receipt = station.move_line(goal)
    assert receipt.accepted and receipt.outcome == 'completed'
    # Joints are the TCP pose in this mock: every command lies on the start-goal segment.
    base = np.linalg.inv(station.T_world_base)
    points = np.array([(station.T_world_base @ np.r_[q[:3], 1.0])[:3] for q in sent])
    a, b = start[:3, 3], goal[:3, 3]
    direction = (b - a) / np.linalg.norm(b - a)
    off_line = np.linalg.norm(np.cross(points - a, direction), axis=1)
    assert len(points) > 10 and off_line.max() < 1e-3
    assert base is not None
    station.close()


def test_nudge_moves_in_world_or_tool_axes_and_rejects_bad_input():
    station = make_station()
    before = station.read().T_world_control
    assert station.nudge([0, 0, 0.02]).outcome == 'completed'
    np.testing.assert_allclose(station.read().T_world_control[:3, 3], before[:3, 3] + [0, 0, 0.02], atol=1e-3)
    pose = station.read().T_world_control
    station.nudge([0.01, 0, 0], frame='tool')
    np.testing.assert_allclose(station.read().T_world_control[:3, 3], pose[:3, 3] + pose[:3, 0] * 0.01, atol=1e-3)
    with pytest.raises(Rejected):
        station.nudge([0, 0, np.nan])
    with pytest.raises(Rejected):
        station.nudge([0, 0, 0.01], frame='camera')
    station.close()


def test_command_speed_times_the_move_and_cannot_exceed_the_robot_limit():
    station = make_station()
    joints = station.read().q.copy()
    target = joints.copy()
    target[0] += 0.2
    slow = station._plan(joints, target[None], station._profile(0.1, None), straight=True)
    fast = station._plan(joints, target[None], station._profile(None, None), straight=True)
    assert len(slow) > len(fast)
    with pytest.raises(Rejected, match='limit'):
        station._profile(station.speed * 10, None)
    with pytest.raises(Rejected):
        station.move_joints(target, speed=-1.0)
    station.close()


def test_reachable_checks_many_targets_without_moving(monkeypatch):
    station = make_station()
    sent = recorded_commands(station)
    here = station.read().T_world_control
    solve = station.robot.inverse_kinematics
    monkeypatch.setattr(station.robot, 'inverse_kinematics',
                        lambda pose, seed=None: None if pose[2] < 0.25 else solve(pose, seed=seed))
    results = station.reachable([shifted(here, dx=0.03), shifted(here, dz=-0.2), shifted(here, dy=0.02)],
                                line=True)
    assert [entry['ok'] for entry in results] == [True, False, True]
    assert 'inverse-kinematics' in results[1]['why'] and results[0]['joints'] is not None
    assert results[0]['limit_margin_rad'] is not None and not sent
    station.close()


def test_actions_run_in_order_report_each_and_own_the_arm():
    station = make_station()
    here = station.read().T_world_control
    first = station.actions.queue({'name': 'over', 'steps': [{'op': 'move_pose', 'pose': shifted(here, 0.03)},
                                                             {'op': 'gripper', 'opening': 0.0}]})
    station.actions.queue({'name': 'down', 'steps': [{'op': 'nudge', 'delta_m': [0, 0, -0.02]},
                                                     {'op': 'wait', 'seconds': 0.05}]})
    assert first['queued'] == [1]
    with pytest.raises(Rejected, match='queued actions'):
        station.move_pose(here)                     # the queue is the one mover
    reports = wait_for(station, count=2)
    assert [(r['name'], r['status']) for r in reports] == [('over', 'done'), ('down', 'done')]
    assert [step['op'] for step in reports[0]['steps']] == ['move_pose', 'gripper']
    np.testing.assert_allclose(reports[1]['state']['control_position_m'], here[:3, 3] + [0.03, 0, -0.02],
                               atol=2e-3)
    assert station.move_pose(here).accepted        # idle again: direct commands work
    station.close()


def test_a_refused_step_ends_its_action_and_drops_the_queue(monkeypatch):
    station = make_station()
    here = station.read().T_world_control
    monkeypatch.setattr(station.robot, 'inverse_kinematics', lambda pose, seed=None: None)
    station.actions.queue([{'name': 'bad', 'steps': [{'op': 'move_pose', 'pose': shifted(here, 0.02)}]},
                           {'name': 'later', 'steps': [{'op': 'wait', 'seconds': 0.01}]}])
    report = wait_for(station)[0]
    assert report['status'] == 'error' and 'inverse-kinematics' in report['error']
    assert report['dropped'] == [2] and not station.actions.busy
    station.close()


def test_stop_replace_and_limits():
    station = make_station()
    with pytest.raises(ValueError, match='op'):
        station.actions.queue({'name': 'x', 'steps': [{'op': 'teleport'}]})
    with pytest.raises(ValueError, match='missing'):
        station.actions.queue({'name': 'x', 'steps': [{'op': 'move_line'}]})
    station.actions.queue([{'name': 'long', 'steps': [{'op': 'wait', 'seconds': 5}]},
                           {'name': 'a', 'steps': [{'op': 'wait', 'seconds': 0.01}]},
                           {'name': 'b', 'steps': [{'op': 'wait', 'seconds': 0.01}]}])
    time.sleep(0.1)
    replaced = station.actions.queue({'name': 'c', 'steps': [{'op': 'wait', 'seconds': 0.01}]}, replace_from=3)
    assert [entry['name'] for entry in replaced['waiting']] == ['a', 'c']
    station.actions.queue([{'name': 'd', 'steps': [{'op': 'wait', 'seconds': 0.01}]}])
    with pytest.raises(ValueError, match='at most'):
        station.actions.queue({'name': 'e', 'steps': [{'op': 'wait', 'seconds': 0.01}]})
    started = time.monotonic()
    station.stop()
    report = wait_for(station)[0]
    assert report['name'] == 'long' and report['status'] == 'stopped' and time.monotonic() - started < 2
    assert not station.actions.busy
    station.close()


def test_planned_end_and_reachable_from_the_queue_end():
    station = make_station()
    joints = station.read().q
    target = joints + np.r_[0.02, 0, 0, 0, 0, 0]
    station.actions.queue([{'name': 'hold', 'steps': [{'op': 'wait', 'seconds': 0.3}]},
                           {'name': 'go', 'steps': [{'op': 'move_joints', 'joints': target}]}])
    np.testing.assert_allclose(station.actions.planned_end(), target)
    here = station.control_pose(target)
    result = station.reachable([shifted(here, dz=0.01)], start='queue')[0]
    assert result['ok'] and result['joint_jump_rad'] == pytest.approx(0.01, abs=2e-3)
    wait_for(station, count=2)
    station.close()


def test_the_queue_is_served_and_long_polled_remotely():
    station = make_station()
    server = build_server(station, TOKEN)
    host, port = server.start('127.0.0.1', 0)
    remote = RemoteStation(f'http://{host}:{port}', token=TOKEN).open(execute=True)
    try:
        here = remote.read().T_world_control
        queued = remote.actions_queue({'name': 'remote', 'steps': [{'op': 'move_line', 'pose': shifted(here, 0.02),
                                                                    'speed': 0.2}]})
        assert queued['queued'] == [1]
        events = []
        deadline = time.monotonic() + 10
        while not events and time.monotonic() < deadline:
            events = remote.actions_events(0, timeout=2.0)['events']
        assert events[0]['status'] == 'done' and events[0]['steps'][0]['outcome'] == 'completed'
        assert remote.reachable([here])[0]['ok']
        assert remote.nudge([0, 0, 0.01]).outcome == 'completed'
    finally:
        remote.close()
        server.stop()
        station.close()


def test_cli_queues_and_every_call_carries_new_reports(tmp_path, monkeypatch, capsys):
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        'station_cli', Path(__file__).resolve().parents[1] / 'skills/robot-station/scripts/station_cli.py')
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    station = make_station()
    server = build_server(station, TOKEN)
    host, port = server.start('127.0.0.1', 0)
    url = f'http://{host}:{port}'
    monkeypatch.setenv('ROBOT_STATION_TOKEN', TOKEN)
    monkeypatch.setenv('STATION_CLI_STATE', str(tmp_path))

    def call(*args):
        cli.main(['--url', url, *args])
        return json.loads(capsys.readouterr().out)

    try:
        x, y, z = station.read().T_world_control[:3, 3]
        queued = call('queue', json.dumps({'name': 'step', 'steps': [{'op': 'move_line', 'to': [x + 0.02, y, z]}]}),
                      '--yes')
        assert queued['queued'] == [1]
        reports = call('events', '--wait', '5')['reports']
        assert reports and reports[0]['name'] == 'step' and reports[0]['status'] == 'done'
        later = call('state')                       # already printed: not repeated
        assert later['reports'] == [] and later['queue']['running'] is None
        reach = call('reachable', '--to', str(x), str(y), str(z + 0.01), '--line')
        assert reach['targets'][0]['ok']
    finally:
        server.stop()
        station.close()


def test_reads_refuse_ik_mid_stream_on_a_backend_that_would_block():
    """A UR CB3 blocks controller IK while servoJ streams: reachable/solve must not call it."""
    station = make_station()
    inner = getattr(station.robot, 'inner', station.robot)
    inner.ik_while_streaming = False
    target = shifted(station.read().T_world_control, dz=0.02)
    seen = {}
    servo_j = station.robot.servo_j

    def probe(q, dt):
        if 'reachable' not in seen:
            seen['reachable'] = station.reachable([target])[0]
            with pytest.raises(Rejected, match='cannot solve IK while the arm is streaming'):
                station.solve(target)
        return servo_j(q, dt)

    station.robot.servo_j = probe
    assert station.move_pose(shifted(station.read().T_world_control, dx=0.02)).outcome == 'completed'
    assert seen['reachable']['ok'] is False and 'streaming' in seen['reachable']['why']
    assert station.reachable([target])[0]['ok'] is True        # answered again once the move ends
    station.close()


def test_hold_can_squeeze_harder_without_reopening():
    """A held tool is clamped with a chosen force; the same opening is resent when a force is given."""
    station = make_station()
    sent = []
    move = station.gripper.move
    station.gripper.move = lambda width, **kw: (sent.append((round(width, 4), kw.get('force'))), move(width, **kw))[1]
    assert station.hold(0.0).accepted
    assert station.hold(0.0).diagnostics['gripper']['status'] == 'unchanged'
    receipt = station.hold(0.0, force=3.0)
    assert receipt.diagnostics['gripper']['force'] == 3.0
    assert sent[-1][1] == 3.0 and len(sent) == 2
    with pytest.raises(Rejected, match='positive'):
        station.hold(0.0, force=-1.0)
    station.close()


def test_colour_only_capture_skips_depth_work():
    station = make_station()
    calls = []
    station._stereo_depth = lambda *args: calls.append(args)
    station.options.stereo_depth = {name: 'http://127.0.0.1:1' for name in station.cameras.names}
    frames = station.capture(depth=False)
    assert frames and all(frame.depth_m is None and frame.rgb is not None for frame in frames.values())
    assert calls == []
    station.close()


def test_cartesian_circle_cruises_even_with_duplicate_start():
    station = make_station()
    try:
        sent = recorded_commands(station)
        start = station.read().T_world_control
        poses = [shifted(start, .04 * (np.cos(a) - 1), .04 * np.sin(a))
                 for a in np.linspace(0, 2*np.pi, 97)]
        assert station.move_path(poses, speed=.15, accel=.5).accepted
        steps = np.linalg.norm(np.diff(np.asarray(sent)[:, :2], axis=0), axis=1)
        middle = steps[len(steps)*3//10:len(steps)*7//10]
        assert np.ptp(middle) < .005 * middle.mean()
    finally:
        station.close()
