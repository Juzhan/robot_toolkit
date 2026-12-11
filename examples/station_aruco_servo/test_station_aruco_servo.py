"""Offline checks for the station visual-servo client: argument guards and detector wiring."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import station_aruco_servo as probe  # noqa: E402


def test_stop_prediction_adds_motion_in_flight_relative_to_the_marker():
    interaction = probe.shared.image_jacobian(
        [[-.1, -.1], [.1, -.1], [.1, .1], [-.1, .1]], [.3] * 4)
    error = np.linspace(-.05, .05, 8)
    frame = {'q': np.zeros(6), 'q_stop': [.01, 0, 0, 0, 0, 0], 'camera_jacobian': np.eye(6),
             'T_world_optical': np.eye(4), 'stop_s': .08, 'age_s': .02}
    predicted, pixels = probe.predict_stop_error(error, interaction, frame, np.zeros(3), np.eye(3))
    np.testing.assert_allclose(predicted, error + .01 * interaction[:, 0])
    assert pixels == pytest.approx(np.sqrt(np.mean(np.sum(predicted.reshape(4, 2) ** 2, axis=1))))
    # A marker moving with the camera leaves the relative error unchanged.
    same, _ = probe.predict_stop_error(error, interaction, frame, [.1, 0, 0], np.eye(3))
    np.testing.assert_allclose(same, error, atol=1e-12)
    assert probe.predict_stop_error(error, interaction, {**frame, 'q_stop': None},
                                    np.zeros(3), np.eye(3))[1] is None


def test_feedforward_holds_through_a_skipped_frame_instead_of_dropping_to_zero():
    estimator = probe.shared.MarkerVelocity(.08, .02, .7, .4)
    frame = {'T_world_optical': np.eye(4)}
    marker = np.eye(4)
    speeds = []
    for stamp in [0, 1 / 60, 2 / 60, 3 / 60, 4 / 60, 5 / 60, 8.5 / 60, 9.5 / 60]:   # frames skipped
        marker[0, 3] = .3 * stamp
        _, speed = probe.marker_feedforward(estimator, {**frame, 't': stamp},
                                            {'T_camera_marker': marker.copy()}, 1.)
        speeds.append(speed[0])
    assert all(value > .2 for value in speeds[3:])


def test_read_only_is_the_default():
    args = probe.parse_args([])
    assert args.read_only is True
    assert args.yes is False
    assert args.control == 'ibvs'
    assert args.stream_mode == 'velocity'


def test_motion_needs_execute_and_yes():
    with pytest.raises(SystemExit):
        probe.parse_args(['--execute'])                 # no --yes
    args = probe.parse_args(['--execute', '--yes'])
    assert args.read_only is False
    assert args.yes is True


def test_motion_feedforward_needs_capture_aligned_stream():
    with pytest.raises(SystemExit):
        probe.parse_args(['--execute', '--yes', '--feedforward', '.9', '--stream-mode', 'position'])
    for mode in ('velocity', 'native'):
        assert probe.parse_args(['--execute', '--yes', '--feedforward', '.9',
                                 '--stream-mode', mode]).feedforward == .9
    assert probe.parse_args(['--feedforward', '.9']).read_only


@pytest.mark.parametrize('extra', [
    ['--distance', '0'], ['--gain', '-1'], ['--max-joint-speed', 'nan'],
    ['--control-hz', '0'], ['--marker-length', '0'],
    ['--resume-px', 'nan'], ['--lost-timeout', '0'], ['--lost-timeout', 'nan'],
    ['--max-joint-accel', '0'], ['--max-joint-accel', 'nan'], ['--max-joint-accel', '201'],
    ['--feedforward', '-1'], ['--feedforward', 'nan'], ['--feedforward', '1.6'],
    ['--ff-window', '0'], ['--ff-max-speed', 'nan'], ['--ff-deadband', '-1'],
    ['--feedforward', '.9', '--ff-window', '.05'],
    ['--max-joint-jerk', 'nan'], ['--max-joint-jerk', '0'], ['--max-joint-jerk', '10001'],
])
def test_invalid_numbers_are_rejected(extra):
    with pytest.raises(SystemExit):
        probe.parse_args(extra)


def test_hysteresis_must_be_ordered():
    with pytest.raises(SystemExit):
        probe.parse_args(['--stop-px', '5', '--resume-px', '4'])
    assert probe.parse_args(['--stop-px', '3', '--resume-px', '6']).resume_px == 6


def test_detector_is_built_from_the_marker_size():
    _, detector, object_points = probe.make_detector(
        probe.parse_args(['--marker-length', '.05', '--dictionary', 'DICT_4X4_50']))
    assert object_points.shape == (4, 3)
    # corners sit on the marker perimeter, i.e. half the side length from the centre
    assert np.isclose(np.abs(object_points[:, 0]).max(), 0.025)
    assert np.allclose(object_points[:, 2], 0.0)
    assert detector is not None


def test_pbvs_and_ibvs_share_the_same_options():
    for name in ('gain', 'damping', 'distance', 'max_joint_speed', 'control_hz'):
        ibvs = probe.parse_args(['--control', 'ibvs'])
        pbvs = probe.parse_args(['--control', 'pbvs'])
        assert getattr(ibvs, name) == getattr(pbvs, name)


def run_scripted_ibvs(monkeypatch, errors, stamps=None, *, capture_delay=.001,
                      completes=False, coarse_clock=False, feedforward=False,
                      reprojection=1., measured=None, expected_error=StopIteration,
                      velocity_mode=False):
    clock = [10.0]
    targets = []
    captures = []
    stopped = []
    records = []

    class Client:
        index = 0

        def servo_start(self, **kwargs):
            expected = {'rate_hz': 100., 'max_speed_rad_s': .5, 'max_accel_rad_s2': 4.}
            if velocity_mode:
                expected.update(mode='velocity', max_jerk_rad_s3=30., hold_timeout_s=.2)
            assert kwargs == expected

        def servo_stop(self):
            stopped.append(True)

        def read(self):
            joints = np.full(6, self.index * .001) if measured is None else measured[self.index]
            return {'q': joints, 'T_world_control': np.eye(4)}

        def capture(self, cameras):
            if self.index == len(errors):
                raise StopIteration
            captures.append(clock[0])
            marker = np.eye(4)
            marker[:3, 3] = [.1 * self.index / 30, 0., .3]
            frame = {'error': errors[self.index],
                     't': self.index / 30 if stamps is None else stamps[self.index],
                     'T_world_optical': np.eye(4), 'T_camera_marker': marker,
                     'reprojection_error_px': reprojection}
            self.index += 1
            clock[0] += (capture_delay[self.index - 1]
                         if isinstance(capture_delay, list) else capture_delay)
            return {'wrist': frame}

        def jacobian(self, joints):
            return np.eye(6)

        def servo_target(self, *, joints):
            assert not velocity_mode
            targets.append((self.index - 1, np.array(joints)))

        def servo_observe(self, camera, marker=None):
            frame = self.capture([camera])[camera]
            return {**frame, 'ready': True, 'observation': str(self.index), 'corners': frame,
                    'q': np.full(6, self.index * .001), 'camera_jacobian': np.eye(6),
                    'alignment': 'host_capture_interpolated', 'age_s': .02}

        def servo_velocity(self, velocity, observation):
            assert velocity_mode and observation == str(self.index)
            targets.append((self.index - 1, np.array(velocity)))
            return {'active': True}

    monkeypatch.setattr(probe.time, 'monotonic',
                        lambda: np.floor(clock[0] * 64) / 64 if coarse_clock else clock[0])
    monkeypatch.setattr(probe.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(probe.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    monkeypatch.setattr(probe, 'detect',
                        lambda *args: None if args[3]['error'] is None else args[3])
    monkeypatch.setattr(probe.shared, 'marker_from_corners',
                        lambda cv2, points, corners, *args: None if corners['error'] is None else corners)
    monkeypatch.setattr(probe.shared, 'ibvs_features',
                        lambda cv2, detection, *args: (np.zeros(8), np.zeros((8, 6)), detection['error']))
    monkeypatch.setattr(probe.shared, 'camera_jacobian', lambda *args: np.eye(6))
    monkeypatch.setattr(probe.shared, 'ibvs_joint_velocity',
                        lambda *args: np.asarray(args[-1]) if feedforward else np.full(6, .2))
    monkeypatch.setattr(probe, 'write_log', lambda record, payload: records.append(payload))
    args = probe.parse_args(['--duration', '0', '--feedforward', '.9' if feedforward else '0',
                             '--stream-mode', 'velocity' if velocity_mode else 'position'])

    def run():
        probe.run_ibvs(Client(), args, None, 'wrist', np.eye(3), None, np.eye(4),
                       None, np.zeros((4, 3)))

    if completes:
        run()
    else:
        with pytest.raises(expected_error):
            run()
    assert stopped == [True]
    assert records[-1]['status'] == 'stopped'
    return targets, captures, records


def test_reference_fault_logs_failing_sample_and_still_stops(monkeypatch):
    targets, _, records = run_scripted_ibvs(
        monkeypatch, [10., 10.], measured=[np.zeros(6), np.full(6, -.1)],
        expected_error=ValueError)
    assert len(targets) == 1
    fault = records[-2]
    assert fault['status'] == 'reference_fault'
    assert 'tracking limit' in fault['error']
    np.testing.assert_allclose(fault['q'], -.1)
    np.testing.assert_allclose(fault['reference'], targets[0][1])
    assert max(np.abs(fault['lead_rad'])) > fault['max_reference_lead_rad']


def test_ibvs_holds_until_resume_threshold_and_reanchors(monkeypatch):
    targets, _, records = run_scripted_ibvs(monkeypatch, [10., 2.9, 3.2, 5.9, 6.1])
    assert [index for index, _ in targets] == list(range(5))
    for _, target in targets[1:4]:
        np.testing.assert_allclose(target, .001)
    np.testing.assert_allclose(targets[4][1], .004 + .2 / 30)
    assert [record['status'] for record in records[:-1]] == [
        'tracking', 'holding', 'holding', 'holding', 'tracking']


def test_ibvs_processes_a_camera_frame_only_once_and_paces(monkeypatch):
    targets, captures, records = run_scripted_ibvs(monkeypatch, [10.] * 4, [1., 1., 2., 2.])
    assert [index for index, _ in targets] == [0, 2]
    assert np.min(np.diff(captures)) >= 1 / 30 - 1e-9
    np.testing.assert_allclose(targets[1][1], .2 * 3 / 30)
    assert records[0]['capture_ms'] == pytest.approx(1.)
    assert records[1]['status'] == 'duplicate'


def test_ibvs_holds_on_marker_loss_and_reanchors_on_return(monkeypatch):
    targets, _, _ = run_scripted_ibvs(monkeypatch, [10., None, None, 10.])
    assert [index for index, _ in targets] == list(range(4))
    np.testing.assert_allclose(targets[1][1], .001)
    np.testing.assert_allclose(targets[2][1], .001)
    np.testing.assert_allclose(targets[3][1], .003 + .2 / 30)


def test_ibvs_stops_if_camera_repeats_until_timeout(monkeypatch):
    targets, _, records = run_scripted_ibvs(monkeypatch, [10.] * 20, [1.] * 20,
                                            completes=True)
    assert len(targets) == 1
    assert records[-2]['status'] == 'duplicate'


def test_ibvs_does_not_command_a_delayed_observation(monkeypatch):
    targets, _, records = run_scripted_ibvs(monkeypatch, [10.], capture_delay=.5,
                                            completes=True)
    assert targets == []
    assert records[0]['status'] == 'capture_timeout'


def test_ibvs_integration_does_not_use_coarse_windows_clock(monkeypatch):
    _, captures, records = run_scripted_ibvs(monkeypatch, [10.] * 8, coarse_clock=True)
    np.testing.assert_allclose(np.diff(captures), 1 / 30, atol=1e-9)
    tracking = [record for record in records if record['status'] == 'tracking']
    np.testing.assert_allclose([record['dt'] for record in tracking], 1 / 30, atol=1e-9)
    np.testing.assert_allclose([record['capture_ms'] for record in tracking], 1., atol=1e-8)


def test_ibvs_short_frame_interval_cannot_reverse_a_forward_command(monkeypatch):
    targets, _, records = run_scripted_ibvs(
        monkeypatch, [10.] * 4, capture_delay=[.047, .015, .047, .015])
    positions = np.asarray([target for _, target in targets])
    assert np.all(np.diff(positions, axis=0) >= 0.)
    tracking = [record for record in records if record['status'] == 'tracking']
    np.testing.assert_allclose(positions[-1], .2 * sum(record['dt'] for record in tracking))


@pytest.mark.parametrize('direction', [-1., 1.])
def test_reference_lead_limit_scales_only_new_increment(direction):
    reference = direction * np.array([.032, .01])
    velocity = direction * np.array([.2, .1])
    target, scale = probe.integrate_reference(reference, np.zeros(2), velocity, .03, .033)
    assert 0. < scale < 1.
    assert np.max(np.abs(target)) <= .033 + 1e-12
    np.testing.assert_allclose(target - reference, velocity * .03 * scale)
    held, scale = probe.integrate_reference(target, np.zeros(2), velocity, .03, .033)
    np.testing.assert_allclose(held, target)
    assert scale == pytest.approx(0.)
    returning, scale = probe.integrate_reference(target, np.zeros(2), -velocity, .03, .033)
    assert scale == 1.
    assert np.max(np.abs(returning)) < np.max(np.abs(target))


def test_reference_tracking_fault_is_not_hidden_by_reanchoring():
    with pytest.raises(ValueError, match='tracking limit'):
        probe.integrate_reference(np.array([.04]), np.zeros(1), np.array([.2]), .03, .033)


@pytest.mark.parametrize('velocity, dt', [(np.nan, .03), (.2, np.nan), (.2, 0.)])
def test_reference_rejects_nonfinite_or_nonpositive_input(velocity, dt):
    with pytest.raises(ValueError, match='invalid'):
        probe.integrate_reference(np.zeros(1), np.zeros(1), np.array([velocity]), dt, .033)


def test_marker_feedforward_detects_motion_and_respects_camera_axes():
    estimator = probe.shared.MarkerVelocity(.15, .02, .15, .4)
    camera = np.eye(4)
    camera[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    for index in range(10):
        stamp = index / 30
        world_marker = np.eye(4)
        world_marker[:3, 3] = [.1 * stamp, 0., .3]
        detection = {'T_camera_marker': np.linalg.inv(camera) @ world_marker}
        twist, world_speed = probe.marker_feedforward(
            estimator, {'t': stamp, 'T_world_optical': camera}, detection, .9)
    np.testing.assert_allclose(world_speed, [.072, 0., 0.], atol=1e-10)
    np.testing.assert_allclose(twist, [0., -.072, 0., 0., 0., 0.], atol=1e-10)


def test_marker_feedforward_does_not_follow_camera_ego_motion():
    estimator = probe.shared.MarkerVelocity(.15, .02, .15, .4)
    world_marker = np.eye(4)
    world_marker[:3, 3] = [.1, -.2, .3]
    for index in range(10):
        camera = np.eye(4)
        camera[:3, 3] = [index * .003, index * .001, 0.]
        twist, world_speed = probe.marker_feedforward(
            estimator, {'t': index / 30, 'T_world_optical': camera},
            {'T_camera_marker': np.linalg.inv(camera) @ world_marker}, .9)
        np.testing.assert_allclose(twist, 0., atol=1e-10)
        np.testing.assert_allclose(world_speed, 0., atol=1e-10)


def test_marker_feedforward_limits_speed_and_resets_after_gap():
    estimator = probe.shared.MarkerVelocity(.15, 0., .15, .4)
    for index in range(10):
        marker = np.eye(4)
        marker[:3, 3] = [index / 30, 0., .3]
        twist, _ = probe.marker_feedforward(
            estimator, {'t': index / 30, 'T_world_optical': np.eye(4)},
            {'T_camera_marker': marker}, .9)
    assert np.linalg.norm(twist[:3]) == pytest.approx(.135)
    twist, _ = probe.marker_feedforward(
        estimator, {'t': 1., 'T_world_optical': np.eye(4)},
        {'T_camera_marker': marker}, .9)
    np.testing.assert_allclose(twist, 0.)


def test_moving_marker_keeps_tracking_inside_pixel_hold_threshold(monkeypatch):
    targets, _, records = run_scripted_ibvs(monkeypatch, [1.] * 10, feedforward=True)
    cycles = records[:-1]
    assert cycles[0]['status'] == 'holding'
    assert cycles[-1]['status'] == 'tracking'
    assert cycles[-1]['pixel_rms'] < 3.
    assert cycles[-1]['marker_ff_mps'][0] == pytest.approx(.072)
    np.testing.assert_allclose(cycles[-1]['velocity'], [.072, 0., 0., 0., 0., 0.])
    assert targets[-1][1][0] > targets[-2][1][0]


def test_marker_loss_clears_old_feedforward(monkeypatch):
    _, _, records = run_scripted_ibvs(
        monkeypatch, [1.] * 6 + [None] + [1.] * 2, feedforward=True)
    assert records[5]['status'] == 'tracking'
    assert records[6]['status'] == 'lost'
    assert records[7]['status'] == 'holding'
    np.testing.assert_allclose(records[7]['marker_ff_mps'], 0.)


def test_unreliable_marker_pose_is_held_with_feedforward(monkeypatch):
    _, _, records = run_scripted_ibvs(
        monkeypatch, [10.] * 5, feedforward=True, reprojection=3.)
    assert all(record['status'] == 'lost' for record in records[:-1])


def test_feedforward_and_feedback_share_final_speed_caps():
    velocity = probe.shared.ibvs_joint_velocity(
        np.zeros(6), np.eye(6), np.eye(6), 2., .05, .5, .15, .8,
        np.array([1., 0., 0., 0., 0., 0.]))
    assert np.linalg.norm(velocity[:3]) == pytest.approx(.15)


@pytest.mark.parametrize('bad_camera', [None, np.full((4, 4), np.nan)])
def test_feedforward_requires_valid_camera_pose(bad_camera):
    estimator = probe.shared.MarkerVelocity(.15, .02, .15, .4)
    with pytest.raises(ValueError, match='calibrated'):
        probe.marker_feedforward(estimator, {'t': 0., 'T_world_optical': bad_camera},
                                 {'T_camera_marker': np.eye(4)}, .9)


def test_log_header_records_runtime_and_explicit_control_settings(tmp_path):
    path = tmp_path / 'servo.jsonl'
    with probe.open_log(path, settings={'feedforward': .9, 'max_linear_speed': .22}):
        pass
    header = json.loads(path.read_text(encoding='utf-8'))
    assert header['status'] == 'runtime'
    assert header['executable'] == sys.executable
    assert header['settings'] == {'feedforward': .9, 'max_linear_speed': .22}


def test_velocity_client_sends_rates_not_integrated_positions(monkeypatch):
    commands, _, records = run_scripted_ibvs(
        monkeypatch, [10., 10., 2., 4., 7., None], velocity_mode=True)
    for index in (0, 1, 4):
        np.testing.assert_allclose(commands[index][1], .2)
    for index in (2, 3):
        np.testing.assert_allclose(commands[index][1], 0.)
    assert len(commands) == 5
    cycles = [record for record in records if record['status'] in ('tracking', 'holding', 'lost')]
    assert [record['status'] for record in cycles] == [
        'tracking', 'tracking', 'holding', 'holding', 'tracking', 'lost']
    assert all(record['alignment'] == 'host_capture_interpolated' for record in cycles)


def test_velocity_client_holds_through_long_marker_loss_and_resumes(monkeypatch):
    commands, _, records = run_scripted_ibvs(
        monkeypatch, [10.] + [None] * 30 + [10.], velocity_mode=True)
    statuses = [record['status'] for record in records if record['status'] in ('tracking', 'lost')]
    assert statuses == ['tracking'] + ['lost'] * 30 + ['tracking']
    assert len(commands) == 2
    np.testing.assert_allclose(commands[-1][1], .2)
