from unittest.mock import Mock

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')
from robot_toolkit.examples import (
    nut_pick, nut_repeatability, nut_scale_check, nut_taught_lift, nut_track, nut_visual_replay,
)


def test_bore_tracking_resets_on_loss_and_requires_fresh_alignment():
    rgb = np.full((480, 640, 3), [180, 20, 20], np.uint8)
    cv2.circle(rgb, (320, 240), 16, (150, 150, 150), -1)
    cv2.circle(rgb, (320, 240), 7, (45, 45, 45), -1)
    tracker = nut_track.BoreTracker()
    goal = np.array([320, 240])
    assert [tracker.observe(rgb, i*.03, goal)[0] for i in range(3)] == [
        'tracking', 'tracking', 'aligned']
    assert tracker.observe(rgb, .09, goal + [3, 0])[0] == 'aligned'
    assert tracker.observe(np.zeros_like(rgb), .12, goal)[1] is None
    assert tracker.observe(rgb, .15, goal)[0] == 'tracking'
    with pytest.raises(ValueError, match='stale'):
        tracker.observe(rgb, .15, goal)
    assert tracker.observe(rgb, .18, goal)[0] == 'tracking'
    assert tracker.observe(rgb, .5, goal)[0] == 'tracking'


def test_pixel_goal_tracks_height_not_world_xy():
    K = np.array([[600., 0, 320], [0, 600, 240], [0, 0, 1]])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = .266
    cal = dict(T=T, K=K, dist=np.zeros(5))
    current = T.copy()
    current[:3, 3] += [.04, -.03, .05]
    goal = nut_track.reference_pixel(dict(live_bore_uv=[420, 390]), cal, .066,
                                     dict(K=K, T_world_optical=current))
    np.testing.assert_allclose(goal, [400, 360])


def test_scale_from_stationary_target_with_distortion():
    K = np.array([[610., 0, 320], [0, 610, 240], [0, 0, 1]])
    distortion = np.array([.16, -.36, 0., 0., 0.])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = .25
    tcp = T.copy()
    tcp[2, 3] = .11
    xyz = np.array([[x, y, .11] for x in (0., .04, .07) for y in (0., .04)])
    camera_points = ([.08, .05, .077] - (xyz + [0, 0, .14])) @ T[:3, :3]
    pixels, _ = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), K, distortion)
    samples = np.c_[pixels[:, 0], xyz]
    z, errors = nut_scale_check.calibrate(samples, K, T, tcp, distortion)
    assert z == pytest.approx(.077, abs=1e-6)
    assert max(errors) < 1e-6
    samples[0, 0] += 10
    _, errors = nut_scale_check.calibrate(samples, K, T, tcp, distortion)
    assert errors[0] > .002


def test_scale_rejects_collinear_views():
    slopes = np.c_[np.arange(6), np.zeros(6)]
    with pytest.raises(ValueError, match='independent'):
        nut_scale_check.fit_plane(-.075 * slopes, slopes)


def test_visual_replay_converges_unless_fixed_finger_hides_target():
    rgb = np.full((480, 640, 3), [180, 20, 20], np.uint8)
    cv2.circle(rgb, (420, 240), 16, (150, 150, 150), -1)
    cv2.circle(rgb, (420, 240), 7, (45, 45, 45), -1)
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = .266
    frame = dict(rgb=rgb, T_world_optical=T, K=np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]]))
    mask = np.zeros(rgb.shape[:2], bool)
    _, errors, _ = nut_visual_replay.replay(frame, [0, 0], .066, 0, mask)
    assert errors[0] > 90 and errors[-1] <= 2
    mask[:, 300:341] = True
    _, errors, reason = nut_visual_replay.replay(frame, [0, 0], .066, 0, mask)
    assert errors[-1] > 2 and 'tolerance' not in reason


def station_fixture(offset=0.0):
    station = Mock()
    station.describe.return_value = dict(robot_id='ur5e-lab', control_site='2F-85 0.1488',
                                         execute=True, gripper={'max_width_m': .085})
    rgb = np.full((100, 100, 3), [190, 20, 20], np.uint8)
    cv2.circle(rgb, (50, 50), 6, (120, 120, 120), -1)
    depth = np.full((100, 100), .44)
    depth[44:57, 44:57] = 0
    camera = np.diag([1., -1., -1., 1.])
    camera[2, 3] = .5
    frame = dict(rgb=rgb, depth_m=depth, K=np.array([[600, 0, 50], [0, 600, 50], [0, 0, 1]]),
                 T_world_optical=camera)
    external = camera.copy()
    external[2, 3] += offset
    station.capture.side_effect = [dict(wrist_camera=dict(frame, t=i),
                                        external_camera=dict(frame, t=i, T_world_optical=external))
                                   for i in range(21)]
    state = dict(T_world_control=camera.copy(), q=np.zeros(6), gripper_measured=True,
                 gripper_width=.084, protective_stop=False, fault=None)
    state['T_world_control'][2, 3] = .3
    station.read.return_value = state
    station.reachable.return_value = [dict(ok=True, joints=state['q'])]
    station.move_line.return_value = station.gripper.return_value = dict(
        accepted=True, outcome='completed', requires_operator=False)
    return station


def test_disagreement_blocks_execution():
    station = station_fixture(.018)
    with pytest.raises(ValueError, match='precision'):
        nut_pick.trial(station, [60, 6, 10], True)
    station.move_line.assert_not_called()
    station.gripper.assert_not_called()


def test_single_camera_relative_offset_without_depth():
    rgb = np.full((100, 100, 3), [180, 20, 20], np.uint8)
    cv2.circle(rgb, (50, 50), 6, (120, 120, 120), -1)
    uv = [nut_repeatability.centroid(image) for image in (rgb, np.roll(rgb, (2, 3), axis=(0, 1)))]
    camera = np.diag([1., -1., -1., 1.])
    camera[:3, 3] = [-.3, -.2, .666]
    K = np.array([[600, 0, 50], [0, 600, 50], [0, 0, 1]])
    xy = nut_repeatability.plane_xy(uv, K, camera, .066)
    np.testing.assert_allclose(xy[1] - xy[0], [.003, -.002], atol=1e-9)


def test_open_replay_near_border_recovers_only_with_more_view_margin():
    rgb = np.full((480, 640, 3), [180, 20, 20], np.uint8)
    cv2.circle(rgb, (320, 449), 16, (150, 150, 150), -1)
    cv2.circle(rgb, (320, 449), 7, (45, 45, 45), -1)
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = .266
    frame = dict(rgb=rgb, T_world_optical=T, K=np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]]))
    mask = np.zeros(rgb.shape[:2], bool)
    target = [0., -209 / 3000]
    _, low, _ = nut_visual_replay.replay(frame, target, .066, 0, mask, initial_xy=(0., .010))
    _, high, _ = nut_visual_replay.replay(frame, target, .066, .04, mask, initial_xy=(0., .010))
    assert not low
    assert high[0] > 20 and high[-1] <= 2


def test_bore_center_is_independent_of_exposure_but_rejects_flat_patch():
    rgb = np.full((240, 320, 3), 155, np.uint8)
    with pytest.raises(ValueError, match='contrast'):
        nut_repeatability.hole_center(rgb, [152, 118])
    cv2.circle(rgb, (151, 119), 3, (90, 90, 90), -1)
    for exposure in (0, 25):
        uv = nut_repeatability.hole_center(rgb + exposure, [152, 118])
        np.testing.assert_allclose(uv, [302.5, 238.5])


def test_recorded_bore_uses_only_taught_open_frames(tmp_path):
    import json
    folder = tmp_path / 'wrist_camera'
    folder.mkdir()
    taught = dict(q_rad=[0]*6, gripper_width_m=.084)
    rows = []
    for i in range(21):
        frame = np.full((240, 320, 3), 160, np.uint8)
        if i >= 2:
            cv2.circle(frame, (221, 233), 3, (60, 60, 60), -1)
        cv2.imwrite(str(folder / f'{i}.jpg'), frame)
        rows.append(json.dumps(dict(t_ms=i, q=[.01 if i == 0 else 0]*6,
                                    gripper_width_m=.014 if i == 1 else .084)))
    (tmp_path / 'robot.jsonl').write_text('\n'.join(rows), encoding='utf-8')
    uv = nut_repeatability.recorded_bore(tmp_path, taught, [221, 234])
    np.testing.assert_allclose(uv, [442.5, 466.5], atol=.1)
    (folder / '20.jpg').unlink()
    with pytest.raises(ValueError, match='missing'):
        nut_repeatability.recorded_bore(tmp_path, taught, [221, 234])


@pytest.mark.parametrize('shift', [0, 10])
def test_relocation_requires_wrist_agreement_without_motion(shift):
    station = station_fixture()
    state = station.read.return_value
    taught = dict(robot_id='ur5e-lab', control_site='2F-85 0.1488', q_rad=[0]*6,
                  T_world_control=state['T_world_control'])
    frames = [station.capture() for _ in range(21)]
    for pair in frames:
        wrist = pair['wrist_camera']
        wrist['rgb'] = wrist['rgb'].copy()
        cv2.circle(wrist['rgb'], (50, 50), 15, (120, 120, 120), -1)
        cv2.circle(wrist['rgb'], (20, 80), 4, (120, 120, 120), -1)
        wrist['rgb'] = np.roll(wrist['rgb'], shift, axis=1)
    scene = frames[0]['external_camera']
    ref = dict(calibration=dict(robot='ur5e-lab', q=[0]*6, z=.066,
                                K=scene['K'], T=scene['T_world_optical']), uv=[50, 50])
    station.call.side_effect = [True, *frames]
    if shift:
        with pytest.raises(ValueError, match='measurement limits'):
            nut_repeatability.relocation(station, taught, ref, .066)
        station.reachable.assert_not_called()
    else:
        nut_repeatability.relocation(station, taught, ref, .066)
        assert station.reachable.call_count == 4
    station.move_line.assert_not_called()
    station.move_joints.assert_not_called()
    station.gripper.assert_not_called()


def test_reference_selects_block_but_not_between_nuts_on_same_block():
    rgb = np.zeros((100, 220, 3), np.uint8)
    for x in (50, 170):
        rgb[10:90, x-40:x+40] = [180, 20, 20]
        cv2.circle(rgb, (x, 50), 6, (120, 120, 120), -1)
    with pytest.raises(ValueError, match='found 2'):
        nut_repeatability.centroid(rgb)
    np.testing.assert_allclose(nut_repeatability.centroid(rgb, reference_uv=[50, 50]), [50, 50])
    with pytest.raises(ValueError, match='found 0'):
        nut_repeatability.centroid(rgb, reference_uv=[110, 50])
    cv2.circle(rgb, (70, 50), 6, (120, 120, 120), -1)
    with pytest.raises(ValueError, match='found 2'):
        nut_repeatability.centroid(rgb, reference_uv=[50, 50])


def test_benchmark_rejects_stale_frame_without_motion():
    station = station_fixture()
    station.capture.side_effect = None
    station.capture.return_value = next(station_fixture().capture.side_effect)
    taught = dict(robot_id='ur5e-lab', control_site='2F-85 0.1488', q_rad=np.zeros(6),
                  T_world_control=np.eye(4), gripper_width_m=.084)
    with pytest.raises(ValueError, match='stale'):
        nut_repeatability.benchmark(station, taught, None, .066)
    station.move_line.assert_not_called()
    station.gripper.assert_not_called()


def test_plan_never_moves_and_uses_closed_tip_envelope():
    station = station_fixture()
    nut_pick.trial(station, [60, 6, 10], False)
    np.testing.assert_allclose(station.reachable.call_args_list[1].args[0][0][:3, 3],
                               [0, 0, .091], atol=1e-12)
    station.move_line.assert_not_called()
    station.gripper.assert_not_called()


@pytest.mark.parametrize('shift_at', [None, 0, 14])
def test_alignment_ignores_duplicate_but_rejects_offset_and_late_drift(shift_at):
    station = station_fixture()
    frames = list(station.capture.side_effect)
    first = frames[0]['external_camera']
    reference = dict(uv=[50, 50], calibration=dict(K=first['K'], T=first['T_world_optical'], z=.066))
    if shift_at is not None:
        shifted = np.roll(first['rgb'], 1, axis=1)
        for pair in frames[shift_at:]:
            pair['external_camera']['rgb'] = shifted
    station.capture.side_effect = [frames[0], *frames]
    if shift_at is None:
        assert nut_taught_lift.alignment(station, reference) == pytest.approx(0)
        assert station.capture.call_count == 22
    else:
        with pytest.raises(ValueError, match='alignment failed'):
            nut_taught_lift.alignment(station, reference)


def test_trusted_taught_accepts_stable_offset_within_limit():
    station = station_fixture()
    frames = list(station.capture.side_effect)
    first = frames[0]['external_camera']
    reference = dict(uv=[50, 50], calibration=dict(K=first['K'], T=first['T_world_optical'], z=.066))
    shifted = np.roll(first['rgb'], 1, axis=1)
    for pair in frames:
        pair['external_camera']['rgb'] = shifted
    station.capture.side_effect = [frames[0], *frames]
    offset = nut_taught_lift.alignment(station, reference, max_offset=.004, max_peak=.005)
    assert .0005 < offset < .004


def test_stream_error_preserves_station_detail():
    receipt = dict(accepted=False, outcome='unknown', reason='stream_error', stop_confirmed=True,
                   requires_operator=True, diagnostics={'error': 'RuntimeError: test transport failure'})
    with pytest.raises(RuntimeError, match='stream_error.*requires_operator=True.*test transport failure'):
        nut_pick.checked(receipt)


def test_blocked_station_prevents_even_gripper_command():
    station = station_fixture()
    station.call.return_value = {'blocked': 'stream_error'}
    with pytest.raises(RuntimeError, match='Station blocked: stream_error'):
        nut_taught_lift.trial(station, {}, {}, True)
    station.gripper.assert_not_called()
    station.move_line.assert_not_called()


@pytest.mark.parametrize('execute,width', [(False, .084), (True, .014), (True, .01633)])
def test_taught_lift_gate(monkeypatch, execute, width):
    monkeypatch.setattr(nut_taught_lift, 'controller_check', Mock())
    station = station_fixture()
    station.call.return_value = {'blocked': None}
    station.describe.return_value['gripper'] = {'max_width_m': .085}
    station.queue_status.return_value = dict(running=None, waiting=[])
    state = station.read.return_value
    start = state['T_world_control'].copy()
    def model(q):
        tcp = start.copy()
        tcp[:3, 3] += q[:3] + [0, .001, 0]
        return tcp

    station.jacobian.return_value = np.eye(6)
    station.control_pose.side_effect = model
    taught = dict(robot_id='ur5e-lab', control_site='2F-85 0.1488', q_rad=[0.] * 6,
                  T_world_control=start, gripper_width_m=.084, gripper_measured=True)
    frame = next(station_fixture().capture.side_effect)['external_camera']
    reference = dict(uv=[50, 50], calibration=dict(robot='ur5e-lab', q=taught['q_rad'],
                     T=frame['T_world_optical'].tolist(), K=frame['K'].tolist(), z=.066))
    monkeypatch.setattr(nut_taught_lift.time, 'sleep', lambda _: None)

    def grip(opening):
        state['gripper_width'] = width
        return station.gripper.return_value

    def move(path, **kwargs):
        state['T_world_control'] = start.copy()
        state['T_world_control'][:3, 3] += path[-1, :3]
        return station.gripper.return_value

    station.gripper.side_effect = grip
    station.move_joints.side_effect = move
    if width == .014:
        with pytest.raises(RuntimeError, match='unexpected gripper'):
            nut_taught_lift.trial(station, taught, reference, execute)
        station.move_joints.assert_not_called()
    else:
        nut_taught_lift.trial(station, taught, reference, execute)
        if execute:
            station.move_joints.assert_called_once()
            np.testing.assert_allclose((state['T_world_control'] - start)[:3, 3], [0, 0, .01])
        else:
            station.move_joints.assert_not_called()
            station.gripper.assert_not_called()


def test_lift_rejects_predicted_lateral_drift():
    station = station_fixture()
    station.jacobian.return_value = np.eye(6)
    end = np.eye(4)
    end[:3, 3] = [-.00086, -.00106, .002]
    station.control_pose.side_effect = [np.eye(4), end]
    with pytest.raises(ValueError, match='deviates from vertical'):
        nut_taught_lift.lift_path(station, np.zeros(6))
    station.move_joints.assert_not_called()


@pytest.mark.parametrize('misaligned', [True, False])
def test_return_from_lift_after_manual_open(monkeypatch, misaligned):
    station = station_fixture()
    station.describe.return_value['gripper'] = {'max_width_m': .085}
    station.queue_status.return_value = dict(running=None, waiting=[])
    station.call.side_effect = lambda method, *args: {
        'station.status': dict(blocked=None, gripper_command=.014 / .085),
        'station.stationary': True, 'station.check_joint_path': {},
    }[method]
    state = station.read.return_value
    start = state['T_world_control'].copy()
    taught = dict(robot_id='ur5e-lab', control_site='2F-85 0.1488', q_rad=[0.] * 6,
                  T_world_control=start, gripper_width_m=.084, gripper_measured=True)
    reference = dict(calibration=dict(robot='ur5e-lab', q=taught['q_rad']))
    monkeypatch.setattr(nut_taught_lift, 'controller_check', Mock())
    monkeypatch.setattr(nut_taught_lift.time, 'sleep', lambda _: None)
    monkeypatch.setattr(nut_taught_lift, 'alignment', Mock(
        side_effect=ValueError('misaligned') if misaligned else None, return_value=.0001))

    def model(q):
        pose = start.copy()
        pose[:3, 3] += q[:3]
        return pose

    def move(path, **kwargs):
        state['q'] = path[-1]
        state['T_world_control'] = model(state['q'])
        return station.gripper.return_value

    def grip(opening):
        state['gripper_width'] = .084 if opening == 1 else .01633
        return station.gripper.return_value

    state['q'][:3] = [-.00086, -.00106, .010]
    state['T_world_control'] = model(state['q'])
    station.control_pose.side_effect = model
    station.jacobian.return_value = np.eye(6)
    station.move_joints.side_effect = move
    station.gripper.side_effect = grip
    nut_taught_lift.trial(station, taught, reference, return_to_teach=True)
    station.move_joints.assert_not_called()
    station.gripper.assert_not_called()
    if misaligned:
        with pytest.raises(ValueError, match='misaligned'):
            nut_taught_lift.trial(station, taught, reference, True, return_to_teach=True)
        station.gripper.assert_not_called()
        np.testing.assert_allclose(state['T_world_control'], start)
    else:
        nut_taught_lift.trial(station, taught, reference, True, return_to_teach=True)
        assert [c.args[0] for c in station.gripper.call_args_list] == [1., .014 / .085]
        assert station.move_joints.call_count == 2
        np.testing.assert_allclose(state['q'][:3], [0, 0, .010])


def test_stopped_ur_program_prevents_close(monkeypatch):
    import sys

    station = station_fixture()
    station.call.return_value = {'blocked': None}
    station.queue_status.return_value = dict(running=None, waiting=[])
    station.describe.return_value['gripper'] = {'max_width_m': .085}
    state = station.read.return_value
    taught = dict(robot_id='ur5e-lab', control_site='2F-85 0.1488', q_rad=[0.] * 6,
                  T_world_control=state['T_world_control'], gripper_width_m=.084, gripper_measured=True)
    frame = next(station_fixture().capture.side_effect)['external_camera']
    reference = dict(uv=[50, 50], calibration=dict(robot='ur5e-lab', q=taught['q_rad'],
                     T=frame['T_world_optical'].tolist(), K=frame['K'].tolist(), z=.066))
    driver = Mock()
    monkeypatch.setitem(sys.modules, 'rtde_receive', driver)
    receiver = driver.RTDEReceiveInterface.return_value
    receiver.getActualQ.return_value = state['q']
    receiver.getRobotStatus.return_value = 1
    receiver.getSpeedScaling.return_value = 0.
    receiver.getTargetSpeedFraction.return_value = 1.
    with pytest.raises(RuntimeError, match='controller not ready'):
        nut_taught_lift.trial(station, taught, reference, True)
    station.gripper.assert_not_called()
    station.move_line.assert_not_called()
    receiver.disconnect.assert_called_once()


@pytest.mark.parametrize('held, moves', [(0., 2), (.010, 3)])
def test_lift_only_with_confirmed_width(held, moves):
    station = station_fixture()
    state = station.read.return_value

    def move(target, **kwargs):
        state['T_world_control'] = target
        return station.move_line.return_value

    def grip(opening):
        state['gripper_width'] = opening * .085 if opening else held
        return station.gripper.return_value

    station.move_line.side_effect = move
    station.gripper.side_effect = grip
    if held:
        nut_pick.trial(station, [60, 6, 10], True)
        assert state['T_world_control'][2, 3] == pytest.approx(.101)
    else:
        with pytest.raises(RuntimeError, match='grasp width'):
            nut_pick.trial(station, [60, 6, 10], True)
    assert station.move_line.call_count == moves
