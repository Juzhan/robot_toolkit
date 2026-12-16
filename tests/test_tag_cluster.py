"""Hardware-free tests for sparse end-effector tag calibration."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
pytest.importorskip('scipy')

from robot_toolkit.calibrate.capture import (  # noqa: E402
    BoardObservation, CalibrationSession)
from robot_toolkit.calibrate.intrinsics import project_points  # noqa: E402
from robot_toolkit.calibrate.options import CalibrateOptions  # noqa: E402
from robot_toolkit.calibrate.protocol import capture_station, finish  # noqa: E402
from robot_toolkit.calibrate.quality import solve, verify  # noqa: E402
from robot_toolkit.calibrate.tag_cluster import (  # noqa: E402
    TagClusterDetector, TagClusterObservation, TagDetection, locate_tcp)
from robot_toolkit.calibrate.targets import build_detector, build_scene_detector  # noqa: E402
from robot_toolkit.camera.base import CameraFrame  # noqa: E402
from robot_toolkit.core.mathutils import (  # noqa: E402
    matrix_to_pose, matrix_to_rotvec, pose_to_matrix, rotvec_to_matrix)
from robot_toolkit.errors import CalibrationError  # noqa: E402
from robot_toolkit.tasks.config import load_task_config  # noqa: E402


def _tag_object_points(size=0.03):
    half = size / 2.0
    return np.array([[-half, half, 0.0], [half, half, 0.0],
                     [half, -half, 0.0], [-half, -half, 0.0]], dtype=float)


def _synthetic_dataset(train_views=14, holdout_views=8, seed=17, tag_shift=None):
    rng = np.random.default_rng(seed)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    dist = np.zeros(5)
    extrinsic = pose_to_matrix([0.4, -0.2, 0.5, 0.2, -0.3, 0.1])
    tag_ids = [20, 21, 22, 23]
    size = 0.03
    obj = _tag_object_points(size)
    tag_poses = {
        20: pose_to_matrix([0.0, 0.0, 0.05, 0.0, 0.0, 0.0]),
        21: pose_to_matrix([0.06, 0.0, 0.02, 0.0, np.pi / 2, 0.0]),
        22: pose_to_matrix([-0.06, 0.0, 0.02, 0.0, -np.pi / 2, 0.0]),
        23: pose_to_matrix([0.0, 0.06, 0.02, np.pi / 2, 0.0, 0.0]),
    }
    if tag_shift is not None:        # the whole held cluster moved on the TCP (slipped in a gripper)
        tag_poses = {tag_id: pose_to_matrix(tag_shift) @ pose for tag_id, pose in tag_poses.items()}
    T_cam_board = pose_to_matrix([0.1, 0.0, 0.8, 0.2, 0.1, 0.0])
    T_base_board = extrinsic @ T_cam_board
    board_obj = np.zeros((20, 3))
    board_obj[:, :2] = np.mgrid[0:5, 0:4].T.reshape(-1, 2) * 0.024

    def make_view(index, want_board):
        for _ in range(100):
            camera_tcp_pos = np.array([0.0, 0.0, 0.55]) + rng.uniform(-0.08, 0.08, 3)
            camera_tcp = np.eye(4)
            camera_tcp[:3, :3] = rotvec_to_matrix(rng.uniform(-0.9, 0.9, 3))
            camera_tcp[:3, 3] = camera_tcp_pos
            base_tcp = matrix_to_pose(extrinsic @ camera_tcp)
            objects, images, groups = [], [], []
            for tag_id in tag_ids:
                if rng.random() < 0.2:
                    continue
                T_cam_tag = camera_tcp @ tag_poses[tag_id]
                uv = project_points(obj, K, dist, T_cam_tag[:3, :3], T_cam_tag[:3, 3])
                uv = uv + rng.normal(0.0, 0.1, uv.shape)
                if np.any(uv[:, 0] < 5) or np.any(uv[:, 0] > 635):
                    continue
                if np.any(uv[:, 1] < 5) or np.any(uv[:, 1] > 475):
                    continue
                objects.extend(obj.tolist())
                images.extend(uv.tolist())
                groups.extend([tag_id] * 4)
            if objects:
                break
        assert objects, 'synthetic pose did not keep a tag in view'
        view = dict(index=index, base_tcp=base_tcp.tolist(),
                    object_points=objects, image_points=images, groups=groups)
        if want_board:
            board_uv = project_points(board_obj, K, dist,
                                      T_cam_board[:3, :3], T_cam_board[:3, 3])
            view['scene_board'] = dict(object_points=board_obj.tolist(),
                                       image_points=board_uv.tolist(),
                                       groups=[0] * len(board_obj))
        return view

    total = train_views + holdout_views
    views = []
    for index in range(total):
        # The fixed board is visible only in every fourth view: all others are
        # treated as arm-occluded, which must not abort the tag calibration.
        views.append(make_view(index, want_board=(index % 4 == 0)))
    doc = dict(schema='robot_toolkit.calibration.views.v1', camera='external_camera',
               serial='123', mode='eye_to_hand',
               board=dict(pattern='tag_cluster', tag_dictionary='DICT_APRILTAG_36h11',
                          tag_ids=tag_ids, tag_size=size, min_tags=1),
               scene_board=dict(pattern='hybrid', preset='hybrid_v3', squares=[5, 6],
                                square_size=0.024, marker_size=0.018,
                                aruco_dict='DICT_5X5_100', min_corners=6),
               image_size=[640, 480],
               intrinsics=dict(K=K.tolist(), dist=dist.tolist()),
               views=views[:train_views], scene_board_required=False,
               scene_min_views=1)
    holdout = dict(doc, views=views[train_views:])
    truth = dict(extrinsic=extrinsic, tag_poses=tag_poses,
                 T_cam_board=T_cam_board, T_base_board=T_base_board)
    return doc, holdout, truth, views


def _with_roles(doc, holdout):
    views = ([dict(view, role='train') for view in doc['views']]
             + [dict(view, role='verify') for view in holdout['views']])
    return dict(doc, views=views)


def test_merged_runs_solve_jointly_and_per_run_layouts_absorb_a_slipped_cluster():
    from robot_toolkit.calibrate.quality import merge, split_roles

    first, first_holdout, truth, _ = _synthetic_dataset(seed=17)
    second, second_holdout, _, _ = _synthetic_dataset(seed=29)
    merged = merge([_with_roles(first, first_holdout), _with_roles(second, second_holdout)])
    training, heldout = split_roles(merged)
    assert len(training['views']) == 28 and len(heldout['views']) == 16
    state, report = solve(training, source='factory', min_views=24)
    assert report['pooled_rms_px'] < 0.5
    np.testing.assert_allclose(state['extrinsic'], truth['extrinsic'], atol=2e-3)
    assert verify(state, heldout, min_views=8)['status'] == 'pass'

    # The held tags moved 8 mm / 5 degrees between the runs: one shared layout cannot fit both.
    slipped, slipped_holdout, _, _ = _synthetic_dataset(seed=29, tag_shift=[0.008, 0, 0, 0, 0, 0.09])
    runs = [_with_roles(first, first_holdout), _with_roles(slipped, slipped_holdout)]
    _, shared = solve(split_roles(merge(runs))[0], source='factory', min_views=24)
    training, heldout = split_roles(merge(runs, per_run_layout=True))
    state, report = solve(training, source='factory', min_views=24)
    assert shared['pooled_rms_px'] > 3 * report['pooled_rms_px'] and report['pooled_rms_px'] < 0.5
    np.testing.assert_allclose(state['extrinsic'], truth['extrinsic'], atol=2e-3)
    assert {1020, 1021, 1022, 1023} <= set(int(key) for key in state['tag_poses'])
    assert report['tag_views']['1022'] > 0
    assert verify(state, heldout, min_views=8)['status'] == 'pass'

    changed = copy.deepcopy(second)
    changed['intrinsics']['K'][0][0] += 1.0
    with pytest.raises(CalibrationError, match='intrinsics'):
        merge([first, changed])
    with pytest.raises(CalibrationError, match='serial'):
        merge([first, dict(second, serial='other')])
    # A run aimed at one face may look for only its own tags; size or dictionary must still match.
    subset = dict(second, board=dict(second['board'], tag_ids=[20, 21]))
    assert merge([first, subset])['board']['tag_ids'] == sorted(first['board']['tag_ids'])
    with pytest.raises(CalibrationError, match='board'):
        merge([first, dict(second, board=dict(second['board'], tag_size=0.04))])


def test_tag_cluster_detector_reads_configured_ids():
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    image = np.full((480, 640), 255, np.uint8)
    for index, tag_id in enumerate((20, 21, 24)):
        marker = cv2.aruco.generateImageMarker(dictionary, tag_id, 180, borderBits=1)
        image[120:300, 60 + index * 190:240 + index * 190] = marker
    K = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1.0]])
    detector = TagClusterDetector([20, 21, 22, 23], 0.03)
    observation = detector.detect(image, K=K, dist=np.zeros(5))
    assert isinstance(observation, TagClusterObservation)
    assert [tag.tag_id for tag in observation.tags] == [20, 21]
    assert observation.groups.tolist() == [20] * 4 + [21] * 4
    for tag in observation.tags:
        assert tag.T_cam_tag is not None
        assert tag.reprojection_px < 0.5
        assert tag.T_cam_tag[2, 3] > 0
    assert TagClusterDetector([20, 21, 22, 23], 0.03, min_tags=3).detect(
        image, K=K, dist=np.zeros(5)) is None
    with pytest.raises(CalibrationError):
        TagClusterDetector([20, 20], 0.03)


def test_tag_without_quiet_zone_needs_subpixel_corner_refinement():
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    image = np.full((480, 640), 255, np.uint8)
    image[150:330, 200:380] = cv2.aruco.generateImageMarker(dictionary, 20, 180, borderBits=1)
    image[:, :200] = 60  # a dark box edge touching the tag: no white margin on that side
    image = cv2.GaussianBlur(image, (5, 5), 1.5)
    assert TagClusterDetector([20], 0.03).detect(image) is None
    observation = TagClusterDetector([20], 0.03, corner_refine='subpix').detect(image)
    assert [tag.tag_id for tag in observation.tags] == [20]
    with pytest.raises(CalibrationError):
        TagClusterDetector([20], 0.03, corner_refine='contour')


def test_tag_cluster_solver_recovers_extrinsics_tags_and_occluded_board():
    doc, holdout, truth, _ = _synthetic_dataset()
    state, report = solve(doc, source='factory', min_views=len(doc['views']))
    assert report['pooled_rms_px'] < 0.5
    np.testing.assert_allclose(state['extrinsic'], truth['extrinsic'], atol=2e-3)
    for tag_id, expected in truth['tag_poses'].items():
        np.testing.assert_allclose(state['tag_poses'][tag_id], expected, atol=1e-2)
    assert report['scene_board']['views'] == 4
    np.testing.assert_allclose(np.asarray(state['scene_board_pose']['T_base_board']),
                               truth['T_base_board'], atol=2e-3)

    verification = verify(state, holdout, min_views=8)
    assert verification['status'] == 'pass'
    assert verification['independent_verified'] is True
    assert verification['scene_board']['views'] == 2
    assert verification['scene_board']['status'] == 'pass'

    located = locate_tcp(state, holdout['views'][0])
    assert located is not None
    expected_base = pose_to_matrix(holdout['views'][0]['base_tcp'])
    assert np.linalg.norm(located[:3, 3] - expected_base[:3, 3]) < 0.005
    assert np.linalg.norm(matrix_to_rotvec(
        expected_base[:3, :3].T @ located[:3, :3])) < 0.01


def test_tag_cluster_verification_checks_identity_and_heldout_poses():
    doc, holdout, _, _ = _synthetic_dataset()
    state, _ = solve(doc, source='factory', min_views=len(doc['views']))
    with pytest.raises(CalibrationError):
        verify(state, doc, min_views=8)
    changed = copy.deepcopy(state)
    changed['board']['tag_ids'] = [20, 21, 22]
    with pytest.raises(CalibrationError):
        verify(changed, holdout, min_views=8)
    changed = copy.deepcopy(state)
    changed['extrinsic'][0, 3] += 0.05
    assert verify(changed, holdout, min_views=8)['status'] != 'pass'


def test_tag_cluster_requires_scene_board_only_when_configured():
    doc, _, _, _ = _synthetic_dataset()
    required = dict(doc, scene_board_required=True, scene_min_views=1)
    with pytest.raises(CalibrationError):
        solve(dict(required, views=[{k: v for k, v in view.items()
                                     if k != 'scene_board'} for view in doc['views']]),
              source='factory', min_views=len(doc['views']))
    state, report = solve(required, source='factory', min_views=len(doc['views']))
    assert report['scene_board']['status'] == 'ok'
    assert 'T_base_board' in state['scene_board_pose']


def test_capture_station_aggregates_tags_and_optional_scene_board():
    obj = _tag_object_points(0.03)
    uv = np.c_[np.arange(4) * 10 + 100.0, np.arange(4) * 5 + 100.0]
    tick = [time.perf_counter()]
    called = [0]

    class Camera:
        opened = True

        def snapshot(self):
            tick[0] += 0.1
            return CameraFrame(t=tick[0], rgb=np.zeros((24, 24, 3), np.uint8))

    class Scene:
        min_corners = 6

        def detect(self, image):
            called[0] += 1
            if called[0] % 2:
                return None
            return BoardObservation(
                np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]]),
                np.array([[10, 10], [20, 10], [20, 20], [10, 20]], float))

    def observation():
        return TagClusterObservation([
            TagDetection(20, obj, uv), TagDetection(21, obj, uv + 200.0)])

    camera = Camera()
    session = SimpleNamespace(
        camera=camera,
        robot=SimpleNamespace(state=lambda: SimpleNamespace(tcp=np.zeros(6))),
        detector=SimpleNamespace(min_corners=4, detect=lambda image: observation()),
        scene_detector=Scene())
    view = capture_station(session, frames=4, timeout=2.0)
    assert view is not None
    assert view['groups'] == [20] * 4 + [21] * 4
    assert len(view['image_points']) == 8
    assert view['scene_board']['frames'] == 2
    assert len(view['scene_board']['image_points']) == 4

    session.scene_detector = None
    view = capture_station(session, frames=4, timeout=2.0)
    assert view is not None and 'scene_board' not in view


def test_session_capture_stores_tags_without_requiring_board_pnp():
    obj = _tag_object_points(0.03)
    uv = np.c_[np.arange(4) * 10 + 100.0, np.arange(4) * 5 + 100.0]

    def detect(image, K=None, dist=None):
        return TagClusterObservation([TagDetection(20, obj, uv)])

    scene = SimpleNamespace(
        detect=lambda image, K=None, dist=None: BoardObservation(
            np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]]),
            np.array([[10, 10], [20, 10], [20, 20], [10, 20]], float)))
    camera = SimpleNamespace(name='external_camera', intrinsics=None, distortion=None)
    session = CalibrationSession(
        camera=camera, mode='eye_to_hand',
        detector=SimpleNamespace(is_tag_cluster=True, detect=detect),
        scene_detector=scene)
    observation = session.capture(image=np.zeros((24, 24, 3), np.uint8),
                                  base_tcp=[0.1, 0.2, 0.3, 0, 0, 0])
    assert observation is not None
    assert len(session.views) == 1 and len(session.base_tcp) == 1
    view = session.views[0]
    assert view['groups'] == [20] * 4
    assert view['base_tcp'] == [0.1, 0.2, 0.3, 0.0, 0.0, 0.0]
    assert 'scene_board' in view
    assert session.images[0].shape == (24, 24, 3)


def test_session_save_tag_cluster_without_quality_protocol(tmp_path):
    doc, _, truth, views = _synthetic_dataset()
    K = np.asarray(doc['intrinsics']['K'], float)
    dist = np.asarray(doc['intrinsics']['dist'], float)
    camera = SimpleNamespace(name='external_camera', serial='123', width=640,
                             height=480, intrinsics=K, distortion=dist)
    session = CalibrationSession(camera=camera, mode='eye_to_hand',
                                 detector=SimpleNamespace(is_tag_cluster=True))
    session.views = views[:14]
    session.base_tcp = [np.asarray(view['base_tcp'], float) for view in session.views]
    cfg = CalibrateOptions(
        kind='handeye', eye='eye_to_hand', board='tag_cluster',
        tag_dictionary='DICT_APRILTAG_36h11', tag_ids=[20, 21, 22, 23],
        tag_size=0.03, min_tags=1, scene_board='hybrid',
        scene_board_preset='hybrid_v3', scene_squares=[5, 6],
        scene_square_size=0.024, scene_marker_size=0.018,
        min_samples=14, verify_after=False, quality_protocol=False,
        intrinsics_mode='factory')
    summary = session.save(tmp_path / 'calibration.json', cfg=cfg)
    assert summary['camera'] == 'external_camera'
    assert set(summary['tag_poses']) == {'20', '21', '22', '23'}
    stored = json.loads((tmp_path / 'calibration.json').read_text(encoding='utf-8'))
    entry = stored['cameras']['external_camera']
    np.testing.assert_allclose(np.asarray(entry['base_camera']), truth['extrinsic'],
                               atol=2e-3)
    assert entry['meta']['tag_poses']['20']


def test_tag_cluster_finish_writes_store_and_reports(tmp_path):
    doc, _, truth, views = _synthetic_dataset()
    K = np.asarray(doc['intrinsics']['K'], float)
    dist = np.asarray(doc['intrinsics']['dist'], float)
    camera = SimpleNamespace(name='external_camera', serial='123', width=640,
                             height=480, intrinsics=K, distortion=dist)
    cfg = CalibrateOptions(
        kind='handeye', eye='eye_to_hand', board='tag_cluster',
        tag_dictionary='DICT_APRILTAG_36h11', tag_ids=[20, 21, 22, 23],
        tag_size=0.03, min_tags=1, scene_board='hybrid',
        scene_board_preset='hybrid_v3', scene_squares=[5, 6],
        scene_square_size=0.024, scene_marker_size=0.018,
        min_samples=14, verify_samples=8, verify_after=True,
        quality_protocol=True, intrinsics_mode='factory')
    path = tmp_path / 'run' / 'calibration.json'
    with contextlib.redirect_stdout(io.StringIO()):
        code = finish(SimpleNamespace(camera=camera), cfg, path, views)
    assert code == 0
    stored = json.loads(path.read_text(encoding='utf-8'))['cameras']['external_camera']
    np.testing.assert_allclose(np.asarray(stored['base_camera']), truth['extrinsic'],
                               atol=2e-3)
    assert set(stored['meta']['tag_poses']) == {'20', '21', '22', '23'}
    assert 'T_base_board' in stored['meta']['scene_board_pose']
    report = json.loads((path.parent / 'report.json').read_text(encoding='utf-8'))
    assert report['verification']['status'] == 'pass'
    assert (path.parent / 'verify.json').exists()
    assert (path.parent / 'overlays').is_dir()


def test_tag_cluster_auto_sweep_uses_joint_walker_and_explicit_poses():
    from robot_toolkit.calibrate import auto

    class Robot:
        def state(self):
            return SimpleNamespace(q=np.zeros(6))

    cfg = CalibrateOptions(board='tag_cluster', eye='eye_to_hand', auto=True,
                           pose_count=10, pose_delta_rad=0.4, sweep_step_rad=0.1)
    robot = Robot()
    plan = auto.sweep_stations(robot, cfg, robot.state(), 4)
    assert plan['source'] == 'sweep' and plan['walker'] is not None
    explicit = CalibrateOptions(poses=[[0.1, 0.2, 0.3, 0.0, 0.0, 0.0],
                                       [0.2, 0.1, 0.4, 0.0, 0.0, 0.0]])
    plan = auto.sweep_stations(robot, explicit, robot.state(), 2)
    assert plan['source'] == 'poses' and len(plan['stations']) == 2
    detector = TagClusterDetector([20, 21], 0.03)
    assert auto.board_centre_xy(detector) is None


def test_tag_cluster_task_config_loads():
    task = load_task_config('piper_calibrate_tags_v3')
    assert task.calibrate.board == 'tag_cluster'
    assert task.calibrate.eye == 'eye_to_hand'
    assert task.calibrate.tag_ids == [20, 21, 22, 23]
    assert task.calibrate.tag_size == pytest.approx(0.03)
    assert task.calibrate.scene_board == 'hybrid'
    detector = build_detector(task.calibrate)
    scene = build_scene_detector(task.calibrate)
    assert isinstance(detector, TagClusterDetector)
    assert scene is not None and getattr(scene, 'preset') == 'hybrid_v3'


def test_start_evaluation_prefers_starts_that_see_tags_closer_and_from_more_angles():
    from robot_toolkit.calibrate.start_eval import evaluate_start

    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    # Camera at the origin looking along +z; the "arm" maps q to a TCP in front of it:
    # q[0..2] position offsets, q[3..5] a rotation vector of the tool.
    camera = np.eye(4)

    def fk(q, distance):
        q = np.asarray(q, float)
        return np.r_[q[0], q[1], distance + q[2], np.pi + q[3], q[4], q[5]]

    prior = dict(extrinsic=camera.tolist(), K=K.tolist(), dist=[0.0] * 5, image_size=[640, 480],
                 tag_poses={'22': np.eye(4).tolist()})
    common = dict(tag_size=0.03, radius=0.3, weights=[0.2, 0.2, 0.2, 1, 1, 1], samples=300,
                  views=24, seed=3)
    near = evaluate_start(lambda q: fk(q, 0.35), np.zeros(6), prior, **common)
    far = evaluate_start(lambda q: fk(q, 0.7), np.zeros(6), prior, **common)
    assert near.visible > 0 and far.visible > 0
    assert near.mean_tag_side_px > far.mean_tag_side_px
    assert near.sigma_translation_mm < far.sigma_translation_mm
    narrow = evaluate_start(lambda q: fk(q, 0.35), np.zeros(6), prior, **dict(common, radius=0.05))
    assert narrow.sigma_rotation_deg > near.sigma_rotation_deg      # little rotation, little information
    away = evaluate_start(lambda q: np.r_[q[0], q[1], 0.35 + q[2], 0.0, 0.0, 0.0], np.zeros(6), prior,
                          **dict(common, weights=[0.2, 0.2, 0.2, 0, 0, 0]))
    assert away.visible == 0 and away.sigma_translation_mm == float('inf')   # tag faces away
