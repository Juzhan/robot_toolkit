"""Hardware-free tests for the 6 x 6 AprilGrid Tag6-150 scene board."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')

from robot_toolkit.calibrate.aprilgrid import AprilGridDetector  # noqa: E402
from robot_toolkit.calibrate.identity import calibration_identity  # noqa: E402
from robot_toolkit.calibrate.targets import build_scene_detector  # noqa: E402
from robot_toolkit.errors import CalibrationError  # noqa: E402
from robot_toolkit.tasks.config import load_task_config  # noqa: E402


def _render_board(pitch_px=214, tag_px=165, corner_px=49, canvas=1600):
    """Straight-on rendering of the physical Tag6-150 board (upright, y down)."""
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    image = np.full((canvas, canvas), 255, dtype=np.uint8)
    first_center = (canvas - 5 * pitch_px) // 2  # tag centre of col 0 / bottom row
    centres = [first_center + i * pitch_px for i in range(6)]
    vertices = [first_center - pitch_px // 2 + i * pitch_px for i in range(7)]
    for vy in vertices:
        for vx in vertices:
            half = corner_px // 2
            image[vy - half:vy + half, vx - half:vx + half] = 0
    for row in range(6):  # row 0 is the bottom row in the physical board
        for col in range(6):
            marker_id = row * 6 + col
            # Image y grows downward: physical bottom row (row 0) sits at the largest y.
            cx = centres[col]
            y = centres[-1] - row * pitch_px
            half = tag_px // 2
            marker = cv2.aruco.generateImageMarker(dictionary, marker_id, tag_px, borderBits=1)
            image[y - half:y - half + tag_px, cx - half:cx - half + tag_px] = marker
    return image


def test_aprilgrid_tag6_geometry_and_scaling():
    detector = AprilGridDetector('tag6_150')
    layout = detector.layout()
    assert layout['grid'] == [6, 6]
    assert layout['tag_size'] == pytest.approx(0.0165)
    assert layout['spacing'] == pytest.approx(0.00495)
    assert layout['corner_size'] == pytest.approx(0.00495)
    assert layout['board_size'] == pytest.approx(0.150)
    assert layout['pitch'] == pytest.approx(0.02145)
    assert detector.tag_ids == list(range(36))
    # Origin at the board's lower-left corner: ID 0 bottom-left, ID 35 top-right.
    assert detector.tag_center(0) == pytest.approx((0.021375, 0.021375))
    assert detector.tag_center(5) == pytest.approx((0.128625, 0.021375))
    assert detector.tag_center(30) == pytest.approx((0.021375, 0.128625))
    assert detector.tag_center(35) == pytest.approx((0.128625, 0.128625))
    corners = detector.object_points(0)
    assert corners[:, 0].min() == pytest.approx(0.021375 - 0.00825)
    assert corners[:, 1].max() == pytest.approx(0.021375 + 0.00825)

    scaled = AprilGridDetector('tag6_150', tag_size=0.016)
    assert scaled.layout()['scale'] == pytest.approx(0.016 / 0.0165)
    assert scaled.tag_size == pytest.approx(0.016)
    assert scaled.spacing == pytest.approx(0.00495 * 0.016 / 0.0165)
    assert scaled.board_size == pytest.approx(0.150 * 0.016 / 0.0165)

    with pytest.raises(CalibrationError):
        AprilGridDetector('unknown')
    with pytest.raises(CalibrationError):
        detector.tag_center(36)


def test_aprilgrid_detector_decodes_all_ids_and_solves_pose():
    image = _render_board()
    detector = AprilGridDetector('tag6_150')
    observation = detector.detect(image)
    assert observation is not None
    ids = sorted(set(observation.groups.tolist()))
    assert ids == list(range(36))
    assert len(observation.object_points) == 144
    assert len(observation.image_points) == 144
    assert observation.T_cam_board is None

    K = np.array([[1500.0, 0.0, 800.0], [0.0, 1500.0, 800.0], [0.0, 0.0, 1.0]])
    solved = detector.detect(image, K=K, dist=np.zeros(5))
    assert solved is not None and solved.T_cam_board is not None
    assert np.isfinite(solved.T_cam_board).all()
    import cv2
    rvec = cv2.Rodrigues(solved.T_cam_board[:3, :3])[0]
    projected, _ = cv2.projectPoints(solved.object_points, rvec,
                                     solved.T_cam_board[:3, 3], K, np.zeros(5))
    residual = np.sqrt(np.mean(np.sum(
        (projected.reshape(-1, 2) - solved.image_points) ** 2, axis=1)))
    assert residual < 1.5


def test_aprilgrid_detector_handles_partial_occlusion():
    image = _render_board()
    image[:760, :760] = 255  # hide the top-left tags
    detector = AprilGridDetector('tag6_150')
    observation = detector.detect(image)
    assert observation is not None
    ids = set(observation.groups.tolist())
    assert len(ids) >= 12
    # Top-left IDs (30-32) are covered; bottom-left ID 0 and top-right ID 35 remain.
    assert 35 in ids and 0 in ids and 30 not in ids
    assert len(observation.image_points) == 4 * len(ids)


def test_tag6_task_config_loads_aprilgrid_scene_detector():
    task = load_task_config('piper_calibrate_tags_tag6')
    assert task.calibrate.board == 'tag_cluster'
    assert task.calibrate.eye == 'eye_to_hand'
    # Fixed Tag6-150 board occupies AprilTag 36h11 IDs 0-35, so the end-effector tags use 36-39.
    assert task.calibrate.tag_ids == [36, 37, 38, 39]
    assert task.calibrate.tag_size == pytest.approx(0.030)
    assert task.calibrate.scene_board == 'aprilgrid'
    assert task.calibrate.scene_board_preset == 'tag6_150'
    assert task.calibrate.scene_square_size == pytest.approx(0.0165)
    detector = build_scene_detector(task.calibrate)
    assert isinstance(detector, AprilGridDetector)
    assert detector.preset == 'tag6_150'
    assert detector.tag_size == pytest.approx(0.0165)
    identity = calibration_identity(
        SimpleNamespace(name='external_camera', serial='', width=640, height=480),
        task.calibrate,
    )
    assert identity['scene_board']['pattern'] == 'aprilgrid'
    assert identity['scene_board']['preset'] == 'tag6_150'
    assert identity['scene_board']['tag_size'] == pytest.approx(0.0165)
