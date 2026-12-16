"""Board deformation as a fitted calibration variable (hardware-free)."""

import unittest

import numpy as np

from robot_toolkit.calibrate.board_shape import (apply_shape, build_shape,
                                                 describe_shape, shape_size)
from robot_toolkit.calibrate.hybrid import HybridDetector
from robot_toolkit.calibrate.quality import project, solve, verify
from robot_toolkit.core.mathutils import pose_to_matrix, rotvec_to_matrix
from robot_toolkit.errors import CalibrationError


def _sheet(columns=6, rows=5, size=0.03, two_patches=False):
    grid = np.zeros((columns * rows, 3))
    grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * size
    groups = None
    if two_patches:
        groups = (grid[:, 0] > grid[:, 0].mean()).astype(int)
    return grid, groups


def _views(state, grid, groups=None, samples=27, seed=3):
    rng = np.random.default_rng(seed)
    views = []
    for index in range(samples):
        pose = np.r_[rng.uniform(-0.04, 0.04, 3), rng.uniform(-0.25, 0.25, 3)]
        view = dict(index=index, base_tcp=pose.tolist(), object_points=grid.tolist())
        if groups is not None:
            view['groups'] = groups.tolist()
        view['image_points'] = project(state, view).tolist()
        views.append(view)
    return views


def _doc(views, shape='none'):
    return dict(schema='robot_toolkit.calibration.views.v1', camera='test', serial='1',
                mode='eye_in_hand', board={'test': True}, image_size=[640, 480],
                intrinsics=dict(K=[[600., 0, 320], [0, 600., 240], [0, 0, 1]], dist=[0.] * 5),
                shape=dict(kind=shape), views=views)


class BoardShapeTests(unittest.TestCase):
    def test_quadratic_modes_are_orthogonal_to_rigid_motion(self):
        grid, _ = _sheet()
        shape = build_shape('quadratic', grid)
        for mode in np.eye(3):
            z = apply_shape(shape, mode, grid)[:, 2]
            # z, x*z and y*z must vanish over the fitted points, otherwise the
            # board pose could absorb the deformation instead of the model.
            for column in (np.ones_like(z), grid[:, 0] - grid[:, 0].mean(),
                           grid[:, 1] - grid[:, 1].mean()):
                self.assertAlmostEqual(float(column @ z), 0.0, places=9)
            self.assertGreater(np.abs(z).max(), 1e-4)

    def test_quadratic_shape_recovers_a_sagging_board(self):
        grid, _ = _sheet()
        truth = dict(mode='eye_in_hand', K=np.array([[600., 0, 320], [0, 600., 240], [0, 0, 1]]),
                     dist=np.zeros(5), extrinsic=pose_to_matrix([0.02, -0.01, 0.05, 0.1, -0.2, 0.3]),
                     target=pose_to_matrix([0, 0, 0.7, 0, 0, 0]))
        sag = build_shape('quadratic', grid)
        truth['shape'] = dict(sag, params=[1.0, 0.3, 0.7])      # 3.4 mm across the sheet
        described = describe_shape(sag, truth['shape']['params'])
        self.assertGreater(described['sag_mm'], 3.0)
        views = _views(truth, grid, samples=35)

        rigid_state, rigid = solve(_doc(views[:27]), source='factory', min_views=27)
        shaped_state, shaped = solve(_doc(views[:27], 'quadratic'), source='factory', min_views=27)

        self.assertGreater(rigid['pooled_rms_px'], 0.25)
        self.assertLess(shaped['pooled_rms_px'], 1e-3)
        error_rigid = np.linalg.norm(rigid_state['extrinsic'][:3, 3] - truth['extrinsic'][:3, 3])
        error_shaped = np.linalg.norm(shaped_state['extrinsic'][:3, 3] - truth['extrinsic'][:3, 3])
        self.assertLess(error_shaped, error_rigid / 10)
        self.assertAlmostEqual(shaped['board_shape']['sag_mm'], described['sag_mm'], places=6)
        self.assertGreater(shaped['shape_comparison']['rigid_train_rms_px'],
                           shaped['shape_comparison']['with_shape_train_rms_px'])
        # The solved shape must survive the JSON round trip and transfer to
        # held-out views, otherwise independent verification would be meaningless.
        import json
        import tempfile
        from pathlib import Path

        from robot_toolkit.calibrate.quality import write_json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'solution.json'
            write_json(path, shaped_state)
            stored = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(verify(stored, _doc(views[27:], 'quadratic'))['status'], 'pass')

    def test_fold_needs_both_patches(self):
        grid, _ = _sheet()
        with self.assertRaises(CalibrationError):
            build_shape('fold', grid)
        with self.assertRaises(CalibrationError):
            build_shape('fold', grid, groups=np.zeros(len(grid), int))

    def test_fold_only_moves_the_second_patch(self):
        grid, groups = _sheet(two_patches=True)
        shape = build_shape('fold', grid, groups)
        self.assertEqual(shape_size(shape), 6)
        moved = apply_shape(shape, [0.0, 0.02, 0.0, 0, 0, 0.001], grid, groups)
        self.assertTrue(np.allclose(moved[groups == 0], grid[groups == 0]))
        self.assertFalse(np.allclose(moved[groups == 1], grid[groups == 1]))

    def test_fold_recovers_a_tilted_patch(self):
        grid, groups = _sheet(columns=8, size=0.035, two_patches=True)
        truth = dict(mode='eye_in_hand', K=np.array([[600., 0, 320], [0, 600., 240], [0, 0, 1]]),
                     dist=np.zeros(5), extrinsic=pose_to_matrix([0.02, -0.01, 0.05, 0.1, -0.2, 0.3]),
                     target=pose_to_matrix([0, 0, 0.7, 0, 0, 0]))
        fold = build_shape('fold', grid, groups)
        truth['shape'] = dict(fold, params=[0.0, np.deg2rad(2.5), 0.0, 0, 0, 0])
        views = _views(truth, grid, groups)

        rigid_state, rigid = solve(_doc(views), source='factory', min_views=27)
        shaped_state, shaped = solve(_doc(views, 'fold'), source='factory', min_views=27)

        self.assertGreater(rigid['pooled_rms_px'], 0.25)
        self.assertLess(shaped['pooled_rms_px'], 1e-3)
        self.assertAlmostEqual(shaped['board_shape']['angle_deg'], 2.5, delta=0.05)


class HybridDetectorTests(unittest.TestCase):
    def test_composed_sheet_is_detected_in_both_targets(self):
        detector = HybridDetector(preset='hybrid_v3')
        layout = detector.layout()
        detector._ensure()
        ppm, origin = 2000.0, (10, 10)
        charuco_image = detector._board.generateImage(
            (int(round(layout['squares'][0] * layout['square_size'] * ppm)),
             int(round(layout['squares'][1] * layout['square_size'] * ppm))),
            marginSize=0, borderBits=1)
        grid_image = detector._grid_board.generateImage(
            (int(round(layout['grid'][0] * layout['tag_size'] * ppm
                       + (layout['grid'][0] - 1) * layout['tag_gap'] * ppm)),
             int(round(layout['grid'][1] * layout['tag_size'] * ppm
                       + (layout['grid'][1] - 1) * layout['tag_gap'] * ppm))),
            marginSize=0, borderBits=1)
        ox = int(round(layout['offset'][0] * ppm))
        oy = int(round(layout['offset'][1] * ppm))
        canvas = np.full((520, 820), 255, np.uint8)
        canvas[origin[1]:origin[1] + charuco_image.shape[0],
               origin[0]:origin[0] + charuco_image.shape[1]] = charuco_image
        canvas[origin[1] + oy:origin[1] + oy + grid_image.shape[0],
               origin[0] + ox:origin[0] + ox + grid_image.shape[1]] = grid_image

        observation = detector.detect(canvas)
        self.assertIsNotNone(observation)
        groups = np.asarray(observation.groups)
        self.assertEqual(set(groups.tolist()), {0, 1})
        self.assertEqual(int((groups == 0).sum()), len(detector.object_grid()))
        object_points = np.asarray(observation.object_points)
        # The AprilGrid must sit at the offset printed on the sheet, in the
        # ChArUco board frame.
        self.assertAlmostEqual(object_points[groups == 1, 0].min(), layout['offset'][0], places=9)
        self.assertAlmostEqual(object_points[groups == 1, 1].min(), layout['offset'][1], places=9)
        self.assertAlmostEqual(object_points[groups == 0, 0].min(), layout['square_size'], places=9)

        # A 2000 px/m render is a flat sheet 1 m in front of a 2000 px camera,
        # so PnP must return exactly that pose.
        K = np.array([[2000.0, 0, 410], [0, 2000.0, 260], [0, 0, 1]])
        posed = detector.detect(canvas, K=K, dist=np.zeros(5))
        self.assertIsNotNone(posed.T_cam_board)
        expected = np.array([(origin[0] - 410) / 2000.0, (origin[1] - 260) / 2000.0, 1.0])
        np.testing.assert_allclose(posed.T_cam_board[:3, 3], expected, atol=2e-3)

    def test_grid_corners_follow_a_sub_pixel_shift(self):
        # Integer contour vertices would make the frame-to-frame jitter gate
        # reject views from a still arm. Render 8x, shift by whole high-res
        # pixels and area-downsample, so the true shift is exactly (3/8, 5/8) px.
        import cv2
        detector = HybridDetector(preset='hybrid_v3')
        layout = detector.layout()
        scale = 8
        side = int(round((4 * layout['tag_size'] + 3 * layout['tag_gap']) * 1600 * scale))
        grid = detector._grid_board.generateImage((side, side), marginSize=0, borderBits=1)

        def render(dx, dy):
            canvas = np.full((side + 80 * scale, side + 80 * scale), 255, np.uint8)
            top, left = 40 * scale + dy, 40 * scale + dx
            canvas[top:top + side, left:left + side] = grid
            centre = (canvas.shape[1] / 2, canvas.shape[0] / 2)
            canvas = cv2.warpAffine(canvas, cv2.getRotationMatrix2D(centre, 7.0, 1.0),
                                    canvas.shape[::-1], flags=cv2.INTER_AREA,
                                    borderValue=255)
            return cv2.resize(canvas, (canvas.shape[1] // scale, canvas.shape[0] // scale),
                              interpolation=cv2.INTER_AREA)

        def tag_points(image):
            obs = detector.detect(image)
            mask = np.asarray(obs.groups) == 1
            return {tuple(o): p for o, p in zip(np.asarray(obs.object_points)[mask],
                                                np.asarray(obs.image_points)[mask])}
        before, after = tag_points(render(0, 0)), tag_points(render(3, 5))
        common = sorted(set(before) & set(after))
        self.assertEqual(len(common), 64)
        offsets = np.array([after[key] - before[key] for key in common])
        np.testing.assert_allclose(np.median(offsets, axis=0), [3 / 8, 5 / 8], atol=0.1)


class HybridCaptureTests(unittest.TestCase):
    def test_station_keeps_sub_board_ids(self):
        import time
        from types import SimpleNamespace

        from robot_toolkit.calibrate.capture import BoardObservation
        from robot_toolkit.calibrate.protocol import capture_station
        from robot_toolkit.camera.base import CameraFrame

        objects = np.c_[np.arange(6) * 0.03, np.zeros((6, 2))]
        points = np.c_[np.arange(6) + 10.0, np.full(6, 10.0)]
        groups = np.array([0, 0, 0, 1, 1, 1])
        camera = SimpleNamespace(snapshot=lambda: CameraFrame(
            t=time.perf_counter(), rgb=np.zeros((24, 24, 3), np.uint8)))
        session = SimpleNamespace(
            camera=camera,
            robot=SimpleNamespace(state=lambda: SimpleNamespace(tcp=np.zeros(6))),
            detector=SimpleNamespace(min_corners=6, detect=lambda image: BoardObservation(
                objects, points, groups=groups)))
        result = capture_station(session, frames=6)
        self.assertEqual(len(result['groups']), len(result['object_points']))
        found = dict(zip((tuple(obj) for obj in result['object_points']), result['groups']))
        for obj, group in zip(objects, groups):
            self.assertEqual(found[tuple(obj)], group)


if __name__ == '__main__':
    unittest.main()
