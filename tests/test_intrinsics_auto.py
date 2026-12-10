"""Intrinsics sweep planning and fit, without hardware."""

import unittest

import numpy as np

from robot_toolkit.calibrate.auto import board_centre_xy, look_at_poses
from robot_toolkit.calibrate.intrinsics import project_points
from robot_toolkit.calibrate.intrinsics_auto import (_fit_intrinsics, _stations, camera_side,
                                                     sweep_poses)
from robot_toolkit.calibrate.options import CalibrateOptions
from robot_toolkit.core.mathutils import invert_transform, pose_to_matrix, rotvec_to_matrix


class _FakeRobot:
    """Joints double as the TCP pose, so IK is the identity mapping."""

    def __init__(self):
        self._q = np.zeros(6)

    def state(self):
        return type('State', (), {'q': self._q.copy(), 'tcp': self._q.copy()})()

    def forward_kinematics(self, joints):
        return np.asarray(joints, float)

    def inverse_kinematics(self, pose, seed=None):
        self._q = np.asarray(pose, float)[:6].copy()
        return self._q.copy()


def _views(k_true, dist_true, n=24, seed=5):
    rng = np.random.default_rng(seed)
    columns, rows, size = 6, 5, 0.03
    grid = np.zeros((columns * rows, 3))
    grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * size
    centre = grid[:, :2].mean(axis=0)
    views = []
    while len(views) < n:
        rotation = rotvec_to_matrix(rng.normal(0, 0.35, 3))
        # Spread the board over the frame, which is what the sweep is for.
        translation = np.array([rng.uniform(-0.08, 0.08) + centre[0],
                                rng.uniform(-0.06, 0.06) + centre[1] - centre[1],
                                rng.uniform(0.30, 0.45)])
        image = project_points(grid, k_true, dist_true, rotation, translation)
        if (image[:, 0].min() < 5 or image[:, 0].max() > 635
                or image[:, 1].min() < 5 or image[:, 1].max() > 475):
            continue
        views.append({'object_points': grid, 'image_points': image})
    return views


class IntrinsicsSweepTests(unittest.TestCase):
    # OpenCV board frame for a sheet on the table seen from above: z points down,
    # into the table, away from the camera. Yawed so x/y are not the base axes.
    BOARD = np.eye(4)
    BOARD[:3, :3] = rotvec_to_matrix([0.0, 0.0, 0.3]) @ rotvec_to_matrix([np.pi, 0.0, 0.0])
    BOARD[:3, 3] = [0.30, 0.05, 0.05]

    def test_board_centre_lands_on_the_principal_point(self):
        centre = np.array([0.143, 0.064])
        side = camera_side(self.BOARD, self.BOARD[:3, 3] + [0.0, 0.0, 0.4])
        self.assertEqual(side, -1.0)
        (_, pose), = sweep_poses(self.BOARD, centre, [[0.0, 0.0]], [0.40], side=side)
        # Regression: flipping the frame to make z face the camera mirrored y and
        # put the sheet 2*centre_y off axis, off the bottom of the image.
        in_camera = invert_transform(pose) @ np.array([centre[0], centre[1], 0.0, 1.0])
        np.testing.assert_allclose(in_camera[:3], [0.0, 0.0, 0.40], atol=1e-9)
        camera_in_base = (self.BOARD @ pose)[:3, 3]
        self.assertAlmostEqual(float(camera_in_base[2]), 0.05 + 0.40, places=9)

    def test_sweep_swings_the_wrist_instead_of_the_shoulder(self):
        centre = np.array([0.131, 0.061])
        poses = sweep_poses(self.BOARD, centre, [0.0, 0.14, -0.14], [0.38])
        self.assertEqual(len(poses), 9)
        eyes = np.array([pose[:3, 3] for _, pose in poses])
        np.testing.assert_allclose(eyes, np.tile([centre[0], centre[1], -0.38], (9, 1)),
                                   atol=1e-9)
        axes = np.array([(self.BOARD @ pose)[:3, 2] for _, pose in poses])
        angles = np.degrees(np.arccos(np.clip(axes @ axes[0], -1.0, 1.0)))
        expected = np.degrees(np.arctan(np.hypot(0.14, 0.14) / 0.38))
        self.assertAlmostEqual(float(angles.max()), expected, delta=0.5)
        # Every aim point is on the sheet plane and in front of the camera.
        for (_, pose), (dx, dy) in zip(poses, [(a, b) for a in (0.0, 0.14, -0.14)
                                               for b in (0.0, 0.14, -0.14)]):
            aim = invert_transform(pose) @ np.array([centre[0] + dx, centre[1] + dy, 0.0, 1.0])
            self.assertAlmostEqual(float(np.hypot(aim[0], aim[1])), 0.0, places=9)
            self.assertGreater(float(aim[2]), 0.0)

    def test_stations_stay_above_the_table(self):
        robot = _FakeRobot()
        robot._q = np.array([0.30, 0.05, 0.60, np.pi, 0.0, 0.0])
        cfg = CalibrateOptions(intrinsics_offsets=[0.0, 0.1], intrinsics_distances=[0.36, 0.46])
        stations = _stations(robot, cfg, self.BOARD, np.array([0.143, 0.064]), np.eye(4),
                             cfg.intrinsics_offsets, cfg.intrinsics_distances)
        self.assertEqual(len(stations), 8)
        heights = sorted({round(s['eye_m'][2], 6) for s in stations})
        self.assertEqual(heights, [round(0.05 + 0.36, 6), round(0.05 + 0.46, 6)])

    def test_hybrid_aim_centre_sits_between_the_two_patches(self):
        from robot_toolkit.calibrate.hybrid import HybridDetector
        detector = HybridDetector(preset='hybrid_v3')
        cx, cy = board_centre_xy(detector)
        layout = detector.layout()
        charuco_right = float(np.max(detector.object_grid()[:, 0]))
        # The hand-eye grid used a constant from the old 7x10 sheet (78, 117) mm,
        # which is off the v3 sheet; the centre must come from the layout.
        self.assertGreater(cx, charuco_right)
        self.assertLess(cx, layout['offset'][0])
        self.assertAlmostEqual(cy, 0.064, delta=0.002)

    def test_default_offsets_stay_narrow_for_hand_eye(self):
        robot = _FakeRobot()
        cfg = CalibrateOptions()
        board = pose_to_matrix([0.30, 0.0, 0.05, np.pi, 0.0, 0.0])
        tcp_cam = pose_to_matrix([0.0, 0.0, 0.14, 0.0, 0.0, 0.0])
        stations = look_at_poses(robot, cfg, board, tcp_cam)
        eyes = np.array([s['eye_m'] for s in stations])
        widest = 2 * max(abs(v) for v in cfg.aim_grid_offsets)
        self.assertAlmostEqual(float(np.ptp(eyes[:, 0])), widest, delta=0.02)

    def test_fit_picks_the_model_that_generalises(self):
        k_true = np.array([[611.0, 0.0, 317.4], [0.0, 611.0, 247.2], [0.0, 0.0, 1.0]])
        dist_true = np.array([0.16, -0.35, 0.0, 0.0, 0.0])
        views = _views(k_true, dist_true)
        result = _fit_intrinsics(views, (640, 480))
        self.assertIn(result['model'], ('full', 'k2'))
        self.assertAlmostEqual(result['K'][0][0] / k_true[0, 0], 1.0, delta=0.03)
        self.assertAlmostEqual(result['K'][1][1] / k_true[1, 1], 1.0, delta=0.03)
        self.assertLess(result['rms_px'], 1.0)
        self.assertIn('fx_half_spread_pct', result)

    def test_fit_without_distortion_reports_a_clean_model(self):
        k_true = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
        views = _views(k_true, np.zeros(5), n=20, seed=11)
        result = _fit_intrinsics(views, (640, 480))
        self.assertAlmostEqual(result['K'][0][0] / 600.0, 1.0, delta=0.02)
        self.assertLess(abs(result['dist'][0]), 0.05)


if __name__ == '__main__':
    unittest.main()
