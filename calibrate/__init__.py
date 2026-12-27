"""Calibration: intrinsics (Zhang), hand-eye (AX=XB) and a JSON store."""

from .handeye import (HandEyeResult, camera_pose_from_robot, solve_hand_eye,
                      solve_ax_xb)
from .intrinsics import (IntrinsicsResult, calibrate_checkerboard, estimate_intrinsics,
                         planar_homography, project_points, undistort_points)
from .capture import (BoardObservation, CalibrationSession, CharucoDetector,
                      ChessboardDetector)
from .hybrid import HybridDetector, preset_for_squares
from .aprilgrid import AprilGridDetector, preset_for_grid
from .tag_cluster import (TagClusterDetector, TagClusterObservation, TagDetection,
                          locate_tcp)
from .targets import build_detector, build_scene_detector
from .board_shape import apply_shape, build_shape, describe_shape, shape_size
from .store import CalibrationStore, CameraCalibration
from .options import CalibrateOptions
from .auto import run_auto, run_stations, screen, sweep_poses

__all__ = [
    'CalibrateOptions',
    'run_auto',
    'run_stations',
    'screen',
    'sweep_poses',
    'HandEyeResult',
    'camera_pose_from_robot',
    'solve_hand_eye',
    'solve_ax_xb',
    'IntrinsicsResult',
    'calibrate_checkerboard',
    'estimate_intrinsics',
    'planar_homography',
    'project_points',
    'undistort_points',
    'CalibrationStore',
    'CameraCalibration',
    'CalibrationSession',
    'ChessboardDetector',
    'CharucoDetector',
    'HybridDetector',
    'preset_for_squares',
    'AprilGridDetector',
    'preset_for_grid',
    'TagClusterDetector',
    'TagClusterObservation',
    'TagDetection',
    'locate_tcp',
    'build_detector',
    'build_scene_detector',
    'apply_shape',
    'build_shape',
    'describe_shape',
    'shape_size',
    'BoardObservation',
]
