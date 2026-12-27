"""Construct calibration target detectors from task options."""
from __future__ import annotations

from ..errors import CalibrationError


def _hybrid_preset(cfg, prefix=''):
    preset = getattr(cfg, f'{prefix}board_preset', '') or ''
    if preset:
        return preset
    from .hybrid import preset_for_squares
    return preset_for_squares(getattr(cfg, f'{prefix}squares'))


def build_detector(cfg):
    """Detector for the calibration target selected by ``cfg.board``."""
    kind = str(getattr(cfg, 'board', '')).strip().lower()
    if kind == 'tag_cluster':
        from .tag_cluster import TagClusterDetector
        return TagClusterDetector(
            tag_ids=getattr(cfg, 'tag_ids', []),
            tag_size=float(getattr(cfg, 'tag_size', 0.0)),
            dictionary=str(getattr(cfg, 'tag_dictionary', 'DICT_APRILTAG_36h11')),
            min_tags=int(getattr(cfg, 'min_tags', 1)),
            corner_refine=str(getattr(cfg, 'tag_corner_refine', 'apriltag')),
        )
    if kind == 'hybrid':
        from .hybrid import HybridDetector
        return HybridDetector(
            preset=_hybrid_preset(cfg),
            square_size=float(cfg.square_size),
            min_corners=int(cfg.min_corners),
        )
    if kind == 'charuco':
        from .capture import CharucoDetector
        return CharucoDetector(
            squares=tuple(int(value) for value in cfg.squares),
            square_size=float(cfg.square_size),
            marker_size=float(cfg.marker_size),
            aruco_dict=str(cfg.aruco_dict),
            min_corners=int(cfg.min_corners),
        )
    if kind == 'chessboard':
        from .capture import ChessboardDetector
        return ChessboardDetector(
            pattern=tuple(int(value) for value in cfg.pattern),
            square_size=float(cfg.square_size),
        )
    if kind == 'aprilgrid':
        from .aprilgrid import AprilGridDetector
        # square_size is the measured tag black-square edge (0 keeps the preset's nominal size).
        return AprilGridDetector(
            preset=str(getattr(cfg, 'board_preset', '') or 'tag6_150'),
            tag_size=float(getattr(cfg, 'square_size', 0.0) or 0.0),
            min_corners=int(cfg.min_corners),
            corner_refine=str(getattr(cfg, 'tag_corner_refine', 'apriltag')),
        )
    raise CalibrationError(f'unknown calibration board {kind!r}')


def build_scene_detector(cfg):
    """Optional fixed scene-board detector (for ``board='tag_cluster'``)."""
    kind = str(getattr(cfg, 'scene_board', '') or '').strip().lower()
    if not kind:
        return None
    minimum = int(getattr(cfg, 'scene_min_corners', 6) or 6)
    square_size = float(getattr(cfg, 'scene_square_size', 0.0) or 0.0)
    if kind == 'hybrid':
        from .hybrid import HybridDetector
        preset = getattr(cfg, 'scene_board_preset', '') or ''
        if not preset:
            from .hybrid import preset_for_squares
            preset = preset_for_squares(getattr(cfg, 'scene_squares'))
        return HybridDetector(preset=preset, square_size=square_size, min_corners=minimum)
    if kind == 'charuco':
        from .capture import CharucoDetector
        return CharucoDetector(
            squares=tuple(int(value) for value in getattr(cfg, 'scene_squares')),
            square_size=square_size,
            marker_size=float(getattr(cfg, 'scene_marker_size', 0.0)),
            aruco_dict=str(getattr(cfg, 'scene_aruco_dict', 'DICT_5X5_100')),
            min_corners=minimum,
        )
    if kind == 'chessboard':
        from .capture import ChessboardDetector
        return ChessboardDetector(
            pattern=tuple(int(value) for value in getattr(cfg, 'scene_pattern')),
            square_size=square_size,
        )
    if kind == 'aprilgrid':
        from .aprilgrid import AprilGridDetector
        preset = getattr(cfg, 'scene_board_preset', '') or 'tag6_150'
        # scene_square_size is the measured tag square edge (0 uses the preset's 16.5 mm).
        return AprilGridDetector(
            preset=preset,
            tag_size=square_size,
            min_corners=minimum,
            corner_refine=str(getattr(cfg, 'tag_corner_refine', 'apriltag')),
        )
    raise CalibrationError(f'unknown scene_board {kind!r}')
