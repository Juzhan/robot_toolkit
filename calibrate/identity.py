"""Camera/board identity shared by capture, planning and verification.

Accepts JSON mappings or configuration/camera objects, without device imports.
"""
from collections.abc import Mapping


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def _scene_board_identity(cfg):
    kind = str(_get(cfg, 'scene_board', '') or '').strip().lower()
    if not kind:
        return None
    spec = dict(pattern=kind, min_corners=int(_get(cfg, 'scene_min_corners', 6) or 6))
    if kind == 'hybrid':
        spec.update(preset=_get(cfg, 'scene_board_preset', '') or '',
                    squares=list(_get(cfg, 'scene_squares', [5, 6])),
                    square_size=_get(cfg, 'scene_square_size'),
                    marker_size=_get(cfg, 'scene_marker_size'),
                    aruco_dict=_get(cfg, 'scene_aruco_dict', 'DICT_5X5_100') or 'DICT_5X5_100')
    elif kind == 'charuco':
        spec.update(squares=list(_get(cfg, 'scene_squares', [7, 10])),
                    square_size=_get(cfg, 'scene_square_size'),
                    marker_size=_get(cfg, 'scene_marker_size'),
                    aruco_dict=_get(cfg, 'scene_aruco_dict', 'DICT_5X5_100') or 'DICT_5X5_100')
    elif kind == 'chessboard':
        spec.update(chessboard=list(_get(cfg, 'scene_pattern', [9, 6])),
                    square_size=_get(cfg, 'scene_square_size'))
    elif kind == 'aprilgrid':
        spec.update(preset=_get(cfg, 'scene_board_preset', '') or 'tag6_150',
                    tag_size=_get(cfg, 'scene_square_size'))
    return spec


def calibration_identity(camera, cfg):
    pattern = str(_get(cfg, 'board') or '').strip().lower()
    if pattern == 'tag_cluster':
        board = dict(pattern='tag_cluster',
                     tag_dictionary=str(_get(cfg, 'tag_dictionary', 'DICT_APRILTAG_36h11')),
                     tag_ids=[int(value) for value in (_get(cfg, 'tag_ids', []) or [])],
                     tag_size=_get(cfg, 'tag_size'),
                     min_tags=int(_get(cfg, 'min_tags', 1) or 1))
    else:
        board = dict(pattern=_get(cfg, 'board'), squares=list(_get(cfg, 'squares')),
                     square_size=_get(cfg, 'square_size'), marker_size=_get(cfg, 'marker_size'),
                     aruco_dict=_get(cfg, 'aruco_dict'))
        if board['pattern'] == 'hybrid':
            board['preset'] = _get(cfg, 'board_preset', '')
        elif board['pattern'] == 'aprilgrid':
            board['preset'] = _get(cfg, 'board_preset', '') or 'tag6_150'
    return dict(
        camera=_get(camera, 'name'), serial=_get(camera, 'serial', ''),
        mode=_get(cfg, 'eye'),
        image_size=[_get(camera, 'width'), _get(camera, 'height')],
        board=board,
        scene_board=_scene_board_identity(cfg),
    )
