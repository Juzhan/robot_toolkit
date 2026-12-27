"""Pure AprilGrid calibration target (Kalibr style, AprilTag 36h11 tags).

Matches ``assets/AprilGrid_Tag6_150mm_16.5mm_A4.pdf``: 6 x 6 AprilTag 36h11
tags (IDs 0-35 row-major from bottom-left), 16.5 mm tag squares, 4.95 mm gaps,
4.95 mm corner squares on the 7 x 7 grid vertices and a 150 x 150 mm board face.

The board coordinate frame has its origin at the board's lower-left corner,
x to the right, y up and z out of the board toward the camera. The black corner
squares are not used as corners; the 4 corners of every detected tag give up to
144 point correspondences, so partial occlusion is handled naturally.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import CalibrationError
from .capture import BoardObservation

PRESETS = {
    'tag6_150': dict(asset='assets/AprilGrid_Tag6_150mm_16.5mm_A4.pdf',
                     grid=(6, 6), tag_size=0.0165, tag_spacing=0.00495,
                     corner_size=0.00495, board_size=0.150,
                     tag_dict='DICT_APRILTAG_36h11', id_start=0),
    # Commercial Kalibr-style board "Tag6-150-16.5mm" (tag size 1.65 cm, spacing 0.495 cm): same layout as
    # tag6_150 but Kalibr's tags carry a 2-cell black border (OpenCV's default expects 1) and are printed rotated
    # 180 deg relative to the board axes, so OpenCV's corner 0 is the board-frame corner 2 (corner_roll 2;
    # verified 2026-12-25 on the real board: reprojection 42.8 px without, 0.58 px with).
    'tag6_150_kalibr': dict(asset='commercial Kalibr AprilGrid Tag6-150-16.5mm',
                            grid=(6, 6), tag_size=0.0165, tag_spacing=0.00495,
                            corner_size=0.00495, board_size=0.150,
                            tag_dict='DICT_APRILTAG_36h11', id_start=0, border_bits=2, corner_roll=2),
}

CORNER_REFINE = {'apriltag': 'CORNER_REFINE_APRILTAG', 'subpix': 'CORNER_REFINE_SUBPIX',
                 'none': 'CORNER_REFINE_NONE'}


def _tag_object_points(tag_size: float) -> np.ndarray:
    """Four tag corners in tag frame, matching OpenCV detected-corner order."""
    half = float(tag_size) / 2.0
    return np.array([[-half, half, 0.0], [half, half, 0.0],
                     [half, -half, 0.0], [-half, -half, 0.0]], dtype=np.float64)


@dataclass
class AprilGridDetector:
    """Detect a multi-tag AprilGrid and return board-frame correspondences."""

    preset: str = 'tag6_150'
    tag_size: float = 0.0
    min_corners: int = 6
    corner_refine: str = 'apriltag'

    def __post_init__(self):
        if self.preset not in PRESETS:
            raise CalibrationError(f'unknown AprilGrid preset {self.preset!r}; '
                                   f'choose one of {sorted(PRESETS)}')
        spec = PRESETS[self.preset]
        self.asset = spec['asset']
        self.grid = tuple(int(value) for value in spec['grid'])
        self.tag_dict = spec['tag_dict']
        self.id_start = int(spec['id_start'])
        self.border_bits = int(spec.get('border_bits', 1))
        self.corner_roll = int(spec.get('corner_roll', 0)) % 4
        nominal = float(spec['tag_size'])
        measured = float(self.tag_size or 0.0)
        self.scale = (measured / nominal) if measured > 0 else 1.0
        self.tag_size = nominal * self.scale
        self.spacing = float(spec['tag_spacing']) * self.scale
        self.corner_size = float(spec['corner_size']) * self.scale
        self.board_size = float(spec['board_size']) * self.scale
        self.pitch = self.tag_size + self.spacing
        self.min_corners = max(4, int(self.min_corners))
        self.corner_refine = str(self.corner_refine or 'apriltag').lower()
        if self.corner_refine not in CORNER_REFINE:
            raise CalibrationError(f'unknown corner_refine {self.corner_refine!r}')
        self._dictionary = None
        self._detector = None

    @property
    def tag_count(self) -> int:
        return self.grid[0] * self.grid[1]

    @property
    def tag_ids(self) -> list[int]:
        return list(range(self.id_start, self.id_start + self.tag_count))

    def layout(self) -> dict:
        return dict(preset=self.preset, asset=self.asset, grid=list(self.grid),
                    tag_size=self.tag_size, spacing=self.spacing,
                    corner_size=self.corner_size, pitch=self.pitch,
                    board_size=self.board_size, tag_dict=self.tag_dict,
                    id_start=self.id_start, scale=self.scale,
                    origin='board lower-left corner, x right, y up')

    def _ensure(self):
        if self._detector is not None:
            return
        import cv2
        dictionary = getattr(cv2.aruco, self.tag_dict, None)
        if dictionary is None:
            raise CalibrationError(f'unknown ArUco dictionary {self.tag_dict!r}')
        self._dictionary = cv2.aruco.getPredefinedDictionary(dictionary)
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = getattr(cv2.aruco, CORNER_REFINE[self.corner_refine])
        parameters.markerBorderBits = self.border_bits
        self._detector = cv2.aruco.ArucoDetector(self._dictionary, parameters)

    def tag_center(self, tag_id: int) -> tuple[float, float]:
        """Tag centre in board coordinates (metres), row-major from bottom-left."""
        index = int(tag_id) - self.id_start
        if index < 0 or index >= self.tag_count:
            raise CalibrationError(f'tag id {tag_id} is outside {self.id_start}-'
                                   f'{self.id_start + self.tag_count - 1}')
        columns, rows = self.grid
        col, row = index % columns, index // columns
        cx = self.board_size / 2.0 + (col - (columns - 1) / 2.0) * self.pitch
        cy = self.board_size / 2.0 + (row - (rows - 1) / 2.0) * self.pitch
        return cx, cy

    def object_points(self, tag_id: int) -> np.ndarray:
        cx, cy = self.tag_center(tag_id)
        points = _tag_object_points(self.tag_size)
        points[:, 0] += cx
        points[:, 1] += cy
        return points

    def object_grid(self) -> np.ndarray:
        """All tag corners in board coordinates, (4 * tag_count, 3)."""
        return np.vstack([self.object_points(tag_id) for tag_id in self.tag_ids])

    def detect(self, image, K=None, dist=None) -> BoardObservation | None:
        import cv2
        self._ensure()
        image = np.asarray(image)
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        marker_corners, marker_ids, _ = self._detector.detectMarkers(gray)
        if marker_ids is None or not len(marker_ids):
            return None
        objects, images, groups = [], [], []
        for corners, marker_id in zip(marker_corners, marker_ids.reshape(-1)):
            tag_id = int(marker_id)
            if tag_id < self.id_start or tag_id >= self.id_start + self.tag_count:
                continue
            objects.append(self.object_points(tag_id))
            images.append(np.roll(np.asarray(corners, dtype=np.float64).reshape(4, 2), self.corner_roll, axis=0))
            groups.append(np.full(4, tag_id, dtype=int))
        if not objects:
            return None
        object_points = np.concatenate(objects, axis=0)
        image_points = np.concatenate(images, axis=0)
        if len(image_points) < self.min_corners:
            return None
        transform = None
        if K is not None:
            K = np.asarray(K, dtype=np.float64).reshape(3, 3)
            dist = np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64).reshape(-1)
            ok, rvec, tvec = cv2.solvePnP(object_points, image_points, K, dist,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                transform = np.eye(4)
                transform[:3, :3] = cv2.Rodrigues(rvec)[0]
                transform[:3, 3] = np.asarray(tvec).reshape(3)
        return BoardObservation(object_points=object_points, image_points=image_points,
                                T_cam_board=transform,
                                image_size=(gray.shape[1], gray.shape[0]),
                                groups=np.concatenate(groups, axis=0))


def preset_for_grid(grid) -> str:
    wanted = tuple(int(value) for value in grid)
    for name, spec in PRESETS.items():
        if tuple(spec['grid']) == wanted:
            return name
    raise CalibrationError(f'no AprilGrid preset has grid {wanted[0]}x{wanted[1]}; '
                           f'choose one of {sorted(PRESETS)}')
