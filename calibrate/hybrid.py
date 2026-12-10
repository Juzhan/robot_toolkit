"""Hybrid calibration target: ChArUco and AprilGrid on the same printed sheet.

``assets/Hybrid_Calibration_A4_v2.pdf`` and ``_v3_large.pdf`` carry two targets
side by side on one A4 page.  Both are detected independently and expressed in
the ChArUco board frame using the offset printed on the sheet, so one view feeds
about four times as many corner observations as the ChArUco grid alone.

The second patch is also what makes board deformation observable: two rigid
patches on one sheet let ``shape='fold'`` estimate the relative tilt, which a
single planar target cannot distinguish from its own pose.

The presets use the OpenCV conventions the PDF was drawn with
(``CharucoBoard`` and ``GridBoard``, ``markerSeparation`` = the gap between tag
borders).  Measure the printed square size and pass it as ``square_size``; every
other dimension, including the offset, scales with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import CalibrationError
from .capture import BoardObservation

PRESETS = {
    'hybrid_v2': dict(asset='assets/Hybrid_Calibration_A4_v2.pdf',
                      squares=(7, 8), square_size=0.018, marker_size=0.013,
                      charuco_dict='DICT_5X5_100',
                      grid=(6, 6), tag_size=0.018, tag_spacing=0.30,
                      tag_dict='DICT_APRILTAG_36h11', offset=(0.138, 0.005)),
    'hybrid_v3': dict(asset='assets/Hybrid_Calibration_A4_v3_large.pdf',
                      squares=(5, 6), square_size=0.024, marker_size=0.018,
                      charuco_dict='DICT_5X5_100',
                      grid=(4, 4), tag_size=0.024, tag_spacing=0.30,
                      tag_dict='DICT_APRILTAG_36h11', offset=(0.144, 0.005)),
}


def preset_for_squares(squares) -> str:
    """Pick the preset whose ChArUco square count matches ``squares``."""
    wanted = tuple(int(value) for value in squares)
    for name, spec in PRESETS.items():
        if tuple(spec['squares']) == wanted:
            return name
    raise CalibrationError(f'no hybrid preset has {wanted[0]}x{wanted[1]} ChArUco squares; '
                           f'choose one of {sorted(PRESETS)}')


@dataclass
class HybridDetector:
    """Detect both targets of a hybrid sheet and merge them in the ChArUco frame."""

    preset: str = 'hybrid_v2'
    square_size: float | None = None
    min_corners: int = 6

    def __post_init__(self):
        if self.preset not in PRESETS:
            raise CalibrationError(f'unknown hybrid preset {self.preset!r}; '
                                   f'choose one of {sorted(PRESETS)}')
        spec = PRESETS[self.preset]
        self.asset = spec['asset']
        self.squares = tuple(spec['squares'])
        self.grid = tuple(spec['grid'])
        self.charuco_dict = spec['charuco_dict']
        self.tag_dict = spec['tag_dict']
        # A printed sheet is rarely exactly nominal: one measured square fixes
        # every other dimension, including the offset between the two targets.
        self.scale = (1.0 if self.square_size is None
                      else float(self.square_size) / spec['square_size'])
        self.square_size = spec['square_size'] * self.scale
        self.marker_size = spec['marker_size'] * self.scale
        self.tag_size = spec['tag_size'] * self.scale
        self.tag_gap = spec['tag_spacing'] * self.tag_size
        self.offset = (spec['offset'][0] * self.scale, spec['offset'][1] * self.scale)
        self._board = None
        self._grid_board = None
        self._detector = None
        self._marker_detector = None

    def _ensure(self):
        if self._detector is not None:
            return
        import cv2
        charuco_id = getattr(cv2.aruco, self.charuco_dict, None)
        tag_id = getattr(cv2.aruco, self.tag_dict, None)
        if charuco_id is None or tag_id is None:
            raise CalibrationError(f'unknown ArUco dictionary '
                                   f'{self.charuco_dict!r} / {self.tag_dict!r}')
        dictionary = cv2.aruco.getPredefinedDictionary(charuco_id)
        self._board = cv2.aruco.CharucoBoard(self.squares, self.square_size,
                                             self.marker_size, dictionary)
        self._detector = cv2.aruco.CharucoDetector(self._board)
        tag_dictionary = cv2.aruco.getPredefinedDictionary(tag_id)
        self._grid_board = cv2.aruco.GridBoard(self.grid, self.tag_size, self.tag_gap,
                                               tag_dictionary)
        # The default CORNER_REFINE_NONE returns integer contour vertices (1-2 px
        # frame-to-frame jitter on a still arm). SUBPIX is pulled by the tag's inner
        # bit edges; APRILTAG refinement is sub-pixel unless the tag edges are
        # exactly parallel to the image axes.
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self._marker_detector = cv2.aruco.ArucoDetector(tag_dictionary, parameters)

    def object_grid(self) -> np.ndarray:
        self._ensure()
        return np.asarray(self._board.getChessboardCorners(), dtype=np.float64)

    def layout(self) -> dict:
        """Nominal geometry, for identity checks and reports."""
        self._ensure()
        return dict(preset=self.preset, asset=self.asset, scale=self.scale,
                    squares=list(self.squares), square_size=self.square_size,
                    marker_size=self.marker_size, charuco_dict=self.charuco_dict,
                    grid=list(self.grid), tag_size=self.tag_size, tag_gap=self.tag_gap,
                    tag_dict=self.tag_dict, offset=list(self.offset))

    def detect(self, image, K=None, dist=None) -> BoardObservation | None:
        import cv2

        self._ensure()
        image = np.asarray(image)
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        objects, points, groups = [], [], []

        corners, ids, _, _ = self._detector.detectBoard(gray)
        if corners is not None and ids is not None and len(ids):
            index = ids.reshape(-1).astype(int)
            objects.append(self.object_grid()[index])
            points.append(corners.reshape(-1, 2).astype(np.float64))
            groups.append(np.zeros(len(index), dtype=int))

        marker_corners, marker_ids, _ = self._marker_detector.detectMarkers(gray)
        if marker_ids is not None and len(marker_ids):
            grid_objects, grid_points = self._grid_board.matchImagePoints(
                marker_corners, marker_ids)
            if grid_objects is not None and grid_points is not None:
                grid_objects = np.asarray(grid_objects, dtype=np.float64).reshape(-1, 3)
                grid_objects[:, 0] += self.offset[0]
                grid_objects[:, 1] += self.offset[1]
                objects.append(grid_objects)
                points.append(np.asarray(grid_points, dtype=np.float64).reshape(-1, 2))
                groups.append(np.ones(len(grid_objects), dtype=int))

        if not objects:
            return None
        object_points = np.concatenate(objects, axis=0)
        image_points = np.concatenate(points, axis=0)
        group_ids = np.concatenate(groups, axis=0)
        if len(image_points) < max(4, int(self.min_corners)):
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
                                T_cam_board=transform, groups=group_ids,
                                image_size=(gray.shape[1], gray.shape[0]))
