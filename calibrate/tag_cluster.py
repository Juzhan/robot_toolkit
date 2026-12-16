"""Sparse end-effector fiducial calibration for a fixed (eye-to-hand) camera.

The end-effector carries a small rigid cluster of AprilTag/ArUco markers whose
layout relative to the TCP is not known ahead of time.  Each visible tag is
detected independently; per-tag PnP poses seed a joint nonlinear fit for the
camera-to-base transform and every tag's pose on the TCP.  An optional fixed
scene board (for example the Hybrid v3 sheet) is observed whenever it is not
occluded and supplies a static base-frame anchor for localization and a
held-out consistency check.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.mathutils import (average_transforms, invert_transform, matrix_to_pose,
                              matrix_to_rotvec, pose_to_matrix)
from ..errors import CalibrationError
from .handeye import solve_ax_xb, solve_hand_eye
from .intrinsics import project_points

TAG_DICTIONARY = 'DICT_APRILTAG_36h11'
TAG_BOARD_PATTERN = 'tag_cluster'
CORNER_REFINE = {'apriltag': 'CORNER_REFINE_APRILTAG', 'subpix': 'CORNER_REFINE_SUBPIX',
                 'none': 'CORNER_REFINE_NONE'}


def _tag_object_points(tag_size: float) -> np.ndarray:
    """Four marker corners in the tag frame, in OpenCV ArUco corner order."""
    half = float(tag_size) / 2.0
    return np.array(
        [[-half, half, 0.0], [half, half, 0.0],
         [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )


def _robust_pnp_square(object_points, image_points, K, dist):
    """Solve a square-marker PnP and pick the lowest-error positive-depth pose.

    OpenCV's IPPE square solver can return a slightly tilted local solution on a
    fronto-parallel marker; compare its candidates with the iterative solution so
    a frame with a lower reprojection error is never discarded in favor of one
    with a 3 px residual.
    """
    import cv2
    object_points = np.asarray(object_points, dtype=float).reshape(4, 3)
    image_points = np.asarray(image_points, dtype=float).reshape(4, 2)
    K = np.asarray(K, dtype=float).reshape(3, 3)
    dist = np.zeros(5) if dist is None else np.asarray(dist, dtype=float).reshape(-1)
    candidates = []
    for flag in (cv2.SOLVEPNP_IPPE_SQUARE, cv2.SOLVEPNP_ITERATIVE):
        try:
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                object_points, image_points, K, dist, flags=flag)
        except cv2.error:
            continue
        if not ok:
            continue
        for rvec, tvec in zip(rvecs, tvecs):
            rotation = cv2.Rodrigues(rvec)[0]
            translation = np.asarray(tvec, dtype=float).reshape(3)
            points_camera = object_points @ rotation.T + translation
            if np.any(points_camera[:, 2] <= 1e-6):
                continue
            projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, dist)
            residual = float(np.sqrt(np.mean(np.sum(
                (projected.reshape(4, 2) - image_points) ** 2, axis=1))))
            candidates.append((residual, rotation, translation))
    if not candidates:
        return None, None
    residual, rotation, translation = min(candidates, key=lambda item: item[0])
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform, residual


@dataclass
class TagDetection:
    """One detected marker: its ID, four tag-frame corners and optional PnP pose."""

    tag_id: int
    object_points: np.ndarray
    image_points: np.ndarray
    T_cam_tag: np.ndarray | None = None
    reprojection_px: float | None = None

    def to_dict(self) -> dict:
        return dict(tag_id=self.tag_id,
                    object_points=np.asarray(self.object_points).tolist(),
                    image_points=np.asarray(self.image_points).tolist(),
                    T_cam_tag=None if self.T_cam_tag is None else np.asarray(self.T_cam_tag).tolist(),
                    reprojection_px=self.reprojection_px)


@dataclass
class TagClusterObservation:
    """All configured end-effector tags detected in one camera frame."""

    tags: list[TagDetection]
    image_size: tuple[int, int] = (0, 0)
    groups: np.ndarray = field(init=False)
    object_points: np.ndarray = field(init=False)
    image_points: np.ndarray = field(init=False)
    T_cam_board: np.ndarray | None = None

    def __post_init__(self):
        if not self.tags:
            raise CalibrationError('tag cluster observation needs at least one tag')
        self.object_points = np.concatenate(
            [np.asarray(tag.object_points, dtype=float).reshape(-1, 3) for tag in self.tags], axis=0)
        self.image_points = np.concatenate(
            [np.asarray(tag.image_points, dtype=float).reshape(-1, 2) for tag in self.tags], axis=0)
        self.groups = np.concatenate(
            [np.full(len(tag.image_points), int(tag.tag_id), dtype=int) for tag in self.tags], axis=0)

    @property
    def view(self) -> dict:
        """JSON-friendly corner observation used by capture and verification."""
        return dict(object_points=self.object_points.tolist(),
                    image_points=self.image_points.tolist(),
                    groups=self.groups.tolist(),
                    tag_ids=[int(tag.tag_id) for tag in self.tags])


class TagClusterDetector:
    """Detect the configured sparse marker IDs and optionally solve per-tag poses."""

    is_tag_cluster = True

    def __init__(self, tag_ids, tag_size: float, dictionary: str = TAG_DICTIONARY,
                 min_tags: int = 1, corner_refine: str = 'apriltag'):
        ids = tuple(int(value) for value in tag_ids)
        corner_refine = str(corner_refine).strip().lower()
        if corner_refine not in CORNER_REFINE:
            raise CalibrationError(f'tag_corner_refine must be one of {sorted(CORNER_REFINE)}')
        self.corner_refine = corner_refine
        if not ids:
            raise CalibrationError('tag_ids must list at least one marker ID')
        if len(set(ids)) != len(ids):
            raise CalibrationError('tag_ids must be unique')
        if any(value < 0 for value in ids):
            raise CalibrationError('tag_ids must be non-negative integers')
        if not np.isfinite(float(tag_size)) or float(tag_size) <= 0:
            raise CalibrationError('tag_size must be a finite positive number')
        min_tags = int(min_tags)
        if min_tags < 1 or min_tags > len(ids):
            raise CalibrationError('min_tags must be between 1 and len(tag_ids)')
        self.tag_ids = ids
        self.tag_size = float(tag_size)
        self.dictionary = str(dictionary)
        self.min_tags = min_tags
        self.min_corners = 4 * min_tags
        self._detector = None

    def layout(self) -> dict:
        return dict(pattern=TAG_BOARD_PATTERN, tag_dictionary=self.dictionary,
                    tag_ids=list(self.tag_ids), tag_size=self.tag_size,
                    min_tags=self.min_tags)

    def _ensure(self):
        if self._detector is not None:
            return
        import cv2
        dictionary_id = getattr(cv2.aruco, self.dictionary, None)
        if dictionary_id is None:
            raise CalibrationError(f'unknown ArUco dictionary {self.dictionary!r}')
        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        rows = getattr(getattr(dictionary, 'bytesList', None), 'shape', (None,))[0]
        if rows is not None and any(value >= rows for value in self.tag_ids):
            raise CalibrationError(
                f'tag_ids {list(self.tag_ids)} exceed dictionary {self.dictionary!r} size {rows}')
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = getattr(cv2.aruco, CORNER_REFINE[self.corner_refine])
        self._detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    def detect(self, image, K=None, dist=None) -> TagClusterObservation | None:
        """Detect configured tags; return ``None`` when fewer than ``min_tags`` are visible."""
        import cv2

        self._ensure()
        image = np.asarray(image)
        if image.ndim == 2:
            gray = image
        elif image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            raise CalibrationError('image must be a 2-D or 3-D array')
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None or not len(ids):
            return None
        object_points = _tag_object_points(self.tag_size)
        K_array = None if K is None else np.asarray(K, dtype=float).reshape(3, 3)
        dist_array = (np.zeros(5) if dist is None
                      else np.asarray(dist, dtype=float).reshape(-1))
        accepted: dict[int, tuple[float, TagDetection]] = {}
        for marker_corners, marker_id in zip(corners, ids.reshape(-1)):
            tag_id = int(marker_id)
            if tag_id not in self.tag_ids:
                continue
            points = np.asarray(marker_corners, dtype=float).reshape(4, 2)
            area = float(cv2.contourArea(points.astype(np.float32)))
            transform, residual = None, None
            if K_array is not None:
                transform, residual = _robust_pnp_square(
                    object_points, points, K_array, dist_array)
            detection = TagDetection(tag_id, object_points.copy(), points,
                                     transform, residual)
            if tag_id not in accepted or area > accepted[tag_id][0]:
                accepted[tag_id] = (area, detection)
        if len(accepted) < self.min_tags:
            return None
        tags = sorted((item[1] for item in accepted.values()), key=lambda tag: tag.tag_id)
        return TagClusterObservation(tags=tags, image_size=(gray.shape[1], gray.shape[0]))


def _is_tag_document(doc) -> bool:
    board = doc.get('board') if isinstance(doc, dict) else None
    return isinstance(board, dict) and board.get('pattern') == TAG_BOARD_PATTERN


def to_plain(value):
    """Recursively convert NumPy values to JSON-serializable Python containers."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    return value


def _state_tag_poses(state) -> dict[int, np.ndarray]:
    raw = state.get('tag_poses')
    if not isinstance(raw, dict):
        raw = {}
    return {int(key): np.asarray(value, dtype=float).reshape(4, 4)
            for key, value in raw.items()}


def _state_extrinsic(state) -> np.ndarray:
    return np.asarray(state['extrinsic'], dtype=float).reshape(4, 4)


def _state_intrinsics(state) -> tuple[np.ndarray, np.ndarray]:
    raw = state.get('intrinsics') if 'K' not in state else state
    if raw is None:
        raw = {}
    K = np.asarray(raw.get('K'), dtype=float).reshape(3, 3)
    raw_dist = raw.get('dist')
    dist = (np.zeros(5) if raw_dist is None
            else np.asarray(raw_dist, dtype=float).reshape(-1))
    if dist.size == 0:
        dist = np.zeros(5)
    return K, dist


def _parse_views(views) -> list[dict]:
    parsed = []
    for index, view in enumerate(views):
        if not isinstance(view, dict) or 'base_tcp' not in view:
            raise CalibrationError(f'view {index} is missing base_tcp')
        base = np.asarray(view['base_tcp'], dtype=float).reshape(6)
        object_points = np.asarray(view.get('object_points', []), dtype=float)
        image_points = np.asarray(view.get('image_points', []), dtype=float)
        if object_points.size == 0 or image_points.size == 0:
            raise CalibrationError(f'view {index} has no corner observations')
        object_points = object_points.reshape(-1, 3)
        image_points = image_points.reshape(-1, 2)
        if len(object_points) != len(image_points):
            raise CalibrationError(f'view {index} has mismatched object/image points')
        groups = view.get('groups')
        if groups is None:
            if len(object_points) % 4:
                raise CalibrationError(f'view {index} needs groups or whole 4-corner tags')
            groups = np.repeat(np.arange(len(object_points) // 4), 4)
        groups = np.asarray(groups, dtype=int).reshape(-1)
        if len(groups) != len(object_points):
            raise CalibrationError(f'view {index} groups do not match its corners')
        blocks = []
        for tag_id in sorted(set(int(value) for value in groups)):
            mask = groups == tag_id
            blocks.append((tag_id, object_points[mask], image_points[mask]))
        parsed.append(dict(index=view.get('index', index),
                           view=view,
                           T_base_tcp=pose_to_matrix(base),
                           base=base,
                           blocks=blocks))
    return parsed


def _solve_tag_pnp(object_points, image_points, K, dist):
    if len(object_points) != 4:
        return None
    transform, _ = _robust_pnp_square(object_points, image_points, K, dist)
    return transform


def _initial_candidates(parsed, K, dist):
    """Candidate camera extrinsics from same-tag AX=XB pairs plus PnP samples."""
    by_tag: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for item in parsed:
        for tag_id, object_points, image_points in item['blocks']:
            T_cam_tag = _solve_tag_pnp(object_points, image_points, K, dist)
            if T_cam_tag is not None:
                by_tag.setdefault(tag_id, []).append((item['T_base_tcp'], T_cam_tag))
    if not by_tag:
        raise CalibrationError('no four-corner tag was detected reliably enough for PnP')

    candidates = []
    # Per-tag AX=XB works without knowing the cluster layout: T_tcp_tag cancels.
    for tag_id, samples in sorted(by_tag.items()):
        if len(samples) < 3:
            continue
        bases = [sample[0] for sample in samples]
        cams = [sample[1] for sample in samples]
        try:
            result = solve_hand_eye('eye_to_hand', bases, cams)
        except CalibrationError:
            continue
        candidates.append((f'tag_{tag_id}', result.transform))

    # Pool every tag's same-tag pose pairs into one AX=XB least-squares problem.
    a_list, b_list = [], []
    for samples in by_tag.values():
        for i in range(len(samples)):
            for j in range(len(samples)):
                if i == j:
                    continue
                a_list.append(samples[i][0] @ invert_transform(samples[j][0]))
                b_list.append(samples[i][1] @ invert_transform(samples[j][1]))
    if a_list:
        try:
            candidates.append(('pooled', solve_ax_xb(a_list, b_list)))
        except CalibrationError:
            pass

    if not candidates:
        raise CalibrationError(
            'insufficient tag motion for hand-eye initialization: track at least one tag '
            'through three poses with rotations around two non-parallel axes')

    pose_sets = {}
    for name, extrinsic in candidates:
        poses = {}
        for tag_id, samples in sorted(by_tag.items()):
            transforms = [invert_transform(base) @ extrinsic @ cam
                          for base, cam in samples]
            poses[tag_id] = average_transforms(transforms)
        pose_sets[name] = (extrinsic, poses)

    # Score candidates by initial reprojection error so a noisy single tag cannot win.
    def score(extrinsic, poses):
        residuals = []
        for item in parsed:
            for tag_id, object_points, image_points in item['blocks']:
                if tag_id not in poses:
                    continue
                T_cam_tag = invert_transform(extrinsic) @ item['T_base_tcp'] @ poses[tag_id]
                projected = project_points(object_points, K, dist,
                                           T_cam_tag[:3, :3], T_cam_tag[:3, 3])
                residuals.extend((projected - image_points).ravel())
        if not residuals:
            return float('inf')
        return float(np.sqrt(np.mean(np.square(residuals))))

    best_name = min(pose_sets, key=lambda key: score(*pose_sets[key]))
    return best_name, pose_sets[best_name]


def _residuals(parsed_views, params, tag_ids, K, dist):
    extrinsic = pose_to_matrix(np.asarray(params[:6], dtype=float))
    inv_extrinsic = invert_transform(extrinsic)
    poses = {
        tag_id: pose_to_matrix(np.asarray(params[6 + 6 * index:12 + 6 * index], dtype=float))
        for index, tag_id in enumerate(tag_ids)
    }
    residuals = []
    for item in parsed_views:
        base = item['T_base_tcp']
        for tag_id, object_points, image_points in item['blocks']:
            tag_pose = poses.get(tag_id)
            if tag_pose is None:
                continue
            T_cam_tag = inv_extrinsic @ base @ tag_pose
            camera_points = (object_points @ T_cam_tag[:3, :3].T
                             + T_cam_tag[:3, 3])
            projected = project_points(object_points, K, dist,
                                       T_cam_tag[:3, :3], T_cam_tag[:3, 3])
            difference = projected - image_points
            invalid = camera_points[:, 2] <= 1e-6
            if np.any(invalid):
                difference[invalid] = 1e4
            residuals.append(difference.reshape(-1))
    if not residuals:
        raise CalibrationError('no tag observations remain for fitting')
    return np.concatenate(residuals)


def _evaluate(state, parsed_views) -> dict:
    K, dist = _state_intrinsics(state)
    extrinsic = _state_extrinsic(state)
    inv_extrinsic = invert_transform(extrinsic)
    poses = _state_tag_poses(state)
    rows, errors = [], []
    for item in parsed_views:
        view_errors = []
        for tag_id, object_points, image_points in item['blocks']:
            tag_pose = poses.get(tag_id)
            if tag_pose is None:
                continue
            T_cam_tag = inv_extrinsic @ item['T_base_tcp'] @ tag_pose
            projected = project_points(object_points, K, dist,
                                       T_cam_tag[:3, :3], T_cam_tag[:3, 3])
            residual = projected - image_points
            if not np.isfinite(residual).all():
                raise CalibrationError('non-finite reprojection')
            view_errors.append(residual)
        if not view_errors:
            continue
        residual = np.concatenate(view_errors, axis=0)
        rms = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
        rows.append(dict(index=item['index'], rms_px=rms))
        errors.extend(residual)
    if not rows:
        raise CalibrationError('no views to evaluate')
    rms_values = [row['rms_px'] for row in rows]
    return dict(views=len(rows), mean_rms_px=float(np.mean(rms_values)),
                worst_rms_px=float(np.max(rms_values)),
                pooled_rms_px=float(np.sqrt(np.mean(np.sum(np.asarray(errors) ** 2, axis=1)))),
                bias_px=np.mean(errors, axis=0).tolist(), per_view=rows)


def _fit(doc, views, source='factory'):
    _ = source
    K, dist = _state_intrinsics(doc)
    parsed = _parse_views(views)
    if len(parsed) < 6:
        raise CalibrationError('need at least six tag views for fitting')
    name, (extrinsic, poses) = _initial_candidates(parsed, K, dist)
    tag_ids = sorted(poses)
    initial = np.concatenate(
        [matrix_to_pose(extrinsic)] + [matrix_to_pose(poses[tag_id]) for tag_id in tag_ids])
    active = list(parsed)
    rejected = []
    params = initial
    for iteration in range(3):
        from scipy.optimize import least_squares
        result = least_squares(
            lambda value, active=active: _residuals(active, value, tag_ids, K, dist),
            params, loss='soft_l1', f_scale=1.2, max_nfev=160)
        if not result.success or not np.isfinite(result.x).all():
            raise CalibrationError(f'nonlinear tag fit did not converge: {result.message}')
        params = result.x
        fitted_extrinsic = pose_to_matrix(params[:6])
        fitted_poses = {
            tag_id: pose_to_matrix(params[6 + 6 * index:12 + 6 * index])
            for index, tag_id in enumerate(tag_ids)
        }
        candidate = dict(mode='eye_to_hand', extrinsic=fitted_extrinsic,
                         K=K.copy(), dist=dist.copy(), tag_poses=fitted_poses)
        rms = np.array([row['rms_px'] for row in _evaluate(candidate, active)['per_view']])
        keep = rms <= max(1.0, 3.0 * float(np.median(rms)))
        if keep.all() or iteration == 2:
            break
        if int(keep.sum()) < 6:
            raise CalibrationError('tag outlier rejection leaves fewer than six views')
        rejected.extend(item['index'] for item, flag in zip(active, keep) if not flag)
        active = [item for item, flag in zip(active, keep) if flag]

    state = dict(mode='eye_to_hand', extrinsic=pose_to_matrix(params[:6]),
                 K=K.copy(), dist=dist.copy(),
                 tag_poses={tag_id: pose_to_matrix(params[6 + 6 * idx:12 + 6 * idx])
                            for idx, tag_id in enumerate(tag_ids)},
                 source='factory')
    report = _evaluate(state, active)
    report['rejected'] = rejected
    report['initial_candidate'] = name
    board = doc.get('board') if isinstance(doc, dict) else None
    configured = (board or {}).get('tag_ids') if isinstance(board, dict) else None
    configured = [int(value) for value in configured] if configured else tag_ids
    # Merged runs with per-run layouts solve ids offset by 1000 per run; report those too.
    configured = list(configured) + [tag_id for tag_id in tag_ids if tag_id not in configured]
    report['tag_views'] = {
        str(tag_id): sum(1 for item in parsed
                         if any(block_tag == tag_id for block_tag, _, _ in item['blocks']))
        for tag_id in configured
    }
    return state, report


def _pnp_board(observation, K, dist):
    import cv2
    if not isinstance(observation, dict):
        return None
    object_points = np.asarray(observation.get('object_points', []), dtype=float)
    image_points = np.asarray(observation.get('image_points', []), dtype=float)
    if object_points.size == 0 or image_points.size == 0:
        return None
    object_points = object_points.reshape(-1, 3)
    image_points = image_points.reshape(-1, 2)
    if len(object_points) != len(image_points) or len(object_points) < 4:
        return None
    ok, rvec, tvec = cv2.solvePnP(
        object_points, image_points, np.asarray(K, float).reshape(3, 3),
        np.zeros(5) if dist is None else np.asarray(dist, float).reshape(-1),
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(rvec)[0]
    transform[:3, 3] = np.asarray(tvec, float).reshape(3)
    projected, _ = cv2.projectPoints(
        object_points, rvec, tvec, np.asarray(K, float).reshape(3, 3),
        np.zeros(5) if dist is None else np.asarray(dist, float).reshape(-1))
    rms = float(np.sqrt(np.mean(np.sum(
        (projected.reshape(-1, 2) - image_points) ** 2, axis=1))))
    return transform, rms


def _scene_board_pose(doc, extrinsic, K, dist, views=None):
    spec = doc.get('scene_board')
    if not spec:
        return None
    views = doc.get('views', []) if views is None else views
    transforms, base_transforms, rms_values, indices = [], [], [], []
    for index, view in enumerate(views):
        observation = view.get('scene_board') if isinstance(view, dict) else None
        solved = _pnp_board(observation, K, dist)
        if solved is None:
            continue
        transform, rms = solved
        transforms.append(transform)
        base_transforms.append(extrinsic @ transform)
        rms_values.append(rms)
        indices.append(view.get('index', index))
    minimum = max(1, int(doc.get('scene_min_views', 1) or 1))
    if not transforms:
        return dict(spec=spec, views=0, min_views=minimum, required=bool(
            doc.get('scene_board_required', False)), status='unavailable',
            view_indices=[])
    mean_camera = average_transforms(transforms)
    mean_base = average_transforms(base_transforms)
    translations = np.array([item[:3, 3] for item in base_transforms])
    spread_mm = float(np.max(np.linalg.norm(translations - mean_base[:3, 3], axis=1)) * 1000.0)
    angles = [float(np.linalg.norm(matrix_to_rotvec(
        mean_base[:3, :3].T @ item[:3, :3])) * 180.0 / np.pi) for item in base_transforms]
    return dict(spec=spec, views=len(transforms), min_views=minimum,
                required=bool(doc.get('scene_board_required', False)),
                status='ok' if len(transforms) >= minimum else 'insufficient',
                T_cam_board=mean_camera, T_base_board=mean_base,
                rms_px=float(np.mean(rms_values)),
                translation_spread_mm=spread_mm,
                angle_spread_deg=float(max(angles)) if angles else 0.0,
                view_indices=indices)


def _identity_matches(state, doc):
    for key in ('camera', 'mode', 'board', 'image_size', 'scene_board'):
        if state.get(key) != doc.get(key):
            raise CalibrationError(f'verification {key} does not match solution')
    if state.get('serial') and state['serial'] != doc.get('serial'):
        raise CalibrationError('verification camera serial does not match solution')


def _distinct(views):
    for index, view in enumerate(views):
        if any(np.allclose(view['base_tcp'], other['base_tcp'], atol=1e-5, rtol=0)
               for other in views[:index]):
            raise CalibrationError('duplicate stationary pose cannot count as a new view')


def solve_tag_cluster(doc, source='auto', min_views=8):
    """Solve camera-to-base and per-tag TCP transforms from a tag-cluster document."""
    if doc.get('mode') != 'eye_to_hand':
        raise CalibrationError('tag_cluster calibration requires eye_to_hand')
    source = str(source or 'auto').lower()
    if source == 'auto':
        source = 'factory'
    if source != 'factory':
        raise CalibrationError(
            'tag_cluster needs frozen intrinsics; use intrinsics_mode=factory (or auto)')
    views = list(doc.get('views', []))
    if len(views) < max(6, int(min_views)):
        raise CalibrationError(
            f'need at least {max(6, int(min_views))} tag views; got {len(views)}')
    _distinct(views)
    state, report = _fit(doc, views, source='factory')
    state.update(camera=doc['camera'], serial=doc.get('serial'),
                 board=doc.get('board'), scene_board=doc.get('scene_board'),
                 image_size=doc['image_size'],
                 training_poses=[view['base_tcp'] for view in views])
    K, dist = _state_intrinsics(state)
    scene = _scene_board_pose(doc, state['extrinsic'], K, dist, views)
    if doc.get('scene_board_required') and (
            scene is None or scene['views'] < scene['min_views']):
        got = 0 if scene is None else scene['views']
        raise CalibrationError(
            f'fixed scene board observed in {got} views; '
            f'{0 if scene is None else scene["min_views"]} required')
    if scene is not None:
        state['scene_board_pose'] = scene
        report['scene_board'] = to_plain(scene)
    report.update(candidates={'factory': {
                    'cv_rms_px': report['pooled_rms_px'],
                    'train_rms_px': report['pooled_rms_px']}},
                  chosen_source='factory', independent_verified=False,
                  views_captured=len(views),
                  note='Tag layout is solved jointly with the extrinsic; '
                       'training residuals are not absolute positioning accuracy.')
    return state, report


def validate_identity(state, doc):
    if not _is_tag_document(doc) and not _is_tag_document(state):
        raise CalibrationError('not a tag_cluster calibration document')
    _identity_matches(state, doc)


def verify_tag_cluster(state, doc, min_views=8):
    """Held-out verification of per-tag reprojection and fixed scene-board stability."""
    if doc.get('mode') != 'eye_to_hand':
        raise CalibrationError('tag_cluster verification requires eye_to_hand')
    _identity_matches(state, doc)
    views = list(doc.get('views', []))
    if not views:
        raise CalibrationError('tag_cluster verification has no views')
    _distinct(views)
    for view in views:
        if any(np.allclose(view['base_tcp'], pose, atol=1e-6, rtol=0)
               for pose in state.get('training_poses', [])):
            raise CalibrationError('verification reuses a training pose')
    report = _evaluate(state, _parse_views(views))
    good, acceptable = 1.5, 3.0
    report['thresholds_px'] = dict(good=good, acceptable=acceptable)
    report['status'] = ('insufficient' if len(views) < max(6, int(min_views)) else
                        'pass' if report['mean_rms_px'] <= good else
                        'warning' if report['mean_rms_px'] <= acceptable else 'fail')
    report['independent_verified'] = report['status'] == 'pass'
    report['depth_status'] = 'unavailable'
    report['note'] = ('Tags are rigidly attached to the TCP; pixel consistency is '
                      'not absolute TCP accuracy.')
    K, dist = _state_intrinsics(state)
    stored_scene = state.get('scene_board_pose')
    scene_views = [view for view in views if view.get('scene_board')]
    if stored_scene and scene_views:
        held_scene = _scene_board_pose(doc, _state_extrinsic(state), K, dist, views)
        if held_scene and held_scene.get('views'):
            delta = invert_transform(
                np.asarray(stored_scene['T_base_board'], float)
            ) @ np.asarray(held_scene['T_base_board'], float)
            translation = float(np.linalg.norm(delta[:3, 3]) * 1000.0)
            angle = float(np.linalg.norm(matrix_to_rotvec(delta[:3, :3])) * 180.0 / np.pi)
            scene_status = ('pass' if translation <= 5.0 and angle <= 2.0 else
                            'warning' if translation <= 10.0 and angle <= 5.0 else 'fail')
            report['scene_board'] = dict(
                views=held_scene['views'], status=scene_status,
                translation_mm=translation, angle_deg=angle,
                translation_spread_mm=held_scene['translation_spread_mm'],
                angle_spread_deg=held_scene['angle_spread_deg'],
                thresholds=dict(translation_mm=(5.0, 10.0), angle_deg=(2.0, 5.0)))
            if scene_status == 'fail' and doc.get('scene_board_required'):
                report['status'] = 'fail'
                report['independent_verified'] = False
    elif state.get('scene_board'):
        report['scene_board'] = dict(views=0, status='unavailable')
    if len(views) >= max(6, int(min_views)):
        try:
            fixed = dict(doc, intrinsics=dict(K=K.tolist(), dist=dist.tolist()))
            redo, _ = _fit(fixed, views, source='factory')
            delta = invert_transform(_state_extrinsic(state)) @ redo['extrinsic']
            report['drift'] = dict(
                trans_mm=float(np.linalg.norm(delta[:3, 3]) * 1000.0),
                angle_deg=float(np.linalg.norm(matrix_to_rotvec(delta[:3, :3])) * 180.0 / np.pi))
        except (CalibrationError, ValueError, np.linalg.LinAlgError) as exc:
            report['drift_error'] = str(exc)
            report['independent_verified'] = False
            report['status'] = 'inconclusive'
    return report


def locate_tcp(state, view: dict, K=None, dist=None) -> np.ndarray | None:
    """Estimate ``T_base_tcp`` from one tagged camera observation.

    Uses the solved per-tag ``T_tcp_tag`` poses and the camera-to-base transform.
    Returns ``None`` when no configured tag can be measured in the view.
    """
    if isinstance(view, TagClusterObservation):
        view = view.view
    try:
        parsed = _parse_views([dict(view, base_tcp=[0.0] * 6)])[0]
    except CalibrationError:
        return None
    if K is None:
        K, dist = _state_intrinsics(state)
    elif dist is None:
        dist = np.zeros(5)
    extrinsic = _state_extrinsic(state)
    poses = _state_tag_poses(state)
    samples = []
    for tag_id, object_points, image_points in parsed['blocks']:
        if tag_id not in poses:
            continue
        T_cam_tag = _solve_tag_pnp(object_points, image_points, K, dist)
        if T_cam_tag is None:
            continue
        samples.append(T_cam_tag @ invert_transform(poses[tag_id]))
    if not samples:
        return None
    return extrinsic @ average_transforms(samples)


def save_overlays(state, doc, output):
    """Draw measured and projected tag corners (and an optional fixed board)."""
    import cv2
    from pathlib import Path

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    extrinsic = _state_extrinsic(state)
    poses = _state_tag_poses(state)
    K, dist = _state_intrinsics(state)
    for index, view in enumerate(doc.get('views', [])):
        width, height = doc['image_size']
        image = view.get('_rgb')
        canvas = (cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image is not None
                  else np.full((height, width, 3), 35, np.uint8))
        parsed = _parse_views([view])[0]
        for tag_id, object_points, image_points in parsed['blocks']:
            tag_pose = poses.get(tag_id)
            if tag_pose is None:
                continue
            T_cam_tag = invert_transform(extrinsic) @ parsed['T_base_tcp'] @ tag_pose
            projected = project_points(object_points, K, dist,
                                       T_cam_tag[:3, :3], T_cam_tag[:3, 3])
            for observed, predicted in zip(image_points, projected):
                a = tuple(np.round(observed).astype(int))
                b = tuple(np.round(predicted).astype(int))
                cv2.line(canvas, a, b, (0, 255, 255), 1)
                cv2.circle(canvas, a, 3, (0, 220, 0), 1)
                cv2.drawMarker(canvas, b, (0, 0, 255), cv2.MARKER_CROSS, 7, 1)
        scene = view.get('scene_board')
        if scene:
            solved = _pnp_board(scene, K, dist)
            if solved is not None:
                transform, _ = solved
                object_points = np.asarray(scene['object_points'], float).reshape(-1, 3)
                image_points = np.asarray(scene['image_points'], float).reshape(-1, 2)
                projected = project_points(object_points, K, dist,
                                           transform[:3, :3], transform[:3, 3])
                for observed, predicted in zip(image_points, projected):
                    a = tuple(np.round(observed).astype(int))
                    b = tuple(np.round(predicted).astype(int))
                    cv2.line(canvas, a, b, (255, 255, 0), 1)
                    cv2.circle(canvas, a, 2, (255, 160, 0), 1)
                    cv2.drawMarker(canvas, b, (0, 160, 255), cv2.MARKER_CROSS, 5, 1)
        cv2.imwrite(str(output / f'view_{index:03d}.png'), canvas)
