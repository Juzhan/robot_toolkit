"""Robot-independent reprojection fitting and held-out verification.

The UR5 workflow supplies the protocol (27 stations, six frames, eight held-out
stations). No UR controller, camera SDK or motion planner is used here.
Transforms are metres and rotation vectors; pixel RMS is per 2-D corner.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.mathutils import (average_transforms, invert_transform, matrix_to_pose,
                              matrix_to_rotvec, pose_to_matrix)
from ..errors import CalibrationError
from .board_shape import (SHAPES, apply_shape, build_shape, describe_shape, shape_size)
from .handeye import solve_hand_eye


def _is_tag_doc(doc) -> bool:
    board = doc.get('board') if isinstance(doc, dict) else None
    return isinstance(board, dict) and board.get('pattern') == 'tag_cluster'


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                              default=lambda x: x.tolist() if isinstance(x, np.ndarray)
                              else float(x)), encoding='utf-8')


def normalize(doc):
    """Accept native views or the supplied UR5 views.json (ChArUco)."""
    if doc.get('schema') == 'robot_toolkit.calibration.views.v1':
        return doc
    if doc['board']['pattern'] != 'charuco':
        raise CalibrationError('legacy import currently supports ChArUco only')
    import cv2
    b = doc['board']
    scale = float(doc.get('scale', 1))
    board = cv2.aruco.CharucoBoard(
        (b['squares_x'], b['squares_y']), b['square_mm'] * scale / 1000,
        b['marker_mm'] * scale / 1000,
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b['dict_name'])))
    grid = np.asarray(board.getChessboardCorners(), float)
    return dict(schema='robot_toolkit.calibration.views.v1', camera=doc['camera'],
                mode={'wrist': 'eye_in_hand', 'external': 'eye_to_hand'}[doc['mode']],
                board=b, image_size=doc['image_size'], intrinsics=doc['intrinsics'],
                views=[dict(v, object_points=grid[v['point_ids']].tolist(),
                            image_points=v['points'], base_tcp=v['tcp_pose'])
                       for v in doc['views']])


_MERGE_IDENTITY = ('schema', 'camera', 'serial', 'mode', 'image_size', 'board', 'scene_board', 'shape')


def _identity(doc, key):
    """Field compared across merged runs; tag runs may each look for a different ID subset."""
    value = doc.get(key)
    if key == 'board' and _is_tag_doc(doc):
        return {name: item for name, item in value.items() if name not in ('tag_ids', 'min_tags')}
    return value


def merge(docs, sources=None, per_run_layout=False):
    """One views document from several capture runs of the same camera, target and intrinsics.

    Each run may favour different poses, e.g. the end-effector turned so that one face of
    tags is frontal, then the other face. The target (tag layout, scene board) is solved
    jointly, so it must not have been touched between runs; identity fields and the frozen
    intrinsics must match exactly. Views keep their ``train``/``verify`` roles and record
    their run (``source``) and index there (``source_index``); image paths become absolute
    when ``sources`` gives each run's directory.

    ``per_run_layout`` (tag clusters only) solves each run's tag poses separately while the
    camera extrinsic stays shared: tag ``i`` of run ``r`` becomes ``i + 1000 r``. Use it when
    the held tags may have shifted between runs (re-gripped, slipped); the fixed scene board and
    the shared camera still tie the runs together.
    """
    docs = [normalize(doc) for doc in docs]
    if len(docs) < 2:
        raise CalibrationError('merge needs at least two views documents')
    sources = [None] * len(docs) if sources is None else [None if s is None else Path(s) for s in sources]
    if len(sources) != len(docs):
        raise CalibrationError('give one source directory per document')
    first = docs[0]
    for index, doc in enumerate(docs[1:], start=1):
        for key in _MERGE_IDENTITY:
            if _identity(doc, key) != _identity(first, key):
                raise CalibrationError(f'run {index} {key} differs from run 0; '
                                       'only captures of the same camera and target can be merged')
        K0, K1 = (np.asarray((d.get('intrinsics') or {}).get('K', np.nan), float) for d in (first, doc))
        d0, d1 = (np.asarray((d.get('intrinsics') or {}).get('dist', np.nan), float).ravel()
                  for d in (first, doc))
        if K0.shape != K1.shape or d0.shape != d1.shape or not (
                np.allclose(K0, K1, atol=1e-6) and np.allclose(d0, d1, atol=1e-9)):
            raise CalibrationError(f'run {index} intrinsics differ from run 0')
    merged = {key: value for key, value in first.items() if key != 'views'}
    if _is_tag_doc(first):
        merged['board'] = dict(first['board'], tag_ids=sorted({
            int(tag) for doc in docs for tag in doc['board'].get('tag_ids', [])}), min_tags=min(
            int(doc['board'].get('min_tags', 1)) for doc in docs))
    if any('scene_board_required' in doc for doc in docs):
        merged['scene_board_required'] = any(doc.get('scene_board_required') for doc in docs)
        merged['scene_min_views'] = max(int(doc.get('scene_min_views', 0) or 0) for doc in docs)
    if per_run_layout and not _is_tag_doc(first):
        raise CalibrationError('per_run_layout applies to tag_cluster captures only')
    views = []
    for run, (doc, source) in enumerate(zip(docs, sources)):
        for view in doc['views']:
            row = dict(view, source=str(source) if source is not None else run,
                       source_index=view.get('index'), index=len(views))
            if per_run_layout and view.get('groups') is not None:
                row['groups'] = [int(value) + 1000 * run for value in view['groups']]
            if source is not None and isinstance(view.get('image'), str):
                row['image'] = str(source / view['image'])
            views.append(row)
    _distinct(views)
    merged['views'] = views
    merged['merged_from'] = [str(source) if source is not None else run
                             for run, source in enumerate(sources)]
    if per_run_layout:
        merged['per_run_layout'] = True
    return merged


def split_roles(doc):
    """(training, held-out) documents by view role; views without a role train."""
    views = doc['views']
    held = [view for view in views if view.get('role') == 'verify']
    return dict(doc, views=[view for view in views if view.get('role') != 'verify']), dict(doc, views=held)


def board_pose(state, base_tcp):
    z = pose_to_matrix(base_tcp)
    x, y = np.asarray(state['extrinsic']), np.asarray(state['target'])
    if state['mode'] == 'eye_in_hand':
        return invert_transform(z @ x) @ y
    return invert_transform(x) @ z @ y


def board_points(state, view):
    """Object points with the shared board deformation applied."""
    shape = state.get('shape') or dict(kind='none')
    if shape.get('kind', 'none') == 'none':
        return np.asarray(view['object_points'], float)
    return apply_shape(shape, shape.get('params'), view['object_points'], view.get('groups'))


def project(state, view, require_positive_depth=True):
    import cv2
    t = board_pose(state, view['base_tcp'])
    objects = board_points(state, view)
    if require_positive_depth and np.any((objects @ t[:3, :3].T + t[:3, 3])[:, 2] <= 0):
        raise CalibrationError('predicted board is behind camera')
    points, _ = cv2.projectPoints(objects, cv2.Rodrigues(t[:3, :3])[0],
                                 t[:3, 3], np.asarray(state['K']),
                                 np.asarray(state['dist']))
    return points.reshape(-1, 2)


def evaluate(state, views):
    rows, errors, depths = [], [], []
    for i, v in enumerate(views):
        residual = project(state, v) - np.asarray(v['image_points'])
        if not np.isfinite(residual).all():
            raise CalibrationError('non-finite reprojection')
        rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        row = dict(index=v.get('index', i), rms_px=rms)
        measured = v.get('point_depth_mm')
        if measured is not None:
            d = np.asarray([np.nan if x is None else x for x in measured])
            t = board_pose(state, v['base_tcp'])
            predicted = (np.asarray(v['object_points']) @ t[:3, :3].T + t[:3, 3])[:, 2]*1000
            mask = np.isfinite(d) & (d > 0)
            if mask.sum() >= 4:
                row['depth_median_abs_mm'] = float(np.median(np.abs(d[mask]-predicted[mask])))
                depths.append(row['depth_median_abs_mm'])
        rows.append(row)
        errors.extend(residual)
    if not rows:
        raise CalibrationError('no views to evaluate')
    rms = [r['rms_px'] for r in rows]
    return dict(views=len(rows), mean_rms_px=float(np.mean(rms)),
                worst_rms_px=float(np.max(rms)),
                pooled_rms_px=float(np.sqrt(np.mean(np.sum(np.asarray(errors)**2, axis=1)))),
                bias_px=np.mean(errors, axis=0).tolist(), per_view=rows,
                depth_error_mm_median=float(np.median(depths)) if depths else None)


def _board_layout(views):
    """Unique object points, in a stable order, with their sub-board id."""
    points, groups = {}, {}
    complete = True
    for view in views:
        ids = view.get('groups')
        if ids is None:
            complete = False
        else:
            ids = np.asarray(ids).reshape(-1)
        for index, obj in enumerate(np.asarray(view['object_points'], float)):
            key = tuple(np.round(np.asarray(obj, float), 9))
            points[key] = np.asarray(obj, float)
            if ids is not None:
                groups[key] = int(ids[index])
    keys = sorted(points, key=lambda key: (key[2], key[1], key[0]))
    layout = np.array([points[key] for key in keys], float)
    if not complete:
        return layout, None
    return layout, np.array([groups[key] for key in keys], int)


def _shape_spec(doc, views):
    """Model definition for this run: a stored one is reused verbatim.

    A stored spec carries the basis and the fitted modes, so verification applies
    exactly the deformation the training fit solved for instead of re-deriving a
    slightly different basis from the held-out corners.
    """
    spec = doc.get('shape')
    if isinstance(spec, dict):
        kind = (spec.get('kind') or 'none').lower()
        if kind != 'none' and ('centre' in spec or 'pivot' in spec):
            return dict(spec)
        guess = spec.get('params')
    else:
        kind = (spec or 'none').lower()
        guess = None
    if kind not in SHAPES:
        raise CalibrationError(f'shape must be one of {SHAPES}, got {kind!r}')
    if kind == 'none':
        return dict(kind='none', params=[])
    points, groups = _board_layout(views)
    model = build_shape(kind, points, groups)
    if guess is not None and len(guess) == shape_size(model):
        model['params'] = list(guess)
    return model


INTRINSICS_SOURCES = ('factory', 'calibrated', 'calibrated_k2')

# Five distortion parameters need corner coverage right to the image border. A
# wrist camera sweeping one small board covers only the middle of the frame, and
# the fit then trades k3 against the focal length: on the UR5 data that moved fx
# by 2 % and the hand-eye translation by 8 mm while making the held-out error
# worse. Restricting to k1/k2 is what survives cross-validation there, so both
# models are candidates and the held-out comparison picks.


def _fit(doc, views, source):
    import cv2
    from scipy.optimize import least_squares
    if len(views) < 6:
        raise CalibrationError('need at least six views for fitting')
    k = np.asarray(doc['intrinsics']['K'], float).copy()
    dist = np.asarray(doc['intrinsics']['dist'], float).copy()
    shape = _shape_spec(doc, views)
    modes = shape_size(shape)
    guess = np.asarray(shape.get('params') or [0.0] * modes, float)

    def objects_of(view, values=None):
        if not modes:
            return np.asarray(view['object_points'], float)
        return apply_shape(shape, guess if values is None else values,
                           view['object_points'], view.get('groups'))

    if source in ('calibrated', 'calibrated_k2'):
        flags = (cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
                 if source == 'calibrated_k2' else 0)
        _, k, dist, _, _ = cv2.calibrateCamera(
            [objects_of(v).astype(np.float32) for v in views],
            [np.asarray(v['image_points'], np.float32) for v in views],
            tuple(doc['image_size']), k, None,
            flags=cv2.CALIB_USE_INTRINSIC_GUESS | flags)
        if source == 'calibrated_k2':
            dist = np.pad(np.asarray(dist, float).reshape(-1), (0, 3))[:5]
    ms = []
    for v in views:
        ok, rv, tv = cv2.solvePnP(objects_of(v), np.asarray(v['image_points'], float), k, dist)
        if not ok:
            raise CalibrationError('PnP failed')
        ms.append(pose_to_matrix(np.r_[tv.ravel(), rv.ravel()]))
    zs = [pose_to_matrix(v['base_tcp']) for v in views]
    mode = doc['mode']
    # Invert robot poses to obtain the fixed-camera AX=XB equation.
    x = solve_hand_eye('eye_in_hand',
                      zs if mode == 'eye_in_hand' else [invert_transform(z) for z in zs],
                      ms).transform
    ys = [(z @ x @ m if mode == 'eye_in_hand' else invert_transform(z) @ x @ m)
          for z, m in zip(zs, ms)]
    y = average_transforms(ys)
    state = dict(mode=mode, extrinsic=x, target=y, K=k, dist=dist.ravel(), source=source,
                 shape=dict(shape, params=guess.tolist()))
    active = list(views)
    rejected = []
    for iteration in range(3):
        def residual(p):
            candidate = dict(state, extrinsic=pose_to_matrix(p[:6]), target=pose_to_matrix(p[6:12]))
            if modes:
                candidate['shape'] = dict(shape, params=list(p[12:12 + modes]))
            return np.concatenate([(project(candidate, v, require_positive_depth=False)-v['image_points']).ravel()
                                   for v in active])
        opt = least_squares(residual, np.r_[matrix_to_pose(state['extrinsic']),
                                           matrix_to_pose(state['target']), guess],
                            loss='soft_l1', f_scale=1.2, max_nfev=160)
        if not opt.success or not np.isfinite(opt.x).all():
            raise CalibrationError(f'nonlinear fit did not converge: {opt.message}')
        state.update(extrinsic=pose_to_matrix(opt.x[:6]), target=pose_to_matrix(opt.x[6:12]))
        if modes:
            guess = np.asarray(opt.x[12:12 + modes], float)
            state['shape'] = dict(shape, params=guess.tolist())
        rms = np.array([r['rms_px'] for r in evaluate(state, active)['per_view']])
        keep = rms <= max(1.0, 3*float(np.median(rms)))
        if keep.all() or iteration == 2:
            break
        if keep.sum() < 6:
            raise CalibrationError('outlier rejection leaves fewer than six views')
        rejected.extend(v['index'] for v, flag in zip(active, keep) if not flag)
        active = [v for v, flag in zip(active, keep) if flag]
    report = dict(evaluate(state, active), rejected=rejected)
    if modes:
        report['board_shape'] = describe_shape(shape, guess)
    return state, report


def solve(doc, source='auto', min_views=27):
    doc = normalize(doc)
    if _is_tag_doc(doc):
        from .tag_cluster import solve_tag_cluster
        return solve_tag_cluster(doc, source=source, min_views=min_views)
    views = doc['views']
    _distinct(views)
    if len(views) < max(12, min_views):
        raise CalibrationError(f'need {max(12, min_views)} views; got {len(views)}')
    candidates, fits = {}, {}
    for name in (INTRINSICS_SOURCES if source == 'auto' else [source]):
        if name not in INTRINSICS_SOURCES:
            raise CalibrationError(f'intrinsics must be auto or one of {INTRINSICS_SOURCES}')
        try:
            scores = []
            for parity in (0, 1):
                train = views[parity::2]
                test = views[1-parity::2]
                state, _ = _fit(doc, train, name)
                scores.extend(r['rms_px']**2 for r in evaluate(state, test)['per_view'])
            state, report = _fit(doc, views, name)
            # min_views is the capture requirement. Outlier rejection is
            # allowed to reduce the fit set, but never below six (_fit).
            candidates[name] = dict(cv_rms_px=float(np.sqrt(np.mean(scores))),
                                    train_rms_px=report['pooled_rms_px'])
            fits[name] = state, report
        except (CalibrationError, ValueError, np.linalg.LinAlgError) as exc:
            candidates[name] = {'error': str(exc)}
    if not fits:
        raise CalibrationError(f'all candidates failed: {candidates}')
    chosen = min(fits, key=lambda name: candidates[name]['cv_rms_px'])
    state, report = fits[chosen]
    state.update(camera=doc['camera'], serial=doc.get('serial'), board=doc.get('board'),
                 image_size=doc['image_size'],
                 training_poses=[v['base_tcp'] for v in views])
    report.update(candidates=candidates, chosen_source=chosen, independent_verified=False,
                  views_captured=len(views), required_capture_views=min_views,
                  note='Training/CV residuals are not absolute positioning accuracy.')
    if shape_size(state.get('shape') or {}):
        # A deformation model always lowers the training residual it was fitted
        # with. The honest comparison is the same pipeline with the rigid board.
        try:
            _, rigid = _fit(dict(doc, shape=dict(kind='none')), views, chosen)
            report['shape_comparison'] = dict(
                with_shape_train_rms_px=report['pooled_rms_px'],
                rigid_train_rms_px=rigid['pooled_rms_px'],
                note='held-out verification decides; these are training residuals')
        except (CalibrationError, ValueError, np.linalg.LinAlgError) as exc:
            report['shape_comparison'] = dict(error=str(exc))
    return state, report


def _distinct(views):
    for i, view in enumerate(views):
        if any(np.allclose(view['base_tcp'], other['base_tcp'], atol=1e-5, rtol=0)
               for other in views[:i]):
            raise CalibrationError('duplicate stationary pose cannot count as a new view')


def validate_identity(state, doc):
    """Check the camera, board and pose convention before capture or evaluation."""
    if _is_tag_doc(state) or _is_tag_doc(doc):
        from .tag_cluster import validate_identity as tag_validate_identity
        tag_validate_identity(state, doc)
        return
    for key in ('camera', 'mode', 'board', 'image_size'):
        if state.get(key) != doc.get(key):
            raise CalibrationError(f'verification {key} does not match solution')
    if state.get('scene_board') != doc.get('scene_board'):
        raise CalibrationError('verification scene_board does not match solution')
    if state.get('serial') and state['serial'] != doc.get('serial'):
        raise CalibrationError('verification camera serial does not match solution')


def verify(state, doc, min_views=8):
    doc = normalize(doc)
    if _is_tag_doc(doc):
        from .tag_cluster import verify_tag_cluster
        return verify_tag_cluster(state, doc, min_views=min_views)
    _distinct(doc['views'])
    validate_identity(state, doc)
    for v in doc['views']:
        if any(np.allclose(v['base_tcp'], p, atol=1e-6, rtol=0)
               for p in state.get('training_poses', [])):
            raise CalibrationError('verification reuses a training pose')
    report = evaluate(state, doc['views'])
    good, acceptable = (1., 2.) if state['mode'] == 'eye_in_hand' else (1.5, 3.)
    report['thresholds_px'] = dict(good=good, acceptable=acceptable)
    report['status'] = ('insufficient' if len(doc['views']) < min_views else
                        'pass' if report['mean_rms_px'] <= good else
                        'warning' if report['mean_rms_px'] <= acceptable else 'fail')
    report['independent_verified'] = report['status'] == 'pass'
    depth_good, depth_ok = (4., 8.) if state['mode'] == 'eye_in_hand' else (6., 12.)
    depth = report['depth_error_mm_median']
    report['depth_status'] = ('unavailable' if depth is None else
                              'pass' if depth <= depth_good else
                              'warning' if depth <= depth_ok else 'fail')
    report['depth_thresholds_mm'] = dict(good=depth_good, acceptable=depth_ok)
    report['note'] = 'Board must remain fixed; pixel/depth consistency is not absolute TCP accuracy.'
    if len(doc['views']) >= min_views:
        try:
            fixed = dict(doc, intrinsics=dict(K=state['K'], dist=state['dist']),
                         shape=state.get('shape') or dict(kind='none'))
            redo, _ = _fit(fixed, doc['views'], 'factory')
            delta = invert_transform(np.asarray(state['extrinsic'])) @ redo['extrinsic']
            report['drift'] = dict(trans_mm=float(np.linalg.norm(delta[:3, 3])*1000),
                                  angle_deg=float(np.linalg.norm(matrix_to_rotvec(delta[:3, :3]))*180/np.pi))
        except (CalibrationError, ValueError, np.linalg.LinAlgError) as exc:
            report['drift_error'] = str(exc)
            report['independent_verified'] = False
            report['status'] = 'inconclusive'
    return report


def save_overlays(state, doc, output):
    """Green measured corners, red projected corners and residual segments."""
    if _is_tag_doc(doc):
        from .tag_cluster import save_overlays as save_tag_overlays
        return save_tag_overlays(state, doc, output)
    import cv2
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for i, view in enumerate(doc['views']):
        width, height = doc['image_size']
        image = view.get('_rgb')
        canvas = (cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image is not None
                  else np.full((height, width, 3), 35, np.uint8))
        for observed, predicted in zip(view['image_points'], project(state, view)):
            a, b = tuple(np.round(observed).astype(int)), tuple(np.round(predicted).astype(int))
            cv2.line(canvas, a, b, (0, 255, 255), 1)
            cv2.circle(canvas, a, 3, (0, 220, 0), 1)
            cv2.drawMarker(canvas, b, (0, 0, 255), cv2.MARKER_CROSS, 7, 1)
        cv2.imwrite(str(output / f'view_{i:03d}.png'), canvas)
