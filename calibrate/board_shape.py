"""Low-DOF board deformation models for planar-target calibration.

A target printed on A4 and glued to plywood is never flat: the sheet sags along
the long or the short edge and the sag changes nothing between views, so it is a
*property of the board*, not of a single view.  It therefore has to be one
shared parameter vector across all views, estimated together with the hand-eye
transform.  A per-view free shape would absorb the pose itself.

Only the part of the surface that no rigid motion of the board can reproduce is
parameterised.  Rotating the board about x adds ``z += a*y``, about y adds
``z += b*x``, and translating adds ``z += c``; a model built from ``1, x, y,
x^2, xy, y^2`` is therefore projected onto the orthogonal complement of
``span{1, x, y}`` over the observed board points.  Without that gauge fix the
shape and the pose compete for the same residual and the fit is undetermined.

Two models are provided:

``quadratic``
    One smooth surface over the whole board.  Works with the single ChArUco
    sheet in ``assets/``.  Three modes, metres of sag.
``fold``
    A rigid relative transform between the two sub-boards of a hybrid sheet
    (ChArUco + AprilGrid on one page).  Six modes; four of them are the ones a
    single board cannot observe: the tilt of one patch against the other.
"""

from __future__ import annotations

import numpy as np

from ..core.mathutils import rotvec_to_matrix
from ..errors import CalibrationError

SHAPES = ('none', 'quadratic', 'fold')

# Extent used to report sag: the model is evaluated on the board rectangle, not
# only on the corners that happened to be detected.
_SAG_GRID = 9


def _as_points(points) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.shape[1] == 2:
        array = np.concatenate([array, np.zeros((len(array), 1))], axis=1)
    return array


def _quadratic_terms(xy, centre, scale):
    """Rigid rows ``[1, u, v]`` and quadratic rows ``[u^2, uv, v^2]``."""
    u = (np.asarray(xy, dtype=float)[:, 0] - centre[0]) / scale
    v = (np.asarray(xy, dtype=float)[:, 1] - centre[1]) / scale
    rigid = np.column_stack([np.ones_like(u), u, v])
    quadratic = np.column_stack([u * u, u * v, v * v])
    return rigid, quadratic


def shape_size(shape) -> int:
    return {'none': 0, 'quadratic': 3, 'fold': 6}.get(shape.get('kind', 'none'), 0)


def build_shape(kind, points=None, groups=None) -> dict:
    """Return the serialisable model definition for one calibration run."""
    kind = (kind or 'none').lower()
    if kind not in SHAPES:
        raise CalibrationError(f'shape must be one of {SHAPES}, got {kind!r}')
    if kind == 'none':
        return dict(kind='none', params=[])
    points = _as_points(points) if points is not None else np.zeros((0, 3))
    if len(points) < 4:
        raise CalibrationError(f'shape={kind} needs at least four board points')
    xy = points[:, :2]
    centre = xy.mean(axis=0)
    scale = float(np.max(np.ptp(xy, axis=0)))
    if not np.isfinite(scale) or scale <= 1e-9:
        raise CalibrationError('board points are degenerate; cannot model deformation')
    extent = [float(xy[:, 0].min()), float(xy[:, 0].max()),
              float(xy[:, 1].min()), float(xy[:, 1].max())]
    if kind == 'quadratic':
        rigid, quadratic = _quadratic_terms(xy, centre, scale)
        gauge, *_ = np.linalg.lstsq(rigid, quadratic, rcond=None)
        effective = quadratic - rigid @ gauge
        gain = np.sqrt(np.mean(effective ** 2, axis=0))
        if (gain < 1e-9).any():
            raise CalibrationError('board points cannot resolve an out-of-plane quadratic '
                                   '(collinear layout?)')
        return dict(kind='quadratic', params=[0.0] * 3, centre=centre.tolist(),
                    scale=scale, gauge=gauge.tolist(), gain=gain.tolist(),
                    extent=extent)
    if groups is None:
        raise CalibrationError('shape=fold needs the sub-board id of every point')
    groups = np.asarray(groups).reshape(-1).astype(int)
    if len(groups) != len(points):
        raise CalibrationError('groups must have one entry per board point')
    second = xy[groups >= 1]
    if len(second) < 4:
        raise CalibrationError('shape=fold needs at least four points on the second sub-board')
    pivot = np.r_[second.mean(axis=0), 0.0]
    return dict(kind='fold', params=[0.0] * 6, pivot=pivot.tolist(), extent=extent)


def apply_shape(shape, params, points, groups=None) -> np.ndarray:
    """Return board points with the deformation applied, in the board frame."""
    array = _as_points(points)
    kind = shape.get('kind', 'none')
    values = np.asarray([] if params is None else params, dtype=float).reshape(-1)
    if kind == 'none' or values.size == 0:
        return array
    if kind == 'quadratic':
        rigid, quadratic = _quadratic_terms(array[:, :2], np.asarray(shape['centre'], float),
                                            float(shape['scale']))
        effective = quadratic - rigid @ np.asarray(shape['gauge'], float)
        out = array.copy()
        out[:, 2] += float(shape['scale']) * effective @ (np.asarray(shape['gain'], float) * values)
        return out
    if kind == 'fold':
        if groups is None:
            raise CalibrationError('shape=fold needs the sub-board id of every point')
        mask = np.asarray(groups).reshape(-1).astype(int) >= 1
        if not mask.any():
            return array
        pivot = np.asarray(shape['pivot'], float).reshape(3)
        rotation = rotvec_to_matrix(values[:3])
        out = array.copy()
        out[mask, :3] = (array[mask, :3] - pivot) @ rotation.T + pivot + values[3:6]
        return out
    raise CalibrationError(f'unknown shape model {kind!r}')


def describe_shape(shape, params) -> dict:
    """Physical reading of the fitted modes: sag in mm, fold angle in degrees."""
    kind = shape.get('kind', 'none')
    values = np.asarray([] if params is None else params, dtype=float).reshape(-1)
    out = dict(kind=kind, params=values.round(6).tolist())
    if kind == 'none' or values.size == 0:
        return out
    extent = shape.get('extent')
    if kind == 'quadratic' and extent:
        xs = np.linspace(extent[0], extent[1], _SAG_GRID)
        ys = np.linspace(extent[2], extent[3], _SAG_GRID)
        grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
        flat = np.concatenate([grid, np.zeros((len(grid), 1))], axis=1)
        z = apply_shape(shape, values, flat)[:, 2]
        out.update(sag_mm=float(np.max(np.abs(z))) * 1000,
                   z_min_mm=float(z.min()) * 1000, z_max_mm=float(z.max()) * 1000)
    if kind == 'fold':
        out.update(angle_deg=float(np.linalg.norm(values[:3])) * 180 / np.pi,
                   translation_mm=float(np.linalg.norm(values[3:6])) * 1000)
    return out
