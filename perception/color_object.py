"""Metric localization of one color-identifiable object in a calibrated RGB-D frame.

The function here is deliberately sensor-agnostic: it takes an RGB image, an
aligned depth image, camera intrinsics and the camera-to-world transform that the
station already publishes, and returns the object's position in metres. It never
guesses an object that colour alone cannot disambiguate, and it reports why a
frame was rejected so a caller can decide whether the episode is still valid.

Depth is sampled only on pixels belonging to the chosen colour component. The
median of the back-projected points is robust to a few stray depth pixels, and
the reported spread exposes a bad mask instead of hiding it.
"""

from __future__ import annotations

import numpy as np

# OpenCV HSV units (hue 0..179). Saturated red wraps around the hue origin, so a
# single inclusive range would either miss dark red or catch orange.
# Saturated red plastic sits at hue 0-3 with S above 200; the brown desk and human skin
# both land at hue 8-12 with S 70-145, so the wide band used to hand the localizer a
# desk patch or a forearm instead of the block whenever one was in view.
RED_HSV_RANGES = (((0, 150, 60), (6, 255, 255)),
                  ((172, 150, 60), (179, 255, 255)))

# A saturated green block sits near hue 60; the wide band tolerates white balance.
GREEN_HSV_RANGES = (((35, 90, 50), (85, 255, 255)),)


def _rgb(value):
    image = np.asarray(value)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('rgb must be an (H, W, 3) uint8 image')
    return image


def _depth(value, shape):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f'depth must have shape {shape}, got {array.shape}')
    return array


def _matrix(value, size, name):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (size, size) or not np.all(np.isfinite(matrix)):
        raise ValueError(f'{name} must be a finite {size}x{size} matrix')
    return matrix


def _ranges(value):
    ranges = []
    for lower, upper in value:
        low = np.asarray(lower, dtype=np.int64)
        high = np.asarray(upper, dtype=np.int64)
        if (low.shape != (3,) or high.shape != (3,) or np.any(low < 0)
                or np.any(low > [179, 255, 255]) or np.any(high > [179, 255, 255])
                or np.any(low > high)):
            raise ValueError('HSV ranges must be ordered OpenCV triples within (179, 255, 255)')
        ranges.append((tuple(int(v) for v in low), tuple(int(v) for v in high)))
    if not ranges:
        raise ValueError('at least one HSV range is required')
    return tuple(ranges)


def color_mask(rgb, hsv_ranges=RED_HSV_RANGES, *, open_kernel_px: int = 3):
    """Return the combined HSV mask as an (H, W) uint8 image of 0/255."""
    import cv2

    image = _rgb(rgb)
    ranges = _ranges(hsv_ranges)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        mask |= cv2.inRange(hsv, np.array(lower, dtype=np.uint8),
                            np.array(upper, dtype=np.uint8))
    if open_kernel_px >= 3:
        kernel = np.ones((int(open_kernel_px), int(open_kernel_px)), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def estimate_support_plane(rgb, depth_m, K, T_world_optical, *,
                           exclude_box_xywh=None, stride_px: int = 6,
                           depth_range_m: tuple[float, float] = (0.05, 2.0),
                           inlier_m: float = 0.015, iterations: int = 3,
                           min_points: int = 500, window_px: int = 160) -> dict:
    """Fit the dominant support plane (usually the table) around the object.

    The plane is expressed in world metres as ``z = a*x + b*y + c``. Points
    outside the object's padded box are subsampled, then reweighted so a few
    stray returns cannot tilt the plane.
    """
    image = _rgb(rgb)
    depth = _depth(depth_m, image.shape[:2])
    intrinsics = _matrix(K, 3, 'K')
    camera_to_world = _matrix(T_world_optical, 4, 'T_world_optical')
    low_depth, high_depth = (float(value) for value in depth_range_m)
    if not 0 < low_depth < high_depth:
        raise ValueError('depth_range_m must be ordered and positive')
    height, width = image.shape[:2]
    rows, columns = np.mgrid[0:height:stride_px, 0:width:stride_px]
    rows, columns = rows.ravel(), columns.ravel()
    if exclude_box_xywh is not None:
        left, top, box_width, box_height = (int(value) for value in exclude_box_xywh)
        pad = max(8, stride_px * 2)
        inside = ((columns >= left - pad) & (columns <= left + box_width + pad)
                  & (rows >= top - pad) & (rows <= top + box_height + pad))
        # The support is what surrounds the objects; the far scene (arm, wall) is not.
        near = ((columns >= left - window_px) & (columns <= left + box_width + window_px)
                & (rows >= top - window_px) & (rows <= top + box_height + window_px))
        rows, columns = rows[near & ~inside], columns[near & ~inside]
    depths = depth[rows, columns]
    valid = np.isfinite(depths) & (depths >= low_depth) & (depths <= high_depth)
    rows, columns, depths = rows[valid], columns[valid], depths[valid]
    if depths.size < min_points:
        return {'ok': False, 'reason': 'too_few_points', 'points': int(depths.size)}
    fx, fy, cx, cy = (float(intrinsics[0, 0]), float(intrinsics[1, 1]),
                      float(intrinsics[0, 2]), float(intrinsics[1, 2]))
    camera_points = np.column_stack(((columns - cx) / fx * depths,
                                     (rows - cy) / fy * depths, depths))
    world = camera_points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    # Seed with the dominant height: a plain least-squares start is dragged off by an arm in view.
    keep = np.abs(world[:, 2] - np.median(world[:, 2])) <= 3.0 * inlier_m
    coefficients = np.zeros(3)
    for _ in range(max(1, int(iterations))):
        if keep.sum() < min_points:
            return {'ok': False, 'reason': 'too_few_inliers', 'points': int(keep.sum())}
        design = np.column_stack((world[keep, 0], world[keep, 1], np.ones(int(keep.sum()))))
        coefficients, *_ = np.linalg.lstsq(design, world[keep, 2], rcond=None)
        residual = world[:, 2] - (world[:, 0] * coefficients[0]
                                 + world[:, 1] * coefficients[1] + coefficients[2])
        keep = np.abs(residual) <= inlier_m
    inlier_residual = residual[keep]
    return {'ok': True, 'reason': 'fitted',
            'a': float(coefficients[0]), 'b': float(coefficients[1]),
            'c': float(coefficients[2]),
            'rms_m': float(np.sqrt(np.mean(inlier_residual ** 2))),
            'points': int(keep.sum())}


def height_above_plane(point_m, plane: dict) -> float:
    """Signed world-Z distance of a point from a fitted ``z = ax + by + c`` plane."""
    if not plane.get('ok'):
        raise ValueError('a fitted plane is required')
    point = np.asarray(point_m, dtype=np.float64)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError('point_m must be a finite 3-vector')
    return float(point[2] - (plane['a'] * point[0] + plane['b'] * point[1] + plane['c']))


def _component_median_world(labels, index, depth, intrinsics, camera_to_world,
                            low_depth: float, high_depth: float):
    """Median world point of one labelled component, or None without depth."""
    rows, columns = np.nonzero(labels == index)
    depths = depth[rows, columns]
    keep = np.isfinite(depths) & (depths >= low_depth) & (depths <= high_depth)
    if int(keep.sum()) < 10:
        return None
    depths = depths[keep]
    fx, fy, cx, cy = (float(intrinsics[0, 0]), float(intrinsics[1, 1]),
                      float(intrinsics[0, 2]), float(intrinsics[1, 2]))
    camera_points = np.column_stack(((columns[keep] - cx) / fx * depths,
                                     (rows[keep] - cy) / fy * depths, depths))
    world = camera_points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    return np.median(world, axis=0)


def footprint_yaw_rad(points_xy) -> tuple[float, float, float, float]:
    """Minimum-area rectangle of a footprint.

    Returns ``(yaw_rad, short_m, long_m, fill)``, with ``yaw_rad`` the direction of the
    rectangle's *short* side in ``[-pi/4, pi/4)`` relative to world +x. A parallel-jaw
    gripper closing along that direction meets the object's faces square on instead of
    its corners, which is what makes a grasp independent of how the block was dropped.

    ``fill`` is the fraction of that rectangle the points actually occupy: a whole face
    fills most of it (0.85-1.0) while a partly hidden or irregular blob does not, so a
    caller can refuse an angle that a contaminated outline would otherwise invent.
    """
    xy = np.asarray(points_xy, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 6:
        raise ValueError('points_xy must be an (n >= 6, 2) array')
    if len(xy) > 4000:
        xy = xy[:: int(np.ceil(len(xy) / 4000.0))]
    centred = xy - xy.mean(axis=0)
    best_area, best = None, None
    for degrees in np.arange(0.0, 90.0, 0.5):
        angle = np.radians(degrees)
        cos, sin = float(np.cos(angle)), float(np.sin(angle))
        u = centred[:, 0] * cos + centred[:, 1] * sin
        v = centred[:, 1] * cos - centred[:, 0] * sin
        width, height = float(u.max() - u.min()), float(v.max() - v.min())
        area = width * height
        if best_area is None or area < best_area - 1e-12:
            best_area, best = area, (angle, width, height, u, v)
    angle, width, height, u, v = best
    if height < width:
        # The short side is the perpendicular one, so the direction moves 90 deg.
        angle, width, height = angle + np.pi / 2.0, height, width
        u, v = v, -u
    # Fraction of the fitted rectangle covered by a 12x12 occupancy check.
    occupied = np.zeros((12, 12), bool)
    i = np.clip(((u - u.min()) / max(1e-9, width) * 12).astype(int), 0, 11)
    j = np.clip(((v - v.min()) / max(1e-9, height) * 12).astype(int), 0, 11)
    occupied[i, j] = True
    return (float((angle + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0),
            float(width), float(height), float(occupied.mean()))


def top_face_normal(points, *, inlier_m: float = 0.003, max_tilt_deg: float = 45.0,
                    iterations: int = 150):
    """Upward unit normal of the largest roughly-horizontal plane in ``points``, or None.

    Returns ``(normal, inlier_fraction)``. A block resting on something uneven sits tilted;
    its top face is still the plane whose normal is closest to vertical.
    """
    points = np.asarray(points, float)
    if len(points) < 30:
        return None, 0.0
    if len(points) > 3000:
        points = points[:: int(np.ceil(len(points) / 3000.0))]
    rng = np.random.default_rng(0)
    min_up = float(np.cos(np.radians(max_tilt_deg)))
    best, best_count = None, 0
    for _ in range(iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = float(np.linalg.norm(normal))
        if length < 1e-9:
            continue
        normal = normal / length
        if normal[2] < 0:
            normal = -normal
        if normal[2] < min_up:
            continue
        count = int(np.count_nonzero(np.abs((points - a) @ normal) < inlier_m))
        if count > best_count:
            best, best_count = (a, normal), count
    if best is None:
        return None, 0.0
    inliers = points[np.abs((points - best[0]) @ best[1]) < inlier_m]
    centred = inliers - inliers.mean(axis=0)
    normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
    normal = normal if normal[2] >= 0 else -normal
    return normal, best_count / float(len(points))


def localize_color_object(rgb, depth_m, K, T_world_optical, *,
                          hsv_ranges=RED_HSV_RANGES,
                          min_area_px: int = 80,
                          max_area_px: int | None = None,
                          ambiguous_ratio: float = 0.25,
                          roi_lower_m=None, roi_upper_m=None,
                          plane_filter: bool = True,
                          plane: dict | None = None,
                          min_height_m: float = 0.006,
                          depth_range_m: tuple[float, float] = (0.05, 2.0),
                          min_pixels: int = 25,
                          open_kernel_px: int = 3,
                          allow_clipped: bool = False,
                          allow_ambiguous: bool = False,
                          footprint_slab_m: float | None = None,
                          object_mask=None) -> dict:
    """Return ``{'ok': True, ...}`` with the object position, or a labelled rejection.

    ``object_mask`` (HxW bool, e.g. from a segmentation network) replaces the colour
    threshold; everything after the mask is the same.

    ``point_world_m`` is the median of the back-projected surface points (the
    visible faces, not the geometric centre); ``aabb_center_world_m`` and
    ``aabb_size_m`` describe the same points' bounding box so a caller can choose
    a centre estimate per task. Callers must treat ``ok=False`` as "unknown",
    never as "absent but fine".

    A component that reaches the image border is normally rejected: half an object
    has half a centre. ``allow_clipped`` keeps such a reading and flags it as
    ``clipped`` instead, which is what a servo needs to notice that the object is
    only part in view and to steer toward it.
    """
    import cv2

    image = _rgb(rgb)
    depth = _depth(depth_m, image.shape[:2])
    intrinsics = _matrix(K, 3, 'K')
    camera_to_world = _matrix(T_world_optical, 4, 'T_world_optical')
    ranges = _ranges(hsv_ranges)
    if not isinstance(min_area_px, int) or isinstance(min_area_px, bool) or min_area_px < 1:
        raise ValueError('min_area_px must be a positive integer')
    if max_area_px is not None and (not isinstance(max_area_px, int)
                                    or isinstance(max_area_px, bool)
                                    or max_area_px < min_area_px):
        raise ValueError('max_area_px must be an integer >= min_area_px')
    if not 0 < float(ambiguous_ratio) <= 1.0:
        raise ValueError('ambiguous_ratio must be in (0, 1]')
    low_depth, high_depth = (float(value) for value in depth_range_m)
    if not 0 < low_depth < high_depth:
        raise ValueError('depth_range_m must be ordered and positive')
    fx, fy, cx, cy = (float(intrinsics[0, 0]), float(intrinsics[1, 1]),
                      float(intrinsics[0, 2]), float(intrinsics[1, 2]))
    if min(fx, fy) <= 0:
        raise ValueError('K must carry positive focal lengths')

    if object_mask is None:
        mask = color_mask(image, ranges, open_kernel_px=open_kernel_px)
    else:
        object_mask = np.asarray(object_mask, dtype=bool)
        if object_mask.shape != image.shape[:2]:
            raise ValueError('object_mask must match the image size')
        mask = object_mask.astype(np.uint8) * 255

    roi = None
    cropped_out = None
    if roi_lower_m is not None or roi_upper_m is not None:
        if roi_lower_m is None or roi_upper_m is None:
            raise ValueError('roi_lower_m and roi_upper_m must be given together')
        low = np.asarray(roi_lower_m, dtype=np.float64)
        high = np.asarray(roi_upper_m, dtype=np.float64)
        if (low.shape != (3,) or high.shape != (3,) or np.any(high <= low)
                or not np.all(np.isfinite(low)) or not np.all(np.isfinite(high))):
            raise ValueError('roi bounds must be ordered finite 3-vectors')
        roi = (low, high)
        # Crop by the box before labelling: a block of the target colour that touches a
        # same-coloured background (the reddish desk behind it) labels as one component, and
        # its median point then lands on the background and reads as outside the reach.
        kept = np.zeros_like(mask)
        # Only pixels that have depth and still fall outside the box count as "cut off by
        # the box": a silhouette pixel without depth is normal and would otherwise flag
        # every reading as trimmed.
        cropped_out = np.zeros(mask.shape, dtype=bool)
        ys, xs = np.nonzero(mask)
        if len(xs):
            z = depth[ys, xs]
            usable = np.isfinite(z) & (z > low_depth) & (z < high_depth)
            ys, xs, z = ys[usable], xs[usable], z[usable]
            if len(xs):
                rays = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(z)], 1)
                points = ((camera_to_world[:3, :3] @ (rays * z[:, None]).T).T
                          + camera_to_world[:3, 3])
                inside = np.all(points >= roi[0], axis=1) & np.all(points <= roi[1], axis=1)
                kept[ys[inside], xs[inside]] = 255
                cropped_out[ys[~inside], xs[~inside]] = True
        mask = kept

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    candidates = [index for index in range(1, count)
                  if stats[index, cv2.CC_STAT_AREA] >= min_area_px]
    if not candidates and roi is not None:
        return {'ok': False, 'reason': 'outside_roi', 'components': 0, 'areas_px': [],
                'roi_lower_m': [float(v) for v in roi[0]],
                'roi_upper_m': [float(v) for v in roi[1]]}
    if not candidates:
        return {'ok': False, 'reason': 'no_color', 'mask_pixels': int(mask.sum() // 255),
                'hsv_ranges': [[list(map(int, low)), list(map(int, high))]
                               for low, high in ranges]}
    candidates.sort(key=lambda item: int(stats[item, cv2.CC_STAT_AREA]), reverse=True)
    largest = int(stats[candidates[0], cv2.CC_STAT_AREA])
    runner_up = int(stats[candidates[1], cv2.CC_STAT_AREA]) if len(candidates) > 1 else 0
    if roi is not None:
        # Background objects share the colour; only the reachable region counts,
        # and a target cut off by the frame cannot be localized reliably.
        height, width = image.shape[:2]
        index, skipped = None, 0
        for candidate in candidates:
            left_i, top_i, width_i, height_i, _ = (int(v) for v in stats[candidate])
            if (not allow_clipped
                    and (left_i <= 0 or top_i <= 0 or left_i + width_i >= width
                         or top_i + height_i >= height)):
                skipped += 1
                continue
            point = _component_median_world(labels, candidate, depth, intrinsics,
                                            camera_to_world, low_depth, high_depth)
            if point is not None and np.all(point >= roi[0]) and np.all(point <= roi[1]):
                index = candidate
                break
            skipped += 1
        if index is None:
            return {'ok': False, 'reason': 'outside_roi', 'components': len(candidates),
                    'areas_px': [int(stats[item, cv2.CC_STAT_AREA]) for item in candidates],
                    'roi_lower_m': [float(v) for v in roi[0]],
                    'roi_upper_m': [float(v) for v in roi[1]]}
        runner_up = 0
    if roi is None:
        skipped = 0
        # Table reflections leave small specks; only comparable blobs are ambiguous.
        if (runner_up and runner_up >= float(ambiguous_ratio) * largest
                and not allow_ambiguous):
            return {'ok': False, 'reason': 'ambiguous', 'components': len(candidates),
                    'areas_px': [int(stats[index, cv2.CC_STAT_AREA]) for index in candidates]}
        index = candidates[0]

    left, top, box_width, box_height, area = (int(value) for value in stats[index])
    if max_area_px is not None and area > max_area_px:
        return {'ok': False, 'reason': 'too_large', 'area_px': area,
                'max_area_px': max_area_px}
    height, width = image.shape[:2]
    clipped = (left <= 0 or top <= 0 or left + box_width >= width
               or top + box_height >= height)
    if clipped and not allow_clipped:
        return {'ok': False, 'reason': 'clipped', 'area_px': area,
                'bbox_xywh': [left, top, box_width, box_height]}

    rows, columns = np.nonzero(labels == index)
    depths = depth[rows, columns]
    keep = np.isfinite(depths) & (depths >= low_depth) & (depths <= high_depth)
    used = int(keep.sum())
    if used < min_pixels:
        return {'ok': False, 'reason': 'no_depth', 'area_px': area, 'depth_pixels': used,
                'bbox_xywh': [left, top, box_width, box_height]}
    columns, rows, depths = columns[keep], rows[keep], depths[keep]

    # Depth at a silhouette edge often lands on the surface behind the object.
    # Drop pixels that disagree with the component's own depth distribution so a
    # few edge samples cannot drag the centre estimate.
    depth_median = float(np.median(depths))
    deviation = float(np.median(np.abs(depths - depth_median)))
    gate = max(4.0 * deviation, 0.01)
    consistent = np.abs(depths - depth_median) <= gate
    removed = int((~consistent).sum())
    if int(consistent.sum()) >= min_pixels:
        columns, rows, depths = columns[consistent], rows[consistent], depths[consistent]

    camera_points = np.column_stack(((columns - cx) / fx * depths,
                                     (rows - cy) / fy * depths,
                                     depths))
    world_points = camera_points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]

    # A mask edge often reaches the table behind the object, and auto-exposure
    # drift moves that edge. Keep only points standing above the support plane so
    # the estimate describes the object rather than the surface it sits on.
    plane = {'ok': False, 'reason': 'disabled'} if plane is None else dict(plane)
    if plane_filter and not plane.get('ok'):
        plane = estimate_support_plane(image, depth, intrinsics, camera_to_world,
                                       exclude_box_xywh=[left, top, box_width, box_height],
                                       depth_range_m=depth_range_m)
        if plane['ok']:
            heights = world_points[:, 2] - (world_points[:, 0] * plane['a']
                                            + world_points[:, 1] * plane['b'] + plane['c'])
            above = heights >= float(min_height_m)
            if int(above.sum()) >= min_pixels:
                world_points, camera_points = world_points[above], camera_points[above]
                removed += int((~above).sum())

    median = np.median(world_points, axis=0)
    radial = np.linalg.norm(world_points - median, axis=1)
    lower = world_points.min(axis=0)
    upper = world_points.max(axis=0)
    robust_lower = np.percentile(world_points, 5, axis=0)
    robust_upper = np.percentile(world_points, 95, axis=0)
    # For a top-down grasp the footprint centre is the top face's centre: the median and
    # the AABB both drift toward whichever side faces the camera.
    band = robust_upper[2] - 0.25 * max(0.004, robust_upper[2] - robust_lower[2])
    top_band = world_points[world_points[:, 2] >= band]
    top_center = top_band.mean(axis=0) if len(top_band) >= 6 else median
    # The footprint wants a thinner slab than the centre does: the camera also sees the
    # side walls, and a thick band lets them widen the rectangle and drag its angle by a
    # few degrees. 5 mm (or a fifth of the height, whichever is smaller) is the top face.
    slab = robust_upper[2] - (min(0.006, 0.2 * max(0.004, robust_upper[2] - robust_lower[2]))
                              if footprint_slab_m is None else float(footprint_slab_m))
    outline = world_points[world_points[:, 2] >= slab]
    top_normal, top_fraction = top_face_normal(world_points)
    if top_normal is not None and footprint_slab_m is None:
        # Measure the slab along the top face's own normal: a tilted face is then still one
        # slab, and side walls seen obliquely (off-centre in a close camera) stay out of it.
        along = world_points @ top_normal
        outline = world_points[along >= np.percentile(along, 95) - 0.005]
    top_face_center = outline.mean(axis=0) if len(outline) >= 6 else top_center
    if len(outline) < 6:
        outline = top_band if len(top_band) >= 6 else world_points
    try:
        yaw_rad, footprint_short, footprint_long, footprint_fill = footprint_yaw_rad(
            outline[:, :2])
    except ValueError:  # pragma: no cover - min_pixels already guarantees a footprint
        yaw_rad = footprint_short = footprint_long = footprint_fill = None
    center = np.median(camera_points, axis=0)
    ambiguous = bool(runner_up and runner_up >= float(ambiguous_ratio) * largest)
    # A few edge pixels with bad depth always fall outside the box; only a real cut counts.
    cropped_next_to = 0 if cropped_out is None else int(np.count_nonzero(
        cropped_out & cv2.dilate((labels == index).astype(np.uint8),
                                 np.ones((5, 5), np.uint8)).astype(bool)))
    on_roi_edge = cropped_next_to > 0.10 * area
    return {
        'ok': True, 'reason': 'detected',
        'clipped': bool(clipped),
        'ambiguous': ambiguous,
        # The 3D box cut this component: its "centre" is the centre of what was left
        # inside, so a servo must not read it as "the object is where I am".
        'on_roi_edge': bool(on_roi_edge),
        'area_px': area, 'pixels_used': int(depths.size),
        'ignored_components': len(candidates) - 1 - skipped,
        'runner_up_ratio': (round(runner_up / largest, 4) if runner_up else 0.0),
        'bbox_xywh': [left, top, box_width, box_height],
        'centroid_px': [float(centroids[index][0]), float(centroids[index][1])],
        'depth_m': depth_median,
        'depth_mad_m': deviation,
        'depth_p5_m': float(np.percentile(depths, 5)),
        'depth_p95_m': float(np.percentile(depths, 95)),
        'depth_outliers_removed': removed,
        'point_camera_m': [float(v) for v in center],
        'point_world_m': [float(v) for v in median],
        'top_center_world_m': [float(v) for v in top_center],
        'top_face_center_world_m': [float(v) for v in top_face_center],
        'aabb_center_world_m': [float(v) for v in (lower + upper) / 2.0],
        'aabb_size_m': [float(v) for v in upper - lower],
        'robust_center_world_m': [float(v) for v in (robust_lower + robust_upper) / 2.0],
        'robust_size_m': [float(v) for v in robust_upper - robust_lower],
        'robust_z_range_m': [float(robust_lower[2]), float(robust_upper[2])],
        'footprint_yaw_rad': yaw_rad,
        'footprint_short_m': footprint_short,
        'footprint_long_m': footprint_long,
        'footprint_fill': footprint_fill,
        'top_normal_world': None if top_normal is None else [float(v) for v in top_normal],
        'top_plane_fraction': float(top_fraction),
        'spread_m': float(np.percentile(radial, 95)),
        'z_range_m': [float(lower[2]), float(upper[2])],
        'plane_ok': bool(plane['ok']),
        'plane_rms_m': (float(plane['rms_m']) if plane['ok'] else None),
        'plane': ({'a': float(plane['a']), 'b': float(plane['b']),
                   'c': float(plane['c']), 'rms_m': float(plane['rms_m'])}
                  if plane['ok'] else None),
        'height_above_plane_m': (float(median[2] - (median[0] * plane['a']
                                                  + median[1] * plane['b'] + plane['c']))
                                 if plane['ok'] else None),
        'hsv_ranges': [[list(map(int, low)), list(map(int, high))]
                       for low, high in ranges],
    }


def judge_stack(red: dict, green: dict, *, max_xy_m: float = 0.03,
                gap_range_m: tuple[float, float] = (-0.01, 0.03),
                max_spread_m: float = 0.08, max_depth_mad_m: float = 0.02,
                require_plane: bool = True) -> dict:
    """Judge "red block released on top of the green block".

    Horizontal agreement uses the visible-surface medians; the vertical gap uses
    robust height bounds, because a raw min/max is biased by silhouette pixels.
    A negative gap means the red block sits slightly below the green top, which is
    normal once it rests on it; a positive gap is the "within 3 cm above" budget.
    """
    low_gap, high_gap = (float(value) for value in gap_range_m)
    if not low_gap <= high_gap:
        raise ValueError('gap_range_m must be ordered')
    if float(max_xy_m) <= 0:
        raise ValueError('max_xy_m must be positive')

    def gate(estimate):
        if not isinstance(estimate, dict) or not estimate.get('ok'):
            return estimate.get('reason', 'not_detected') if isinstance(estimate, dict) else 'not_detected'
        if float(estimate.get('spread_m', float('inf'))) > float(max_spread_m):
            return 'mask_spread'
        if float(estimate.get('depth_mad_m', float('inf'))) > float(max_depth_mad_m):
            return 'depth_noise'
        if require_plane and not estimate.get('plane_ok'):
            return 'no_support_plane'
        return None

    for name, estimate in (('red', red), ('green', green)):
        problem = gate(estimate)
        if problem is not None:
            return {'decided': False, 'success': None, 'reason': 'not_detected'
                    if problem == 'not_detected' else 'quality_gate',
                    'object': name, 'detail': problem}

    red_point = np.asarray(red['point_world_m'], dtype=np.float64)
    green_point = np.asarray(green['point_world_m'], dtype=np.float64)
    red_bottom = float(red.get('robust_z_range_m', red.get('z_range_m'))[0])
    green_top = float(green.get('robust_z_range_m', green.get('z_range_m'))[1])
    xy_distance = float(np.linalg.norm(red_point[:2] - green_point[:2]))
    gap = red_bottom - green_top
    success = xy_distance <= float(max_xy_m) and low_gap <= gap <= high_gap
    return {'decided': True, 'success': success,
            'reason': 'stacked' if success else 'not_stacked',
            'xy_distance_m': xy_distance, 'vertical_gap_m': gap,
            'max_xy_m': float(max_xy_m), 'gap_range_m': [low_gap, high_gap],
            'red_point_m': [float(value) for value in red_point],
            'green_point_m': [float(value) for value in green_point]}


def localize_scene(rgb, depth_m, K, T_world_optical, objects: dict, *,
                   plane_filter: bool = True, min_height_m: float = 0.006,
                   masks: dict | None = None, **options) -> dict:
    """Localize several colour objects against one shared support plane.

    Two objects must not each fit their own table plane: a small bias between the
    fits turns into a fake vertical gap, which is exactly the quantity a stacking
    judge reads. Detect first, fit one plane around the union of the boxes, then
    re-measure both objects against it. ``masks`` maps names to segmentation masks
    that replace the colour thresholds.
    """
    if not isinstance(objects, dict) or not objects:
        raise ValueError('objects must map names to HSV ranges')
    masks = masks or {}
    without_plane = {name: localize_color_object(rgb, depth_m, K, T_world_optical,
                                                 hsv_ranges=ranges, plane_filter=False,
                                                 object_mask=masks.get(name), **options)
                     for name, ranges in objects.items()}
    boxes = [estimate['bbox_xywh'] for estimate in without_plane.values()
             if estimate.get('ok')]
    plane = {'ok': False, 'reason': 'disabled'}
    if plane_filter and boxes:
        left = min(box[0] for box in boxes)
        top = min(box[1] for box in boxes)
        right = max(box[0] + box[2] for box in boxes)
        bottom = max(box[1] + box[3] for box in boxes)
        plane = estimate_support_plane(rgb, depth_m, K, T_world_optical,
                                       exclude_box_xywh=[left, top, right - left, bottom - top])
    if not plane.get('ok'):
        return {'plane': plane, 'objects': without_plane}
    return {'plane': plane,
            'objects': {name: localize_color_object(rgb, depth_m, K, T_world_optical,
                                                    hsv_ranges=ranges, plane=plane,
                                                    min_height_m=min_height_m,
                                                    object_mask=masks.get(name), **options)
                        for name, ranges in objects.items()}}


def within_box(point_m, lower_m, upper_m, *, tolerance_m: float = 0.0) -> bool:
    """Report whether a point lies inside an axis-aligned box, optionally inflated."""
    point = np.asarray(point_m, dtype=np.float64)
    lower = np.asarray(lower_m, dtype=np.float64)
    upper = np.asarray(upper_m, dtype=np.float64)
    tolerance = float(tolerance_m)
    if point.shape != (3,) or lower.shape != (3,) or upper.shape != (3,):
        raise ValueError('point_m and both box corners must be 3-vectors')
    if not (np.all(np.isfinite(point)) and np.all(np.isfinite(lower))
            and np.all(np.isfinite(upper)) and np.isfinite(tolerance)):
        raise ValueError('box comparison requires finite values')
    if np.any(upper <= lower):
        raise ValueError('upper_m must exceed lower_m on every axis')
    if tolerance < 0:
        raise ValueError('tolerance_m must be nonnegative')
    return bool(np.all(point >= lower - tolerance) and np.all(point <= upper + tolerance))


def box_distance(point_m, lower_m, upper_m) -> float:
    """Euclidean distance from a point to a box; zero inside it."""
    point = np.asarray(point_m, dtype=np.float64)
    lower = np.asarray(lower_m, dtype=np.float64)
    upper = np.asarray(upper_m, dtype=np.float64)
    outside = np.maximum(np.maximum(lower - point, point - upper), 0.0)
    return float(np.linalg.norm(outside))


def judge_in_box(estimate: dict, lower_m, upper_m, *, tolerance_m: float = 0.0,
                 max_spread_m: float = 0.08, max_depth_mad_m: float = 0.02,
                 require_plane: bool = True) -> dict:
    """Turn a localization into a tri-state judgement, never a guess.

    ``decided=False`` means the observation was not trustworthy enough to call
    the task either way; callers must record it as unknown, not as a failure.
    """
    if not isinstance(estimate, dict) or not estimate.get('ok'):
        reason = estimate.get('reason', 'not_detected') if isinstance(estimate, dict) else 'not_detected'
        return {'decided': False, 'success': None, 'reason': 'not_detected',
                'detail': reason}
    gates = []
    if float(estimate.get('spread_m', float('inf'))) > float(max_spread_m):
        gates.append('mask_spread')
    if float(estimate.get('depth_mad_m', float('inf'))) > float(max_depth_mad_m):
        gates.append('depth_noise')
    if require_plane and not estimate.get('plane_ok'):
        gates.append('no_support_plane')
    if gates:
        return {'decided': False, 'success': None, 'reason': 'quality_gate',
                'gates': gates, 'est_margin': {'spread_m': estimate.get('spread_m'),
                                               'depth_mad_m': estimate.get('depth_mad_m')}}
    point = estimate['point_world_m']
    success = within_box(point, lower_m, upper_m, tolerance_m=tolerance_m)
    return {'decided': True, 'success': success,
            'reason': 'in_box' if success else 'out_of_box',
            'point_m': [float(value) for value in point],
            'distance_m': box_distance(point, lower_m, upper_m),
            'tolerance_m': float(tolerance_m)}
