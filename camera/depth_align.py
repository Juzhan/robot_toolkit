"""Align raw RealSense depth to the colour camera grid with NumPy only.

``align_depth_to_color`` splats every valid depth pixel's projected corner rectangle
onto the colour image and resolves overlaps with a z-buffer (nearest wins), like
``rs.align`` but without pyrealsense2 or the station's GIL. ``run_aligner`` is a
shared-memory worker meant to run in a separate ``spawn`` process between the raw
depth ring (uint16, depth-sensor grid) and the aligned depth ring (uint16 mm on the
colour grid).

Calibration dict keys (all plain lists / floats, see ``RealSenseCamera.open``):
``K_depth``, ``K_color`` (3x3), ``T_color_depth`` (4x4, depth -> colour metres),
``depth_scale`` (metres per z16 unit), ``depth_size``/``color_size`` ``[w, h]``,
``distortion_color``/``distortion_depth`` (5 Brown-Conrady coefficients).
"""

from __future__ import annotations

import sys
import time

import numpy as np

_RAY_CACHE = {}
_RAY_CACHE_MAX = 32


def _rays(calibration: dict, depth_h: int, depth_w: int) -> dict:
    """Precompute per-depth-pixel projection data; cached per calibration and size."""
    key = (id(calibration), int(depth_h), int(depth_w))
    entry = _RAY_CACHE.get(key)
    if entry is not None and entry[0] is calibration:
        return entry[1]
    if len(_RAY_CACHE) >= _RAY_CACHE_MAX:
        _RAY_CACHE.clear()
    K_depth = np.asarray(calibration['K_depth'], dtype=np.float64)
    K_color = np.asarray(calibration['K_color'], dtype=np.float64)
    T = np.asarray(calibration['T_color_depth'], dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    u = np.arange(depth_w, dtype=np.float64)
    v = np.arange(depth_h, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)

    def transformed(u_corner, v_corner):
        x = (u_corner - K_depth[0, 2]) / K_depth[0, 0]
        y = (v_corner - K_depth[1, 2]) / K_depth[1, 1]
        rays = np.stack((x, y, np.ones_like(x)), axis=0).reshape(3, -1)
        return (R @ rays).astype(np.float32)

    data = {
        'tl': transformed(uu - 0.5, vv - 0.5),
        'br': transformed(uu + 0.5, vv + 0.5),
        'center_z': transformed(uu, vv)[2],
        't': t.astype(np.float32),
        'K_color': K_color,
        'distortion': np.asarray(calibration.get('distortion_color') or (), dtype=np.float32),
    }
    _RAY_CACHE[key] = (calibration, data)
    return data


def _distort(x, y, d: np.ndarray):
    """Apply forward Brown-Conrady distortion (k1, k2, p1, p2, k3) to normalized coords."""
    coeffs = np.zeros(5, dtype=np.float32)
    coeffs[:min(5, d.size)] = d[:5]
    k1, k2, p1, p2, k3 = (np.float32(v) for v in coeffs)
    r2 = x * x + y * y
    radial = np.float32(1.0) + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + np.float32(2.0) * p1 * x * y + p2 * (r2 + np.float32(2.0) * x * x)
    yd = y * radial + p1 * (r2 + np.float32(2.0) * y * y) + np.float32(2.0) * p2 * x * y
    return xd, yd


def _project_rect(X0, Y0, Z0, X1, Y1, Z1, K_color, distortion, color_w, color_h):
    """Project two corners and return integer pixel rectangles ``(u_lo, u_hi, v_lo, v_hi)``."""
    fx, fy = np.float32(K_color[0, 0]), np.float32(K_color[1, 1])
    cx, cy = np.float32(K_color[0, 2]), np.float32(K_color[1, 2])
    with np.errstate(divide='ignore', invalid='ignore'):
        # Zero depth divides by zero here; those rows stay NaN and fail ``inside``.
        x0, y0 = X0 / Z0, Y0 / Z0
        x1, y1 = X1 / Z1, Y1 / Z1
        if distortion.size and np.any(distortion):
            x0, y0 = _distort(x0, y0, distortion)
            x1, y1 = _distort(x1, y1, distortion)
        u0, v0 = fx * x0 + cx, fy * y0 + cy
        u1, v1 = fx * x1 + cx, fy * y1 + cy
    u_min, u_max = np.minimum(u0, u1), np.maximum(u0, u1)
    v_min, v_max = np.minimum(v0, v1), np.maximum(v0, v1)
    u_lo, u_hi = np.ceil(u_min), np.floor(u_max)
    u_mid = np.floor(0.5 * (u0 + u1) + 0.5)
    empty = u_hi < u_lo
    u_lo = np.where(empty, u_mid, u_lo)
    u_hi = np.where(empty, u_mid, u_hi)
    v_lo, v_hi = np.ceil(v_min), np.floor(v_max)
    v_mid = np.floor(0.5 * (v0 + v1) + 0.5)
    empty = v_hi < v_lo
    v_lo = np.where(empty, v_mid, v_lo)
    v_hi = np.where(empty, v_mid, v_hi)
    u_hi = np.minimum(u_hi, u_lo + 2)      # cap the splat at 3x3 colour pixels
    v_hi = np.minimum(v_hi, v_lo + 2)
    return u_lo, u_hi, v_lo, v_hi


def align_depth_to_color(raw_z16: np.ndarray, calibration: dict) -> np.ndarray:
    """Align raw depth-sensor z16 pixels to the colour image grid, in millimetres.

    ``raw_z16`` is ``(H_depth, W_depth)`` uint16 on the depth-sensor grid (``0`` =
    invalid). Returns ``(H_color, W_color)`` uint16 millimetres of the colour camera
    frame, ``0`` where no depth pixel projects. Each depth pixel's projected corner
    rectangle is splatted; overlapping colour pixels keep the nearest depth.
    """
    raw = np.asarray(raw_z16)
    if raw.ndim == 3 and raw.shape[-1] == 1:
        raw = raw[:, :, 0]
    depth_h, depth_w = raw.shape[:2]
    data = _rays(calibration, depth_h, depth_w)
    color_w, color_h = (int(v) for v in calibration['color_size'])
    out_shape = (color_h, color_w)
    tl, br, t = data['tl'], data['br'], data['t']
    flat = raw.reshape(-1)
    z = flat.astype(np.float32) * np.float32(float(calibration['depth_scale']))
    X0, Y0, Z0 = tl[0] * z + t[0], tl[1] * z + t[1], tl[2] * z + t[2]
    X1, Y1, Z1 = br[0] * z + t[0], br[1] * z + t[1], br[2] * z + t[2]
    u_lo, u_hi, v_lo, v_hi = _project_rect(
        X0, Y0, Z0, X1, Y1, Z1, data['K_color'], data['distortion'], color_w, color_h)
    inside = ((flat > 0) & (Z0 > 1e-6) & (Z1 > 1e-6)
              & (u_hi >= 0) & (u_lo <= color_w - 1)
              & (v_hi >= 0) & (v_lo <= color_h - 1))
    if not np.any(inside):
        return np.zeros(out_shape, np.uint16)
    index = np.nonzero(inside)[0]
    u_lo = np.maximum(u_lo, 0)[inside].astype(np.int64)
    u_hi = np.minimum(u_hi, color_w - 1)[inside].astype(np.int64)
    v_lo = np.maximum(v_lo, 0)[inside].astype(np.int64)
    v_hi = np.minimum(v_hi, color_h - 1)[inside].astype(np.int64)
    widths = u_hi - u_lo + 1
    counts = widths * (v_hi - v_lo + 1)
    total = int(counts.sum())
    parent = np.repeat(index, counts)
    starts = np.cumsum(counts) - counts
    offset = np.arange(total, dtype=np.int64) - np.repeat(starts, counts)
    widths_rep = np.repeat(widths, counts)
    target = ((np.repeat(v_lo, counts) + offset // widths_rep) * color_w
              + np.repeat(u_lo, counts) + offset % widths_rep)
    zc = z * data['center_z'] + t[2]
    values = np.clip(np.rint(zc[parent].astype(np.float64) * 1000.0), 0, 65535).astype(np.int32)
    buf = np.full(color_h * color_w, 65536, dtype=np.int32)
    np.minimum.at(buf, target, values)
    buf = buf.reshape(out_shape)
    return np.where(buf > 65535, 0, buf).astype(np.uint16)


class DepthAligner:
    """Wait on the raw depth ring, align each new frame and write the aligned ring.

    The raw ring is ``(H_depth, W_depth)`` uint16; the aligned ring is
    ``(H_color, W_color)`` uint16 with ``channels=1``, created by the caller and
    attached by name. Frame metadata (frame_number, capture_t, host_time) is copied
    unchanged from the raw frame. Per-frame failures are counted in ``errors`` and
    never raise out of ``run``.
    """

    def __init__(self, raw_ring: str, aligned_ring: str, calibration: dict):
        from .shm import FrameReader, FrameRing

        self.reader = FrameReader(raw_ring)
        self.writer = FrameRing.attach(aligned_ring)
        self.calibration = calibration
        self.errors = 0
        self.frames = 0

    def run(self, stop_event) -> None:
        """Loop until ``stop_event`` is set; poll the raw ring and publish aligned frames."""
        last = 0
        try:
            while not stop_event.is_set():
                try:
                    frame = self.reader.wait(last, timeout=0.05)
                except Exception:  # noqa: BLE001 - keep the worker alive on a bad read
                    self.errors += 1
                    time.sleep(0.01)
                    continue
                if frame is None:
                    continue
                raw, meta = frame
                last = meta['seq']
                try:
                    aligned = align_depth_to_color(raw, self.calibration)
                    if not self.writer.write(aligned, meta):
                        self.errors += 1
                    else:
                        self.frames += 1
                except Exception:  # noqa: BLE001 - one bad frame must not kill the worker
                    self.errors += 1
        finally:
            self.close()

    def close(self) -> None:
        self.reader.close()
        self.writer.close()


def run_aligner(raw_ring: str, aligned_ring: str, calibration: dict, stop_event) -> None:
    """Process entry point (``multiprocessing`` spawn): run a ``DepthAligner`` loop."""
    DepthAligner(raw_ring, aligned_ring, calibration).run(stop_event)


def benchmark(frames: int = 30, height: int = 480, width: int = 640) -> dict:
    """Measure alignment time on synthetic 640x480 depth; returns timing statistics."""
    calibration = {
        'K_depth': [[383.0, 0.0, 320.0], [0.0, 383.0, 240.0], [0.0, 0.0, 1.0]],
        'K_color': [[385.0, 0.0, 321.0], [0.0, 385.0, 239.0], [0.0, 0.0, 1.0]],
        'T_color_depth': [[1.0, 0.0, 0.0, 0.015], [0.0, 1.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        'depth_scale': 0.001,
        'depth_size': [width, height],
        'color_size': [width, height],
        'distortion_color': [0.0, 0.0, 0.0, 0.0, 0.0],
        'distortion_depth': [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    v = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    raw = (800.0 + 500.0 * v + 20.0 * np.sin(np.linspace(0, 6, width))[None, :]).astype(np.uint16)
    raw[::13, ::17] = 0
    align_depth_to_color(raw, calibration)       # warm the ray cache
    times = []
    for _ in range(frames):
        start = time.perf_counter()
        aligned = align_depth_to_color(raw, calibration)
        times.append((time.perf_counter() - start) * 1000.0)
    times_arr = np.asarray(times)
    return {'frames': frames, 'size': [width, height],
            'mean_ms': float(times_arr.mean()), 'median_ms': float(np.median(times_arr)),
            'p95_ms': float(np.percentile(times_arr, 95)), 'min_ms': float(times_arr.min()),
            'valid_pixels': int(np.count_nonzero(aligned))}


if __name__ == '__main__':
    if '--benchmark' in sys.argv:
        stats = benchmark()
        print(f"align_depth_to_color {stats['size'][0]}x{stats['size'][1]}: "
              f"mean {stats['mean_ms']:.2f} ms, median {stats['median_ms']:.2f} ms, "
              f"p95 {stats['p95_ms']:.2f} ms, min {stats['min_ms']:.2f} ms "
              f"({stats['frames']} frames)")
