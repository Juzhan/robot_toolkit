"""Browser console served beside the station RPC: live camera frames and static UI assets.

The page at ``/ui`` is a plain HTML/JS client of the normal ``/call`` RPC surface
(``station.read``, ``station.servo_*``, ``station.hold``, ``station.home``, ...)
plus authenticated ``GET /ui/frame`` (a camera's latest colour or colour-mapped depth
frame as JPEG, or PNG when no image library is installed) and ``GET /ui/camera_model``
(the pinhole model for projecting world points onto those frames). The station stays the
single owner of motion planning, safety checks and cameras.
"""

from __future__ import annotations

import io
import json
import struct
import threading
import time
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..agent_rpc.server import HttpReply, RpcServer

_UI_DIR = Path(__file__).with_name('ui')
_FILES = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/ui': ('index.html', 'text/html; charset=utf-8'),
    '/ui/': ('index.html', 'text/html; charset=utf-8'),
    '/ui/app.js': ('app.js', 'text/javascript; charset=utf-8'),
    '/ui/app.css': ('app.css', 'text/css; charset=utf-8'),
}
_MAX_CACHE_ENTRIES = 32


def _json_reply(status: int, payload: dict[str, Any]) -> HttpReply:
    return HttpReply(status, json.dumps(payload).encode('utf-8'), 'application/json', {'Cache-Control': 'no-store'})


def _query_int(query: Mapping[str, list[str]], name: str, default: int, low: int, high: int) -> int:
    raw = query.get(name, [None])[0]
    if raw is None or raw == '':
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f'{name} must be an integer') from exc
    return max(low, min(high, value))


def _png_bytes(rgb: np.ndarray) -> bytes:
    """Minimal RGB PNG encoder using NumPy and zlib (fallback when OpenCV/Pillow are absent)."""
    height, width, _ = rgb.shape

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack('>I', len(data)) + kind + data
                + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff))

    rows = np.zeros((height, 1 + width * 3), dtype=np.uint8)
    rows[:, 1:] = rgb.reshape(height, width * 3)
    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
            + chunk(b'IDAT', zlib.compress(rows.tobytes(), 1)) + chunk(b'IEND', b''))


def encode_image(rgb: Any, width: int = 640, quality: int = 75) -> tuple[bytes, str, tuple[int, int]]:
    """Downscale one RGB frame to at most ``width`` pixels and encode JPEG or PNG.

    Prefers OpenCV, then Pillow, and falls back to a small PNG encoder so a station
    without an image library can still serve the mock UI.
    """
    image = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[..., :3])
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('camera frame must be HxWx3 RGB')
    source_h, source_w = image.shape[:2]
    target_w = max(1, min(int(width), source_w))
    target_h = max(1, round(source_h * target_w / source_w))
    try:
        import cv2

        resized = image if (target_h, target_w) == (source_h, source_w) else cv2.resize(
            image, (target_w, target_h), interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode('.jpg', cv2.cvtColor(resized, cv2.COLOR_RGB2BGR),
                                  [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            return bytes(buffer), 'image/jpeg', (target_w, target_h)
    except ImportError:
        pass
    try:
        from PIL import Image

        picture = Image.fromarray(image)
        if (target_h, target_w) != (source_h, source_w):
            picture = picture.resize((target_w, target_h), Image.Resampling.BILINEAR)
        output = io.BytesIO()
        picture.save(output, format='JPEG', quality=int(quality))
        return output.getvalue(), 'image/jpeg', (target_w, target_h)
    except ImportError:
        pass
    xs = np.linspace(0, source_w - 1, target_w).astype(np.int32)
    ys = np.linspace(0, source_h - 1, target_h).astype(np.int32)
    small = np.ascontiguousarray(image[ys][:, xs])
    return _png_bytes(small), 'image/png', (target_w, target_h)


_TURBO = None


def _turbo_lut() -> np.ndarray:
    """256x3 uint8 Turbo colour map (Google's polynomial fit), index 0 blue .. 255 red."""
    global _TURBO
    if _TURBO is None:
        x = np.linspace(0.0, 1.0, 256)
        r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
        g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
        b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
        _TURBO = (np.clip(np.stack([r, g, b], axis=1), 0.0, 1.0) * 255.0).astype(np.uint8)
    return _TURBO


def colorize_depth(depth: Any, near_m: float | None = None, far_m: float | None = None
                   ) -> tuple[np.ndarray, float, float, float]:
    """Colour an (H, W) depth image (uint16 mm or float metres) for display.

    Returns ``(rgb, near_m, far_m, valid_fraction)``: near is red, far is blue, missing depth
    (zero or non-finite) is light grey. Unset bounds come from the 2nd/98th percentiles of the
    valid pixels. Raises ``ValueError`` for a malformed image or one with no valid depth.
    """
    raw = np.asarray(depth)
    if raw.ndim != 2:
        raise ValueError('depth image must be HxW')
    metres = raw.astype(np.float32) * np.float32(0.001) if raw.dtype == np.uint16 else raw.astype(np.float32)
    valid = np.isfinite(metres) & (metres > 0)
    fraction = float(valid.mean()) if valid.size else 0.0
    if not valid.any():
        raise ValueError('no valid depth in this frame')
    if near_m is None or far_m is None:
        low, high = np.percentile(metres[valid], [2.0, 98.0])
        near_m = float(low) if near_m is None else float(near_m)
        far_m = float(high) if far_m is None else float(far_m)
    if not far_m > near_m:
        far_m = near_m + 0.01
    scaled = np.clip((far_m - metres) / (far_m - near_m), 0.0, 1.0)
    # The Turbo ends are near-black; the 0.08..0.95 band keeps far blue and near red.
    index = np.where(valid, np.rint(20.0 + scaled * 222.0), 0).astype(np.uint8)
    rgb = _turbo_lut()[index]
    rgb[~valid] = (236, 238, 242)
    return rgb, float(near_m), float(far_m), fraction


def _float_query(query: Mapping[str, list[str]], name: str, low: float, high: float) -> float | None:
    raw = query.get(name, [None])[0]
    if raw is None or raw == '':
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f'{name} must be a number') from exc
    if not np.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return max(low, min(high, value))


class FrameStore:
    """Serve one camera's latest colour or depth frame as the station's clients see it.

    Colour frames are read without depth (no alignment or stereo work) and, for a calibrated
    camera with distortion, rectified to the calibrated pinhole K like ``Station.capture``, so
    overlays projected with ``/ui/camera_model`` line up. Depth is the camera's own aligned
    depth, rectified the same way; a camera without a depth stream but listed in
    ``agent.stereo_depth`` gets its network stereo depth through ``Station.capture`` instead
    (a few frames per second). Both are colour-mapped. Identical source timestamps reuse the
    encoded bytes.
    """

    def __init__(self, station: Any):
        self.station = station
        self._cache: dict[tuple, tuple[float, bytes, str, tuple[int, int], dict]] = {}
        self._lock = threading.Lock()
        self._stereo_locks: dict[str, threading.Lock] = {}
        self._stereo: dict[str, tuple[float, Any, Any]] = {}

    def _stereo_source(self, name: str) -> bool:
        options = getattr(self.station, 'options', None)
        return name in (getattr(options, 'stereo_depth', None) or {})

    def _stereo_frame(self, name: str):
        """Colour + network-stereo depth via ``Station.capture`` (rectified, registered to colour).

        One request per camera runs at a time; requests arriving meanwhile share its result, so
        several open pages cost one stereo match per refresh, not one each.
        """
        with self._lock:
            lock = self._stereo_locks.setdefault(name, threading.Lock())
        asked = time.perf_counter()
        with lock:
            cached = self._stereo.get(name)
            if cached is not None and cached[0] >= asked:
                return cached[1], cached[2]
            frame = self.station.capture([name], depth=True)[name]
            self._stereo[name] = (time.perf_counter(), frame, frame.depth_m)
            return frame, frame.depth_m

    def _calibration(self, name: str):
        calibrations = getattr(self.station, 'calibrations', None) or {}
        calibration = calibrations.get(name)
        return calibration if calibration is not None and calibration.intrinsics is not None else None

    def _rectify(self, name: str, rgb: np.ndarray, depth) -> tuple[np.ndarray, Any, bool]:
        calibration = self._calibration(name)
        rectify = getattr(self.station, '_rectify', None)
        if calibration is None or not callable(rectify):
            return rgb, depth, False
        distortion = getattr(calibration, 'distortion', None)
        if distortion is None or not np.any(np.asarray(distortion, float)):
            return rgb, depth, True
        try:
            rgb, depth = rectify(name, calibration, rgb, depth)
        except ImportError:
            return rgb, depth, False
        return rgb, depth, True

    def _render(self, name: str, frame: Any, kind: str, width: int, quality: int,
                near: float | None, far: float | None) -> tuple[bytes, str, tuple[int, int], dict]:
        key = (name, kind, width, quality, near, far)
        stamp = float(frame.t)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and cached[0] == stamp:
                return cached[1], cached[2], cached[3], cached[4]
        rgb = np.asarray(frame.rgb, np.uint8)
        extra: dict[str, str] = {}
        if kind == 'stereo':
            # Station.capture already rectified and registered this depth to the colour frame.
            image, near_m, far_m, valid = colorize_depth(frame.depth_m, near, far)
            extra.update({'X-Depth-Near-M': f'{near_m:.4f}', 'X-Depth-Far-M': f'{far_m:.4f}',
                          'X-Depth-Valid': f'{valid:.3f}', 'X-Depth-Source': 'stereo'})
            rectified = self._calibration(name) is not None
        elif kind == 'depth':
            extra['X-Depth-Source'] = 'camera'
            _, depth, rectified = self._rectify(name, rgb, frame.depth)
            image, near_m, far_m, valid = colorize_depth(depth, near, far)
            extra.update({'X-Depth-Near-M': f'{near_m:.4f}', 'X-Depth-Far-M': f'{far_m:.4f}',
                          'X-Depth-Valid': f'{valid:.3f}'})
        else:
            image, _, rectified = self._rectify(name, rgb, None)
        extra['X-Rectified'] = '1' if rectified else '0'
        data, mime, size = encode_image(image, width=width, quality=quality)
        with self._lock:
            if len(self._cache) >= _MAX_CACHE_ENTRIES:
                self._cache.clear()
            self._cache[key] = (stamp, data, mime, size, extra)
        return data, mime, size, extra

    def _camera_name(self, query: Mapping[str, list[str]]):
        cameras = getattr(self.station, 'cameras', None)
        if cameras is None or not len(cameras):
            return None, _json_reply(404, {'error': 'this station has no cameras'})
        name = (query.get('camera', [''])[0] or '').strip()
        if not name:
            try:
                name = self.station.camera_for('scene')
            except Exception:  # noqa: BLE001 - fall back to the first configured camera
                name = cameras.names[0]
        if name not in cameras.names:
            return None, _json_reply(404, {'error': f'unknown camera {name!r}; cameras are {cameras.names}'})
        return name, None

    def handle(self, query: dict[str, list[str]], _headers: Mapping[str, str]) -> HttpReply:
        name, error = self._camera_name(query)
        if error is not None:
            return error
        kind = (query.get('kind', ['rgb'])[0] or 'rgb').strip()
        if kind not in ('rgb', 'depth'):
            return _json_reply(400, {'error': "kind must be 'rgb' or 'depth'"})
        try:
            width = _query_int(query, 'width', 640, 16, 1600)
            quality = _query_int(query, 'quality', 75, 30, 95)
            near = _float_query(query, 'near', 0.0, 20.0)
            far = _float_query(query, 'far', 0.0, 20.0)
        except ValueError as exc:
            return _json_reply(400, {'error': str(exc)})
        camera = self.station.cameras[name]
        render_kind = kind
        if kind == 'depth' and not getattr(camera, 'depth_enabled', False) and self._stereo_source(name):
            render_kind = 'stereo'
        try:
            if render_kind == 'stereo':
                frame, _ = self._stereo_frame(name)
            else:
                frame = camera.snapshot(depth=kind == 'depth')
        except Exception as exc:  # noqa: BLE001 - a camera or stereo failure is reported to the page
            return _json_reply(503, {'error': f'camera {name!r} failed: {type(exc).__name__}: {exc}'})
        if frame.rgb is None:
            return _json_reply(503, {'error': f'camera {name!r} has no frame yet'})
        lost = getattr(camera, 'lost', None)
        why = lost() if callable(lost) else None
        if why:                 # never pass the last frame before a dropout off as a live view
            return _json_reply(503, {'error': f'camera {name!r} is offline: {why}'})
        if render_kind == 'depth' and frame.depth is None:
            return _json_reply(404, {'error': f'camera {name!r} has no depth stream'})
        if render_kind == 'stereo' and frame.depth_m is None:
            return _json_reply(503, {'error': f'camera {name!r} returned no stereo depth'})
        try:
            data, mime, size, extra = self._render(name, frame, render_kind, width, quality, near, far)
        except ValueError as exc:
            return _json_reply(503, {'error': f'camera {name!r}: {exc}'})
        except Exception as exc:  # noqa: BLE001 - encode failure is reported to the page
            return _json_reply(500, {'error': f'camera {name!r} encode failed: {type(exc).__name__}: {exc}'})
        age_ms = max(0.0, (time.perf_counter() - float(frame.t)) * 1000.0)
        return HttpReply(200, data, mime, {
            'Cache-Control': 'no-store',
            'X-Camera': name,
            'X-Frame-Kind': kind,
            'X-Frame-Time': f'{float(frame.t):.6f}',
            'X-Frame-Age-Ms': f'{age_ms:.1f}',
            'X-Image-Width': str(size[0]),
            'X-Image-Height': str(size[1]),
            **extra,
        })

    def camera_model(self, query: dict[str, list[str]], _headers: Mapping[str, str]) -> HttpReply:
        """Pinhole model of the served colour frames: ``K``, ``T_world_optical`` and source size.

        ``K`` is the calibrated intrinsics (frames are rectified to it) or the driver's, and
        ``T_world_optical`` comes from the calibration at the current TCP (eye-in-hand moves with
        the arm) or the driver; either is ``None`` when unknown.
        """
        name, error = self._camera_name(query)
        if error is not None:
            return error
        camera = self.station.cameras[name]
        try:
            frame = camera.snapshot(depth=False)
        except Exception as exc:  # noqa: BLE001
            return _json_reply(503, {'error': f'camera {name!r} failed: {type(exc).__name__}: {exc}'})
        if frame.rgb is None:
            return _json_reply(503, {'error': f'camera {name!r} has no frame yet'})
        height, width = np.asarray(frame.rgb).shape[:2]
        calibration = self._calibration(name)
        K = (np.asarray(calibration.intrinsics, float) if calibration is not None
             else None if frame.intrinsics is None else np.asarray(frame.intrinsics, float))
        T, source = None, 'uncalibrated'
        if calibration is not None:
            try:
                tcp = self.station.robot.state().tcp
            except Exception:  # noqa: BLE001 - an eye-in-hand transform then stays unknown
                tcp = None
            base_optical = calibration.world_transform(tcp)
            if base_optical is not None:
                T = np.asarray(self.station.T_world_base, float) @ np.asarray(base_optical, float)
                source = 'eye_to_hand' if calibration.base_camera is not None else 'eye_in_hand'
        if T is None and frame.T_world_camera is not None:
            T, source = np.asarray(frame.T_world_camera, float), 'camera_driver'
        return _json_reply(200, {
            'camera': name, 'width': int(width), 'height': int(height), 'source': source,
            'K': None if K is None else K.tolist(),
            'T_world_optical': None if T is None else T.tolist(),
            'depth': bool(getattr(camera, 'depth_enabled', False)) or self._stereo_source(name),
            'depth_source': ('camera' if getattr(camera, 'depth_enabled', False)
                             else 'stereo' if self._stereo_source(name) else None),
        })


def _static_handler(filename: str, content_type: str):
    def handler(_query: dict[str, list[str]], _headers: Mapping[str, str]) -> HttpReply:
        try:
            body = (_UI_DIR / filename).read_bytes()
        except OSError:
            return _json_reply(404, {'error': f'missing UI asset {filename!r}'})
        return HttpReply(200, body, content_type, {'Cache-Control': 'no-cache'})
    return handler


def register_ui(server: RpcServer, station: Any) -> None:
    """Expose the console page and its camera endpoint on an existing station RPC server."""
    for route, (filename, content_type) in _FILES.items():
        server.register_get(route, _static_handler(filename, content_type))
    server.register_get('/favicon.ico', lambda _query, _headers: HttpReply(204, b'', 'image/x-icon'))
    frames = FrameStore(station)
    server.register_get('/ui/frame', frames.handle, auth=True)
    server.register_get('/ui/camera_model', frames.camera_model, auth=True)
