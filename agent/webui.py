"""Browser console served beside the station RPC: live camera frames and static UI assets.

The page at ``/ui`` is a plain HTML/JS client of the normal ``/call`` RPC surface
(``station.read``, ``station.servo_*``, ``station.hold``, ``station.home``, ...)
plus one authenticated ``GET /ui/frame`` endpoint that returns a camera's latest
frame as JPEG (or PNG when no image library is installed). The station stays the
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


class FrameStore:
    """Serve one camera's latest frame; identical source timestamps reuse the encoded bytes."""

    def __init__(self, station: Any):
        self.station = station
        self._cache: dict[tuple[str, int, int], tuple[float, bytes, str, tuple[int, int]]] = {}
        self._lock = threading.Lock()

    def _encode(self, camera: str, frame: Any, width: int, quality: int) -> tuple[bytes, str, tuple[int, int]]:
        key = (camera, width, quality)
        stamp = float(frame.t)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and cached[0] == stamp:
                return cached[1], cached[2], cached[3]
        data, mime, size = encode_image(frame.rgb, width=width, quality=quality)
        with self._lock:
            if len(self._cache) >= _MAX_CACHE_ENTRIES:
                self._cache.clear()
            self._cache[key] = (stamp, data, mime, size)
        return data, mime, size

    def handle(self, query: dict[str, list[str]], _headers: Mapping[str, str]) -> HttpReply:
        cameras = getattr(self.station, 'cameras', None)
        if cameras is None or not len(cameras):
            return _json_reply(404, {'error': 'this station has no cameras'})
        name = (query.get('camera', [''])[0] or '').strip()
        if not name:
            try:
                name = self.station.camera_for('scene')
            except Exception:  # noqa: BLE001 - fall back to the first configured camera
                name = cameras.names[0]
        if name not in cameras.names:
            return _json_reply(404, {'error': f'unknown camera {name!r}; cameras are {cameras.names}'})
        try:
            width = _query_int(query, 'width', 640, 16, 1600)
            quality = _query_int(query, 'quality', 75, 30, 95)
        except ValueError as exc:
            return _json_reply(400, {'error': str(exc)})
        try:
            frame = cameras[name].snapshot(depth=False)   # RGB only: depth alignment holds the GIL
        except Exception as exc:  # noqa: BLE001 - a camera failure is reported to the page
            return _json_reply(503, {'error': f'camera {name!r} failed: {type(exc).__name__}: {exc}'})
        if frame.rgb is None:
            return _json_reply(503, {'error': f'camera {name!r} has no frame yet'})
        try:
            data, mime, size = self._encode(name, frame, width, quality)
        except Exception as exc:  # noqa: BLE001 - encode failure is reported to the page
            return _json_reply(500, {'error': f'camera {name!r} encode failed: {type(exc).__name__}: {exc}'})
        age_ms = max(0.0, (time.perf_counter() - float(frame.t)) * 1000.0)
        return HttpReply(200, data, mime, {
            'Cache-Control': 'no-store',
            'X-Camera': name,
            'X-Frame-Time': f'{float(frame.t):.6f}',
            'X-Frame-Age-Ms': f'{age_ms:.1f}',
            'X-Image-Width': str(size[0]),
            'X-Image-Height': str(size[1]),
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
    server.register_get('/ui/frame', FrameStore(station).handle, auth=True)
