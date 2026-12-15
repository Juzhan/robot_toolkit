"""Station browser console: static assets, authenticated camera frames and image encoding."""

from __future__ import annotations

import json
import re
import struct
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from robot_toolkit.agent.remote import build_server
from robot_toolkit.agent.webui import encode_image
from robot_toolkit.agent_rpc import HttpReply, RpcServer

from .station_support import make_station

TOKEN = 'test-token'


def _get(url: str, token: str | None = None):
    headers = {'Authorization': f'Bearer {token}'} if token else {}
    request = urllib.request.Request(url, headers=headers, method='GET')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=5) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    return struct.unpack('>II', data[16:24])


@pytest.fixture
def served():
    station = make_station()
    server = build_server(station, TOKEN)
    host, port = server.start('127.0.0.1', 0)
    yield station, f'http://{host}:{port}'
    server.stop()
    station.close()


def test_console_page_and_assets_are_served(served):
    _, url = served
    cases = [
        ('/', b'Station Console', 'text/html'),
        ('/ui', b'Station Console', 'text/html'),
        ('/ui/app.js', b'station.servo_target', 'javascript'),
        ('/ui/app.css', b'--accent', 'text/css'),
    ]
    for path, marker, content_type in cases:
        status, headers, body = _get(url + path)
        assert status == 200 and marker in body
        assert content_type in headers.get('Content-Type', '')
        assert headers.get('X-Content-Type-Options') == 'nosniff'


def test_camera_frame_requires_a_token_and_returns_an_image(served):
    _, url = served
    status, _, body = _get(url + '/ui/frame?camera=scene')
    assert status == 401 and json.loads(body)['type'] == 'PermissionError'
    assert _get(url + '/ui/frame?camera=scene', token='wrong')[0] == 401

    status, headers, body = _get(url + '/ui/frame?camera=scene&width=16', token=TOKEN)
    assert status == 200
    assert headers['Content-Type'] in ('image/jpeg', 'image/png')
    assert headers['X-Camera'] == 'scene'
    assert headers['X-Image-Width'] == '16' and headers['X-Image-Height'] == '12'
    assert headers['Cache-Control'] == 'no-store'
    assert float(headers['X-Frame-Age-Ms']) >= 0.0
    if headers['Content-Type'] == 'image/png':
        assert _png_size(body) == (16, 12)
    else:
        assert body[:2] == b'\xff\xd8'


def test_camera_frame_defaults_to_the_scene_role_and_rejects_unknown_cameras(served):
    _, url = served
    status, headers, _ = _get(url + '/ui/frame', token=TOKEN)
    assert status == 200 and headers['X-Camera'] == 'scene'
    status, _, body = _get(url + '/ui/frame?camera=missing', token=TOKEN)
    assert status == 404 and b'unknown camera' in body
    status, _, body = _get(url + '/ui/frame?camera=scene&width=abc', token=TOKEN)
    assert status == 400 and b'integer' in body


def test_frame_endpoint_reports_when_the_station_has_no_cameras(served):
    station, url = served
    cameras = station.cameras
    station.cameras = None
    try:
        status, _, body = _get(url + '/ui/frame', token=TOKEN)
        assert status == 404 and b'no cameras' in body
    finally:
        station.cameras = cameras


def test_encode_image_scales_and_rejects_malformed_frames():
    data, mime, size = encode_image(np.zeros((24, 32, 3), np.uint8), width=16, quality=60)
    assert mime in ('image/jpeg', 'image/png') and size == (16, 12)
    if mime == 'image/png':
        assert _png_size(data) == (16, 12)
    with pytest.raises(ValueError):
        encode_image(np.zeros((4, 4), np.uint8), width=4)


def test_get_routes_check_auth_and_report_handler_errors():
    server = RpcServer(token='secret')
    server.register_get('/plain', lambda query, headers: HttpReply(200, b'ok', 'text/plain'))
    server.register_get('/private', lambda query, headers: HttpReply(200, b'yes', 'text/plain'), auth=True)

    def broken(query, headers):
        raise RuntimeError('boom')

    server.register_get('/broken', broken)
    host, port = server.start('127.0.0.1', 0)
    try:
        assert _get(f'http://{host}:{port}/plain')[::2] == (200, b'ok')
        assert _get(f'http://{host}:{port}/private')[0] == 401
        assert _get(f'http://{host}:{port}/private', token='secret')[::2] == (200, b'yes')
        status, _, body = _get(f'http://{host}:{port}/broken')
        assert status == 500 and b'boom' in body
        assert _get(f'http://{host}:{port}/missing')[0] == 404
    finally:
        server.stop()


def test_describe_reports_whether_streaming_pose_targets_are_available(served):
    station, _ = served
    assert station.describe()['servo']['pose_targets'] is True
    inner = getattr(station.robot, 'inner', station.robot)
    inner.ik_while_streaming = False
    assert station.describe()['servo']['pose_targets'] is False


def test_console_assets_keep_dom_ids_in_sync():
    root = Path(__file__).resolve().parents[1] / 'agent' / 'ui'
    html = (root / 'index.html').read_text(encoding='utf-8')
    script = (root / 'app.js').read_text(encoding='utf-8')
    declared = set(re.findall(r'id="([A-Za-z0-9_-]+)"', html))
    referenced = (set(re.findall(r"\$\('([A-Za-z0-9_-]+)'\)", script))
                  | set(re.findall(r"getElementById\('([A-Za-z0-9_-]+)'\)", script)))
    assert referenced <= declared, sorted(referenced - declared)
    assert 'station.servo_target' in script and 'getGamepads' in script
    assert 'function speedSettings' in script and 'max_accel_rad_s2' in script
    assert 'setupDirectionalPad' in script and 'setupStick' not in script
    assert 'id="stick-move"' not in html and 'id="chip-pad"' not in html
    for direction in ('move', 'rot'):
        for arrow in ('up', 'down', 'left', 'right'):
            assert f'id="btn-{direction}-{arrow}"' in html
