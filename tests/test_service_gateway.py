"""The service gateway forwards only token-carrying requests, only to its fixed loopback upstream."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from robot_toolkit.agent.service_gateway import make_server, parse_route
from robot_toolkit.perception import external_tools


@pytest.fixture
def upstream():
    seen = []

    class Echo(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            seen.append((self.path, self.headers.get('Authorization'), body))
            reply = json.dumps({'echo': json.loads(body)}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Echo)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address, seen
    server.shutdown()


@pytest.fixture
def gateway(upstream):
    address, seen = upstream
    server = make_server('127.0.0.1', 0, address, 'secret')
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_address[1]}', seen
    server.shutdown()


def post(url, token=None):
    headers = {'Content-Type': 'application/json'}
    if token is not None:
        headers['Authorization'] = f'Bearer {token}'
    with urlopen(Request(url + '/segment', data=b'{"x": 1}', headers=headers), timeout=5) as response:
        return json.loads(response.read())


def test_forwards_with_the_token_and_does_not_pass_it_upstream(gateway):
    url, seen = gateway
    assert post(url, 'secret') == {'echo': {'x': 1}}
    assert seen == [('/segment', None, b'{"x": 1}')]


@pytest.mark.parametrize('token', [None, 'wrong'])
def test_refuses_without_the_token_and_never_reaches_the_service(gateway, token):
    url, seen = gateway
    with pytest.raises(HTTPError) as error:
        post(url, token)
    assert error.value.code == 401 and seen == []


def test_routes_only_reach_loopback_upstreams():
    assert parse_route('16767=http://127.0.0.1:6767') == (16767, '127.0.0.1', 6767)
    for bad in ('16767=http://10.0.0.5:6767', '16767=https://127.0.0.1:6767', 'x=http://127.0.0.1:1',
                '16767=http://127.0.0.1:6767/path'):
        with pytest.raises(ValueError):
            parse_route(bad)


def test_tool_client_sends_the_station_token_only_to_remote_endpoints(monkeypatch):
    monkeypatch.setenv('ROBOT_STATION_TOKEN', 'secret')
    assert 'Authorization' not in external_tools._service_headers('http://127.0.0.1:6767')
    assert external_tools._service_headers('http://10.0.0.5:16767')['Authorization'] == 'Bearer secret'
    monkeypatch.delenv('ROBOT_STATION_TOKEN')
    monkeypatch.setattr(external_tools.Path, 'home', lambda: external_tools.Path('/nonexistent'))
    with pytest.raises(external_tools.ExternalToolError, match='remote'):
        external_tools._service_headers('http://10.0.0.5:16767')
