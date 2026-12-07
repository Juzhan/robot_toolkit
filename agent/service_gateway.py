"""Token-checked network gateway for loopback-only helper services (SAM3, stereo depth).

The vision services serve 127.0.0.1 only and have no authentication. This gateway listens
on the network and forwards each request to one of them only when it carries the station
token (``Authorization: Bearer <token>``), so other robot hosts on the LAN can use the GPU
services the same way they reach the station. Routes are fixed at start, one listening port
per service: ``--route 16767=http://127.0.0.1:6767``. Request and response bodies pass
through unchanged; nothing else (no redirects, no other upstream host) is reachable.

    python -m robot_toolkit.agent.service_gateway --host 0.0.0.0 \\
        --route 16767=http://127.0.0.1:6767 --route 16790=http://127.0.0.1:6790
"""

from __future__ import annotations

import argparse
import hmac
import http.client
import ipaddress
import logging
import os
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

TOKEN_ENV = 'ROBOT_STATION_TOKEN'
DEFAULT_TOKEN_FILE = Path.home() / '.config' / 'robot_toolkit' / 'station.token'
MAX_BODY = 64 * 1024 * 1024
_HOP = {'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization', 'te', 'trailers',
        'transfer-encoding', 'upgrade', 'authorization', 'host', 'content-length'}
_log = logging.getLogger(__name__)


def load_token(path: Path = DEFAULT_TOKEN_FILE) -> str:
    """The station token: ``ROBOT_STATION_TOKEN``, else the token file; never created here."""
    token = os.environ.get(TOKEN_ENV, '').strip()
    if not token and Path(path).is_file():
        token = Path(path).read_text().strip()
    if not token:
        raise ValueError(f'set {TOKEN_ENV} or create {path} (a station creates it on first start)')
    return token


def parse_route(text: str) -> tuple[int, str, int]:
    """``PORT=http://127.0.0.1:UPSTREAM`` -> (listen port, upstream host, upstream port).

    Upstreams must be plain HTTP on a loopback address: the gateway exposes local services, it is
    not a general proxy."""
    port, separator, url = text.partition('=')
    if not separator or not port.isdigit():
        raise ValueError(f'route {text!r}: expected PORT=http://127.0.0.1:PORT')
    parsed = urlsplit(url)
    if (parsed.scheme != 'http' or not parsed.hostname or parsed.port is None
            or parsed.path not in ('', '/') or parsed.query or parsed.username):
        raise ValueError(f'route {text!r}: upstream must be http://<loopback>:<port>')
    if not ipaddress.ip_address(parsed.hostname).is_loopback:
        raise ValueError(f'route {text!r}: upstream must be a loopback address')
    listen = int(port)
    if not 1 <= listen <= 65535:
        raise ValueError(f'route {text!r}: listen port out of range')
    return listen, parsed.hostname, parsed.port


def make_server(host: str, port: int, upstream: tuple[str, int], token: str,
                timeout_s: float = 120.0) -> ThreadingHTTPServer:
    """One listening server forwarding authorised requests to ``upstream``."""
    expected = f'Bearer {token}'.encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            _log.info('%s %s', self.client_address[0], fmt % args)

        def _reply(self, code: int, message: str) -> None:
            body = message.encode()
            self.send_response(code)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _forward(self) -> None:
            supplied = self.headers.get('Authorization', '').encode()
            if not hmac.compare_digest(supplied, expected):
                self._reply(401, 'missing or wrong token\n')
                return
            length = int(self.headers.get('Content-Length') or 0)
            if length < 0 or length > MAX_BODY:
                self._reply(413, 'request body too large\n')
                return
            body = self.rfile.read(length) if length else None
            headers = {key: value for key, value in self.headers.items() if key.lower() not in _HOP}
            connection = http.client.HTTPConnection(*upstream, timeout=timeout_s)
            try:
                connection.request(self.command, self.path, body=body, headers=headers)
                response = connection.getresponse()
                payload = response.read(MAX_BODY + 1)
            except (OSError, http.client.HTTPException) as error:
                self._reply(502, f'upstream unavailable: {type(error).__name__}\n')
                return
            finally:
                connection.close()
            if len(payload) > MAX_BODY:
                self._reply(502, 'upstream response too large\n')
                return
            self.send_response(response.status, response.reason)
            for key, value in response.getheaders():
                if key.lower() not in _HOP:
                    self.send_header(key, value)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = do_PUT = do_DELETE = _forward

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Token-checked gateway to loopback helper services')
    parser.add_argument('--host', default='0.0.0.0', help='address the gateway listens on')
    parser.add_argument('--route', action='append', required=True, metavar='PORT=http://127.0.0.1:PORT')
    parser.add_argument('--token-file', type=Path, default=DEFAULT_TOKEN_FILE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s: %(message)s')
    token = load_token(args.token_file)
    servers = []
    for text in args.route:
        listen, host, port = parse_route(text)
        servers.append(make_server(args.host, listen, (host, port), token))
        print(f'gateway {args.host}:{listen} -> http://{host}:{port}', flush=True)
    threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in servers]
    for thread in threads:
        thread.start()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        stop.wait()
    except KeyboardInterrupt:
        pass
    for server in servers:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
