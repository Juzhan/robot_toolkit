"""Small HTTP RPC server for agent-facing robot environments.

Wire format (compatible with the RPent ``env.*`` convention)::

    POST /call
    {"method": "env.move_delta", "args": [], "kwargs": {"delta_xyz": ...},
     "session_id": null}
    -> {"ok": true, "result": ...}
    -> {"ok": false, "error": "...", "traceback": "..."}

Failures always use HTTP 200; the envelope carries the error.  Numpy arrays are
tagged by :mod:`robot_toolkit.agent_rpc.codec`.
"""

from __future__ import annotations

import hmac
import json
import logging
import sys
import threading
import time
import traceback
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .codec import dumps, loads

_log = logging.getLogger(__name__)
SESSION_TIMEOUT_S = 3600.0
MAX_BODY_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class HttpReply:
    """One finite GET response served beside the RPC endpoint."""

    status: int
    body: bytes
    content_type: str = 'application/octet-stream'
    headers: dict[str, str] = field(default_factory=dict)


class RpcServer:
    """Method registry plus an HTTP transport.

    All business methods run under one lock: a robot environment is a single
    physical resource, so concurrent motion calls are never correct.  Health
    checks bypass the lock.
    """

    def __init__(self, *, enable_sessions: bool = False,
                 session_timeout_s: float = SESSION_TIMEOUT_S, token: str | None = None):
        self._methods: dict[str, Callable[..., Any]] = {}
        self._readonly: set[str] = set()
        self._unlocked: set[str] = set()
        self._routes: dict[str, tuple[Callable[[dict[str, list[str]], Mapping[str, str]], HttpReply], bool]] = {}
        self.token = token or None
        self._lock = threading.RLock()
        self._shutdown = threading.Event()
        self._sessions: dict[str, float] = {}
        self._session_timeout_s = float(session_timeout_s)
        self._enable_sessions = bool(enable_sessions)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.address: tuple[str, int] | None = None

    # ------------------------------------------------------------- registry
    def register(self, method: str, handler: Callable[..., Any], *,
                 readonly: bool = False, unlocked: bool = False) -> None:
        """``unlocked`` handlers run beside a call in progress (stop, state reads)."""
        if not callable(handler):
            raise TypeError('RPC handler must be callable')
        self._methods[str(method)] = handler
        if readonly:
            self._readonly.add(str(method))
        else:
            self._readonly.discard(str(method))
        if unlocked:
            self._unlocked.add(str(method))
        else:
            self._unlocked.discard(str(method))

    def method(self, name: str, *, readonly: bool = False):
        def decorator(handler):
            self.register(name, handler, readonly=readonly)
            return handler
        return decorator

    def register_object(self, backend: Any, *, prefix: str = 'env.') -> None:
        """Register public methods advertised by ``backend.rpc_methods``."""
        methods = getattr(backend, 'rpc_methods', None)
        if methods is None:
            raise ValueError('backend does not declare rpc_methods')
        for name in methods:
            handler = getattr(backend, name)
            readonly = bool(getattr(backend, 'rpc_readonly', {}).get(name, False))
            self.register(prefix + name, handler, readonly=readonly)

    @property
    def methods(self) -> tuple[str, ...]:
        return tuple(sorted(self._methods))

    def register_get(self, path: str, handler: Callable[[dict[str, list[str]], Mapping[str, str]], HttpReply], *,
                     auth: bool = False) -> None:
        """Serve one finite GET route beside ``POST /call``; ``auth`` requires the bearer token."""
        if not isinstance(path, str) or not path.startswith('/'):
            raise ValueError('route path must start with "/"')
        if not callable(handler):
            raise TypeError('route handler must be callable')
        self._routes[path] = (handler, bool(auth))

    # ------------------------------------------------------------- dispatch
    def dispatch(self, method: str, args: tuple = (), kwargs: dict | None = None,
                 *, session_id: str | None = None) -> Any:
        kwargs = kwargs or {}
        if method == 'healthz':
            return {'status': 'ok'}
        if method == 'shutdown':
            with self._lock:
                self._shutdown.set()
            return {'ok': True}
        if self._enable_sessions:
            if method == 'session.register':
                return self._register_session(session_id)
            if method == 'session.close':
                return self._drop_session(session_id)
            if not session_id or session_id not in self._sessions:
                raise ValueError('session required: call session.register first')
            self._sessions[session_id] = time.monotonic()
        handler = self._methods.get(method)
        if handler is None:
            raise ValueError(f'unknown RPC method: {method!r}')
        if method in self._unlocked:
            return handler(*args, **kwargs)
        with self._lock:
            return handler(*args, **kwargs)

    def authorized(self, header: str | None) -> bool:
        if self.token is None:
            return True
        expected = f'Bearer {self.token}'.encode()
        return hmac.compare_digest((header or '').encode(), expected)

    def _register_session(self, session_id: str | None) -> dict:
        if not isinstance(session_id, str) or not session_id:
            raise ValueError('session_id must be a non-empty string')
        with self._lock:
            self._sessions[session_id] = time.monotonic()
        return {'ok': True, 'session_id': session_id}

    def _drop_session(self, session_id: str | None) -> dict:
        with self._lock:
            self._sessions.pop(session_id or '', None)
        return {'ok': True, 'session_id': session_id}

    # ------------------------------------------------------------- transport
    def start(self, host: str = '127.0.0.1', port: int = 0) -> tuple[str, int]:
        """Bind and serve in a background thread; returns the effective address."""
        if self._httpd is not None:
            raise RuntimeError('server is already running')
        httpd = _HttpServer((host, int(port)), self)
        self._httpd = httpd
        self.address = httpd.server_address
        self._thread = threading.Thread(target=httpd.serve_forever,
                                        name='agent-rpc-http', daemon=True)
        self._thread.start()
        return self.address

    def serve(self, host: str = '127.0.0.1', port: int = 0, *,
              parent_watch: bool = False) -> None:
        """Blocking variant used by a standalone env server process."""
        address = self.start(host, port)
        print(f'RPC server listening on http://{address[0]}:{address[1]}', flush=True)
        if parent_watch:
            threading.Thread(target=self._watch_parent, name='agent-rpc-parent',
                             daemon=True).start()
        try:
            while not self._shutdown.wait(0.2):
                pass
        finally:
            self.stop()

    def _watch_parent(self) -> None:
        try:
            while sys.stdin.buffer.read(1):
                pass
        except Exception:
            pass
        self._shutdown.set()

    def stop(self) -> None:
        self._shutdown.set()
        httpd, thread = self._httpd, self._thread
        self._httpd = self._thread = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback_value):
        self.stop()
        return False


class _HttpServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, rpc: RpcServer):
        self.rpc = rpc
        super().__init__(address, _Handler)

    def handle_error(self, request, client_address):
        error = sys.exc_info()[1]
        if isinstance(error, (ConnectionError, TimeoutError)):
            _log.info('client %s went away: %s', client_address[0], error)
            return                           # a closed page or a killed client, not a server fault
        super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    server_version = 'robot-toolkit-agent-rpc/1'
    # Persistent connections: a client may reuse one TCP connection for many calls (a servo
    # loop at 100 Hz would otherwise pay a handshake per call). Every reply sets its length.
    protocol_version = 'HTTP/1.1'
    # Headers and body are separate writes; with Nagle on, a kept-alive reply waits ~40 ms for an ACK.
    disable_nagle_algorithm = True

    def log_message(self, fmt, *args):
        return

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urllib.parse.urlsplit(self.path)
        route = self.server.rpc._routes.get(parsed.path)
        if route is None:
            self._send_http(HttpReply(404, b'not found', 'text/plain; charset=utf-8'))
            return
        handler, auth = route
        if auth and not self.server.rpc.authorized(self.headers.get('Authorization')):
            self._send_http(HttpReply(
                401, json.dumps({'ok': False, 'error': 'missing or wrong token', 'type': 'PermissionError'}).encode(),
                'application/json'))
            return
        try:
            query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
            reply = handler(query, self.headers)
            if not isinstance(reply, HttpReply):
                raise TypeError('route handler must return HttpReply')
        except Exception as exc:  # noqa: BLE001 - the response reports the failure
            self._send_http(HttpReply(
                500, json.dumps({'ok': False, 'error': str(exc), 'type': type(exc).__name__}).encode(),
                'application/json'))
            return
        self._send_http(reply)

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path != '/call':
            self.send_response(404)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        length = int(self.headers.get('Content-Length', 0))
        if length > MAX_BODY_BYTES:
            self._reply(413, {'ok': False, 'error': 'request body too large', 'type': 'ValueError'})
            return
        body = self.rfile.read(length) if length else b''
        try:
            request = loads(body)
            if not isinstance(request, dict):
                raise ValueError('request body must be a JSON object')
            if request.get('method') != 'healthz' and not self.server.rpc.authorized(
                    self.headers.get('Authorization')):
                self._reply(401, {'ok': False, 'error': 'missing or wrong token', 'type': 'PermissionError'})
                return
            result = self.server.rpc.dispatch(
                request['method'], tuple(request.get('args', ())),
                dict(request.get('kwargs', {})),
                session_id=request.get('session_id'))
            response = {'ok': True, 'result': result}
        except Exception as exc:  # noqa: BLE001 - the envelope reports it
            response = {'ok': False, 'error': str(exc), 'type': type(exc).__name__,
                        'traceback': ''.join(traceback.format_exception(
                            type(exc), exc, exc.__traceback__))}
        self._reply(200, response)

    def _reply(self, status: int, response: dict) -> None:
        payload = dumps(response).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_http(self, reply: HttpReply) -> None:
        self.send_response(reply.status)
        self.send_header('Content-Type', reply.content_type)
        self.send_header('Content-Length', str(len(reply.body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        for key, value in reply.headers.items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(reply.body)
        except (BrokenPipeError, ConnectionResetError):
            pass
