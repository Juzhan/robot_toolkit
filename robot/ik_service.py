"""Drake IK as a tiny TCP service, for hosts where pydrake cannot be installed (Windows).

Drake ships Linux and macOS wheels only. On a Windows station, run the service in WSL
(or on any Linux machine) and point the arm at it; ``RemoteIK`` then stands in for
``DrakeIK`` with the same ``solve(pose, seed)`` contract::

    # WSL, once: python3 -m venv ~/rtk-drake && ~/rtk-drake/bin/pip install drake numpy
    PYTHONPATH=/mnt/d/ws/robot ~/rtk-drake/bin/python -m robot_toolkit.robot.ik_service --port 8790

    # task config, robot.options:  "ik_backend": "auto", "ik_service": "127.0.0.1:8790"

The client sends the solver settings once per connection (URDF path relative to the
package, target link, joints, base link, tolerances); the service builds and caches one
``DrakeIK`` per settings. Messages are one JSON object per line; a solve is ~1 KB and
costs well under a millisecond of transport on the same computer.
"""

from __future__ import annotations

import argparse
import json
import socket
import socketserver
import threading
from pathlib import Path, PureWindowsPath

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_PORT = 8790


def _local_path(path: str) -> str:
    """The URDF on this host: package-relative, as given, or a Windows path under /mnt."""
    candidate = Path(path)
    for option in (PACKAGE / path, candidate):
        if option.is_file():
            return str(option)
    windows = PureWindowsPath(path)
    if windows.drive:
        mounted = Path('/mnt') / windows.drive[0].lower() / Path(*windows.parts[1:])
        if mounted.is_file():
            return str(mounted)
    raise FileNotFoundError(f'URDF not found on the IK service host: {path}')


class _Solvers:
    def __init__(self):
        self._cache, self._lock = {}, threading.Lock()

    def get(self, settings: dict):
        key = json.dumps(settings, sort_keys=True)
        with self._lock:
            if key not in self._cache:
                from .drake_ik import DrakeIK

                self._cache[key] = DrakeIK(_local_path(settings['urdf']),
                                           target_link_name=settings['target_link'],
                                           joint_names=settings.get('joint_names'),
                                           base_link=settings.get('base_link', 'base_link'),
                                           position_tolerance=settings['position_tolerance'],
                                           rotation_tolerance=settings['rotation_tolerance'])
            return self._cache[key]


class _Handler(socketserver.StreamRequestHandler):
    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def handle(self):
        solver = None
        for line in self.rfile:
            try:
                message = json.loads(line)
                if 'settings' in message:
                    solver = self.server.solvers.get(message['settings'])
                    names = solver.actuated_names
                    reply = {'ok': True, 'joint_names': list(names() if callable(names) else names)}
                elif solver is None:
                    reply = {'error': 'send settings first'}
                else:
                    joints = solver.solve(message['pose'], seed=message.get('seed'))
                    reply = {'joints': [float(v) for v in joints]}
            except Exception as exc:  # noqa: BLE001 - reported to the client
                reply = {'error': f'{type(exc).__name__}: {exc}'}
            self.wfile.write((json.dumps(reply) + '\n').encode())
            self.wfile.flush()


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(host: str = '0.0.0.0', port: int = DEFAULT_PORT) -> None:
    import pydrake  # noqa: F401 - fail at start, not at the first request

    with _Server((host, port), _Handler) as server:
        server.solvers = _Solvers()
        print(f'Drake IK service on {host}:{port}', flush=True)
        server.serve_forever()


class RemoteIK:
    """``DrakeIK`` stand-in that solves on an ``ik_service`` over TCP."""

    def __init__(self, address: str, urdf_path, target_link_name: str = 'tool0', joint_names=None,
                 base_link: str = 'base_link', position_tolerance: float = 0.005,
                 rotation_tolerance: float = 0.05, timeout_s: float = 5.0):
        host, _, port = str(address).rpartition(':')
        self.address = (host or '127.0.0.1', int(port or DEFAULT_PORT))
        urdf = Path(urdf_path).resolve()
        try:
            urdf_text = urdf.relative_to(PACKAGE).as_posix()
        except ValueError:
            urdf_text = str(urdf)
        self.settings = {'urdf': urdf_text, 'target_link': target_link_name,
                         'joint_names': None if joint_names is None else list(joint_names),
                         'base_link': base_link, 'position_tolerance': float(position_tolerance),
                         'rotation_tolerance': float(rotation_tolerance)}
        self.timeout_s = float(timeout_s)
        self._socket = self._file = None
        self._lock = threading.Lock()

    def _request(self, message: dict) -> dict:
        data = (json.dumps(message) + '\n').encode()
        for attempt in range(2):          # one reconnect if the service restarted
            try:
                if self._socket is None:
                    self._socket = socket.create_connection(self.address, timeout=self.timeout_s)
                    self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._file = self._socket.makefile('rb')
                    if 'settings' not in message:
                        self._exchange((json.dumps({'settings': self.settings}) + '\n').encode())
                return self._exchange(data)
            except (OSError, ConnectionError):
                self.close()
                if attempt:
                    raise
        raise ConnectionError('unreachable')

    def _exchange(self, data: bytes) -> dict:
        self._socket.sendall(data)
        line = self._file.readline()
        if not line:
            raise ConnectionError('IK service closed the connection')
        reply = json.loads(line)
        if 'error' in reply:
            raise RuntimeError(f'IK service: {reply["error"]}')
        return reply

    def connect(self) -> 'RemoteIK':
        with self._lock:
            self.close()
            self._request({'settings': self.settings})
        return self

    def solve(self, pose, seed=None):
        message = {'pose': [float(v) for v in np.asarray(pose, float).reshape(6)]}
        if seed is not None:
            message['seed'] = [float(v) for v in np.asarray(seed, float).reshape(-1)]
        with self._lock:
            joints = self._request(message)['joints']
        return [] if not joints else np.asarray(joints, float)

    def warmup(self, pose, seed=None) -> bool:
        try:
            self.solve(pose, seed=seed)
            return True
        except Exception:
            return False

    def close(self) -> None:
        for item in (self._file, self._socket):
            try:
                if item is not None:
                    item.close()
            except OSError:
                pass
        self._socket = self._file = None

    def __repr__(self) -> str:
        return f'RemoteIK({self.address[0]}:{self.address[1]}, urdf={self.settings["urdf"]!r})'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Drake IK service (run where pydrake installs)')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    serve(args.host, args.port)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
