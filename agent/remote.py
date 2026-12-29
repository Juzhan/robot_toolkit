"""Serve one Station over HTTP, and use a served Station from another machine.

The robot machine runs ``python -m robot_toolkit.agent.remote serve <task> --execute``;
any agent framework then swaps ``Station`` for ``RemoteStation(url)`` and keeps
the same calls (``read``, ``capture``, ``move_pose``, ``hold``, ``stop`` ...).
Every call needs the bearer token. ``stop``, ``read`` and ``capture`` are answered
while a move is running; motion calls run one at a time.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import secrets
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ..agent_rpc.client import RpcError, make_client, wait_for_ready
from ..agent_rpc.server import RpcServer
from ..config import build_dataclass
from ..errors import RobotUnavailable, SafetyViolation
from .options import AgentOptions
from .station import Receipt, Rejected, Station, StationFrame, StationState, camera_for
from .station_client import save_model
from .webui import register_ui

_log = logging.getLogger(__name__)
DEFAULT_PORT = 8770
TOKEN_ENV = 'ROBOT_STATION_TOKEN'
URL_ENV = 'ROBOT_STATION_URL'
DEFAULT_TOKEN_FILE = Path.home() / '.config' / 'robot_toolkit' / 'station.token'
_ERRORS = {'Rejected': Rejected, 'RobotUnavailable': RobotUnavailable, 'SafetyViolation': SafetyViolation}


def remote_url(explicit: str | None = None) -> str | None:
    """The station URL from an option or ``ROBOT_STATION_URL``; a bind address is retargeted."""
    url = (explicit or os.environ.get(URL_ENV, '')).strip()
    if not url:
        return None
    for bind in ('0.0.0.0', '[::]'):
        if f'://{bind}' in url or url.startswith(f'{bind}:'):
            url = url.replace(bind, '127.0.0.1')
    return url


# ----------------------------------------------------------------------- server
def _wire_frame(frame: StationFrame) -> dict:
    """Depth travels as uint16 millimetres: half the bytes, the camera's own resolution."""
    data = dataclasses.asdict(frame)
    if frame.depth_m is not None:
        data['depth_m'] = None
        data['depth_mm'] = np.clip(np.nan_to_num(frame.depth_m) * 1000.0 + 0.5, 0, 65535).astype(np.uint16)
    return data


def build_server(station: Station, token: str) -> RpcServer:
    if not token:
        raise ValueError('a station server needs a token')
    server = RpcServer(token=token)
    motion = {'move_pose': station.move_pose, 'move_joints': station.move_joints,
              'move_line': station.move_line, 'move_path': station.move_path, 'nudge': station.nudge,
              'hold': station.hold, 'home': station.home, 'clear_block': station.clear_block,
              'recover': station.recover, 'reset_gripper': station.reset_gripper,
              'preview_pose': station.preview_pose, 'prepare': station.prepare,
              'freedrive': station.freedrive, 'servo_start': station.servo_start,
              'servo_target': station.servo_target, 'servo_stop': station.servo_stop,
              'servo_velocity': station.servo_velocity,
              'reload_options': station.reload_options}
    for name, handler in motion.items():
        server.register('station.' + name, handler)
    reads = {
        'describe': station.describe, 'read': station.read, 'tcp_pose': station.tcp_pose,
        'workspace_bounds': station.workspace_bounds, 'stop': station.stop,
        'stationary': station.stationary,
        'options': lambda: dataclasses.asdict(station.options),
        'status': lambda: {'execute': station.execute, 'blocked': station.blocked,
                           'physical': station.physical, 'gripper_command': station.gripper_command,
                           'arm_fault': station.arm_fault(), 'gripper_fault': station.gripper_fault(),
                           'camera_faults': station.camera_faults(), 'contact': station.contact_status(),
                           'start_limit_tolerance_rad': float(station.options.start_limit_tolerance_rad)},
        'joint_limits': station.joint_limits, 'control_pose': station.control_pose,
        'jacobian': station.jacobian,
        'servo_observe': station.servo_observe,
        'image_channels': station.image_channels,
        'camera_extrinsics': station.camera_extrinsics,
        'solve': station.solve, 'check_joint_path': station.check_joint_path,
        'capture': lambda names=None, depth=True: {name: _wire_frame(frame)
                                                   for name, frame in station.capture(names, depth=depth).items()},
        'capture_fresh': lambda names=None, timeout_s=3.0, warmup=0: {
            name: _wire_frame(frame) for name, frame in station.capture_fresh(
                names, timeout_s=timeout_s, warmup=warmup).items()},
        'stereo_pair': station.stereo_pair,
        'look_back': station.look_back,
        'look_back_video': lambda seconds, camera: {
            **(clip := station.look_back_video(seconds, camera)),
            'mp4': np.frombuffer(clip['mp4'], np.uint8)},
    }
    reads['reachable'] = station.reachable
    reads['robot_model'] = station.robot_model
    reads['model_file'] = lambda name: np.frombuffer(station.model_file(name), np.uint8)
    for name, handler in reads.items():
        server.register('station.' + name, handler, readonly=name != 'stop', unlocked=True)
    _register_actions(server, station)
    _register_block_task(server, station)
    register_ui(server, station)
    return server


def _register_actions(server: RpcServer, station: Station) -> None:
    """``station.actions_*``: the pipelined action queue (agent/actions.py), when executing.

    They run beside a call in progress (unlocked): queueing never waits for a motion, and the
    queue's worker takes the server lock for each step, so it is serialized with direct calls."""
    if station.actions is None:
        return
    station.actions.lock = server._lock
    calls = {'queue': station.actions.queue, 'status': station.actions.status,
             'events': station.actions.events, 'flush': station.actions.flush,
             'stop': station.actions.stop, 'planned_end': station.actions.planned_end}
    for name, handler in calls.items():
        server.register('station.actions_' + name, handler, readonly=name in ('status', 'events', 'planned_end'),
                        unlocked=True)


def _register_block_task(server: RpcServer, station: Station) -> None:
    """Scene-task operations run beside the devices and SAM3, so a client needs only HTTP.

    A task is a packaged file in ``configs/scene_tasks`` selected by name, or an inline
    definition in the same format; ``task.catalogue`` lists what tasks may be composed of
    and ``task.inventory`` which known objects the camera sees now.
    """
    from . import blocks, scene_tasks

    def reset_blocks(seed: int | None = None, task=None) -> dict:
        """Spread the coloured blocks; a given task must use only those blocks."""
        if task is not None:
            _, spec = scene_tasks.resolve_task(task)
            others = sorted(name for name, item in spec['objects'].items()
                            if item['query'] not in blocks.QUERIES.values())
            if others:
                raise Rejected(f'automatic reset only spreads the {list(blocks.QUERIES.values())}; '
                               f'set up {others} by hand')
        return {'reset': not blocks.run(station, blocks.Settings(reset=True, seed=seed))}

    def segmenter(objects: dict):
        return blocks.Segmenter(blocks.Settings.sam3_url, {key: spec['query'] for key, spec in objects.items()})

    def scene_task(task) -> dict:
        """The validated task, its identity and ``judged_by``: the sensor this station judges it
        with by default (None when it has none, so judging and locating will be refused)."""
        identity, spec = scene_tasks.resolve_task(task)
        try:
            judged_by = station.camera_for('scene')
        except Rejected:
            judged_by = None
        return {**spec, 'identity': identity, 'judged_by': judged_by}

    def goal_verdict(task, anchors: dict | None = None, *, camera: str | None = None) -> dict:
        _, spec = scene_tasks.resolve_task(task)
        return scene_tasks.goal_verdict(station, spec, segmenter(spec['objects']), camera=camera, anchors=anchors)

    def locate_objects(task, *, camera: str | None = None) -> dict:
        _, spec = scene_tasks.resolve_task(task)
        return scene_tasks.locate(station, spec, segmenter(spec['objects']), camera=camera)

    def inventory(objects: dict | None = None, *, camera: str | None = None) -> dict:
        objects = scene_tasks.catalogue()['objects'] if objects is None else objects
        if not isinstance(objects, dict) or not objects or not all(
                isinstance(spec, dict) and isinstance(spec.get('query'), str) and spec['query'].strip()
                for spec in objects.values()):
            raise ValueError('objects maps names to {"query": text}')
        return scene_tasks.inventory(station, segmenter(objects), objects, camera=camera)

    server.register('task.reset_blocks', reset_blocks)
    server.register('task.scene_task', scene_task, readonly=True, unlocked=True)
    server.register('task.goal_verdict', goal_verdict, readonly=True, unlocked=True)
    server.register('task.locate_objects', locate_objects, readonly=True, unlocked=True)
    server.register('task.catalogue', scene_tasks.catalogue, readonly=True, unlocked=True)
    server.register('task.inventory', inventory, readonly=True, unlocked=True)


def _token(path: Path) -> str:
    token = os.environ.get(TOKEN_ENV, '').strip()
    if token:
        return token
    if path.is_file():
        return path.read_text().strip()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    token = secrets.token_urlsafe(32)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w') as stream:
        stream.write(token + '\n')
    return token


class IdleKeeper:
    """Background thread that runs ``Station._settle_idle`` while no RPC call holds the station.

    It takes the server's call lock without waiting, so a client command always wins and
    an idle action never interleaves with one. Disabled when ``agent.idle`` is empty.
    """

    def __init__(self, station: Station, lock, *, period_s: float = 1.0):
        self.station, self.lock, self.period_s = station, lock, float(period_s)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name='station-idle', daemon=True)

    def start(self) -> 'IdleKeeper':
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=10.0)

    def tick(self) -> list:
        if not self.station.options.idle or not self.lock.acquire(blocking=False):
            return []
        try:
            return self.station._settle_idle()
        finally:
            self.lock.release()

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            try:
                self.tick()
            except Exception:
                _log.exception('idle settling failed')


def _raise_priority() -> None:
    """Run ahead of other programs on this computer: a stalled servo stream stops the arm."""
    if sys.platform != 'win32':
        return
    import ctypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x80):          # HIGH_PRIORITY_CLASS
        _log.warning('could not raise the process priority (error %d)', ctypes.get_last_error())


def serve(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='rtk serve', description='Serve one robot_toolkit station over HTTP')
    parser.add_argument('task', help='task config name or path, e.g. piper_agent')
    parser.add_argument('--execute', action='store_true', help='allow motion (default: observe only)')
    parser.add_argument('--mock', action='store_true')
    parser.add_argument('--host', default='127.0.0.1',
                        help='bind address; 0.0.0.0 exposes the arm to the network')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT)
    parser.add_argument('--token-file', type=Path, default=DEFAULT_TOKEN_FILE,
                        help=f'used when {TOKEN_ENV} is unset; created if missing')
    parser.add_argument('--image-channels', action='store_true',
                        help='also publish camera frames to shared memory for local algorithms '
                             '(camera.shm.FrameReader; names via station.image_channels)')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s: %(message)s')
    token = _token(args.token_file)
    station = Station.from_task(args.task, mock=args.mock).open(execute=args.execute)
    if args.image_channels:
        channels = station._open_image_channels(f'rtk{args.port}')
        print('image channels: ' + ', '.join(f"{name} -> {info['name']}" for name, info in channels.items()),
              flush=True)
    if not args.mock:
        _raise_priority()
    server = build_server(station, token)
    keeper = IdleKeeper(station, server._lock).start()

    def interrupt(signum, frame):
        keeper._stop.set()
        station.stop()
        server.stop()

    signal.signal(signal.SIGTERM, interrupt)
    print(f'station {args.task}: execute={args.execute} mock={args.mock}; token from '
          f'{TOKEN_ENV if os.environ.get(TOKEN_ENV) else args.token_file}', flush=True)
    if args.host in ('0.0.0.0', '::'):
        print(f'console: http://<robot host>:{args.port}/ui (listening on {args.host})', flush=True)
    else:
        print(f'console: http://{args.host}:{args.port}/ui', flush=True)
    try:
        server.serve(args.host, args.port)
    except KeyboardInterrupt:
        pass
    finally:
        keeper.stop()
        try:
            station.stop()
        finally:
            station.close()
    return 0


# ----------------------------------------------------------------------- client
class _Cameras:
    def __init__(self, names):
        self.names = tuple(names)

    def __len__(self):
        return len(self.names)


class RemoteStation:
    """The ``Station`` calls over HTTP; hardware stays owned by the serving process."""

    def __init__(self, url: str, token: str | None = None, *, timeout_s: float = 120.0,
                 token_file: Path = DEFAULT_TOKEN_FILE):
        if token is None:
            token = os.environ.get(TOKEN_ENV, '').strip() or (
                Path(token_file).read_text().strip() if Path(token_file).is_file() else None)
        if not token:
            raise ValueError(f'set {TOKEN_ENV} or pass token= for {url}')
        self.url = url
        self._client = make_client(url, timeout_s=timeout_s, token=token)
        wait_for_ready(self._client, timeout_s=10.0)
        self.info = self._call('describe')
        self.options = build_dataclass(AgentOptions, self._call('options'))
        self.T_world_base = np.asarray(self.options.T_world_base, float)
        self.T_tcp_control = np.asarray(self.options.T_tcp_control, float)
        self.cameras = _Cameras(camera['name'] for camera in self.info['cameras'])
        self.physical = bool(self.info['physical'])

    def _call(self, name, *args, **kwargs):
        return self._rpc('station.' + name, *args, **kwargs)

    def _rpc(self, method, *args, **kwargs):
        try:
            return self._client.call(method, args=args, kwargs=kwargs)
        except RpcError as error:
            kind = _ERRORS.get(error.error_type or '')
            if kind is not None:
                raise kind(error.message) from error
            raise

    def task(self, operation: str, *args, **kwargs):
        """Scene-task services served beside the station (``task.<operation>``): catalogue,
        inventory, scene_task, goal_verdict, locate_objects and reset_blocks (which moves)."""
        return self._rpc('task.' + operation, *args, **kwargs)

    @staticmethod
    def _state(data) -> StationState | None:
        return None if data is None else StationState(**data)

    def _receipt(self, data) -> Receipt:
        return Receipt(**{**data, 'state': self._state(data['state'])})

    # Station surface
    def open(self, *, execute: bool = False) -> 'RemoteStation':
        if execute and not self._call('status')['execute']:
            raise RobotUnavailable(f'{self.url} serves this station read-only; restart it with --execute')
        return self

    def close(self) -> None:
        self._client.close()

    @property
    def execute(self) -> bool:
        return bool(self._call('status')['execute'])

    @property
    def blocked(self):
        return self._call('status')['blocked']

    @property
    def gripper_command(self):
        """The last commanded gripper opening on the station, or None before any command."""
        return self._call('status')['gripper_command']

    def describe(self) -> dict:
        return self._call('describe')

    def robot_model(self) -> dict:
        return self._call('robot_model')

    def model_file(self, name: str) -> bytes:
        return np.asarray(self._call('model_file', name), np.uint8).tobytes()

    def save_model(self, directory) -> Path:
        """Write the station's URDF and meshes to ``directory``; returns the URDF path."""
        return save_model(self.robot_model(), self.model_file, directory)

    def workspace_bounds(self):
        return self._call('workspace_bounds')

    def read(self) -> StationState:
        return self._state(self._call('read'))

    def stationary(self) -> bool | None:
        return self._call('stationary')

    def tcp_pose(self) -> np.ndarray:
        return np.asarray(self._call('tcp_pose'), float)

    def capture(self, names=None, *, depth: bool = True) -> dict[str, StationFrame]:
        names = None if names is None else list(names)
        # Only colour-only requests carry the flag, so older stations keep answering the default.
        return self._frames(self._call('capture', names) if depth else self._call('capture', names, depth=False))

    def stereo_pair(self, name: str | None = None) -> dict:
        return self._call('stereo_pair', name)

    def camera_for(self, role: str) -> str:
        return camera_for(role, self.info['cameras'], self.options.camera_roles)

    def freedrive(self, enabled: bool) -> dict:
        return self._call('freedrive', bool(enabled))

    @staticmethod
    def _frames(data) -> dict[str, StationFrame]:
        frames = {}
        for name, row in data.items():
            row = dict(row)
            depth = row.pop('depth_mm', None)
            if depth is not None:
                row['depth_m'] = np.asarray(depth, np.float32) * np.float32(0.001)
            frames[name] = StationFrame(**row)
        return frames

    def capture_fresh(self, names=None, *, timeout_s: float = 3.0,
                      warmup: int = 0) -> dict[str, StationFrame]:
        """Wait on the station for frames newer than now; only the returned one is processed."""
        return self._frames(self._call('capture_fresh', None if names is None else list(names),
                                       timeout_s=float(timeout_s), warmup=int(warmup)))

    def look_back(self, seconds_ago=None, *, sheet_seconds: float | None = None, count: int = 8,
                  cameras=None) -> dict:
        return self._call('look_back', None if seconds_ago is None else [float(a) for a in seconds_ago],
                          sheet_seconds=sheet_seconds, count=int(count),
                          cameras=None if cameras is None else list(cameras))

    def look_back_video(self, seconds: float, camera: str) -> dict:
        clip = self._call('look_back_video', float(seconds), camera)
        return {**clip, 'mp4': np.asarray(clip['mp4'], np.uint8).tobytes()}

    def preview_pose(self, T_world_control) -> dict:
        return self._call('preview_pose', np.asarray(T_world_control, float))

    def prepare(self) -> bool:
        return bool(self._call('prepare'))

    def joint_limits(self) -> dict:
        return self._call('joint_limits')

    def control_pose(self, joints) -> np.ndarray:
        return np.asarray(self._call('control_pose', np.asarray(joints, float)), float)

    def jacobian(self, joints) -> np.ndarray:
        return np.asarray(self._call('jacobian', np.asarray(joints, float)), float)

    def camera_extrinsics(self, name: str) -> dict:
        entry = self._call('camera_extrinsics', name)
        for key in ('intrinsics', 'distortion', 'tcp_camera', 'base_camera'):
            if entry.get(key) is not None:
                entry[key] = np.asarray(entry[key], float)
        return entry

    def solve(self, T_world_control, seed=None) -> np.ndarray:
        return np.asarray(self._call('solve', np.asarray(T_world_control, float),
                                     seed=None if seed is None else np.asarray(seed, float)), float)

    def check_joint_path(self, path) -> dict:
        return self._call('check_joint_path', [np.asarray(joints, float) for joints in path])

    def move_pose(self, T_world_control, gripper: float | None = None, *, speed=None, accel=None) -> Receipt:
        return self._receipt(self._call('move_pose', np.asarray(T_world_control, float), gripper=gripper,
                                        speed=speed, accel=accel))

    def move_line(self, T_world_control, gripper: float | None = None, *, speed=None, accel=None) -> Receipt:
        return self._receipt(self._call('move_line', np.asarray(T_world_control, float), gripper=gripper,
                                        speed=speed, accel=accel))

    def move_path(self, poses, gripper: float | None = None, *, speed=None, accel=None) -> Receipt:
        return self._receipt(self._call('move_path', [np.asarray(pose, float) for pose in poses],
                                        gripper=gripper, speed=speed, accel=accel))

    def nudge(self, delta_m=(0.0, 0.0, 0.0), rotate_rad=(0.0, 0.0, 0.0), *, frame='world', gripper=None,
              speed=None, accel=None) -> Receipt:
        return self._receipt(self._call('nudge', np.asarray(delta_m, float), np.asarray(rotate_rad, float),
                                        frame=frame, gripper=gripper, speed=speed, accel=accel))

    def reachable(self, targets, *, line: bool = False, start=None) -> list[dict]:
        start = start if start is None or isinstance(start, str) else np.asarray(start, float)
        return self._call('reachable', [np.asarray(target, float) for target in targets], line=line, start=start)

    def actions_queue(self, actions, *, replace_from: int | None = None) -> dict:
        return self._call('actions_queue', actions, replace_from=replace_from)

    def actions_events(self, since: int = 0, timeout: float = 0.0) -> dict:
        return self._call('actions_events', since=since, timeout=timeout)

    def actions_status(self) -> dict:
        return self._call('actions_status')

    def actions_flush(self) -> dict:
        return self._call('actions_flush')

    def actions_stop(self) -> dict:
        return self._call('actions_stop')

    def servo_start(self, rate_hz: float = 100.0, max_speed_rad_s: float | None = None,
                    hold_timeout_s: float = 0.2, response: str = 'planned',
                    max_accel_rad_s2: float | None = None, mode: str = 'position',
                    max_jerk_rad_s3: float = 30., contact_stop: bool | None = None,
                    contact_min_threshold_nm=None) -> dict:
        extra = {} if mode == 'position' else {'mode': mode, 'max_jerk_rad_s3': max_jerk_rad_s3}
        if contact_stop is not None:
            extra['contact_stop'] = bool(contact_stop)
        if contact_min_threshold_nm is not None:
            extra['contact_min_threshold_nm'] = [float(v) for v in np.asarray(
                contact_min_threshold_nm, float).ravel()]
        return self._call('servo_start', rate_hz=rate_hz, max_speed_rad_s=max_speed_rad_s,
                          hold_timeout_s=hold_timeout_s, response=response,
                          max_accel_rad_s2=max_accel_rad_s2, **extra)

    def servo_observe(self, camera: str, marker: dict | None = None, stamp: float | None = None) -> dict:
        extra = {} if marker is None else {'marker': marker}
        if stamp is not None:
            extra['stamp'] = float(stamp)
        return self._call('servo_observe', camera, **extra)

    def image_channels(self) -> dict:
        return self._call('image_channels')

    def servo_velocity(self, velocity, observation: str) -> dict:
        return self._call('servo_velocity', np.asarray(velocity, float), observation)

    def servo_target(self, joints=None, T_world_control=None, gripper: float | None = None) -> dict:
        return self._call('servo_target',
                          joints=None if joints is None else np.asarray(joints, float),
                          T_world_control=None if T_world_control is None else np.asarray(T_world_control, float),
                          gripper=gripper)

    def servo_stop(self) -> dict:
        return self._call('servo_stop')

    def reload_options(self) -> dict:
        """Apply the edited task config's live-changeable ``agent`` options."""
        return self._call('reload_options')

    def move_joints(self, joints, gripper: float | None = None, *, speed=None, accel=None,
                    segment_lengths=None, axis_sync: bool | None = None, slowdown: int = 1) -> Receipt:
        options = {} if segment_lengths is None else {'segment_lengths': np.asarray(segment_lengths, float)}
        if type(slowdown) is not int or slowdown != 1:
            options["slowdown"] = slowdown
        if axis_sync is not None:
            options["axis_sync"] = axis_sync
        return self._receipt(self._call('move_joints', np.asarray(joints, float), gripper=gripper,
                                        speed=speed, accel=accel, **options))

    def hold(self, gripper: float | None = None, *, wait: bool = True, force: float | None = None) -> Receipt:
        return self._receipt(self._call('hold', gripper=gripper, wait=wait, force=force))

    def home(self, gripper: float | None = None) -> Receipt:
        return self._receipt(self._call('home', gripper=gripper))

    def stop(self) -> dict:
        return self._call('stop')

    def clear_block(self) -> None:
        self._call('clear_block')

    def arm_fault(self) -> str | None:
        return self._call('status')['arm_fault']

    def gripper_fault(self) -> str | None:
        return self._call('status')['gripper_fault']

    def camera_faults(self) -> dict:
        return self._call('status')['camera_faults']

    def contact_status(self) -> dict | None:
        return self._call('status')['contact']

    def recover(self) -> dict:
        return self._call('recover')

    def reset_gripper(self) -> dict:
        """Clear a latched gripper; the fingers run a full stroke and drop what they hold."""
        return self._call('reset_gripper')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'serve':
        sys.exit(serve(sys.argv[2:]))
    sys.exit('usage: python -m robot_toolkit.agent.remote serve <task> [--execute] [--host H] [--port P]')
