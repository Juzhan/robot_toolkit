"""Standalone client for a served robot_toolkit station: standard library and NumPy only.

Copy this one file next to any program (an agent plugin, a notebook, another framework) to
observe and move a robot whose station runs ``python -m robot_toolkit.agent.remote serve``;
robot_toolkit itself does not need to be installed. One persistent HTTP connection is reused,
so short calls (``read``, ``servo_target``) cost well under a millisecond on the robot host.

    from station_client import StationClient
    station = StationClient('http://<robot host>:8770')     # token: ROBOT_STATION_TOKEN or the token file
    state = station.read()                                    # joints, control pose, gripper width
    frames = station.capture()                                # rgb, depth_m, K, T_world_optical per camera
    receipt = station.move_pose(T_world_control, gripper=0.0) # planned, checked; see receipt['outcome']
    station.servo_start(rate_hz=100)                          # stream: send targets as often as you like
    station.servo_target(joints=q)                            # returns a compact state
    station.servo_stop()

Motion is planned and safety-checked by the station; a refusal raises ``StationError`` with
``kind == 'Rejected'`` and leaves the arm unmoved. Read ``describe()`` first.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import socket
import threading
import urllib.parse
from pathlib import Path
from typing import Any
import time, math
import numpy as np

TOKEN_ENV = 'ROBOT_STATION_TOKEN'
DEFAULT_TOKEN_FILE = Path.home() / '.config' / 'robot_toolkit' / 'station.token'


class StationError(RuntimeError):
    """A failed station call; ``kind`` is the station's error type (``Rejected``, ...)."""

    def __init__(self, method: str, message: str, kind: str = ''):
        super().__init__(f'{method}: {message}')
        self.method, self.kind = method, kind


def _encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {'__ndarray__': base64.b64encode(np.ascontiguousarray(value).tobytes()).decode('ascii'),
                'dtype': str(value.dtype), 'shape': list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        if '__ndarray__' in value and set(value) <= {'__ndarray__', 'dtype', 'shape'}:
            array = np.frombuffer(base64.b64decode(value['__ndarray__']), dtype=value.get('dtype'))
            return array.reshape(value.get('shape', (-1,))).copy()
        if '__npscalar__' in value and set(value) <= {'__npscalar__', 'dtype'}:
            return np.dtype(value['dtype']).type(value['__npscalar__'])
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def save_model(model: dict, read_file, directory: str | os.PathLike) -> Path:
    """Write ``robot.urdf``, its meshes and ``model.json`` to ``directory``; returns the URDF path.

    ``read_file(name)`` returns one file's bytes; each is checked against its SHA-256."""
    directory = Path(directory)
    for name, entry in model['files'].items():
        path = directory / name
        if directory.resolve() not in path.resolve().parents:
            raise ValueError(f'model file {name!r} would leave {directory}')
        data = read_file(name)
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'model file {name!r} arrived damaged')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    directory.mkdir(parents=True, exist_ok=True)
    urdf = directory / 'robot.urdf'
    urdf.write_text(model['urdf'], encoding='utf-8')
    details = {key: value for key, value in model.items() if key != 'urdf'}
    (directory / 'model.json').write_text(json.dumps(details, indent=2), encoding='utf-8')
    return urdf


def model_joints(model: dict, q, gripper_width: float | None = None) -> dict:
    """``{URDF joint: position}`` for joints ``q`` and a gripper width (m), as ``read()`` gives them."""
    joints = {name: float(value) for name, value in zip(model['joint_names'], q)}
    if gripper_width is not None:
        for joint in model['gripper_joints']:
            joints[joint['name']] = float(np.interp(gripper_width, joint['width_m'], joint['position']))
    return joints


class StationClient:
    """Calls ``station.*`` and ``task.*`` on one station over a persistent connection."""

    def __init__(self, url: str | None = None, token: str | None = None, *, timeout_s: float = 120.0,
                 token_file: str | os.PathLike | None = None):
        url = url or os.environ.get('ROBOT_STATION_URL', '')
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != 'http' or not parsed.hostname:
            raise ValueError('url is the served station, http://<robot host>:<port>')
        if token is None:
            token = os.environ.get(TOKEN_ENV, '').strip()
        path = Path(token_file or DEFAULT_TOKEN_FILE).expanduser()
        if not token and path.is_file():
            token = path.read_text(encoding='utf-8').strip()
        if not token:
            raise ValueError(f'set {TOKEN_ENV} or pass token= (or put the station token in {path})')
        self.url, self._host, self._port = url, parsed.hostname, parsed.port or 80
        self._token, self._timeout_s = token, float(timeout_s)
        self._lock = threading.Lock()
        self._connection: http.client.HTTPConnection | None = None

    # ---------------------------------------------------------------- transport
    def call(self, method: str, *args: Any, timeout_s: float | None = None, **kwargs: Any) -> Any:
        """One RPC; returns the decoded result or raises ``StationError``."""
        body = json.dumps({'method': method, 'args': _encode(list(args)), 'kwargs': _encode(kwargs),
                           'session_id': None}, separators=(',', ':')).encode('utf-8')
        headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {self._token}'}
        with self._lock:
            for attempt in (0, 1):
                connection = self._connection or http.client.HTTPConnection(
                    self._host, self._port, timeout=timeout_s or self._timeout_s)
                try:
                    if connection.sock is None:
                        connection.connect()
                        # Header and body are separate writes; Nagle would hold the body for an ACK.
                        connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    connection.request('POST', '/call', body, headers)
                    response = connection.getresponse()
                    payload = response.read()
                except (ConnectionError, http.client.HTTPException, OSError) as exc:
                    connection.close()
                    self._connection = None
                    # A kept-alive connection the server closed is retried once on a fresh one.
                    if attempt == 0 and not isinstance(exc, TimeoutError):
                        continue
                    raise StationError(method, f'connection failed: {exc}', 'ConnectionError') from exc
                self._connection = connection if response.getheader('Connection', '').lower() != 'close' else None
                break
        envelope = json.loads(payload)
        if response.status == 401:
            raise StationError(method, 'missing or wrong token', 'PermissionError')
        if not envelope.get('ok'):
            raise StationError(method, envelope.get('error', 'call failed'), envelope.get('type', ''))
        return _decode(envelope.get('result'))

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ observe
    def describe(self) -> dict:
        """Robot, cameras, control point (``control_site``), limits, home and recording."""
        return self.call('station.describe')

    def robot_model(self) -> dict:
        """The robot as installed: ``urdf`` text (arm, gripper, TCP, wrist cameras; its ``world`` link
        is the station's world), ``files`` (meshes), ``joint_names`` in the order of ``q``,
        ``gripper_joints`` and the ``frames`` naming the TCP, control point and camera links.
        ``model_joints`` turns a ``read()`` into URDF joint positions."""
        return self.call('station.robot_model')

    def model_file(self, name: str) -> bytes:
        """One file of ``robot_model()['files']``."""
        return np.asarray(self.call('station.model_file', name), np.uint8).tobytes()

    def save_model(self, directory: str | os.PathLike) -> Path:
        """Download the URDF and its meshes; returns the path of ``robot.urdf``, ready to load."""
        return save_model(self.robot_model(), self.model_file, directory)

    def read(self) -> dict:
        """``q`` joints (rad), ``qd`` driver joint velocity (rad/s, when the station reports it),
        ``T_world_control`` 4x4, ``gripper`` opening, ``gripper_width`` (m)."""
        return self.call('station.read')

    def capture(self, cameras: list[str] | None = None, *, fresh: bool = True) -> dict:
        """Per camera: ``rgb`` uint8, ``depth_m`` float (0 = no match), ``K``, ``T_world_optical``."""
        frames = self.call('station.capture_fresh' if fresh else 'station.capture', cameras)
        for frame in frames.values():
            if frame.get('depth_mm') is not None:
                frame['depth_m'] = np.asarray(frame.pop('depth_mm'), np.float32) / 1000.0
        return frames

    def pixel_to_world(self, frame: dict, pixel_uv, radius: int = 2) -> np.ndarray | None:
        """World point under pixel ``(u, v)`` of a captured frame (median depth in a window)."""
        depth = np.asarray(frame['depth_m'])
        u, v = (round(float(c)) for c in pixel_uv)
        window = depth[max(0, v - radius):v + radius + 1, max(0, u - radius):u + radius + 1]
        valid = window[np.isfinite(window) & (window > 0)]
        if valid.size == 0:
            return None
        optical = np.linalg.inv(frame['K']) @ np.array([float(pixel_uv[0]), float(pixel_uv[1]), 1.0])
        world = np.asarray(frame['T_world_optical'], float)
        return world[:3, :3] @ (optical * float(np.median(valid))) + world[:3, 3]

    def look_back(self, seconds_ago=(0.0,), cameras=None) -> dict:
        """Recorded frames nearest each age, with the arm record of that moment."""
        return self.call('station.look_back', list(seconds_ago), cameras=cameras)

    def video(self, seconds: float, camera: str, path: str | os.PathLike | None = None) -> dict:
        """The last ``seconds`` of ``camera`` as an MP4; written to ``path`` when given."""
        clip = self.call('station.look_back_video', float(seconds), camera)
        data = np.asarray(clip.pop('mp4'), np.uint8).tobytes()
        if path is not None:
            Path(path).write_bytes(data)
            clip['path'] = str(path)
        return {**clip, 'mp4': data}

    def solve(self, T_world_control, seed=None) -> np.ndarray:
        """Controller IK for a control pose (read-only, no motion).

        Solve pose targets *before* ``servo_start``: a UR controller cannot run its IK
        script while the servo stream is active and blocks for minutes instead, so
        ``servo_target(T_world_control=...)`` is refused there.  Feed the result back as
        ``servo_target(joints=...)``.
        """
        return np.asarray(self.call('station.solve', np.asarray(T_world_control, float),
                                    seed=None if seed is None else np.asarray(seed, float)), float)

    def control_pose(self, joints) -> np.ndarray:
        """Control point in world for one joint vector (FK only, no motion)."""
        return np.asarray(self.call('station.control_pose', np.asarray(joints, float)), float)

    def jacobian(self, joints) -> np.ndarray:
        """World-frame control-point Jacobian ``(6, dof)``; visual servoing needs it."""
        return np.asarray(self.call('station.jacobian', np.asarray(joints, float)), float)

    def camera_extrinsics(self, name: str) -> dict:
        """Calibration entry for one camera: ``intrinsics``, ``distortion``, ``tcp_camera``."""
        entry = self.call('station.camera_extrinsics', name)
        for key in ('intrinsics', 'distortion', 'tcp_camera', 'base_camera'):
            if entry.get(key) is not None:
                entry[key] = np.asarray(entry[key], float)
        return entry

    def task(self, operation: str, *args: Any, **kwargs: Any) -> Any:
        """Scene-task services: catalogue, inventory, scene_task, goal_verdict, locate_objects."""
        return self.call('task.' + operation, *args, **kwargs)

    # ------------------------------------------------------------------- motion
    def move_pose(self, T_world_control, gripper: float | None = None) -> dict:
        """Planned move of the control point; receipt ``outcome``: completed/none/partial/unknown."""
        return self.call('station.move_pose', np.asarray(T_world_control, float), gripper=gripper)

    def move_joints(self, joints, gripper: float | None = None, *, speed=None, accel=None,
                    segment_lengths=None, axis_sync: bool | None = None, slowdown: int = 1) -> dict:
        """Joint target(s); ``speed``/``accel`` override the station profile for this move (a fast
        move), up to the robot's limits. For precomputed IK, pass one segment length per
        target including the initial step from the current pose."""
        options = {} if segment_lengths is None else {'segment_lengths': np.asarray(segment_lengths, float)}
        if type(slowdown) is not int or slowdown != 1:
            options["slowdown"] = slowdown
        if axis_sync is not None:
            options["axis_sync"] = axis_sync
        return self.call('station.move_joints', np.asarray(joints, float), gripper=gripper, speed=speed,
                         accel=accel, **options)

    def move_line(self, T_world_control, gripper: float | None = None, *, speed=None, accel=None) -> dict:
        """Straight-line move of the control point (for the last centimetres in or out)."""
        return self.call('station.move_line', np.asarray(T_world_control, float), gripper=gripper,
                         speed=speed, accel=accel)

    def move_path(self, poses, gripper: float | None = None, *, speed=None, accel=None) -> dict:
        """Straight segments through control poses, in one motion."""
        return self.call('station.move_path', [np.asarray(pose, float) for pose in poses], gripper=gripper,
                         speed=speed, accel=accel)

    def nudge(self, delta_m=(0.0, 0.0, 0.0), rotate_rad=(0.0, 0.0, 0.0), *, frame: str = 'world',
              gripper=None, speed=None, accel=None) -> dict:
        """Shift the control point from where it is, in a straight line (``frame``: world or tool)."""
        return self.call('station.nudge', np.asarray(delta_m, float), np.asarray(rotate_rad, float), frame=frame,
                         gripper=gripper, speed=speed, accel=accel)

    def gripper(self, opening: float, *, wait: bool = True, force: float | None = None) -> dict:
        """Open (1.0) or close (0.0) in place; afterwards ``read()['gripper_width']`` is what it holds.
        ``wait=False`` sends it and returns at once (a fast gripper command); ``force`` sets the
        grip force for this command (N on the Piper gripper; default: the station's)."""
        return self.call('station.hold', gripper=float(opening), wait=wait,
                         force=None if force is None else float(force))

    def home(self, *, speed=None, accel=None) -> dict:
        return self.call('station.home', gripper=1.0, speed=speed, accel=accel)

    def reachable(self, targets, *, line: bool = False, start=None) -> list[dict]:
        """Check several control poses at once (nothing moves): ``ok``, ``why``, ``joints``,
        ``limit_margin_rad``. ``start``: joints, ``'queue'`` (where queued actions end) or now."""
        start = start if start is None or isinstance(start, str) else np.asarray(start, float)
        return self.call('station.reachable', [np.asarray(target, float) for target in targets], line=line,
                         start=start)

    # ----------------------------------------------------------------- pipeline
    def queue(self, actions, *, replace_from: int | None = None) -> dict:
        """Queue one action ``{"name", "steps": [...]}`` or a list; returns at once with their ids.

        Steps: ``move_pose``/``move_line`` (``pose``), ``move_path`` (``poses``), ``move_joints``
        (``joints``), ``nudge`` (``delta_m``, ``rotate_rad``, ``frame``), ``gripper`` (``opening``,
        ``wait``), ``home``, ``wait`` (``seconds``); moves take ``gripper``, ``speed``, ``accel``."""
        return self.call('station.actions_queue', actions, replace_from=replace_from)

    def events(self, since: int = 0, timeout: float = 0.0) -> dict:
        """Action reports after event ``since``; waits up to ``timeout`` s for the next one."""
        return self.call('station.actions_events', since=since, timeout=timeout)

    def queue_status(self) -> dict:
        return self.call('station.actions_status')

    def flush(self) -> dict:
        """Drop the waiting actions; the running one finishes."""
        return self.call('station.actions_flush')

    def stop(self) -> dict:
        return self.call('station.stop')

    def status(self) -> dict:
        """``blocked``, ``arm_fault`` and ``gripper_fault`` say why commands are refused (None: fine);
        ``camera_faults`` names cameras that stopped delivering; ``contact`` tells whether contact is
        watched, how close to stopping (``ratio``, 1 stops) and the direction refused after one."""
        return self.call('station.status')

    def recover(self) -> dict:
        """After a protective stop, manual jogging or a controller restart: reload the control script
        and clear the block, without motion. First clear the cause at the pendant."""
        return self.call('station.recover')

    def reset_gripper(self) -> dict:
        """Clear a gripper that ignores commands. The fingers run a full stroke: a held object drops."""
        return self.call('station.reset_gripper')

    # -------------------------------------------------------------------- servo
    def servo_start(self, rate_hz: float = 100.0, max_speed_rad_s: float | None = None,
                    hold_timeout_s: float = 0.2, response: str = 'planned',
                    max_accel_rad_s2: float | None = None, mode: str = 'position',
                    max_jerk_rad_s3: float = 30., contact_stop: bool | None = None,
                    contact_min_threshold_nm=None) -> dict:
        """Stream toward the newest ``servo_target``; holds still when targets stop coming.

        ``response='direct'`` (with ``max_accel_rad_s2``) has the arm follow the stream at once
        instead of planning toward each command, where the robot supports it.

        ``contact_stop``: end the session with ``contact_detected`` when the arm meets resistance
        (default: on for planned position streams of a station calibrated for it; pass ``False``
        for fast dynamic control). ``contact_min_threshold_nm`` requests per-joint minimum
        contact thresholds for this session only; the station clamps them to its configured
        policy maximum and restores its defaults afterwards."""
        extra = {} if mode == 'position' else {'mode': mode, 'max_jerk_rad_s3': max_jerk_rad_s3}
        if contact_stop is not None:
            extra['contact_stop'] = bool(contact_stop)
        if contact_min_threshold_nm is not None:
            extra['contact_min_threshold_nm'] = [float(v) for v in np.asarray(
                contact_min_threshold_nm, float).ravel()]
        return self.call('station.servo_start', rate_hz=rate_hz, max_speed_rad_s=max_speed_rad_s,
                         hold_timeout_s=hold_timeout_s, response=response,
                         max_accel_rad_s2=max_accel_rad_s2, **extra)

    def servo_observe(self, camera: str, marker: dict | None = None, stamp: float | None = None) -> dict:
        """Capture-time observation. With ``marker`` (``dictionary``, ``id``) the station
        detects the ArUco corners itself and omits the image (no ~1 MB transfer per frame).
        With ``stamp`` (a ``capture_t`` read from the shared-memory image channel) only the
        capture-time pose, Jacobian and observation token are returned."""
        extra = {} if marker is None else {'marker': marker}
        if stamp is not None:
            extra['stamp'] = float(stamp)
        return self.call('station.servo_observe', camera, **extra)

    def image_channels(self) -> dict:
        """Shared-memory frame channels; open with ``camera.shm.FrameReader`` (or ``open_channel``).
        Empty unless the station was served with ``--image-channels``. Same computer only.

        Each camera has an RGB entry ``{name, shape, slots, dtype, latest_seq}``
        (uint8, HxWx3). Cameras with depth also expose ``f'{camera}_depth'`` (uint16
        millimetres aligned to the colour image, shape HxW, ``units='mm'``,
        ``aligned_to='color'``) and ``f'{camera}_depth_raw'`` (uint16 raw depth on the
        depth-sensor grid, ``aligned_to='depth'``, with the ``calibration`` dict);
        both report ``alive`` for the aligner worker process."""
        return self.call('station.image_channels')

    def open_channel(self, name: str):
        """Open a shared-memory frame channel by name; returns a ``camera.shm.FrameReader``."""
        from ..camera.shm import FrameReader

        return FrameReader(name)

    def servo_velocity(self, velocity, observation: str) -> dict:
        return self.call('station.servo_velocity', np.asarray(velocity, float), observation)

    def servo_target(self, joints=None, T_world_control=None, gripper: float | None = None) -> dict:
        """New target (joints or a control pose); returns ``q``, ``position_m``, ``gripper_width_m``,
        ``tracking_rad``, ``holding`` and ``active``."""
        return self.call('station.servo_target',
                         joints=None if joints is None else np.asarray(joints, float),
                         T_world_control=None if T_world_control is None else np.asarray(T_world_control, float),
                         gripper=gripper)

    def servo_stop(self) -> dict:
        return self.call('station.servo_stop')



def joint_sine(q0, seconds=4.0, rate=10.0, joint=0, amplitude=0.10, hz=0.25):
    """关节目标：第 joint 个关节以起点为中心正弦摆动 ±amplitude rad，其余关节不动。"""
    for i in range(int(seconds * rate)):
        q = np.array(q0, float)
        q[joint] += amplitude * math.sin(2 * math.pi * hz * i / rate)
        yield q

def lift_and_return(T0, seconds=5.0, rate=10.0, height=-0.10):
    """位姿目标：控制点平滑抬高 height 米再回到原处，朝向不变。"""
    for i in range(int(seconds * rate)):
        T = np.array(T0, float)
        T[2, 3] += height * 1.0 * (1 - math.cos(2 * math.pi * i / (seconds * rate)))
        yield T

if __name__ == '__main__':
    # Runs only as `python station_client.py`; importing this module must never move a robot.
    with StationClient('http://10.194.171.22:8770') as s:   # 令牌取自 ROBOT_STATION_TOKEN 或令牌文件，不要写进代码
        st = s.read()
        s.servo_start(rate_hz=100, max_speed_rad_s=0.5)
        try:
            for q in joint_sine(st['q']):                      # 关节目标
                r = s.servo_target(joints=q)
                time.sleep(0.10)                               # 大约按 10 Hz 发目标
            for T in lift_and_return(s.read()['T_world_control']):   # 位姿目标（站点每次做一次 IK）
                r = s.servo_target(T_world_control=T)
                time.sleep(0.10)
        finally:
            s.servo_stop()                                     # 出错也一定停止伺服

        # s.video(10, 'external_camera', 'last10s.mp4')   # 导出最近 10 秒录像