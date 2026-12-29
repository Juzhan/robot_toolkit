"""Framework-neutral execution station: one arm, its gripper and cameras.

External agent frameworks (UNI, StrangeLoop, RPent) adapt this one contract
instead of each re-implementing robot access. Every public pose is the
configured control point in the world frame as a 4x4 transform; gripper
openings are normalized (0 closed, 1 open). Motion returns a ``Receipt``
that states what ran and whether the arm was observed stationary afterwards;
it never claims a stop it did not observe. After an unknown outcome the
station refuses motion until an operator calls ``clear_block``; after a protective
stop or a lost controller, ``recover`` brings the arm back without a restart.
"""

from __future__ import annotations

import functools
import logging
import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from ..core.mathutils import (invert_transform, matrix_to_pose, matrix_to_rotvec, pose_error,
                              pose_to_matrix, rotvec_to_matrix)
from ..errors import ConfigurationError, NotSupported, RobotUnavailable, SafetyViolation
from ..runtime.robot_platform import RobotPlatform
from .options import AgentOptions

# IK is followed along the straight line in samples this fine; a larger joint change
# between neighbouring samples means the solver switched branch.
_LINE_SAMPLE_M, _LINE_SAMPLE_RAD, _IK_BRANCH_JUMP_RAD = 0.01, 0.05, 0.3
_log = logging.getLogger(__name__)

# Servo period of every station motion.
_DT = 0.01


class Rejected(ValueError):
    """A request refused before anything was sent to the hardware."""


@dataclass
class StationState:
    t: float
    q: np.ndarray
    T_world_control: np.ndarray
    gripper: float
    gripper_width: float | None
    gripper_measured: bool
    protective_stop: bool
    fault: bool | None
    timestamp_clock: str
    extra: dict = field(default_factory=dict)
    effort: np.ndarray | None = None       # measured joint torque (N·m), when the arm reports it
    qd: np.ndarray | None = None           # measured joint velocity (rad/s) from the driver, when reported


@dataclass
class StationFrame:
    rgb: np.ndarray
    depth_m: np.ndarray | None
    K: np.ndarray | None
    T_world_optical: np.ndarray | None
    t: float
    calibration_source: str


@dataclass
class Receipt:
    """``outcome``: completed, none (nothing ran), partial or unknown."""

    accepted: bool
    outcome: str
    stop_confirmed: bool | None
    requires_operator: bool
    reason: str
    state: StationState | None
    diagnostics: dict = field(default_factory=dict)


def _matrix(value, name) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f'{name} must be a finite 4x4 transform')
    return matrix


def _depth_m(depth):
    if depth is None:
        return None
    depth = np.asarray(depth)
    return depth.astype(np.float32) * np.float32(0.001) if depth.dtype == np.uint16 else depth.astype(np.float32)


CAMERA_ROLES = ('scene', 'wrist')


def camera_for(role: str, cameras: list, explicit: dict) -> str:
    """The camera name serving ``role`` among ``describe()['cameras']`` entries.

    ``explicit`` is ``agent.camera_roles``; otherwise the one camera mounted for that role
    (from its calibration). Raises ``Rejected`` when none or several cameras qualify.
    """
    if role not in CAMERA_ROLES:
        raise ValueError(f'camera role must be one of {CAMERA_ROLES}, not {role!r}')
    if explicit.get(role):
        return str(explicit[role])
    matches = [camera['name'] for camera in cameras
               if camera['role'] == role and camera.get('has_calibration')]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise Rejected(f'this station has no calibrated {role} camera; name one in agent.camera_roles.{role}'
                       f' (cameras: {[camera["name"] for camera in cameras]})')
    raise Rejected(f'several {role} cameras {matches}; name one in agent.camera_roles.{role}')


def _resolve(path) -> str:
    """Relative config paths name files under the current or the workspace directory."""
    from pathlib import Path
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return str(candidate)
    return str(Path(__file__).resolve().parents[2] / candidate)


class Station:
    def __init__(self, platform: RobotPlatform, options: AgentOptions | None = None, *,
                 calibrations: dict | None = None, physical: bool = True):
        self.platform = platform
        self.robot = platform.robot
        self.gripper = platform.gripper
        self.cameras = platform.cameras
        self.options = options or AgentOptions()
        self.physical = bool(physical)
        self.T_world_base = _matrix(self.options.T_world_base, 'T_world_base')
        self.T_tcp_control = _matrix(self.options.T_tcp_control, 'T_tcp_control')
        self.calibrations = dict(calibrations or {})
        self.execute = False
        self.blocked = None
        self.gripper_command = None
        self.last_stillness = None
        self._prepared = False
        self._abort = threading.Event()
        self._streaming = False
        self._servo = None
        self.actions = None                  # ActionQueue on an executing station (open)
        self._servo_contact = None           # contact monitor of the servo session
        self._contact_block = None           # direction a contact stopped, see _check_contact_block
        self._contact_memory = None
        self.last_command_at = time.monotonic()   # motion, gripper or servo; see _settle_idle
        self.task_source = None              # the task config file, when built by from_task
        self._set_tunables(self._tunables(self.options))
        guard = getattr(self.robot, 'guard', None)
        home = np.asarray(self.options.home_joints_rad, dtype=float).ravel()
        if home.size and (home.size != self.robot.spec.dof or not np.all(np.isfinite(home))):
            raise ConfigurationError(
                f'agent.home_joints_rad must be {self.robot.spec.dof} finite joint angles')
        if home.size and guard is not None and guard.limits.violates(home):
            raise ConfigurationError('agent.home_joints_rad violates the robot joint limits')
        self.home_joints = home if home.size else None
        names = set(self.cameras.names) if self.cameras is not None else set()
        roles = self.options.camera_roles
        if not isinstance(roles, dict) or set(roles) - set(CAMERA_ROLES) or any(
                name not in names for name in roles.values()):
            raise ConfigurationError(f'agent.camera_roles maps {list(CAMERA_ROLES)} to configured '
                                     f'cameras {sorted(names)}, not {roles!r}')
        self.recorder = None
        if self.options.recording:
            from .recording import RecordingOptions

            settings = dict(self.options.recording)
            if settings.get('directory'):
                settings['directory'] = _resolve(settings['directory'])
            try:
                self._recording_options = RecordingOptions(**settings)
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(f'agent.recording: {exc}') from exc

    # ------------------------------------------------------------- building
    @classmethod
    def from_task(cls, task, *, mock: bool = False, options: AgentOptions | None = None) -> 'Station':
        """Build devices from a task config name/path (or a loaded TaskConfig)."""
        from ..calibrate.store import CalibrationStore
        from ..runtime.profiles import build_camera_hub, build_gripper, build_robot
        from ..tasks import load_task_config
        source = task if isinstance(task, str) else None
        task = load_task_config(task) if isinstance(task, str) else task
        options = options or task.agent
        robot = build_robot(task.robot, mock=mock)
        # Only a guarded station with no explicit transport limit uses the
        # calibrated high-rate stream. Leave the task and device profile intact.
        inner = getattr(robot, 'inner', robot)
        if (not mock and getattr(robot, 'collision', None) is not None
                and getattr(inner, 'prefers_axis_sync', False)
                and isinstance(task.robot, dict) and 'command_hz' not in task.robot.get('options', {})):
            inner.station_axis_sync = True
        gripper = None
        kind = str((task.gripper or {}).get('kind', '')).lower()
        if kind not in ('', 'none', 'disabled'):
            if mock:
                # A mock station must not open CAN, serial or Robotiq sockets,
                # and the real backend options do not apply to MockGripper.
                gripper = build_gripper('mock', robot=robot, options={})
            else:
                gripper = build_gripper(
                    kind, robot=robot, options=dict(task.gripper.get('options') or {}))
        entries = list(task.collect.cameras)
        if mock:
            entries = [{'kind': 'mock', 'name': entry.get('name', 'camera'),
                        'width': int(entry.get('width', 640)), 'height': int(entry.get('height', 480)),
                        'fps': int(entry.get('fps', 30)), 'depth': bool(entry.get('depth', False))}
                       for entry in entries]
        cameras = build_camera_hub(entries) if entries else None
        calibrations = {}
        for path in options.calibration_paths:
            calibrations.update(CalibrationStore(_resolve(path)).cameras)
        station = cls(RobotPlatform(robot, gripper=gripper, cameras=cameras), options,
                      calibrations=calibrations, physical=not mock)
        station.task_source = source
        return station

    def open(self, *, execute: bool = False) -> 'Station':
        """Connect devices; without ``execute`` the arm link is read-only and motion is refused."""
        if execute:
            self.robot.connect()
            if self.gripper is not None:
                self.gripper.connect()
                # Robotiq only refreshes its measured width inside move()/wait(); a strict
                # read between commands needs the background poll to stay fresh.
                starter = getattr(self.gripper, 'start_polling', None)
                if callable(starter):
                    starter()
        else:
            try:
                self.robot.connect_read_only()
            except NotSupported:
                if self.physical:
                    raise
                self.robot.connect()
        if self.cameras is not None and len(self.cameras):
            self._open_cameras()
            if self.options.recording:
                from .recording import Recorder

                self.recorder = Recorder(self._recording_sample, self._recording_options)
                self.recorder.start()
        self.execute = bool(execute)
        if self.execute:
            from .actions import ActionQueue

            self.actions = ActionQueue(self)
        return self

    def _recording_sample(self):
        """Cached camera buffers and the arm feedback now, for the recorder; moves nothing."""
        frames = self.cameras.snapshot(strict=False, depth=False)
        images = {name: frame.rgb for name, frame in frames.items() if frame.rgb is not None}
        state = self.read()
        robot = {'q': [round(float(v), 5) for v in state.q],
                 'control_position_m': [round(float(v), 5) for v in state.T_world_control[:3, 3]],
                 'gripper_width_m': None if state.gripper_width is None else round(float(state.gripper_width), 5)}
        if state.effort is not None:
            robot['effort_nm'] = [round(float(v), 4) for v in state.effort]
        if state.extra.get('external_effort_nm') is not None:
            robot['external_effort_nm'] = [round(float(v), 3) for v in state.extra['external_effort_nm']]
        return images, robot

    def _open_cameras(self) -> None:
        """Open and warm up; a camera that delivers nothing gets one hardware reset and a retry.

        Seen on a D435: the stream stalls with depth enabled until the device is reset.
        """
        for camera in self.cameras:
            if hasattr(camera, 'may_reconnect'):
                camera.may_reconnect = self._at_rest
        for attempt in range(2):
            self.cameras.open()
            if self.cameras.warmup(min_frames=2, timeout=8.0):
                return
            stalled = [camera for camera in self.cameras if camera.frames_seen == 0]
            self.cameras.close()
            resettable = [camera for camera in stalled if hasattr(camera, 'hardware_reset')]
            if attempt or not resettable:
                break
            for camera in resettable:
                camera.hardware_reset()
        raise RobotUnavailable('cameras did not deliver frames within 8 s'
                               + (' (after a hardware reset)' if attempt else ''))

    @staticmethod
    def _plain(value):
        """Convert numpy containers/scalars in a calibration dict to JSON-safe lists."""
        if isinstance(value, dict):
            return {key: Station._plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Station._plain(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return value

    def _open_image_channels(self, prefix: str) -> dict:
        """Mirror every threaded camera's frames into shared memory (``camera.shm``).

        Local algorithms then read frames with ``FrameReader(name)`` instead of
        ``capture`` over HTTP; ``image_channels()`` tells them the names. Cameras with
        depth and a ``depth_calibration`` also get a raw depth ring (uint16, depth
        grid) and an aligned depth ring (uint16 mm, colour grid) filled by a spawned
        aligner process. The station creates and owns both rings; the aligner attaches
        to the aligned ring by name and stops on ``_close_image_channels``.
        """
        import multiprocessing

        from ..camera.depth_align import run_aligner
        from ..camera.shm import FrameRing

        rings = self.__dict__.setdefault('_image_rings', {})
        depth_rings = self.__dict__.setdefault('_depth_rings', {})
        aligners = self.__dict__.setdefault('_depth_aligners', {})
        for camera in (self.cameras or ()):
            if camera.name in rings or not hasattr(camera, 'sinks'):
                continue
            ring = FrameRing(f'{prefix}_{camera.name}', camera.height, camera.width)
            camera.sinks.append(ring.write)
            rings[camera.name] = ring
            calibration = getattr(camera, 'depth_calibration', None)
            if (not getattr(camera, 'depth_enabled', False) or not calibration
                    or camera.name in depth_rings):
                continue
            raw_w, raw_h = (int(v) for v in calibration['depth_size'])
            color_w, color_h = (int(v) for v in calibration['color_size'])
            raw_ring = FrameRing(f'{prefix}_{camera.name}_depth_raw', raw_h, raw_w,
                                 channels=1, dtype=np.uint16)
            aligned_ring = FrameRing(f'{prefix}_{camera.name}_depth', color_h, color_w,
                                     channels=1, dtype=np.uint16)
            context = multiprocessing.get_context('spawn')
            stop = context.Event()
            process = context.Process(target=run_aligner,
                                      args=(raw_ring.name, aligned_ring.name,
                                            self._plain(calibration), stop),
                                      name=f'align-{camera.name}', daemon=True)
            if getattr(camera, 'depth_sinks', None) is None:
                camera.depth_sinks = []
            try:
                camera.depth_sinks.append(raw_ring.write)
                process.start()
            except Exception:
                if raw_ring.write in getattr(camera, 'depth_sinks', []):
                    camera.depth_sinks.remove(raw_ring.write)
                raw_ring.close()
                aligned_ring.close()
                raise
            depth_rings[camera.name] = (raw_ring, aligned_ring)
            aligners[camera.name] = (process, stop)
        return self.image_channels()

    def image_channels(self) -> dict:
        """Shared-memory frame rings: per-camera RGB plus depth entries when available.

        RGB entries are ``{name, shape, slots, dtype, latest_seq}``. Depth entries
        ``f'{camera}_depth'`` (aligned to colour, mm) and ``f'{camera}_depth_raw'``
        (depth grid, unaligned, with ``calibration``) add ``units``, ``aligned_to``
        and ``alive`` (whether the aligner process is running).
        """
        channels = {name: ring.describe()
                    for name, ring in self.__dict__.get('_image_rings', {}).items()}
        aligners = self.__dict__.get('_depth_aligners', {})
        for name, (raw_ring, aligned_ring) in self.__dict__.get('_depth_rings', {}).items():
            process, _stop = aligners.get(name, (None, None))
            alive = bool(process is not None and process.is_alive())
            aligned = dict(aligned_ring.describe())
            aligned.update({'units': 'mm', 'aligned_to': 'color', 'alive': alive})
            raw = dict(raw_ring.describe())
            raw.update({'units': 'mm', 'aligned_to': 'depth', 'alive': alive})
            camera = self.cameras[name] if self.cameras is not None else None
            calibration = getattr(camera, 'depth_calibration', None) if camera is not None else None
            if calibration:
                raw['calibration'] = self._plain(calibration)
            channels[f'{name}_depth'] = aligned
            channels[f'{name}_depth_raw'] = raw
        return channels

    def _close_image_channels(self) -> None:
        for _name, (process, stop) in self.__dict__.pop('_depth_aligners', {}).items():
            stop.set()
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        for name, (raw_ring, aligned_ring) in self.__dict__.pop('_depth_rings', {}).items():
            camera = self.cameras[name] if self.cameras is not None else None
            if camera is not None and raw_ring.write in getattr(camera, 'depth_sinks', []):
                camera.depth_sinks.remove(raw_ring.write)
            raw_ring.close()
            aligned_ring.close()
        for name, ring in self.__dict__.pop('_image_rings', {}).items():
            camera = self.cameras[name] if self.cameras is not None else None
            if camera is not None and ring.write in getattr(camera, 'sinks', []):
                camera.sinks.remove(ring.write)
            ring.close()

    def close(self) -> None:
        errors = []
        self._end_servo_watch(None)
        if self.actions is not None:
            self.actions.close()
            self.actions = None
        if self.recorder is not None:
            self.recorder.stop()
            self.recorder = None
        for device in (self.cameras, self.gripper):
            if device is not None:
                try:
                    (device.close if device is self.cameras else device.disconnect)()
                except Exception as exc:
                    errors.append(f'{type(exc).__name__}: {exc}')
        self._close_image_channels()
        try:
            self.robot.disconnect()
        except Exception as exc:
            errors.append(f'{type(exc).__name__}: {exc}')
        self.execute = False
        if errors:
            raise RobotUnavailable('station close failed: ' + '; '.join(errors))

    # ------------------------------------------------------------- describe
    def workspace_bounds(self):
        """Reachable world box as ``(lower_m, upper_m)``, or None when unguarded.

        Perception uses it as a region of interest: background objects of the
        same colour must not decide which blob is the task target.
        """
        box = getattr(getattr(self.robot, 'workspace', None), 'box', None)
        if box is None:
            return None
        return ([float(value) for value in box.lower],
                [float(value) for value in box.upper])

    def _camera_entries(self) -> list[dict]:
        cameras = []
        for name in (self.cameras.names if self.cameras is not None else []):
            calibration = self.calibrations.get(name)
            mounted = 'wrist' if calibration is not None and calibration.tcp_camera is not None else 'scene'
            camera = self.cameras[name]
            cameras.append({'name': name, 'role': mounted,
                            'has_depth': bool(getattr(camera, 'depth_enabled', False)),
                            'has_calibration': calibration is not None and (
                                calibration.base_camera is not None or calibration.tcp_camera is not None)})
        return cameras

    def describe(self) -> dict:
        spec = self.robot.spec
        cameras = self._camera_entries()
        roles = {}
        for role in CAMERA_ROLES:
            try:
                roles[role] = camera_for(role, cameras, self.options.camera_roles)
            except Rejected:
                roles[role] = None
        inner = getattr(self.robot, 'inner', self.robot)
        capabilities = getattr(self.robot, 'capabilities', None)
        pose_targets = bool(
            getattr(inner, 'ik_while_streaming', True)
            and (capabilities is None or bool(getattr(capabilities, 'inverse_kinematics', False))))
        return {
            'arm': self.options.arm_name, 'robot_id': self.options.robot_id or spec.name,
            'robot': spec.name, 'backend': type(self.robot).__name__, 'dof': spec.dof,
            'joint_names': list(getattr(spec, 'joint_names', []) or []),
            'physical': self.physical, 'execute': self.execute,
            'control_site': self.options.control_site,
            'joint_path_slowdown_max': 16,
            'rotation_radius_m': self.options.rotation_radius_m,
            'gripper': None if self.gripper is None else {
                'min_width_m': self.gripper.min_width, 'max_width_m': self.gripper.max_width,
                'resettable': callable(getattr(self.gripper, 'reset', None))},
            'stop_motion_kind': self.robot.capabilities.stop_motion_kind,
            'servo': {'joint_targets': bool(getattr(capabilities, 'servo_j', True)),
                      'pose_targets': pose_targets, 'rate_hz': round(1.0 / _DT, 3)},
            'cameras': cameras,
            'camera_roles': roles,
            'limits': {'workspace_m': self.workspace_bounds(),
                       'joint_speed_rad_s': self.speed, 'joint_accel_rad_s2': self.accel,
                       'position_tolerance_m': self.options.position_tolerance_m,
                       'joint_margin_rad': self.options.joint_margin_rad},
            'home_joints_rad': None if self.home_joints is None else self.home_joints.tolist(),
            'recording': None if self.recorder is None else self.recorder.describe(),
        }

    def robot_model(self) -> dict:
        """This station's arm, gripper, TCP and wrist cameras as one URDF (see ``agent/model.py``)."""
        return self._robot_model.manifest

    def model_file(self, name: str) -> bytes:
        """One mesh named in ``robot_model()['files']``."""
        try:
            return self._robot_model.files[name].read_bytes()
        except KeyError:
            raise Rejected(f'unknown model file {name!r}') from None

    @functools.cached_property
    def _robot_model(self):
        from .model import build_robot_model

        return build_robot_model(self)

    # ---------------------------------------------------------------- state
    def _control_from_tcp(self, tcp) -> np.ndarray:
        return self.T_world_base @ pose_to_matrix(tcp) @ self.T_tcp_control

    def _tcp_from_control(self, T_world_control) -> np.ndarray:
        return matrix_to_pose(invert_transform(self.T_world_base) @ T_world_control
                              @ invert_transform(self.T_tcp_control))

    def tcp_pose(self) -> np.ndarray:
        """Robot TCP in world as a 4x4 matrix.

        ``StationState.T_world_control`` is the *control* point the station steers, which
        sits at ``T_tcp_control`` beyond the TCP (piper_agent: +120 mm). Camera extrinsics
        are solved against the TCP, so transform them with this, not with a control pose.
        """
        state = self.robot.state()
        if state.tcp is None:
            raise RobotUnavailable('robot has no TCP feedback')
        return self.T_world_base @ pose_to_matrix(state.tcp)

    def _gripper_reading(self, sample):
        if self.gripper is not None and self.gripper.connected:
            return float(self.gripper.state().width), True
        width = sample.extra.get('gripper_width')
        if isinstance(width, (int, float)) and np.isfinite(width):
            return float(width), True
        return None, False

    def _normalize(self, width) -> float:
        low, high = (self.gripper.min_width, self.gripper.max_width) if self.gripper is not None \
            else (self.robot.spec.gripper.min_width, self.robot.spec.gripper.max_width)
        return float(np.clip((width - low) / max(high - low, 1e-9), 0.0, 1.0))

    def _width(self, opening) -> float:
        return self.gripper.min_width + float(opening) * (self.gripper.max_width - self.gripper.min_width)

    def read(self) -> StationState:
        sample = self.robot.state()
        if sample.q is None or sample.tcp is None:
            raise RobotUnavailable('joint and TCP feedback are required')
        width, measured = self._gripper_reading(sample)
        opening = self._normalize(width) if measured else (
            1.0 if self.gripper_command is None else self.gripper_command)
        return StationState(t=float(sample.t), q=np.asarray(sample.q, float).copy(),
                            T_world_control=self._control_from_tcp(sample.tcp), gripper=opening,
                            gripper_width=width, gripper_measured=measured,
                            protective_stop=bool(sample.protective_stop), fault=sample.fault,
                            timestamp_clock=sample.timestamp_clock,
                            extra=dict(getattr(sample, 'extra', None) or {}),
                            effort=(None if getattr(sample, 'effort', None) is None
                                    else np.asarray(sample.effort, float).copy()),
                            qd=(None if getattr(sample, 'qd', None) is None
                                else np.asarray(sample.qd, float).copy()))

    def _capture_names(self, names):
        if self.cameras is None:
            raise RobotUnavailable('this station has no cameras')
        names = list(self.cameras.names) if names is None else list(names)
        unknown = set(names) - set(self.cameras.names)
        if unknown:
            raise Rejected(f'unknown cameras: {sorted(unknown)}')
        return names

    def capture(self, names=None, *, depth: bool = True) -> dict[str, StationFrame]:
        """Latest frame per camera. ``depth=False`` returns colour only (``depth_m`` None) and skips
        the depth work, which with ``agent.stereo_depth`` is a network stereo match per camera
        (~0.2 s): for a client reading images at its control rate."""
        names = self._capture_names(names)
        depth_wanted = bool(depth)
        frames = self.cameras.snapshot(strict=True, names=names)
        tcp = self.robot.state().tcp
        result = {}
        for name in names:
            frame = frames[name]
            if frame.rgb is None:
                raise RobotUnavailable(f'camera {name!r} returned no image')
            calibration = self.calibrations.get(name)
            rgb = np.asarray(frame.rgb, np.uint8)
            raw_depth = frame.depth if depth_wanted else None
            if calibration is not None and calibration.intrinsics is not None:
                # The hand-eye extrinsic was solved with these intrinsics; pairing it with the
                # driver's K shifts back-projected points by millimetres. Images are rectified to
                # the calibrated pinhole K so clients can ignore distortion.
                K = np.asarray(calibration.intrinsics, float)
                rgb, raw_depth = self._rectify(name, calibration, rgb, raw_depth)
            else:
                K = frame.intrinsics
            base_optical, source = None, 'uncalibrated'
            if calibration is not None:
                base_optical = calibration.world_transform(tcp)
                source = 'eye_to_hand' if calibration.base_camera is not None else 'eye_in_hand'
            if base_optical is None and frame.T_world_camera is not None:
                base_optical, source = frame.T_world_camera, 'camera_driver'
            T = None if base_optical is None else self.T_world_base @ np.asarray(base_optical, float)
            if T is None:
                source = 'uncalibrated'
            depth = _depth_m(raw_depth) if depth_wanted else None
            if depth_wanted and name in self.options.stereo_depth:
                depth = self._stereo_depth(name, K, rgb.shape)
            result[name] = StationFrame(rgb=rgb, depth_m=depth,
                                        K=None if K is None else np.asarray(K, float), T_world_optical=T,
                                        t=float(frame.t), calibration_source=source)
        return result

    def _rectify(self, name, calibration, rgb: np.ndarray, depth):
        """Undistort an (H, W, 3) colour image and its aligned depth to the calibrated pinhole K.

        Returns the inputs unchanged when the calibration has no non-zero distortion. Depth uses
        nearest-neighbour sampling so no depth values are blended across edges.
        """
        distortion = calibration.distortion
        if distortion is None or not np.any(np.asarray(distortion, float)):
            return rgb, depth
        import cv2

        K = np.asarray(calibration.intrinsics, float)
        size = (rgb.shape[1], rgb.shape[0])
        maps = self.__dict__.setdefault('_rectify_maps', {})
        key = (name, size)
        if key not in maps:
            maps[key] = cv2.initUndistortRectifyMap(K, np.asarray(distortion, float), None, K, size,
                                                    cv2.CV_32FC1)
        map_x, map_y = maps[key]
        rgb = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if depth is not None:
            depth = np.asarray(depth)
            if depth.shape[:2] == rgb.shape[:2]:
                depth = cv2.remap(depth, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        return rgb, depth

    def _stereo_depth(self, name, K, shape) -> np.ndarray:
        """Network stereo depth from the camera's IR pair, registered into its colour image."""
        from pathlib import Path

        from ..perception.external_tools import ToolRuntime
        from ..perception.perception import StereoDepthClient, register_depth

        if K is None:
            raise RobotUnavailable(f'camera {name!r} has no colour intrinsics for stereo depth')
        clients = self.__dict__.setdefault('_stereo_clients', {})
        if name not in clients:
            runtime = ToolRuntime('fast_foundationstereo',
                                  root=Path.home() / '.local/share/robot-toolkit-tools',
                                  endpoint=str(self.options.stereo_depth[name]), enabled=True,
                                  timeout_s=20.0)
            clients[name] = StereoDepthClient(runtime)
        pair = self.stereo_pair(name)
        calibration = pair['calibration']
        result = clients[name].depth(pair['left'], pair['right'], calibration['K_left'],
                                     baseline_m=calibration['baseline_m'])
        return register_depth(result.depth, result.intrinsics, np.asarray(K, float),
                              np.asarray(calibration['T_color_left'], float), shape)

    def look_back(self, seconds_ago=None, *, sheet_seconds: float | None = None, count: int = 8,
                  cameras=None) -> dict:
        """Recorded frames and arm records from the last ``recording.window_s`` seconds.

        ``seconds_ago`` (list, default ``[0]``) returns the frames nearest to each age;
        ``sheet_seconds`` returns one labelled contact sheet per camera of ``count`` evenly spaced
        frames over that span. Images are RGB uint8 arrays; nothing moves.
        """
        if self.recorder is None:
            raise Rejected('this station does not record (configure agent.recording)')
        if cameras is not None:
            unknown = set(cameras) - set(self.cameras.names)
            if unknown:
                raise Rejected(f'unknown cameras: {sorted(unknown)}')
        if sheet_seconds is not None:
            if seconds_ago is not None:
                raise Rejected('give seconds_ago or sheet_seconds, not both')
            return self.recorder.sheet(sheet_seconds, count, cameras)
        ages = [0.0] if seconds_ago is None else list(seconds_ago)
        if not 1 <= len(ages) <= 8:
            raise Rejected('seconds_ago holds 1 to 8 ages')
        try:
            return self.recorder.look_back(ages, cameras)
        except ValueError as exc:
            raise Rejected(str(exc)) from exc

    def look_back_video(self, seconds: float, camera: str) -> dict:
        """The last ``seconds`` of ``camera`` from the recording as MP4 bytes (``mp4``) with
        ``frames``, ``fps`` and the covered ``seconds``; nothing moves."""
        if self.recorder is None:
            raise Rejected('this station does not record (configure agent.recording)')
        if camera not in self.cameras.names:
            raise Rejected(f'unknown camera {camera!r}')
        try:
            return self.recorder.video(seconds, camera)
        except ValueError as exc:
            raise Rejected(str(exc)) from exc

    def capture_fresh(self, names=None, *, timeout_s: float = 3.0,
                      warmup: int = 0) -> dict[str, StationFrame]:
        """Capture only after every requested camera publishes a new frame.

        A threaded camera keeps the newest buffer, so two immediate captures can
        return the same image; exposure also needs a few frames after the stream
        opens. ``warmup`` frames are discarded before the returned capture.
        """
        names = self._capture_names(names)
        last = {name: None for name in names}
        for _ in range(max(0, int(warmup)) + 1):
            deadline = time.monotonic() + float(timeout_s)
            while True:
                try:
                    frames = self.cameras.snapshot(strict=True, names=names)
                except RobotUnavailable:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.02)
                    continue
                if all(last[name] is None or frames[name].t != last[name] for name in names):
                    for name in names:
                        last[name] = frames[name].t
                    break
                if time.monotonic() > deadline:
                    raise RobotUnavailable(
                        f'cameras did not publish a new frame within {timeout_s} s')
                time.sleep(0.004)
        return self.capture(names)

    def camera_for(self, role: str) -> str:
        """Name of the ``'scene'`` or ``'wrist'`` camera (see ``agent.camera_roles``)."""
        return camera_for(role, self._camera_entries(), self.options.camera_roles)

    def camera_extrinsics(self, name: str) -> dict:
        """Stored calibration of one camera: intrinsics, distortion and mount transform.

        Vision clients need the mount transform to turn their own marker pose into a
        station pose; keeping it here means they never read the calibration file.
        """
        if self.cameras is None or name not in self.cameras.names:
            raise Rejected(f'unknown cameras: {name!r}')
        calibration = self.calibrations.get(name)
        if calibration is None:
            raise Rejected(f'camera {name!r} has no calibration entry')

        def array(value):
            return None if value is None else np.asarray(value, float)

        return {'name': calibration.name, 'intrinsics': array(calibration.intrinsics),
                'distortion': array(calibration.distortion),
                'tcp_camera': array(calibration.tcp_camera),
                'base_camera': array(calibration.base_camera),
                'width': int(calibration.width), 'height': int(calibration.height)}

    def stereo_pair(self, name: str | None = None) -> dict:
        """Latest left/right IR images, their calibration and frame timing (default: the wrist camera).

        ``frame`` holds the left image's ``frame_number`` and ``age_s``: seconds from its
        capture (device timestamp mapped to this host) to this reply, or ``None`` when the
        camera clock has no host meaning. ``received_age_s`` is the age since the host
        received the frameset, a lower bound on the capture age.
        """
        if self.cameras is None:
            raise RobotUnavailable('this station has no cameras')
        name = name or self.camera_for('wrist')
        reader = getattr(self.cameras[name], 'stereo_pair', None)
        if not callable(reader):
            raise Rejected(f'camera {name!r} does not publish an IR pair')
        value = reader()
        if value is None:
            raise RobotUnavailable(f'camera {name!r} has not published an IR pair yet')
        left, right, calibration, meta = value
        now = time.perf_counter()
        capture_t = meta.get('capture_t')
        return {'left': np.asarray(left), 'right': np.asarray(right),
                'calibration': dict(calibration),
                'frame': {'frame_number': meta.get('frame_number'),
                          'age_s': None if capture_t is None else now - capture_t,
                          'received_age_s': now - meta['host_time']}}

    def stationary(self) -> bool | None:
        """True once fresh feedback shows the joints still within ``settle_timeout_s``.

        False when they kept moving for the whole wait; None when feedback could
        not show it. ``last_stillness`` keeps the evidence.
        """
        started = time.monotonic()
        spread = None
        while True:
            result, spread = self._still_window()
            waited = time.monotonic() - started
            if result is not False or waited >= self.options.settle_timeout_s:
                self.last_stillness = {'still': result, 'waited_s': round(waited, 3),
                                       'joint_spread_rad': spread}
                return result

    def _still_window(self):
        samples = []
        steps = 3
        for index in range(steps):
            try:
                samples.append(self.robot.state())
            except Exception:
                return None, None
            if index < steps - 1:
                time.sleep(self.options.stationary_window_s / (steps - 1))
        if any(sample.q is None for sample in samples):
            return None, None
        if self.physical and not samples[-1].t > samples[0].t:
            return None, None
        spread = float(np.max(np.ptp(np.stack([np.asarray(sample.q, float) for sample in samples]), axis=0)))
        return spread <= self.options.stationary_joint_rad, spread

    # --------------------------------------------------------------- motion
    def clear_block(self) -> None:
        """Operator confirmation that the arm was inspected and may move again."""
        self.blocked = None

    def arm_fault(self) -> str | None:
        """Why the controller would not carry out a motion now (reads only), or None."""
        probe = getattr(getattr(self.robot, 'inner', self.robot), 'motion_fault', None)
        return probe() if self.execute and callable(probe) else None

    def gripper_fault(self) -> str | None:
        """Why the gripper does not follow commands (reads only), or None."""
        if not self.execute or self.gripper is None:
            return None
        for name in ('command_fault', 'stalled'):
            probe = getattr(self.gripper, name, None)
            fault = probe() if callable(probe) else None
            if fault:
                return fault
        return None

    def camera_faults(self) -> dict:
        """``{camera: why}`` for cameras that stopped delivering. RealSense cameras come back by
        themselves once the cable is in again and the arm is at rest."""
        faults = {}
        for camera in (self.cameras or ()):
            probe = getattr(camera, 'lost', None)
            why = probe() if callable(probe) else None
            if why:
                faults[camera.name] = why
        return faults

    def _at_rest(self) -> bool:
        """No motion is being streamed by this station."""
        return not self._streaming and (self._servo is None or not self._servo.active)

    def recover(self) -> dict:
        """Take the arm back after a protective stop, a pendant intervention or a controller
        restart, once the operator has cleared the cause at the pendant. Nothing moves.

        Ends any servo session and drops queued actions, reconnects lost links, reloads the
        control script, confirms standstill and only then clears the block. While the pendant
        still shows a safety stop this is refused: a client never unlocks one. A latched
        gripper needs ``reset_gripper``.
        """
        if not self.execute:
            raise Rejected('the station is open read-only; there is nothing to recover')
        if self.actions is not None:
            self.actions.stop()
        if self._servo is not None:
            self.servo_stop()
            if self._servo is not None:
                raise Rejected('the servo thread did not end; restart the station')
        report = {}
        restore = getattr(getattr(self.robot, 'inner', self.robot), 'recover_control', None)
        if callable(restore):
            try:
                report['arm'] = restore()
            except RobotUnavailable as exc:
                raise Rejected(f'arm_not_ready: {exc}') from exc
        self._prepared = False
        if self.stationary() is not True:
            raise Rejected('arm_not_ready: standstill could not be confirmed')
        # Someone else may have moved the gripper meanwhile: the next command is always sent.
        self.gripper_command = None
        reconnect = getattr(self.gripper, 'reconnect', None)
        if callable(reconnect):
            reconnect()
        report['gripper_fault'] = self.gripper_fault()
        report['cleared_block'], self.blocked = self.blocked, None
        self.last_command_at = time.monotonic()
        _log.warning('recovered by the operator: %s', report)
        return {'recovered': True, **report}

    def reset_gripper(self) -> dict:
        """Clear a gripper that ignores every command by deactivating and activating it.

        THE FINGERS MOVE through a full stroke and a held object is dropped; the arm does not move.
        """
        if not self.execute:
            raise Rejected('the station is open read-only; no command was sent')
        reset = getattr(self.gripper, 'reset', None)
        if not callable(reset):
            raise NotSupported('this gripper has no reset')
        if self._servo is not None and self._servo.active:
            raise Rejected('a servo session is streaming targets; call servo_stop first')
        if self.actions is not None and self.actions.busy:
            raise Rejected('queued actions are running; stop them first')
        if self.stationary() is False:
            raise Rejected('the arm is moving')
        self.gripper_command = None
        self.last_command_at = time.monotonic()
        report = reset()
        _log.warning('gripper reset by the operator: %s', report)
        return {'reset': True, **report}

    def _admit(self, gripper=None, *, arm: bool = True) -> Receipt | None:
        """Refuse a command the station or the hardware cannot carry out. A gripper-only command
        (``arm=False``) does not need the arm's control script."""
        if not self.execute:
            raise Rejected('the station is open read-only; no command was sent')
        if self._servo is not None and (not self._servo.active or self._servo.holding):
            # Ended, or abandoned by its client (holding still with no targets): release it.
            _log.warning('servo: releasing a session its client left (%s, %d targets)',
                         self._servo.reason or 'holding', self._servo.targets)
            self.servo_stop()
        if self._servo is not None and self._servo.active:
            raise Rejected('a servo session is streaming targets; call servo_stop first')
        if (self.actions is not None and self.actions.busy
                and threading.current_thread() is not self.actions.worker):
            raise Rejected('queued actions are running; wait for their reports, actions_flush or stop first')
        if self.blocked is not None:
            return self._receipt(False, 'none', 'operator_recovery_required', stop=self.stationary(),
                                 operator=True, blocked_reason=self.blocked)
        fault = self.arm_fault() if arm else None
        if fault is not None:
            raise Rejected(f'arm_not_ready: {fault}。处理后调用 station.recover（网页「恢复控制」），不用重启服务')
        if gripper is not None:
            self._check_gripper()
        return None

    def _check_gripper(self) -> None:
        probe = getattr(self.gripper, 'command_fault', None)
        fault = probe(refresh=True) if callable(probe) else None
        if fault is not None:
            raise Rejected(f'gripper_not_ready: {fault}。可调用 station.reset_gripper（网页「复位夹爪」）；'
                           '手指会完整开合，夹着的物体会掉落')

    def _prepare(self) -> None:
        if not self._prepared:
            if not self.robot.prepare_motion():
                raise RobotUnavailable('robot motion preparation failed')
            self._prepared = True

    def _receipt(self, accepted, outcome, reason, *, stop, operator=False, **diagnostics) -> Receipt:
        try:
            state = self.read()
        except Exception as exc:
            state = None
            diagnostics['state_error'] = f'{type(exc).__name__}: {exc}'
            operator = operator or outcome != 'none'
        if state is not None and (state.protective_stop or state.fault):
            operator = True
            diagnostics['protective_stop'], diagnostics['fault'] = state.protective_stop, state.fault
        if outcome == 'unknown' or (outcome == 'partial' and stop is not True):
            operator = True
        if operator and self.blocked is None and outcome != 'none':
            self.blocked = reason
        if self.last_stillness is not None:
            diagnostics['stillness'] = self.last_stillness
        return Receipt(accepted, outcome, stop, operator, reason, state, diagnostics)

    def _line(self, T_world_control, state: StationState, start=None, seed=None,
              segment_lengths=None) -> np.ndarray:
        """IK samples along the straight line, so the goal stays on the current IK branch.

        The line starts at ``start``/``seed`` (a control pose and its joints) when given, else at
        ``state``: a Cartesian path chains its segments this way."""
        self._check_ik_available()
        T = _matrix(T_world_control, 'target')
        start = state.T_world_control if start is None else _matrix(start, 'start')
        dp, angle = pose_error(matrix_to_pose(start), matrix_to_pose(T))
        samples = max(1, int(np.ceil(max(dp / _LINE_SAMPLE_M, angle / _LINE_SAMPLE_RAD))))
        if segment_lengths is not None:
            travel = np.hypot(dp, self.options.rotation_radius_m * angle)
            segment_lengths.extend([travel / samples] * samples)
        turn = matrix_to_rotvec(T[:3, :3] @ start[:3, :3].T)
        joints = np.asarray(state.q if seed is None else seed, float)
        waypoints = []
        for index in range(1, samples + 1):
            s = index / samples
            step = np.eye(4)
            step[:3, :3] = rotvec_to_matrix(turn * s) @ start[:3, :3]
            step[:3, 3] = start[:3, 3] + (T[:3, 3] - start[:3, 3]) * s
            solved = self.robot.inverse_kinematics(self._tcp_from_control(step), seed=joints)
            if solved is None or len(solved) != len(state.q):
                raise Rejected('no inverse-kinematics solution along the path to the target')
            solved = np.asarray(solved, float)
            if float(np.max(np.abs(solved - joints))) > _IK_BRANCH_JUMP_RAD:
                raise Rejected(f'inverse kinematics switches branch {s:.0%} of the way to the target')
            joints = solved
            waypoints.append(solved)
        return np.stack(waypoints)

    def _profile(self, speed=None, accel=None) -> tuple[float, float]:
        """The joint speed and acceleration of one command: the station profile unless given.

        A command may ask for more than the profile (a fast move), up to the robot's
        ``limits.max_velocity`` and the profile's acceleration scaled by the same ratio."""
        guard = getattr(self.robot, 'guard', None)
        top = self.speed if guard is None else float(np.min(guard.limits.max_velocity))
        values = []
        for name, value, default, ceiling in (('speed', speed, self.speed, top),
                                              ('accel', accel, self.accel, self.accel * top / self.speed)):
            if value is None:
                values.append(default)
                continue
            value = float(value)
            if not np.isfinite(value) or value <= 0:
                raise Rejected(f'{name} must be positive')
            if value > ceiling + 1e-9:
                raise Rejected(f'{name} {value:g} exceeds this robot\'s limit {ceiling:g}')
            values.append(value)
        return values[0], values[1]

    def _plan(self, q, waypoints, profile=None, straight=False, segment_lengths=None, dt=_DT, slowdown=1) -> np.ndarray:
        """Samples every ``dt`` from ``q`` through ``waypoints`` at ``profile`` (speed, accel).

        One target with obstacles configured is planned around them (Drake trajectory
        optimization for a Drake collision guard, else RRT-Connect); a given path, or a
        ``straight`` one, is followed as is (a spline through it) and only checked.
        """
        from ..control.drake_planner import make_joint_planner
        from ..control.joint_planner import PlanningFailed
        from ..control.trajectory import TrajectoryLimits, retime

        speed, accel = profile or (self.speed, self.accel)
        limits = TrajectoryLimits(velocity=speed, acceleration=accel,
                                  prefer_cruise=getattr(self.robot, 'prefers_cruise', False))
        collision = getattr(self.robot, 'collision', None)
        if collision is not None and len(waypoints) == 1 and not straight:
            bounds = self.joint_limits()
            planner = make_joint_planner(collision, bounds['lower'], bounds['upper'],
                                         limits=limits, dt=dt)
            try:
                return planner.plan(q, waypoints[0])
            except PlanningFailed as exc:
                raise Rejected(f'no collision-free path: {exc}') from exc
        return retime(np.vstack([q, waypoints]), dt, limits, segment_lengths=segment_lengths,
                      slowdown=slowdown)

    def _run(self, waypoints, state: StationState, gripper, target_pose=None, *, speed=None, accel=None,
             straight=False, gripper_wait=True, gripper_force=None, segment_lengths=None,
             axis_sync: bool | None = None, slowdown: int = 1) -> Receipt:
        """The one motion path: plan/time with the station profile (or the command's), check, stream."""
        self.last_command_at = time.monotonic()
        waypoints = np.asarray(waypoints, float)
        if waypoints.size % state.q.size or not np.all(np.isfinite(waypoints)):
            raise Rejected(f'joint waypoints must be finite rows of {state.q.size} values')
        waypoints = waypoints.reshape(-1, state.q.size)
        if gripper is not None and not 0.0 <= float(gripper) <= 1.0:
            raise Rejected('gripper opening must be in [0, 1]')
        here = np.asarray(state.T_world_control, float)[:3, 3]

        def goal_position():
            if target_pose is not None:
                return np.asarray(target_pose, float)[:3, 3]
            try:
                return np.asarray(self.control_pose(waypoints[-1]), float)[:3, 3]
            except NotSupported:
                return None                       # no forward kinematics: no direction to check

        if len(waypoints) and getattr(self, '_contact_block', None) is not None:
            goal = goal_position()
            if goal is not None:
                self._check_contact_block(here, goal)
        profile = self._profile(speed, accel)
        start = self._limited_start(state.q)
        if type(slowdown) is not int or not 1 <= slowdown <= 16:
            raise Rejected('slowdown must be an integer between 1 and 16')
        if slowdown != 1 and len(waypoints) < 2:
            raise Rejected('slowdown needs a multi-waypoint path')
        if axis_sync is not None and not isinstance(axis_sync, bool):
            raise Rejected('axis_sync must be boolean')
        automatic = (axis_sync is None and len(waypoints)
                     and getattr(self.robot, 'station_axis_sync', False)
                     and getattr(self.robot, 'prefers_axis_sync', False)
                     and getattr(self.robot, 'collision', None) is not None
                     and np.count_nonzero(np.max(abs(waypoints - start), axis=0) > 1e-5) >= 2)
        dt = getattr(self.robot, 'axis_sync_period', _DT) if axis_sync or automatic else _DT
        path = (self._plan(start, waypoints, profile, straight, segment_lengths, dt, slowdown)
                if len(waypoints) else start[None])
        diagnostics = {}
        if slowdown != 1:
            diagnostics['slowdown'] = slowdown
        if len(path) > 1:
            self.check_joint_path(path)
            if axis_sync or automatic:
                sync = getattr(self.robot, 'synchronize_joint_path', None)
                if not callable(sync):
                    raise Rejected('axis sync unavailable for this robot')
                try:
                    adjusted = sync(path, dt, profile[0] / slowdown, profile[1] / slowdown**2)
                except ValueError as exc:
                    if not automatic:
                        raise Rejected(str(exc)) from exc
                    diagnostics['axis_sync_skipped'] = str(exc)
                else:
                    offset = np.max(abs(adjusted - path), axis=0)
                    if automatic and offset.max() < .001:
                        diagnostics['axis_sync_skipped'] = 'correction below 1 mrad'
                    else:
                        self.check_joint_path(adjusted, dense=True)
                        diagnostics['axis_sync_period_s'] = dt
                        diagnostics['axis_sync_max_offset_rad'] = offset.tolist()
                        path = adjusted
                if 'axis_sync_skipped' in diagnostics and dt != _DT:
                    dt = _DT
                    path = self._plan(start, waypoints, profile, straight, segment_lengths, dt, slowdown)
                    self.check_joint_path(path)
        self._prepare()
        if len(path) > 1:
            diagnostics['joint_jump_rad'] = float(np.max(np.abs(path[-1] - state.q)))
            contact = None
            try:
                with self._contact_watch() as contact:
                    result = self._stream(path, float(np.max(np.abs(start - state.q), initial=0.0)), dt)
            except Exception as exc:
                _log.exception('Station trajectory stream failed; operator inspection required')
                return self._receipt(False, 'unknown', 'stream_error', stop=self.stationary(),
                                     error=f'{type(exc).__name__}: {exc}', **diagnostics)
            diagnostics['execution'] = result
            if contact is not None:
                # Carry a contact into the next motion until the arm has backed off it.
                self._contact_memory = contact.memory
                if contact.memory is None:
                    self._contact_block = None
                goal = goal_position() if contact.detected is not None else None
                if goal is not None:
                    heading = goal - here
                    if np.linalg.norm(heading) > 1e-3:
                        self._contact_block = {'direction': heading / np.linalg.norm(heading),
                                               'at': np.asarray(self.read().T_world_control, float)[:3, 3]}
            if contact is not None and contact.peak is not None:
                diagnostics['contact'] = dict(contact.detected or contact.peak, stopped=contact.detected is not None)
            if contact is not None and contact.detected is not None:
                # The monitor aborted the stream: the arm met resistance along the path.
                result = {**result, 'ok': False, 'reason': 'contact_detected'}
            if not result.get('ok'):
                # A stream that stopped early (tracking, timeout, abort) left the arm at a measured
                # pose once stillness is confirmed: a known partial move, not an unknown outcome.
                stop = self.stationary()
                outcome = ('none' if not result.get('servo_commands') else
                           'partial' if stop is True else 'unknown')
                if target_pose is not None and stop is True:
                    diagnostics.update(self._pose_offset(target_pose))
                return self._receipt(False, outcome, result.get('reason') or 'stream_failed',
                                     stop=stop, **diagnostics)
        if gripper is not None:
            try:
                diagnostics['gripper'] = self._command_gripper(float(gripper), wait=gripper_wait,
                                                               force=gripper_force)
            except Exception as exc:
                return self._receipt(False, 'unknown', 'gripper_failed', stop=self.stationary(),
                                     gripper_error=f'{type(exc).__name__}: {exc}', **diagnostics)
        stop = self.stationary()
        if target_pose is not None:
            diagnostics.update(self._pose_offset(target_pose))
            if (diagnostics['position_error_m'] > self.options.position_tolerance_m
                    or diagnostics['rotation_error_rad'] > self.options.rotation_tolerance_rad):
                return self._receipt(False, 'partial', 'tolerance_not_met', stop=stop, **diagnostics)
        return self._receipt(True, 'completed', 'completed', stop=stop, **diagnostics)

    def _pose_offset(self, target_pose) -> dict:
        """Where the control point stopped relative to ``target_pose`` (world frame).

        ``position_offset_m`` is measured minus target, so ``[0, 0, +0.007]`` means it
        stopped 7 mm above the target: what an arm held up by an object looks like.
        """
        after = self.read()
        dp, angle = pose_error(matrix_to_pose(after.T_world_control), matrix_to_pose(target_pose))
        offset = np.asarray(after.T_world_control, float)[:3, 3] - np.asarray(target_pose, float)[:3, 3]
        return {'position_error_m': dp, 'rotation_error_rad': angle,
                'position_offset_m': [float(v) for v in offset]}

    # Options a running station may take from its edited task config (reload_options); the
    # rest describe devices, calibrations or threads built once and need a restart.
    _HOT_OPTIONS = frozenset({
        'position_tolerance_m', 'rotation_tolerance_rad', 'joint_tolerance_rad', 'joint_margin_rad',
        'start_limit_tolerance_rad', 'move_timeout_s', 'move_options', 'gripper_timeout_s',
        'gripper_deadband', 'stationary_window_s', 'stationary_joint_rad', 'settle_timeout_s',
        'contact_calibration', 'contact_options', 'idle'})

    def _tunables(self, options: AgentOptions) -> dict:
        """Validated motion profile and contact settings of ``options``; changes nothing."""
        tunables = {'contact_model': None, 'contact_monitor': {}, 'contact_policy_max_nm': None}
        if options.contact_calibration:
            from ..control.contact import ContactModel, accel_filter_settings
            model = ContactModel.load(_resolve(options.contact_calibration))
            settings = dict(options.contact_options)
            unknown = set(settings) - {'scale', 'min_threshold_nm', 'consecutive', 'rate_hz',
                                       'policy_max_threshold_nm', 'dynamics', 'payload', 'accel_filter'}
            if unknown:
                raise ConfigurationError(f'agent.contact_options does not accept {sorted(unknown)}')
            try:
                model.configure(dynamics=settings.get('dynamics'), payload=settings.get('payload'))
            except ValueError as exc:
                raise ConfigurationError(f'agent.contact_options: {exc}') from exc
            model.thresholds = np.maximum(float(settings.get('scale', 1.0)) * model.thresholds,
                                          np.asarray(settings.get('min_threshold_nm', 0.0), float))
            policy_max = settings.get('policy_max_threshold_nm')
            if policy_max is not None:
                values = np.asarray(policy_max, float)
                if (values.ndim != 1 or values.shape != model.thresholds.shape
                        or not np.isfinite(values).all() or np.any(values < 0)):
                    raise ConfigurationError(
                        'agent.contact_options.policy_max_threshold_nm must be one non-negative number '
                        'per joint')
                tunables['contact_policy_max_nm'] = values
            monitor = {'consecutive': int(settings.get('consecutive', 3)),
                       'rate_hz': float(settings.get('rate_hz', 100.0))}
            if settings.get('accel_filter') is not None:
                if not isinstance(settings['accel_filter'], dict):
                    raise ConfigurationError('agent.contact_options.accel_filter must be an object')
                try:
                    monitor['accel_filter'] = accel_filter_settings(settings['accel_filter'])
                except ValueError as exc:
                    raise ConfigurationError(f'agent.contact_options.accel_filter: {exc}') from exc
            tunables['contact_model'] = model
            tunables['contact_monitor'] = monitor
        # The one motion profile: every station move peaks at this joint speed and accel.
        speed = float(options.move_options.get('speed', 0.5))
        accel = float(options.move_options.get('accel', 1.0))
        if speed <= 0 or accel <= 0:
            raise ConfigurationError('agent.move_options speed and accel must be positive')
        guard = getattr(self.robot, 'guard', None)
        if guard is not None and speed > float(np.min(guard.limits.max_velocity)) + 1e-9:
            raise ConfigurationError(
                f'agent.move_options.speed {speed} rad/s exceeds the robot limit '
                f'robot.limits.max_velocity {float(np.min(guard.limits.max_velocity))} rad/s')
        margin = options.joint_margin_rad
        if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0 <= margin < 0.5:
            raise ConfigurationError('agent.joint_margin_rad must be a number in [0, 0.5) rad')
        tolerance = options.start_limit_tolerance_rad
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0 <= tolerance <= 0.1:
            raise ConfigurationError('agent.start_limit_tolerance_rad must be a number in [0, 0.1] rad')
        idle = dict(options.idle)
        unknown = set(idle) - {'after_s', 'relieve_contact', 'open_empty_gripper', 'empty_width_m'}
        if unknown:
            raise ConfigurationError(f'agent.idle does not accept {sorted(unknown)}')
        if idle and not float(idle.get('after_s', 30.0)) > 0:
            raise ConfigurationError('agent.idle.after_s must be positive')
        tunables.update(speed=speed, accel=accel)
        return tunables

    def _set_tunables(self, tunables: dict) -> None:
        self.contact_model = tunables['contact_model']
        self._contact_monitor = tunables['contact_monitor']
        self._contact_policy_max_nm = tunables.get('contact_policy_max_nm')
        self.speed, self.accel = tunables['speed'], tunables['accel']

    def reload_options(self) -> dict:
        """Re-read the task config and apply what can change while running.

        Returns ``{'applied': [...], 'needs_restart': [...]}`` naming the changed
        ``agent`` options. An invalid edit raises and leaves the station unchanged; so
        does a call while a servo session streams.
        """
        from dataclasses import fields

        from ..tasks import load_task_config

        if self.task_source is None:
            raise Rejected('this station was not built from a task config file')
        if self._servo is not None and self._servo.active:
            raise Rejected('stop the servo session before reloading options')
        options = load_task_config(self.task_source).agent
        changed = [item.name for item in fields(AgentOptions)
                   if getattr(options, item.name) != getattr(self.options, item.name)]
        applied = [name for name in changed if name in self._HOT_OPTIONS]
        tunables = self._tunables(options)
        for name in applied:
            setattr(self.options, name, getattr(options, name))
        self._set_tunables(tunables)
        _log.info('options reloaded: applied %s; needs restart %s', applied,
                  [name for name in changed if name not in self._HOT_OPTIONS])
        return {'applied': applied, 'needs_restart': [name for name in changed if name not in applied]}

    def _settle_idle(self, now: float | None = None) -> list[dict]:
        """Leave an unattended arm in a relaxed state once no client has commanded it.

        With ``agent.idle`` set and ``after_s`` seconds since the last motion, gripper or
        servo command, the arm backs 2 cm off a contact it was stopped on and a gripper
        commanded closed but measured at or below ``empty_width_m`` (it closed on nothing)
        opens. Nothing happens on a read-only, blocked or servoing station. Returns the
        actions taken, each with its receipt or error; an empty list when there was none.
        """
        settings = self.options.idle
        now = time.monotonic() if now is None else now
        if (not settings or not self.execute or self.blocked is not None
                or (self._servo is not None and self._servo.active)
                or (self.actions is not None and self.actions.busy)
                or now - self.last_command_at < float(settings.get('after_s', 30.0))):
            return []
        actions = []

        def act(name, run):
            try:
                receipt = run()
                actions.append({'action': name, 'ok': receipt.accepted and receipt.outcome == 'completed',
                                'outcome': receipt.outcome, 'reason': receipt.reason})
            except Exception as error:
                actions.append({'action': name, 'ok': False, 'error': f'{type(error).__name__}: {error}'})

        block = getattr(self, '_contact_block', None)
        if block is not None and settings.get('relieve_contact', True):
            target = np.array(self.read().T_world_control, float)
            target[:3, 3] -= 0.02 * np.asarray(block['direction'], float)
            act('relieve_contact', lambda: self.move_pose(target))
            if actions[-1]['ok']:
                self._contact_block = None        # 2 cm back clears the 1 cm block anyway
        if (self.gripper is not None and settings.get('open_empty_gripper', True)
                and self.gripper_command is not None and self.gripper_command < 0.5
                and float(self.gripper.state().width) <= float(settings.get('empty_width_m', 0.004))):
            act('open_empty_gripper', lambda: self.hold(1.0))
        self.last_command_at = time.monotonic()   # one attempt per idle period, not a retry loop
        for action in actions:
            _log.info('idle %s: %s', action['action'], 'ok' if action['ok'] else action.get('error') or action)
        return actions

    def _check_contact_block(self, here, goal, *, streaming=False) -> None:
        """Refuse to push on along a direction a contact has just stopped.

        After a motion stops on contact, a client that repeats it (or steps towards the
        same goal) would press harder each time. Until the arm has backed off the stop
        point by 1 cm, a motion whose goal lies further along the blocked direction is
        refused before anything moves; moving back or sideways stays allowed.
        """
        block = getattr(self, '_contact_block', None)
        if block is None:
            return
        direction = block['direction']
        if float(np.dot(here - block['at'], direction)) < -0.01:
            self._contact_block = None
            return
        # A stream of small steps is measured from the stop point, or each step would be let by.
        along = float(np.dot(goal - (block['at'] if streaming else here), direction))
        if along > 0.002:
            raise Rejected(f'contact_in_path: the last motion was stopped by contact while moving '
                           f'{np.round(direction, 2).tolist()} (world); this goal goes {along * 1000:.0f} mm '
                           f'further that way. Move back or sideways first.')

    def contact_status(self) -> dict | None:
        """Contact detection now, or ``None`` when this station does not watch for contact.

        ``ratio`` is how close the worst ``joint`` is to the stop line (1) in the running servo
        session; ``blocked_direction`` is where a contact stopped the arm (world), refused until
        it has backed off by 1 cm.
        """
        if self.contact_model is None:
            return None
        monitor, block = self._servo_contact, self._contact_block
        watching = monitor is not None and monitor.active
        latest = (monitor.latest if watching else None) or {}
        return {'watching': watching, 'ratio': latest.get('ratio'), 'joint': latest.get('joint'),
                'dynamics': self.contact_model.dynamics,
                'thresholds_nm': (None if not watching
                                  else np.round(monitor.model.thresholds, 3).tolist()),
                'default_thresholds_nm': np.round(self.contact_model.thresholds, 3).tolist(),
                'policy_max_threshold_nm': (None if self._contact_policy_max_nm is None
                                            else np.round(self._contact_policy_max_nm, 3).tolist()),
                'blocked_direction': None if block is None else np.round(block['direction'], 3).tolist()}

    def _watch_servo(self, session, contact_min_threshold_nm=None):
        """Watch a servo session for contact from here (at rest) on; ends with the session.

        ``contact_min_threshold_nm`` (per joint, N·m) overrides the thresholds for this session
        only, clamped to ``agent.contact_options.policy_max_threshold_nm``; the station's own
        model is copied, so the default thresholds are untouched when the session ends.
        """
        import copy

        from ..control.contact import ContactMonitor

        def stop(hit):
            if not session.active:
                return
            _log.warning('contact: %s; stopping the servo stream', hit)
            session.contact = hit
            self._abort.set()

        model = self.contact_model
        if contact_min_threshold_nm is not None:
            request = np.asarray(contact_min_threshold_nm, float)
            active = np.minimum(request, self._contact_policy_max_nm)
            model = copy.copy(self.contact_model)
            model.thresholds = active.copy()
        session.contact_thresholds_nm = [float(value) for value in model.thresholds]
        monitor = ContactMonitor(model, self.robot, stop, memory=self._contact_memory,
                                 follow_rests=True, **self._contact_monitor)
        self._servo_contact = monitor.__enter__()
        if monitor.memory is None:
            self._contact_block = None       # the earlier contact has been released
        return monitor

    def _end_servo_watch(self, session) -> None:
        """Stop watching; after a contact, remember its load and refuse to press on that way."""
        monitor, self._servo_contact = self._servo_contact, None
        if monitor is None:
            return
        monitor.__exit__(None, None, None)
        self._contact_memory = monitor.memory
        if session is None or session.reason != 'contact_detected' or not monitor.recent:
            return
        try:
            at = np.asarray(self.read().T_world_control, float)[:3, 3]
            goal = session.target if session.target is not None else session.commanded
            heading = (np.asarray(self.control_pose(goal), float)
                       - np.asarray(self.control_pose(monitor.recent[0]), float))[:3, 3]
        except (NotSupported, RobotUnavailable):
            return                           # no kinematics or feedback: the load memory remains
        if np.linalg.norm(heading) > 1e-3:
            self._contact_block = {'direction': heading / np.linalg.norm(heading), 'at': at}

    def _contact_watch(self):
        """A contact monitor for one streamed motion, or a no-op without a contact model."""
        import contextlib

        if self.contact_model is None:
            return contextlib.nullcontext()
        from ..control.contact import ContactMonitor

        def stop(hit):
            _log.warning('contact: %s; stopping the motion', hit)
            self._abort.set()

        return ContactMonitor(self.contact_model, self.robot, stop,
                              memory=getattr(self, '_contact_memory', None),
                              **getattr(self, '_contact_monitor', {}))

    def _stream(self, path, start_offset: float = 0.0, dt: float = _DT) -> dict:
        """Stream ``path``; ``start_offset`` is how far ``_limited_start`` moved its first sample."""
        from ..control.trajectory import run_trajectory

        self._abort.clear()
        self._streaming = True
        try:
            return run_trajectory(self.robot, path, dt, wait=True, abort_event=self._abort,
                                  start_tolerance=0.02 + start_offset,
                                  tolerance=self.options.joint_tolerance_rad,
                                  timeout=len(path) * dt + self.options.move_timeout_s,
                                  stream_limits=getattr(self.robot, 'stream_limits', None)).as_dict()
        finally:
            self._streaming = False

    def _command_gripper(self, opening, wait: bool = True, force: float | None = None) -> dict:
        """Move the gripper to ``opening`` (0 closed .. 1 open); ``force`` overrides the backend's
        grip force (N on the Piper gripper) and always resends, so a held object can be squeezed
        harder without opening first."""
        if self.gripper is None:
            return {'status': 'no_gripper'}
        previous = self.gripper_command
        overridden = getattr(self.gripper, 'target_overridden', None)
        if (force is None and previous is not None
                and abs(previous - opening) < self.options.gripper_deadband
                and not (callable(overridden) and overridden())):
            self.gripper_command = opening
            return {'status': 'unchanged', 'opening': opening}
        width = self._width(opening)
        extra = {} if force is None else {'force': float(force)}
        self.gripper_command = None          # unknown until sent: a failed command must be repeatable
        # Closing on an object stops short of the target; the reading reports what happened.
        if not wait:
            # A fast command: sent, not waited for; the next reading shows where it got to.
            self.gripper.move(width, wait=False, **extra)
            self.gripper_command = opening
            return {'status': 'sent', 'opening': opening, 'target_width_m': width, **extra}
        reached = self.gripper.move(width, wait=True, timeout=self.options.gripper_timeout_s, **extra)
        self.gripper_command = opening
        return {'status': 'commanded', 'opening': opening, 'target_width_m': width, **extra,
                'target_reached': bool(reached), 'width_m': float(self.gripper.state().width)}

    def preview_pose(self, T_world_control) -> dict:
        """Every pre-dispatch check of ``move_pose`` without sending anything.

        Raises ``Rejected`` (or the guard's ``SafetyViolation``) exactly where a
        real command would be refused; works on a read-only connection.
        """
        state = self.read()
        waypoints = self._line(_matrix(T_world_control, 'target'), state)
        self.check_joint_path([state.q, *waypoints])
        return {'joints': waypoints[-1], 'joint_jump_rad': float(np.max(np.abs(waypoints[-1] - state.q)))}

    # --------------------------------------------------- planning primitives
    # Motion planners run on either a local or a served station through these.
    def prepare(self) -> bool:
        """Re-assert control even after an earlier prepare (a manual drag disables the arm)."""
        self._prepared = False
        self._prepare()
        return True

    def freedrive(self, enabled: bool) -> dict:
        """Hand the arm to the operator for dragging, or take it back.

        Dragging is how a person shows the limits they actually trust, so this is the one
        motion-mode change the station exposes; ``prepare()`` leaves freedrive again.
        """
        if not self.execute:
            raise Rejected('freedrive needs an executing station')
        self._abort.set()          # a drag starts from rest, not mid-stream
        self._prepared = False
        inspect = getattr(self.robot, 'inner', self.robot)
        toggle = getattr(inspect, 'freedrive', None)
        if not callable(toggle):
            raise NotSupported('this robot backend does not support freedrive')
        return {'enabled': bool(enabled), 'ok': bool(toggle(bool(enabled)))}

    def joint_limits(self) -> dict:
        """Hardware joint limits and the configured margin paths may not enter."""
        guard = getattr(self.robot, 'guard', None)
        margin = float(self.options.joint_margin_rad)
        if guard is None:
            return {'lower': None, 'upper': None, 'margin_rad': margin}
        return {'lower': np.asarray(guard.limits.lower, float),
                'upper': np.asarray(guard.limits.upper, float), 'margin_rad': margin}

    def control_pose(self, joints) -> np.ndarray:
        """Control point in world for one joint vector, from forward kinematics alone."""
        joints = np.asarray(joints, float).ravel()
        tcp = pose_to_matrix(np.asarray(self.robot.forward_kinematics(joints), float))
        return self.T_world_base @ tcp @ self.T_tcp_control

    def jacobian(self, joints, step_rad: float = 1e-4) -> np.ndarray:
        """World-frame control-point Jacobian ``(6, dof)`` by central differences on FK.

        A visual-servo client needs the model to turn a camera-frame twist into joint
        rates.  Serving it here keeps that client backend-agnostic: it never has to
        ship its own URDF or know which arm is behind the station.
        """
        q = np.asarray(joints, float).ravel()
        if q.shape != (self.robot.spec.dof,) or not np.isfinite(q).all():
            raise Rejected('jacobian needs one finite joint vector of the configured size')
        step = float(step_rad)
        if not np.isfinite(step) or not 1e-7 <= step <= 1e-2:
            raise Rejected('jacobian step must be between 1e-7 and 1e-2 rad')
        columns = np.empty((6, q.size))
        for index in range(q.size):
            delta = np.zeros_like(q)
            delta[index] = step
            plus = self.control_pose(q + delta)
            minus = self.control_pose(q - delta)
            columns[:3, index] = (plus[:3, 3] - minus[:3, 3]) / (2 * step)
            columns[3:, index] = matrix_to_rotvec(plus[:3, :3] @ minus[:3, :3].T) / (2 * step)
        return columns

    def _check_ik_available(self) -> None:
        """Refuse controller IK while a stream runs on a backend that cannot serve both.

        Unlocked reads (``solve``, ``reachable``) run beside a motion or the action queue; on a
        UR CB3 their IK call would block for the ~300 s script timeout instead of answering."""
        inner = getattr(self.robot, 'inner', self.robot)
        if getattr(inner, 'ik_while_streaming', True):
            return
        if self._streaming or (self._servo is not None and self._servo.active):
            raise Rejected('this backend cannot solve IK while the arm is streaming a motion: '
                           'retry after the motion (or queued action) ends')

    def solve(self, T_world_control, seed=None) -> np.ndarray:
        self._check_ik_available()
        joints = self.robot.inverse_kinematics(self._tcp_from_control(_matrix(T_world_control, 'target')),
                                              seed=seed)
        if joints is None or len(joints) != self.robot.spec.dof:
            raise Rejected('no inverse-kinematics solution for the target pose')
        return np.asarray(joints, float).ravel()

    def _limited_start(self, q) -> np.ndarray:
        """Where a path from the measured joints ``q`` starts: ``q`` itself, or the nearest pose
        inside the hardware limits when ``q`` rests just outside them (a folded rest pose can sit
        a few hundredths of a radian past a limit). Farther outside is refused: nothing moves.
        """
        q = np.asarray(q, float).ravel()
        guard = getattr(self.robot, 'guard', None)
        if guard is None:
            return q
        inside = guard.limits.clamp(q)
        excess = np.abs(q - inside)
        tolerance = self.options.start_limit_tolerance_rad
        if np.max(excess, initial=0.0) > tolerance:
            joint = int(np.argmax(excess))
            raise Rejected(f'joint {joint + 1} rests {excess[joint]:.3f} rad outside its hardware limit, '
                           f'beyond agent.start_limit_tolerance_rad {tolerance}; move it back by hand')
        return inside

    def check_joint_path(self, path, *, dense=False) -> dict:
        """Refuse a joint path that breaks the joint limits or the workspace box."""
        path = [np.asarray(joints, float).ravel() for joints in path]
        if path:
            path[0] = self._limited_start(path[0])
        guard = getattr(self.robot, 'guard', None)
        for joints in path:
            if guard is not None and guard.limits.violates(joints):
                raise Rejected('path violates hardware joint limits')
        if guard is not None and path:
            # Inside the margin the firmware clamps the target and the stream stalls on a
            # tracking error; a path may stay there but not go deeper than it started.
            margin = self.options.joint_margin_rad
            lower = np.asarray(guard.limits.lower, float) + margin
            upper = np.asarray(guard.limits.upper, float) - margin
            allowed = np.maximum(np.maximum(lower - path[0], path[0] - upper), 0.0) + 1e-6
            for joints in path[1:]:
                depth = np.maximum(lower - joints, joints - upper)
                if np.any(depth > allowed):
                    joint = int(np.argmax(depth - allowed))
                    raise Rejected(f'path comes within {margin} rad of joint {joint + 1} limit')
        if hasattr(self.robot, 'check_workspace_path'):
            stride = 1 if dense else 10
            for index in range(1, len(path)):
                if index % stride == 0 or index == len(path) - 1:
                    # Checked before dispatch, so nothing moved: a refusal, not an unknown outcome.
                    try:
                        self.robot.check_workspace_path(path[max(0, index - stride)], path[index])
                    except SafetyViolation as exc:
                        raise Rejected(str(exc)) from exc
        return {'samples': len(path)}

    def move_joints(self, joints, gripper: float | None = None, *, speed: float | None = None,
                    accel: float | None = None, segment_lengths=None, axis_sync: bool | None = None,
                    slowdown: int = 1) -> Receipt:
        """Move through one joint target or a sequence of them, timed by the station profile.

        A planned path (any constraints, e.g. a straight tool line) arrives here as joints.
        ``speed``/``accel`` (rad/s, rad/s^2) time this command instead of the profile (see
        ``_profile``); every other check is the same. For precomputed IK, supply one
        travel length per target, including the first step from the current pose.
        On a guarded Piper X, intermediate samples may be delay compensated.
        Pass axis_sync=False to preserve the nominal joint path.
        slowdown stretches a multi-waypoint profile before lag compensation.
        """
        refusal = self._admit(gripper)
        if refusal is not None:
            return refusal
        return self._run(joints, self.read(), gripper, speed=speed, accel=accel,
                         segment_lengths=segment_lengths, axis_sync=axis_sync, slowdown=slowdown)

    def move_pose(self, T_world_control, gripper: float | None = None, *, speed: float | None = None,
                  accel: float | None = None) -> Receipt:
        """Joint move to the IK goal; path shape (lines, constraints) belongs to the planner."""
        refusal = self._admit(gripper)
        if refusal is not None:
            return refusal
        state = self.read()
        target = _matrix(T_world_control, 'target')
        return self._run(self._line(target, state)[-1:], state, gripper, target_pose=target,
                         speed=speed, accel=accel)

    def move_line(self, T_world_control, gripper: float | None = None, *, speed: float | None = None,
                  accel: float | None = None) -> Receipt:
        """The control point moves along the straight line to the target (orientation slerped).

        For the last centimetres in and out of a grasp or an insertion, where a joint-space
        move would sweep sideways. The joints follow IK samples every 1 cm / 0.05 rad on one
        branch; the path is checked, not planned around obstacles."""
        return self.move_path([T_world_control], gripper, speed=speed, accel=accel)

    def move_path(self, poses, gripper: float | None = None, *, speed: float | None = None,
                  accel: float | None = None) -> Receipt:
        """Straight segments through control poses in order (``move_line`` chained), one motion."""
        refusal = self._admit(gripper)
        if refusal is not None:
            return refusal
        poses = [_matrix(pose, 'path pose') for pose in poses]
        if not poses:
            raise Rejected('a path needs at least one pose')
        state = self.read()
        waypoints, start, seed = [], state.T_world_control, state.q
        lengths = []
        for pose in poses:
            segment = self._line(pose, state, start=start, seed=seed, segment_lengths=lengths)
            waypoints.extend(segment)
            start, seed = pose, segment[-1]
        return self._run(np.stack(waypoints), state, gripper, target_pose=poses[-1], speed=speed,
                         accel=accel, straight=True, segment_lengths=lengths)

    def nudge(self, delta_m=(0.0, 0.0, 0.0), rotate_rad=(0.0, 0.0, 0.0), *, frame: str = 'world',
              gripper: float | None = None, speed: float | None = None, accel: float | None = None) -> Receipt:
        """Shift the control point from where it is now, in a straight line.

        ``delta_m`` is a translation and ``rotate_rad`` an axis-angle rotation about the control
        point, both in ``frame``: ``world`` or ``tool`` (the control frame's own axes)."""
        delta = np.asarray(delta_m, float).ravel()
        rotate = np.asarray(rotate_rad, float).ravel()
        if delta.shape != (3,) or rotate.shape != (3,) or not np.all(np.isfinite(np.r_[delta, rotate])):
            raise Rejected('nudge needs three finite translation and three rotation values')
        if frame not in ('world', 'tool'):
            raise Rejected("nudge frame must be 'world' or 'tool'")
        current = np.asarray(self.read().T_world_control, float)
        target = current.copy()
        axes = current[:3, :3] if frame == 'tool' else np.eye(3)
        target[:3, 3] = current[:3, 3] + axes @ delta
        target[:3, :3] = rotvec_to_matrix(axes @ rotate) @ current[:3, :3]
        return self.move_line(target, gripper, speed=speed, accel=accel)

    def hold(self, gripper: float | None = None, *, wait: bool = True, force: float | None = None) -> Receipt:
        """Gripper in place; ``wait=False`` sends the command and returns without waiting for it.
        ``force`` sets the grip force for this command (e.g. to clamp a held tool firmly)."""
        if force is not None and not (isinstance(force, (int, float)) and math.isfinite(force) and force > 0):
            raise Rejected('gripper force must be a positive number')
        refusal = self._admit(gripper, arm=False)
        if refusal is not None:
            return refusal
        return self._run([], self.read(), gripper, gripper_wait=wait, gripper_force=force)

    def reachable(self, targets, *, line: bool = False, start=None) -> list[dict]:
        """Check several control-pose targets at once; nothing moves.

        Each entry is what ``move_pose`` (or ``move_line`` with ``line``) would decide from
        ``start`` (joints; ``'queue'``: where the queued actions leave the arm; default: the arm
        now): ``ok``, ``why`` (the refusal when not),
        ``joints``, ``joint_jump_rad`` and ``limit_margin_rad`` (distance from the nearest joint
        limit at the goal, larger is safer). Works on a read-only station."""
        state = self.read()
        if isinstance(start, str):
            if start != 'queue':
                raise Rejected("start is joints, None (now) or 'queue' (where queued actions end)")
            start = None if self.actions is None else self.actions.planned_end()
        seed = np.asarray(state.q if start is None else start, float).ravel()
        if seed.shape != state.q.shape or not np.all(np.isfinite(seed)):
            raise Rejected(f'start must be {state.q.size} finite joints')
        start_pose = np.asarray(self.control_pose(seed), float) if start is not None else state.T_world_control
        bounds = self.joint_limits()
        lower, upper = np.asarray(bounds['lower'], float), np.asarray(bounds['upper'], float)
        results = []
        for target in targets:
            entry = {'ok': False, 'why': None, 'joints': None, 'joint_jump_rad': None, 'limit_margin_rad': None}
            try:
                target = _matrix(target, 'target')
                samples = self._line(target, state, start=start_pose, seed=seed)
                goal = samples[-1]
                entry['joints'] = goal.tolist()
                entry['joint_jump_rad'] = float(np.max(np.abs(goal - seed)))
                entry['limit_margin_rad'] = float(np.min(np.minimum(goal - lower, upper - goal)))
                self.check_joint_path([seed, *samples] if line else [seed, goal])
                entry['ok'] = True
            except (Rejected, SafetyViolation, ValueError) as exc:
                entry['why'] = str(exc)
            results.append(entry)
        return results

    def home(self, gripper: float | None = None, *, speed: float | None = None,
             accel: float | None = None) -> Receipt:
        """Return to ``agent.home_joints_rad`` along a planned collision-free path.

        Homing starts from wherever the last task left the arm, so it never falls back to an
        unplanned joint interpolation: without configured obstacles (``robot.limits.obstacles``)
        it is refused and nothing moves.
        """
        if self.home_joints is None:
            raise Rejected('no home pose is configured (agent.home_joints_rad)')
        if getattr(self.robot, 'collision', None) is None:
            raise Rejected('homing needs a collision-free plan; configure robot.limits.obstacles')
        # Homing follows manual handling (a drag drops the arm out of commanded mode), so
        # control is re-asserted first, as prepare() does.
        self._prepared = False
        return self.move_joints(self.home_joints, gripper, speed=speed, accel=accel)

    # ------------------------------------------------------------- servo
    def servo_start(self, rate_hz: float = 100.0, max_speed_rad_s: float | None = None,
                    hold_timeout_s: float = 0.2, response: str = 'planned',
                    max_accel_rad_s2: float | None = None, mode: str = 'position',
                    max_jerk_rad_s3: float = 30., contact_stop: bool | None = None,
                    contact_min_threshold_nm=None) -> dict:
        """Start streaming toward client targets (``servo_target``) at ``rate_hz``.

        Joint speed is capped at ``max_speed_rad_s`` (default: the station's motion profile
        speed). A client may ask for more, up to the robot's own ``limits.max_velocity``:
        the planned-move profile paces station motions, not a streaming client's control
        loop. Targets older than ``hold_timeout_s`` make the stream hold still. Other motion
        commands are refused until ``servo_stop``.

        ``response='direct'`` asks a backend that supports it (``set_servo_response``) to follow
        each streamed command at once instead of planning toward it, for the session only; it
        requires ``max_accel_rad_s2`` so the stream itself is smooth.

        ``contact_stop`` ends the session (reason ``contact_detected``) when the arm meets
        resistance, on a station with a contact calibration. By default planned position streams
        (jogging) are watched, and direct or velocity streams are not: the thresholds come from
        slow motion, and fast accelerations alone can exceed them.

        ``contact_min_threshold_nm`` (one N·m value per joint, opt-in) raises/lowers the contact
        stop line for this session only, clamped to ``agent.contact_options.policy_max_threshold_nm``;
        the station's configured thresholds are restored when the session ends. It needs a
        watched session (planned position stream with contact_stop not False) and a configured
        policy maximum.
        """
        from .servo import NativeVelocitySession, ServoSession, VelocityServoSession

        if mode not in ('position', 'velocity', 'native'):
            raise Rejected('servo mode must be position, velocity or native')
        if mode != 'position' and max_accel_rad_s2 is None:
            raise Rejected(f'{mode} mode needs max_accel_rad_s2')
        if response not in ('planned', 'direct'):
            raise Rejected("response must be 'planned' or 'direct'")
        if response == 'direct' and not callable(getattr(self.robot, 'set_servo_response', None)):
            raise Rejected('this robot has no direct servo response')
        if response == 'direct' and max_accel_rad_s2 is None:
            raise Rejected('a direct servo response needs max_accel_rad_s2')
        if contact_stop and self.contact_model is None:
            raise Rejected('contact_stop needs agent.contact_calibration on this station')
        refusal = self._admit()
        if refusal is not None:
            raise Rejected(f'station blocked: {refusal.reason}')
        self._prepare()
        self._abort.clear()
        speed = self.speed if max_speed_rad_s is None else float(max_speed_rad_s)
        guard = getattr(self.robot, 'guard', None)
        ceiling = self.speed if guard is None else float(np.min(guard.limits.max_velocity))
        factory, extra = ServoSession, {}
        if mode != 'position':
            limits = self.joint_limits()
            if self.physical and limits['lower'] is None:
                raise Rejected(f'{mode} mode requires configured joint limits on hardware')
            factory = VelocityServoSession if mode == 'velocity' else NativeVelocitySession
            margin = limits['margin_rad']
            extra = {'max_jerk_rad_s3': max_jerk_rad_s3,
                     'lower': None if limits['lower'] is None else limits['lower'] + margin,
                     'upper': None if limits['upper'] is None else limits['upper'] - margin}
        session = factory(self.robot, rate_hz=rate_hz, max_speed_rad_s=min(speed, ceiling),
                               hold_timeout_s=hold_timeout_s, abort=self._abort,
                               stream_limits=getattr(self.robot, 'stream_limits', None),
                               response=response, max_accel_rad_s2=max_accel_rad_s2, **extra)
        watch = self.contact_model is not None and (
            contact_stop if contact_stop is not None else mode == 'position' and response == 'planned')
        request = None
        if contact_min_threshold_nm is not None:
            if self.contact_model is None:
                raise Rejected('contact_min_threshold_nm needs agent.contact_calibration on this station')
            if not watch:
                raise Rejected('contact_min_threshold_nm needs a watched contact session '
                               '(contact_stop is off for this stream)')
            if self._contact_policy_max_nm is None:
                raise Rejected('contact_min_threshold_nm needs '
                               'agent.contact_options.policy_max_threshold_nm on this station')
            request = np.asarray(contact_min_threshold_nm, float).ravel()
            if (request.shape != self.contact_model.thresholds.shape or not np.isfinite(request).all()
                    or np.any(request < 0)):
                raise Rejected(f'contact_min_threshold_nm must be one non-negative number per joint '
                               f'({self.contact_model.thresholds.shape[0]} values)')
        monitor = self._watch_servo(session, request) if watch else None
        try:
            session.start()
        except BaseException:
            self._end_servo_watch(None)
            raise
        self._servo = session
        active_thresholds = None if not watch else session.contact_thresholds_nm
        _log.info('servo: started at %.0f Hz, max %.2f rad/s, %s response%s', 1.0 / session.dt,
                  session.max_step / session.dt, response,
                  '' if active_thresholds is None else
                  f'; contact thresholds {np.round(active_thresholds, 3).tolist()} Nm'
                  + (' (policy override clamped)' if request is not None else ''))
        return {'active': True, 'mode': mode, 'rate_hz': round(1.0 / session.dt, 3),
                'max_speed_rad_s': round(session.max_step / session.dt, 4),
                'max_accel_rad_s2': max_accel_rad_s2, 'response': response,
                'contact_stop': monitor is not None and monitor.active,
                'contact_thresholds_nm': active_thresholds,
                'hold_timeout_s': session.hold_timeout_s}

    def servo_observe(self, camera: str, marker: dict | None = None, stamp: float | None = None) -> dict:
        """RGB plus capture-time FK/Jacobian; no guessed timestamp or depth RPC.

        With ``marker={'dictionary': 'DICT_4X4_50', 'id': 0}`` the ArUco corners are
        detected here and returned as ``corners`` (``None`` if not visible) instead of
        the RGB image, so a fast servo loop does not ship a full frame per tick.
        With ``stamp`` (a frame's ``capture_t`` the caller already holds, e.g. read from
        the shared-memory image channel) no image is taken or returned: only the
        capture-time pose, Jacobian and an observation token for that stamp.
        """
        from .servo import VelocityServoSession

        session = self._servo
        if not isinstance(session, VelocityServoSession) or not session.active:
            raise Rejected('servo_observe requires an active velocity session')
        if self.cameras is None or camera not in self.cameras.names:
            raise Rejected('unknown servo camera')
        calibration = self.calibrations.get(camera)
        if calibration is None or calibration.tcp_camera is None:
            raise Rejected('servo camera must have eye-in-hand calibration')
        if stamp is not None and marker is not None:
            raise Rejected('servo_observe takes marker or stamp, not both')
        finder = None if marker is None else self._marker_finder(marker)
        frame = None
        if stamp is None:
            frame = self.cameras[camera].snapshot(depth=False)
            if frame is None or frame.rgb is None:
                return {'ready': False, 'reason': 'no_image'}
            stamp = (frame.meta.get('color') or {}).get('capture_t')
        if stamp is None or not np.isfinite(stamp):
            return {'ready': False, 'reason': 'capture_clock_unavailable'}
        stamp = float(stamp)
        if not 0 <= time.perf_counter() - stamp <= session.hold_timeout_s:
            return {'ready': False, 'reason': 'stale_image'}
        joints = session.state_at(stamp, wait_s=2 * session.dt)
        if joints is None:
            return {'ready': False, 'reason': 'history_unavailable'}
        control = self.control_pose(joints)
        control_camera = invert_transform(self.T_tcp_control) @ np.asarray(calibration.tcp_camera, float)
        world_camera = control @ control_camera
        jacobian = self.jacobian(joints)
        offset = control[:3, :3] @ control_camera[:3, 3]
        cross = np.cross(offset, np.eye(3)).T
        rotation = world_camera[:3, :3].T
        camera_jacobian = np.vstack((rotation @ (jacobian[:3] - cross @ jacobian[3:]),
                                     rotation @ jacobian[3:]))
        observation = session.observe(stamp)
        if observation is None:
            return {'ready': False, 'reason': 'duplicate_image'}
        q_stop, stop_s = session.stopping_point()
        result = {'ready': True, 'observation': observation, 't': stamp,
                  'q': joints, 'T_world_control': control, 'T_world_optical': world_camera,
                  'camera_jacobian': camera_jacobian, 'alignment': 'host_capture_interpolated',
                  'q_stop': q_stop, 'stop_s': stop_s}
        if frame is None:
            pass
        elif finder is None:
            result['rgb'] = frame.rgb
        else:
            began = time.perf_counter()
            result['corners'] = finder(frame.rgb)
            result['detect_ms'] = (time.perf_counter() - began) * 1000.
        result['age_s'] = time.perf_counter() - stamp
        return result

    def _marker_finder(self, marker: dict):
        """Cached ``rgb -> 4x2 corners | None`` for one ArUco dictionary and id."""
        if not isinstance(marker, dict):
            raise Rejected('marker must be {"dictionary": ..., "id": ...}')
        key = (str(marker.get('dictionary', 'DICT_4X4_50')), int(marker.get('id', 0)))
        finders = self.__dict__.setdefault('_marker_finders', {})
        if key not in finders:
            import cv2

            dictionary_id = getattr(cv2.aruco, key[0], None)
            if dictionary_id is None or not key[0].startswith('DICT_'):
                raise Rejected(f'unknown ArUco dictionary {key[0]!r}')
            parameters = cv2.aruco.DetectorParameters()
            parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            detector = cv2.aruco.ArucoDetector(
                cv2.aruco.getPredefinedDictionary(dictionary_id), parameters)

            def find(rgb, detector=detector, wanted=key[1]):
                corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
                if ids is None:
                    return None
                chosen = [c.reshape(4, 2) for c, i in zip(corners, ids.reshape(-1)) if i == wanted]
                if not chosen:
                    return None
                return max(chosen, key=lambda c: cv2.contourArea(c.astype(np.float32))).astype(float)
            finders[key] = find
        return finders[key]

    def servo_velocity(self, velocity, observation: str) -> dict:
        """Update a velocity reference using one fresh, unconsumed observation."""
        from .servo import VelocityServoSession

        session = self._servo
        if not isinstance(session, VelocityServoSession) or not session.active:
            raise Rejected('servo_velocity requires an active velocity session'
                           + (f': {session.reason}' if session is not None and session.reason else ''))
        if self._contact_block is not None and np.shape(velocity) == session.commanded.shape:
            here = np.asarray(self.control_pose(session.commanded), float)[:3, 3]
            ahead = self.jacobian(session.commanded)[:3] @ np.asarray(velocity, float)
            self._check_contact_block(here, here + ahead, streaming=True)
        try:
            session.command(velocity, observation)
        except ValueError as exc:
            raise Rejected(str(exc)) from exc
        self.last_command_at = time.monotonic()
        return {'active': session.active, 'holding': session.holding, 'targets': session.targets}

    def servo_target(self, joints=None, T_world_control=None, gripper: float | None = None) -> dict:
        """Set the newest target (joints, or a control pose solved from the current target) and
        return a compact state: joints, control position, gripper width, tracking and status."""
        self.last_command_at = time.monotonic()
        session = self._servo
        if session is None or not session.active:
            reason = 'no servo session' if session is None else f'servo session ended: {session.reason}'
            raise Rejected(reason)
        from .servo import VelocityServoSession
        if isinstance(session, VelocityServoSession):
            raise Rejected('velocity session requires servo_velocity, not servo_target')
        if (joints is None) == (T_world_control is None):
            raise Rejected('give joints or T_world_control')
        if joints is None:
            inner = getattr(self.robot, 'inner', self.robot)
            if not getattr(inner, 'ik_while_streaming', True):
                raise Rejected(
                    'this backend cannot solve IK while servo is streaming: the controller '
                    'call blocks for minutes. Solve the pose first (station.solve) and send joints')
            joints = self.solve(_matrix(T_world_control, 'target'), seed=session.target)
        joints = np.asarray(joints, float).ravel()
        if self._contact_block is not None and joints.shape == session.commanded.shape:
            self._check_contact_block(np.asarray(self.read().T_world_control, float)[:3, 3],
                                      np.asarray(self.control_pose(joints), float)[:3, 3], streaming=True)
        try:
            self.check_joint_path([session.commanded, joints])
        except Rejected as exc:
            _log.info('servo: target refused (%s); the stream keeps its previous target', exc)
            raise
        session.set_target(joints)
        if gripper is not None and self.gripper is not None:
            opening = float(np.clip(gripper, 0.0, 1.0))
            if self.gripper_command is None or abs(opening - self.gripper_command) >= 1e-3:
                self._check_gripper()
                self.gripper.move(self._width(opening), wait=False)
                self.gripper_command = opening
        sample = self.robot.state()
        q = np.asarray(sample.q, float)
        width, _ = self._gripper_reading(sample)
        return {'t': float(sample.t), 'q': np.round(q, 5).tolist(),
                'position_m': np.round(self._control_from_tcp(sample.tcp)[:3, 3], 5).tolist(),
                'gripper_width_m': None if width is None else round(float(width), 5),
                'tracking_rad': round(float(np.max(np.abs(session.commanded - q))), 5),
                'holding': session.holding, 'active': session.active}

    def servo_stop(self) -> dict:
        """End the servo session; returns its report and the observed stillness."""
        self.last_command_at = time.monotonic()
        session, self._servo = self._servo, None
        if session is None:
            return {'active': False, 'reason': 'no servo session'}
        session.stop()
        still = False if session.active else self.stationary()
        self._end_servo_watch(session)
        if session.active:
            self._servo = session
            self.blocked = 'servo_stop_timeout'
        if session.reason != 'stopped' and still is not True and self.blocked is None:
            self.blocked = f'servo_{session.reason}'
        _log.info('servo: stopped (%s%s), %d targets, still=%s', session.reason,
                  f': {session.error}' if session.error else '', session.targets, still)
        return {**session.summary(), 'stop_confirmed': still, 'blocked': self.blocked}

    def stop(self) -> dict:
        """Best-effort software stop plus observed stillness; never a certified E-stop.

        Queued actions are dropped and the running one interrupted."""
        if self.actions is not None:
            self.actions.stop()
        self._abort.set()
        command_ok, error = None, None
        if self.execute:
            try:
                command_ok = bool(self.robot.stop_motion())
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        still = self.stationary()
        return {'status': 'confirmed_idle' if still else 'unknown', 'command_ok': command_ok,
                'error': error, 'stop_motion_kind': self.robot.capabilities.stop_motion_kind,
                'physical_stop_guaranteed': False}
