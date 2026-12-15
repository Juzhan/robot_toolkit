"""Universal Robots adapter (UR3/UR5/UR10, CB3 and e-Series) via ``ur_rtde``.

The same class is used for real hardware and for dry runs (``mock=True``), so
teaching / replay / collection code never branches on the robot.
"""

from __future__ import annotations

import importlib.util
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.conventions import RobotSpec
from ..core.mathutils import matrix_to_rotvec, rotvec_to_matrix
from ..errors import ConfigurationError, ConnectionFailed, NotSupported, RobotUnavailable
from .base import Capabilities, RobotBackend, RobotState
from .mock import MockRobot


@dataclass
class UrRtdeConfig:
    ip: str = '192.168.1.10'
    frequency: float = 125.0
    home_joints: list = field(default_factory=lambda: [0.0, -1.5708, 1.5708,
                                                       -1.5708, -1.5708, 0.0])
    payload_kg: float = 0.0
    payload_cog: list = field(default_factory=lambda: [0.0, 0.0, 0.06])
    tcp_offset: list = field(default_factory=lambda: [0.0] * 6)
    # Forward kinematics runs on the URDF chain because the controller exposes no host-side
    # FK; leave it empty and ``forward_kinematics`` keeps raising ``NotSupported``.
    urdf_path: str = ''
    fk_base_link: str = 'base_link_inertia'
    servo_lookahead: float = 0.1
    servo_gain: int = 300
    # Use RTDEControlInterface.initPeriod()/waitPeriod() for a stable 125 Hz
    # stream.  The proven Mac deployment keeps the host clock on macOS because
    # ur_rtde 1.6.5 implements waitPeriod relatively there; Windows/Linux use
    # the controller-side period.
    use_sdk_period: bool = True
    approach_speed: float = 0.4
    approach_accel: float = 0.8
    max_joint_speed: float = 1.0
    freedrive_axes: list = field(default_factory=lambda: [1, 1, 1, 1, 1, 1])
    # IK source: 'controller' (getInverseKinematics over RTDE), 'drake' (host IK on
    # ``urdf_path``, requires pydrake) or 'auto' (Drake when pydrake and the URDF are
    # present, otherwise the controller). Only a host IK can solve while servoJ streams,
    # which streamed pose targets (the browser console's pose mode) need.
    ik_backend: str = 'controller'
    # Where pydrake cannot be installed (Windows), 'drake'/'auto' use a Drake IK service at
    # this ``host:port`` instead (``python -m robot_toolkit.robot.ik_service`` in WSL/Linux).
    ik_service: str = ''
    # Host IK accepts any solution within these bounds and keeps the one nearest the seed, so a
    # stream seeded with its previous target tracks at the bound: 5 mm / 0.05 rad left ~5 mm and
    # 2.3 deg of steady error on a 1 mm-step line; 0.5 mm / 0.005 rad cost no extra solve time.
    ik_position_tolerance_m: float = 0.0005
    ik_rotation_tolerance_rad: float = 0.005
    mock: bool = False


UR_JOINT_NAMES = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
                  'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')


class _TcpIK:
    """Host IK for TCP poses: removes ``tcp_offset`` and solves the URDF ``tool0`` frame.

    ``solve(pose, seed)`` takes the controller's TCP ``[x, y, z, rx, ry, rz]`` in the base
    frame (``fk_base_link``), matching ``forward_kinematics``, and returns six joints or ``[]``.
    """

    def __init__(self, solver, tcp_offset):
        self.solver = solver
        offset = np.asarray(tcp_offset, float).reshape(6)
        T = np.eye(4)
        T[:3, :3] = rotvec_to_matrix(offset[3:])
        T[:3, 3] = offset[:3]
        self._tool0_from_tcp = np.linalg.inv(T)

    def _tool0_pose(self, pose):
        pose = np.asarray(pose, float).reshape(6)
        T = np.eye(4)
        T[:3, :3] = rotvec_to_matrix(pose[3:])
        T[:3, 3] = pose[:3]
        T = T @ self._tool0_from_tcp
        return np.r_[T[:3, 3], matrix_to_rotvec(T[:3, :3])]

    def solve(self, pose, seed=None):
        return self.solver.solve(self._tool0_pose(pose), seed=seed)

    def warmup(self, pose, seed=None) -> bool:
        try:
            self.solve(pose, seed=seed)
            return True
        except Exception:
            return False


class UrRtdeRobot(RobotBackend):
    @property
    def ik_while_streaming(self) -> bool:
        # The controller serialises RTDE script calls behind ``servoJ``: on CB3 a
        # getInverseKinematics issued mid-stream blocked for the 300 s script timeout
        # and returned nothing (measured 301 s). A host IK never touches the controller.
        return self._ik_solver is not None

    def __init__(self, config: UrRtdeConfig | None = None, spec: RobotSpec | None = None,
                 mock: bool | None = None):
        spec = spec or RobotSpec.ur5e()
        self.config = config or UrRtdeConfig()
        self.mock = bool(self.config.mock if mock is None else mock)
        super().__init__(spec, Capabilities(servo_j=True, servo_l=True, move_j=True,
                                            move_l=True,
                                            inverse_kinematics=not self.mock,
                                            freedrive=True, gripper=False,
                                            servo_j_kind='simulation' if self.mock else 'native_servo',
                                            servo_j_timing='simulation_step' if self.mock else 'controller_dt',
                                            stop_motion_kind='no_op' if self.mock else 'vendor_servo_stop'))
        self.control = None
        self.receive = None
        self._mock_robot = MockRobot(spec, home=self.config.home_joints,
                                     max_velocity=self.config.max_joint_speed,
                                     forward_kinematics=lambda q: np.zeros(6)) if self.mock else None
        self._freedrive = False
        self._speeding = False
        self._t0 = time.monotonic()
        if not self.mock:
            self._attach_host_ik()

    def _attach_host_ik(self) -> None:
        """Attach the Drake host IK selected by ``ik_backend`` (see ``UrRtdeConfig``)."""
        backend = str(self.config.ik_backend or 'controller').lower()
        if backend not in ('controller', 'drake', 'auto'):
            raise ConfigurationError(
                f"ur_rtde ik_backend must be 'controller', 'drake' or 'auto', got {backend!r}")
        if backend == 'controller':
            return
        try:
            have_drake = importlib.util.find_spec('pydrake') is not None
        except Exception:
            have_drake = False
        urdf = self._urdf_file()
        service = str(self.config.ik_service or '').strip()
        if not have_drake and service and urdf is not None:
            from .ik_service import RemoteIK

            solver = RemoteIK(service, urdf, target_link_name='tool0', joint_names=list(UR_JOINT_NAMES),
                              base_link=self.config.fk_base_link,
                              position_tolerance=self.config.ik_position_tolerance_m,
                              rotation_tolerance=self.config.ik_rotation_tolerance_rad)
            try:
                solver.connect()
            except Exception as exc:
                if backend == 'drake':
                    raise ConfigurationError(f'ur_rtde IK service {service} unavailable: {exc}') from exc
                print(f'ur_rtde: IK service {service} unavailable ({exc}); using the controller IK',
                      flush=True)
                return
            self.set_inverse_kinematics(_TcpIK(solver, self.config.tcp_offset))
            return
        if backend == 'auto' and (not have_drake or urdf is None):
            return
        if not have_drake:
            raise ConfigurationError('ur_rtde ik_backend="drake" but pydrake is not installed')
        if urdf is None:
            raise ConfigurationError('ur_rtde ik_backend="drake" needs robot.options.urdf_path')
        from .drake_ik import DrakeIK

        self.set_inverse_kinematics(_TcpIK(
            DrakeIK(urdf, target_link_name='tool0', joint_names=list(UR_JOINT_NAMES),
                    base_link=self.config.fk_base_link,
                    position_tolerance=self.config.ik_position_tolerance_m,
                    rotation_tolerance=self.config.ik_rotation_tolerance_rad),
            self.config.tcp_offset))

    def _urdf_file(self) -> Path | None:
        configured = str(self.config.urdf_path or '').strip()
        if not configured:
            return None
        candidate = Path(configured)
        if not candidate.is_absolute():
            package = Path(__file__).resolve().parents[1]
            for option in (candidate, package.parent / candidate, package / candidate):
                if option.is_file():
                    return option
        return candidate if candidate.is_file() else None

    # ------------------------------------------------------------------ link
    def connect_read_only(self):
        """RTDE receive only: no control script, so the pendant keeps Freedrive and motion is impossible."""
        return self.connect(with_control=False)

    def connect(self, with_control: bool = True):
        if self.mock:
            self._connected = True
            return self
        if with_control and not self.restart_control():
            raise ConnectionFailed(f'RTDE control 连接失败：{self.config.ip}，请检查网线和机器人 IP')
        import rtde_receive
        self.receive = rtde_receive.RTDEReceiveInterface(self.config.ip, self.config.frequency)
        if not self.receive.isConnected():
            raise ConnectionFailed(f'RTDE receive 未连接：{self.config.ip}')
        self._connected = True
        return self

    def restart_control(self) -> bool:
        if self.mock:
            return True
        import rtde_control
        if self.control is not None:
            try:
                # Ending the script also ends an armed watchdog; a bare disconnect lets it trip.
                self.control.stopScript()
            except Exception:
                pass
            try:
                self.control.disconnect()
            except Exception:
                pass
            self.control = None
        for _ in range(3):
            try:
                control = rtde_control.RTDEControlInterface(self.config.ip, self.config.frequency)
                if control.isConnected():
                    self.control = control
                    self._speeding = False
                    if self.config.payload_kg:
                        control.setPayload(float(self.config.payload_kg), list(self.config.payload_cog))
                    if any(abs(value) > 1e-9 for value in self.config.tcp_offset):
                        control.setTcp(list(self.config.tcp_offset))
                    return True
                control.disconnect()
            except Exception:
                # Transient right after a protective stop / e-stop.
                pass
            time.sleep(1.5)
        return False

    def disconnect(self):
        if self.mock:
            self._connected = False
            return
        for interface in (self.control, self.receive):
            if interface is not None:
                try:
                    interface.disconnect()
                except Exception:
                    pass
        self.control = None
        self.receive = None
        self._connected = False

    # ------------------------------------------------------------ kinematics
    def _fk_chain(self):
        """Cached URDF chain rooted at ``fk_base_link`` (the controller's base frame)."""
        chain = self.__dict__.get('_fk_chain_cache')
        if chain is not None:
            return chain
        configured = str(self.config.urdf_path or '').strip()
        if not configured:
            raise NotSupported(
                'UR forward kinematics needs robot.options.urdf_path '
                '(e.g. robot_toolkit/assets/ur5_assets/generated/ur5.urdf)')
        from ..core.collision import UrdfChain
        candidate = self._urdf_file() or Path(configured)
        chain = UrdfChain(candidate, base_link=self.config.fk_base_link)
        self._fk_chain_cache = chain
        return chain

    def forward_kinematics(self, joints):
        """Base-to-TCP ``[metres, rotation vector]`` from the URDF chain.

        ``tool0`` is the URDF frame sitting on the tool flange; the configured
        ``tcp_offset`` is applied on top of it exactly as the controller does.
        """
        if self.mock:
            return self._mock_robot.forward_kinematics(joints)
        q = np.asarray(joints, float)
        if q.shape != (self.dof,) or not np.isfinite(q).all():
            raise ValueError('invalid joint vector for FK')
        T = np.asarray(self._fk_chain().link_poses(q)['tool0'], float).copy()
        offset = np.asarray(self.config.tcp_offset, float)
        if np.any(np.abs(offset[:3]) > 1e-9):
            T[:3, 3] += T[:3, :3] @ offset[:3]
        if np.any(np.abs(offset[3:]) > 1e-9):
            T[:3, :3] = T[:3, :3] @ rotvec_to_matrix(offset[3:])
        return np.r_[T[:3, 3], matrix_to_rotvec(T[:3, :3])]

    # ----------------------------------------------------------------- state
    def state(self) -> RobotState:
        if self.mock:
            sample = self._mock_robot.state()
            sample.t = time.monotonic() - self._t0
            return sample
        if self.receive is None:
            raise RobotUnavailable('RTDE receive interface is not connected')
        joints = np.asarray(self.receive.getActualQ(), dtype=float)
        qd = np.asarray(self.receive.getActualQd(), dtype=float)
        tcp = np.asarray(self.receive.getActualTCPPose(), dtype=float)
        try:
            timestamp = float(self.receive.getTimestamp())
            timestamp_clock = 'controller'
        except Exception:
            timestamp = time.monotonic() - self._t0
            timestamp_clock = 'host_elapsed'
        return RobotState(t=timestamp, q=joints, qd=qd, tcp=tcp,
                          protective_stop=bool(self.receive.isProtectiveStopped()),
                          connected=self.connected, timestamp_clock=timestamp_clock,
                          protective_stop_known=True,
                          sources={'q': 'controller', 'qd': 'controller', 'tcp': 'controller',
                                   'protective_stop': 'controller'})

    def protective_stop(self) -> bool:
        if self.mock:
            return False
        try:
            return bool(self.receive.isProtectiveStopped()) or bool(
                self.receive.isEmergencyStopped())
        except Exception:
            return True

    def joints_within_safety(self, joints) -> bool:
        if self.mock or self.control is None:
            return bool(np.all(np.isfinite(np.asarray(joints, dtype=float))))
        try:
            return bool(self.control.isJointsWithinSafetyLimits(
                list(map(float, joints))))
        except Exception as exc:
            # Unknown safety state must fail closed, not look like a green light.
            raise RobotUnavailable(f'机器人安全查询失败：{exc}') from exc

    def speed_scaling(self):
        """Teach-pendant speed slider (0..1); ``None`` when it cannot be read.

        The controller keeps accepting ``moveJ``/``servoJ`` at a zero slider and
        simply does not move, so a missing reading must not be treated as zero.
        """
        if self.mock or self.receive is None:
            return None
        try:
            return float(self.receive.getSpeedScaling())
        except Exception:
            return None

    def _require_speed_slider(self) -> None:
        scaling = self.speed_scaling()
        if scaling is not None and scaling <= 1e-6:
            raise RobotUnavailable(
                f'示教器速度标度为 0（speed_scaling={scaling:g}）：控制器会接受指令但机器人不动，'
                '请把示教器速度滑块调高后再发送运动指令')

    @property
    def stream_limits(self):
        """Windows timer granularity trips the default 40 ms send gap on its own.

        A 100 Hz stream from CPython on Windows is scheduled in ~15.6 ms slices, and an
        IK solve or garbage-collection pause on the serving process adds to it, so the
        gap between servoJ commands occasionally exceeds the generic limit.
        """
        from ..control.stream import StreamLimits
        if platform.system() == 'Windows':
            return StreamLimits(max_servo_gap_s=0.12, stale_state_s=0.2)
        return StreamLimits()

    # ------------------------------------------------------ realtime period
    def init_period(self):
        """Start the RTDE real-time period on Windows/Linux.

        macOS is deliberately excluded: the ur_rtde version used on the real
        robot implements ``waitPeriod`` relatively there, which caused drift in
        the 125 Hz loop.  The host-clock fallback is the tested Mac branch.
        """
        if (self.mock or not self.config.use_sdk_period or self.control is None
                or platform.system() == 'Darwin'):
            return None
        try:
            return float(self.control.initPeriod())
        except Exception:
            return None

    def wait_period(self, started) -> bool:
        if self.mock or started is None or self.control is None:
            return False
        try:
            self.control.waitPeriod(float(started))
            return True
        except Exception:
            return False

    def telemetry(self) -> dict:
        """Read-only controller targets used by control/quality diagnostics."""
        if self.mock:
            q = getattr(self._mock_robot, 'state')().extra.get('target')
            return {'controller_target_q': None if q is None else np.asarray(q).tolist(),
                    'controller_target_qd': [0.0] * self.dof,
                    'speed_scaling': 1.0, 'target_speed_fraction': 1.0}
        if self.receive is None:
            return {}
        values = {}
        for key, getter in (
                ('controller_target_q', 'getTargetQ'),
                ('controller_target_qd', 'getTargetQd'),
                ('speed_scaling', 'getSpeedScaling'),
                ('target_speed_fraction', 'getTargetSpeedFraction')):
            try:
                value = getattr(self.receive, getter)()
                values[key] = (float(value) if np.isscalar(value)
                               else np.asarray(value, dtype=float).tolist())
            except Exception:
                values[key] = None
        return values

    # ---------------------------------------------------------------- motion
    def servo_j(self, joints, dt: float) -> bool:
        if self.mock:
            return self._mock_robot.servo_j(joints, dt)
        if self.control is None:
            raise RobotUnavailable('RTDE control interface is not connected')
        self._require_speed_slider()
        return bool(self.control.servoJ(list(map(float, joints)), 0.0, 0.0, float(dt),
                                       float(self.config.servo_lookahead),
                                       float(self.config.servo_gain)))

    def speed_j(self, velocity, acceleration: float) -> bool:
        """Native joint velocity: the controller integrates it until the next command or speed_stop."""
        if self.mock:
            raise NotSupported('MockRobot has no native joint velocity')
        if self.control is None:
            raise RobotUnavailable('RTDE control interface is not connected')
        self._require_speed_slider()
        self._speeding = True
        # t>0 makes the controller's speed thread block a step instead of busy-looping (C218A1).
        return bool(self.control.speedJ(list(map(float, velocity)), float(acceleration),
                                        1.0 / float(self.config.frequency)))

    def speed_stop(self, deceleration: float = 4.0) -> bool:
        if self.mock or self.control is None:
            return self.mock
        if not self._speeding:
            return True
        try:
            stopped = bool(self.control.speedStop(float(deceleration)))
        except Exception:
            return False
        self._speeding = not stopped
        return stopped

    def arm_watchdog(self, min_frequency: float) -> bool:
        """Controller stops the script when commands arrive slower than this; only a script reload clears it."""
        if self.mock or self.control is None:
            return self.mock
        return bool(self.control.setWatchdog(float(min_frequency)))

    def servo_l(self, pose, dt: float) -> bool:
        if self.mock:
            return self._mock_robot.servo_l(pose, dt)
        if self.control is None:
            raise RobotUnavailable('RTDE control interface is not connected')
        self._require_speed_slider()
        return bool(self.control.servoL(list(map(float, pose)), 0.0, 0.0, float(dt),
                                       float(self.config.servo_lookahead * 0.5),
                                       float(self.config.servo_gain)))

    def move_j(self, joints, speed=None, accel=None, wait=True, rate_hz=125.0,
               timeout=None, abort_event=None) -> bool:
        if self.mock:
            return RobotBackend.move_j(self, joints, speed=speed, accel=accel, wait=wait,
                                       rate_hz=rate_hz, timeout=timeout,
                                       abort_event=abort_event)
        if self.control is None:
            raise RobotUnavailable('RTDE control interface is not connected')
        self._require_speed_slider()
        ok = bool(self.control.moveJ(
            list(map(float, joints)),
            float(speed if speed is not None else self.config.approach_speed),
            float(accel if accel is not None else self.config.approach_accel),
            not wait))
        if not ok or not wait:
            return ok
        return self.wait_until_settled(joints, timeout=timeout or 60.0,
                                       rate_hz=rate_hz, abort_event=abort_event)

    def move_l(self, pose, speed=None, accel=None, wait=True, rate_hz=125.0,
               timeout=None, abort_event=None) -> bool:
        if self.mock:
            raise NotSupported('MockRobot has no Cartesian model')
        if self.control is None:
            raise RobotUnavailable('RTDE control interface is not connected')
        self._require_speed_slider()
        ok = bool(self.control.moveL(
            list(map(float, pose)),
            float(speed if speed is not None else self.config.approach_speed * 0.5),
            float(accel if accel is not None else self.config.approach_accel * 0.5),
            not wait))
        if not ok or not wait:
            return ok
        return self.wait_pose(pose, timeout=timeout or 60.0)

    def stop_motion(self, deceleration: float = 2.0) -> bool:
        if self.mock:
            return True
        if self.control is None:
            return False
        try:
            servo = bool(self.control.servoStop(float(deceleration)))
        except Exception:
            return False
        return self.speed_stop(deceleration) and servo

    def freedrive(self, enabled: bool) -> bool:
        if self.mock:
            self._freedrive = bool(enabled)
            return True
        if self.control is None:
            raise RobotUnavailable('freedrive 需要 RTDE control 连接')
        if enabled:
            ok = False
            if hasattr(self.control, 'freedriveMode'):
                try:
                    ok = bool(self.control.freedriveMode(list(self.config.freedrive_axes)))
                except Exception:
                    ok = False
            if not ok and hasattr(self.control, 'teachMode'):
                try:
                    ok = bool(self.control.teachMode())
                except Exception:
                    ok = False
            if not ok:
                raise RobotUnavailable(
                    '无法进入 Freedrive：确认机器人处于 Remote Control；CB3 需要 teach_mode 支持')
            self._freedrive = True
            return True
        ended = False
        if hasattr(self.control, 'endFreedriveMode'):
            try:
                ended = bool(self.control.endFreedriveMode())
            except Exception:
                ended = False
        if hasattr(self.control, 'endTeachMode'):
            try:
                self.control.endTeachMode()
            except Exception:
                pass
        self._freedrive = False
        return ended

    def freedrive_status(self) -> bool:
        if self.mock:
            return self._freedrive
        try:
            return bool(self.control.getFreedriveStatus())
        except Exception:
            return self._freedrive

    # --------------------------------------------------------------- extras
    def inverse_kinematics(self, pose, seed=None):
        if self._ik_solver is not None:
            return self._ik_solver.solve(pose, seed=seed)
        if self.mock or self.control is None:
            return []
        try:
            if seed is None:
                seed = self.state().q
            joints = self.control.getInverseKinematics(
                list(map(float, pose)), list(map(float, seed)))
            return [float(value) for value in joints] if joints else []
        except Exception:
            return []

    def is_pose_within_safety(self, pose) -> bool:
        if self.mock or self.control is None:
            return True
        try:
            return bool(self.control.isPoseWithinSafetyLimits(list(map(float, pose))))
        except Exception:
            return True
