"""``rtk``: one command line for the toolkit (installed by ``pip install -e .``).

    rtk doctor                         which optional SDKs are installed
    rtk selftest                       offline checks of the core maths
    rtk task --list                    task configs (configs/tasks/*.json)
    rtk task ur5e_calibrate calibrate --yes
    rtk serve ur5e_agent --execute     the robot station over HTTP (--image-channels: shared-memory frames)
    rtk nudge ur5e_agent 0 0 3 --yes   move the control point 3 cm up
    rtk calib-show path/to/calibration.json

``python -m robot_toolkit.cli ...`` is the same. Nothing in ``demo``/``selftest`` touches hardware.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import __version__
from .calibrate import CalibrationStore, estimate_intrinsics, solve_hand_eye
from .calibrate.intrinsics import project_points
from .collect import (CameraSpec, DatasetSchema, EpisodeRecorder, export_manifest)
from .core.conventions import GripperSpec, RobotSpec
from .core.mathutils import (invert_transform, matrix_to_pose, pose_to_matrix,
                             rotvec_to_matrix)
from .gripper import MockGripper, RobotiqConfig
from .robot import MockRobot
from .teleop import CartesianMappingConfig, CartesianTeleop, TeleopCommand

ROOT = Path(__file__).resolve().parents[2]


def _json_default(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if hasattr(value, 'item'):
        return value.item()
    return str(value)


# --------------------------------------------------------------------- helpers
def _random_transform(rng, translation_scale=0.4) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotvec_to_matrix(rng.normal(0.0, 0.6, 3))
    matrix[:3, 3] = rng.uniform(-translation_scale, translation_scale, 3)
    return matrix


def synthetic_hand_eye(mode: str = 'eye_in_hand', samples: int = 12, seed: int = 3):
    rng = np.random.default_rng(seed)
    truth = _random_transform(rng, 0.08)
    truth[:3, 3] = [0.05, -0.03, 0.09]
    base_tcp, cam_target = [], []
    if mode == 'eye_in_hand':
        fixed_target = _random_transform(rng, 0.05)
        fixed_target[:3, 3] = [0.0, 0.0, 0.5]
        for _ in range(samples):
            robot = _random_transform(rng, 0.15)
            robot[:3, 3] += [0.3, 0.0, 0.3]
            base_tcp.append(robot)
            cam_target.append(invert_transform(robot @ truth) @ fixed_target)
    else:
        target_in_tcp = _random_transform(rng, 0.05)
        for _ in range(samples):
            robot = _random_transform(rng, 0.15)
            robot[:3, 3] += [0.3, 0.0, 0.3]
            base_tcp.append(robot)
            cam_target.append(invert_transform(truth) @ robot @ target_in_tcp)
    return solve_hand_eye(mode, base_tcp, cam_target), truth


def synthetic_intrinsics(image_size=(640, 480), views: int = 16, seed: int = 7):
    rng = np.random.default_rng(seed)
    K = np.array([[620.0, 1.5, 322.0], [0.0, 615.0, 238.0], [0.0, 0.0, 1.0]])
    columns, rows, square = 8, 6, 0.025
    grid = np.zeros((columns * rows, 3))
    grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square
    samples = []
    while len(samples) < views:
        rotation = rotvec_to_matrix(rng.normal(0.0, 0.35, 3))
        translation = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.04, 0.04),
                                rng.uniform(0.35, 0.6)])
        points = grid @ rotation.T + translation
        if np.any(points[:, 2] <= 0.1):
            continue
        image = project_points(grid, K, None, rotation, translation)
        if (np.any(image[:, 0] < 5) or np.any(image[:, 0] > image_size[0] - 5) or
                np.any(image[:, 1] < 5) or np.any(image[:, 1] > image_size[1] - 5)):
            continue
        samples.append({'object_points': grid, 'image_points': image})
    return estimate_intrinsics(samples, image_size=image_size), K, samples


def _mock_kinematics():
    scale = 0.1
    offset = np.array([0.3, 0.0, 0.3])

    def forward(joints):
        joints = np.asarray(joints, dtype=float)
        return np.array([offset[0] + scale * joints[0],
                         offset[1] + scale * joints[1],
                         offset[2] + scale * joints[2], 0.0, 0.0, 0.0])

    def inverse(pose):
        pose = np.asarray(pose, dtype=float)
        joints = np.zeros(6)
        joints[:3] = (pose[:3] - offset) / scale
        return joints

    return forward, inverse


# ----------------------------------------------------------------------- info
def cmd_info(args) -> int:
    spec = RobotSpec.ur5e()
    print(f'robot_toolkit {__version__}')
    print(f'contract dim : {spec.dim}')
    print(f'state/action : {spec.state_names}')
    print(f'gripper      : {spec.gripper}')
    print('backends     : mock, ur_rtde, agx_piper, mujoco')
    print('grippers     : mock, robotiq (mock/urscript/urcap_socket/tool_modbus/modbus_rtu), agx')
    print('cameras      : mock, opencv, realsense')
    print('piper_x      :', RobotSpec.piper_x().state_names)
    return 0


#: ``doctor`` groups: (title, pip extra, import names).  The extra is what the
#: user should install to make the whole group available; ``None`` is required.
_DOCTOR_GROUPS = (
    ('核心（必需）', None, ('numpy',)),
    ('标定 / 视觉（ChArUco、质量评估、位姿规划）', 'vision', ('cv2', 'scipy')),
    ('连续运动（auto/ruckig 动作流）', 'control', ('ruckig',)),
    ('网格碰撞检查（obstacles.backend = drake）', 'collision', ('pydrake',)),
    ('UR3/UR5/UR10 真机', 'ur', ('rtde_control', 'rtde_receive')),
    ('Piper / Piper X', 'piper-sdk', ('can', 'pyAgxArm')),
    ('Robotiq Modbus', 'modbus', ('pymodbus',)),
    ('RealSense 深度相机', 'cameras', ('pyrealsense2',)),
    ('Agent HTTP 服务（robot_toolkit.agent.uni）', 'server', ('fastapi', 'uvicorn')),
    ('LeRobot 数据集导出', 'lerobot', ('lerobot',)),
    ('Windows 语音播报（collect.speech）', 'voice', ('comtypes',)),
    ('点云 / 重建', 'reconstruction', ('open3d',)),
    ('MuJoCo 仿真示例', 'sim', ('mujoco',)),
    ('Joy-Con 遥操', 'joycon', ('hid',)),
    ('宿主 IK / 运动规划', 'ik', ('warp', 'robokit')),
    ('测试', 'dev', ('pytest',)),
)


def cmd_doctor(args) -> int:
    print(f'robot_toolkit {__version__}')
    print(f'python        {sys.version.split()[0]}')
    print(f'platform      {platform.system()} {platform.release()} ({platform.machine()})')
    missing = []
    for title, extra, modules in _DOCTOR_GROUPS:
        hint = '' if extra is None else f'    pip install -e ".[{extra}]"'
        print(f'\n{title}{hint}')
        for name in modules:
            try:
                module = importlib.import_module(name)
                version = str(getattr(module, '__version__', 'ok'))
            except Exception as exc:
                version = f'MISSING ({type(exc).__name__})'
                missing.append((name, extra))
            print(f'  {name:14s} {version}')
    print(f'\nrobotiq port  {RobotiqConfig().serial_port}')
    print('piper CAN     Windows agx_cando/0; Linux socketcan/can0; macOS slcan/ttyACM0')
    if missing:
        print(f'\n缺少 {len(missing)} 个可选模块：')
        for name, extra in missing:
            target = f'pip install -e ".[{extra}]"' if extra else '核心依赖，必须安装'
            print(f'  {name:14s} {target}')
        print('\n整机一次装齐：pip install -e ".[ur5]"（UR）或 pip install -e ".[piper]"（Piper）')
    else:
        print('\n所有可选模块均已安装。')
    return 0


# -------------------------------------------------------------------- selftest
def _check(results, name, function):
    try:
        detail = function()
        results.append({'check': name, 'ok': True, 'detail': detail})
        print(f'[ok]   {name}')
    except Exception as exc:
        results.append({'check': name, 'ok': False, 'detail': f'{type(exc).__name__}: {exc}'})
        print(f'[FAIL] {name}: {type(exc).__name__}: {exc}')


def cmd_selftest(args) -> int:
    results = []

    def pose_roundtrip():
        pose = np.array([0.1, -0.2, 0.3, 1.2, -0.4, 2.7])
        recovered = matrix_to_pose(pose_to_matrix(pose))
        return float(np.max(np.abs(recovered - pose)))

    def hand_eye(mode):
        result, truth = synthetic_hand_eye(mode)
        error = float(np.max(np.abs(result.transform - truth)))
        if error > 1e-6:
            raise AssertionError(f'{mode} error {error:.2e}')
        return error

    def intrinsics():
        result, truth, _ = synthetic_intrinsics()
        relative = float(max(abs(result.K[0, 0] / truth[0, 0] - 1),
                             abs(result.K[1, 1] / truth[1, 1] - 1)))
        if relative > 0.02:
            raise AssertionError(f'focal length error {relative:.2%}')
        return relative

    def trajectory():
        from .teach import Trajectory, load_trajectory, save_trajectory
        t = np.arange(0.0, 1.0, 0.01)
        with tempfile.TemporaryDirectory() as folder:
            trajectory_in = Trajectory(t=t, q=np.sin(t)[:, None], grip=np.zeros(len(t)))
            save_trajectory(folder, trajectory_in)
            loaded = load_trajectory(folder)
            return float(np.max(np.abs(loaded.q - trajectory_in.q)))

    def control_loop():
        forward, inverse = _mock_kinematics()
        robot = MockRobot(RobotSpec.generic(6, 'selftest'), forward_kinematics=forward,
                          inverse_kinematics=inverse)
        teleop = CartesianTeleop(CartesianMappingConfig(), GripperSpec())
        state = robot.state()
        teleop.reset(state.tcp[:3], rotvec_to_matrix(state.tcp[3:]), 0.05, enabled=True)
        target = teleop.update(TeleopCommand(t=0.0, xyz=(1, 0, 0)), 0.1)
        if not robot.servo_l(target.pose, 0.1):
            raise AssertionError('servo_l failed')
        return float(np.linalg.norm(robot.state().q))

    def recorder():
        from .collect import export_manifest
        schema = DatasetSchema(cameras=(CameraSpec('wrist_camera', 32, 24),))
        with tempfile.TemporaryDirectory() as folder:
            recorder_ = EpisodeRecorder(folder, schema, export=export_manifest)
            recorder_.start('selftest')
            image = np.zeros((24, 32, 3), dtype=np.uint8)
            for index in range(4):
                recorder_.capture(np.zeros(schema.dim), np.zeros(schema.dim),
                                  images={'wrist_camera': image})
            recorder_.save(success=True)
            recorder_.close()
            return (Path(folder) / recorder_.session / 'dataset' / 'episodes.jsonl').exists()

    _check(results, 'pose roundtrip', pose_roundtrip)
    _check(results, 'hand-eye eye_in_hand', lambda: hand_eye('eye_in_hand'))
    _check(results, 'hand-eye eye_to_hand', lambda: hand_eye('eye_to_hand'))
    _check(results, 'intrinsics (Zhang)', intrinsics)
    _check(results, 'trajectory roundtrip', trajectory)
    _check(results, 'mock control loop', control_loop)
    _check(results, 'episode recorder', recorder)
    failed = [item for item in results if not item['ok']]
    print(f'\n{len(results) - len(failed)}/{len(results)} checks passed')
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                   encoding='utf-8')
    return 1 if failed else 0


# ----------------------------------------------------------------------- piper
def cmd_piper_check(args) -> int:
    from .robot import AgxPiperConfig, AgxPiperRobot

    config = AgxPiperConfig(
        model=args.model,
        interface=args.interface,
        channel=args.channel,
        firmware=args.firmware,
        speed_percent=args.speed_percent,
        enable_on_connect=False,
        configure_on_connect=bool(args.allow_writes),
        has_gripper=not args.no_gripper,
        mock=bool(args.mock),
    )
    robot = AgxPiperRobot(config, mock=bool(args.mock))
    try:
        robot.connect()
        state = robot.state()
        payload = robot.describe()
        payload['state'] = {
            'q': None if state.q is None else state.q.tolist(),
            'qd': None if state.qd is None else state.qd.tolist(),
            'tcp': None if state.tcp is None else state.tcp.tolist(),
            'protective_stop': state.protective_stop,
            'extra': state.extra,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default))
        return 0 if state.q is not None else 1
    finally:
        robot.disconnect()


# ------------------------------------------------------------------ piper scan
def cmd_piper_scan(args) -> int:
    from .robot import scan_piper_can

    try:
        payload = scan_piper_can(interface=args.interface, channel=args.channel,
                                 bitrate=args.bitrate, seconds=args.seconds)
    except Exception as exc:
        print(f'[FAIL] {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default))
    if args.json:
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                              default=_json_default), encoding='utf-8')
    print(f"\n适配器 {payload['adapters']} 个 · {payload['seconds']:.1f}s 内 {payload['frames']} 帧 "
          f"/ {len(payload['nodes'])} 个 CAN ID · 估计在线手臂 {payload['arms_estimate']} 台")
    for note in payload['notes']:
        print(f'- {note}')
    return 0 if payload['frames'] else 1


def cmd_piper_linkage(args) -> int:
    from .robot import set_piper_linkage

    if not args.yes:
        print('这会向总线上所有手臂广播 0x470 联动模式配置；确认后加 --yes 执行',
              file=sys.stderr)
        return 2
    try:
        payload = set_piper_linkage(args.role, interface=args.interface,
                                    channel=args.channel, bitrate=args.bitrate)
    except Exception as exc:
        print(f'[FAIL] {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default))
    print(f"- 已发送 {payload['can_id']} = {payload['data']}（role={payload['role']}）")
    print(f"- {payload['note']}")
    return 0


# ----------------------------------------------------------------------- demo
def cmd_demo(args) -> int:
    output = Path(args.out) if args.out else ROOT / 'outputs' / 'robot_toolkit_demo'
    output.mkdir(parents=True, exist_ok=True)
    forward, inverse = _mock_kinematics()
    spec = RobotSpec.generic(6, 'mock_arm')
    spec = RobotSpec(name='mock_arm', joint_names=spec.joint_names,
                     gripper=GripperSpec(name='mock_gripper', max_width=0.085))
    robot = MockRobot(spec, forward_kinematics=forward, inverse_kinematics=inverse)
    gripper = MockGripper(name=spec.gripper.name, max_width=spec.gripper.max_width)
    from .teach import Replayer, TeachRecorder, TeachRecorderConfig, save_trajectory, summarize

    mapping = CartesianTeleop(CartesianMappingConfig(), spec.gripper)
    state = robot.state()
    mapping.reset(state.tcp[:3], rotvec_to_matrix(state.tcp[3:]), 0.085, enabled=True)

    recorder = TeachRecorder(robot, gripper, TeachRecorderConfig(rate=60.0))
    recorder.start()
    rate = 50.0
    dt = 1.0 / rate
    steps = int(3.0 * rate)
    for step in range(steps):
        elapsed = step * dt
        xyz = (0.0, 0.0, 0.0)
        if elapsed < 0.8:
            xyz = (1.0, 0.0, 0.0)
        elif elapsed < 1.4:
            xyz = (0.0, 0.0, -1.0)
        elif elapsed < 2.0:
            xyz = (0.0, 1.0, 0.0)
        grip = -1.0 if 1.0 <= elapsed < 1.6 else 0.0
        command = TeleopCommand(t=elapsed, xyz=xyz, grip=grip,
                                enable=(True if step == 0 else None))
        sample = robot.state()
        target = mapping.update(command, dt, measured_position=sample.tcp[:3],
                                measured_rotation=rotvec_to_matrix(sample.tcp[3:]))
        robot.servo_l(target.pose, dt)
        gripper.move(target.gripper)
        if abs(elapsed - 1.62) < dt / 2:
            recorder.mark('close', label='grasp')
        if abs(elapsed - 2.02) < dt / 2:
            recorder.mark('open', label='release')
        time.sleep(dt)
    trajectory = recorder.stop()
    trajectory_dir = output / 'trajectories'
    save_trajectory(trajectory_dir, trajectory)
    print('teach:', json.dumps(summarize(trajectory), ensure_ascii=False))

    playback_robot = MockRobot(spec, forward_kinematics=forward, inverse_kinematics=inverse)
    playback_gripper = MockGripper(name=spec.gripper.name, max_width=spec.gripper.max_width)
    replayer = Replayer(playback_robot, playback_gripper, rate=125.0)
    result = replayer.run(trajectory, speed_scale=0.9, realtime=False)
    print('replay:', json.dumps(result.as_dict(), ensure_ascii=False))

    schema = DatasetSchema(robot=spec, cameras=(CameraSpec('wrist_camera', 64, 48),), fps=10,
                           include_time=True)
    from .camera import MockCamera
    camera = MockCamera('wrist_camera', 64, 48, depth=True).open()
    collector = EpisodeRecorder(output / 'collect', schema, export=export_manifest)
    collector.start('demo pick and place', meta={'teleoperator': 'scripted'})
    for index in range(30):
        frame = camera.read()
        sample = playback_robot.state()
        state_vector = schema.observation(sample.q, playback_gripper.width)
        collector.capture(state_vector, state_vector,
                          images={camera.name: frame.rgb},
                          depth={camera.name: frame.depth,
                                 f'{camera.name}_K': frame.intrinsics,
                                 f'{camera.name}_T_world_camera': np.eye(4)},
                          timestamp=index / schema.fps)
    collector.save(success=True)
    collector.close()
    camera.close()
    summary = {
        'trajectory': summarize(trajectory),
        'replay': result.as_dict(),
        'collector': collector.status().as_dict(),
        'output': str(output),
    }
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding='utf-8')
    print(json.dumps({'output': str(output), 'frames': trajectory.meta.get('samples'),
                      'replay_frames': result.frames, 'episode_saved': collector.saved},
                     ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- calibration
def cmd_calib_handeye(args) -> int:
    if not args.demo:
        print('only --demo is implemented in the toolkit CLI; '
              'call solve_hand_eye() with your recorded poses for real data')
        return 2
    payload = {}
    for mode in ('eye_in_hand', 'eye_to_hand'):
        result, truth = synthetic_hand_eye(mode, samples=args.samples, seed=args.seed)
        payload[mode] = {'result': result.to_dict(),
                         'truth_error': float(np.max(np.abs(result.transform - truth)))}
        print(f'{mode}: rms_rot={result.rotation_rms:.2e} rms_trans={result.translation_rms:.2e} '
              f'truth_error={payload[mode]["truth_error"]:.2e}')
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                  encoding='utf-8')
    return 0


def cmd_calib_intrinsics(args) -> int:
    if not args.synthetic:
        print('only --synthetic is implemented in the toolkit CLI; '
              'call calibrate_checkerboard() or estimate_intrinsics() for real images')
        return 2
    result, truth, views = synthetic_intrinsics(seed=args.seed)
    payload = {'result': result.to_dict(),
               'truth': {'K': truth.tolist()},
               'focal_error': [float(result.K[0, 0] / truth[0, 0] - 1),
                               float(result.K[1, 1] / truth[1, 1] - 1)],
               'principal_error_px': [float(result.K[0, 2] - truth[0, 2]),
                                      float(result.K[1, 2] - truth[1, 2])]}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                  encoding='utf-8')
    return 0


def _reachable(url: str, timeout: float = 3.0) -> tuple[bool, str]:
    """Whether an HTTP service answers at ``url`` (any status code counts as up)."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return True, f'HTTP {response.status}'
    except urllib.error.HTTPError as error:
        return True, f'HTTP {error.code}'
    except Exception as error:          # refused, timeout, DNS: the service is not there
        return False, f'{type(error).__name__}: {error}'


def cmd_station_check(args) -> int:
    """Read-only readiness check of a station: its config, its services and, live, its devices."""
    results = []

    def check(name, run):
        try:
            ok, detail = run()
        except Exception as error:
            ok, detail = False, f'{type(error).__name__}: {error}'
        results.append((name, ok, detail))
        return ok

    def build():
        from .agent.station import Station
        station = Station.from_task(args.task, mock=True)
        try:
            collision = getattr(station.robot, 'collision', None)
            ik = getattr(getattr(station.robot, 'inner', station.robot), '_ik_solver', None)
            parts = [f'collision {type(collision).__name__ if collision else "none"}',
                     f'IK {type(ik).__name__ if ik else "none"}',
                     f'contact model {"loaded" if station.contact_model is not None else "off"}',
                     f'home {"set" if station.home_joints is not None else "none"}']
            return True, ', '.join(parts)
        finally:
            station.close()

    if args.task:
        from .agent import blocks
        from .tasks import load_task_config

        check(f'task config {args.task} builds (mock devices)', build)
        try:
            options = load_task_config(args.task).agent
        except Exception:
            options = None
        check(f'SAM3 segmentation {blocks.Settings.sam3_url}', lambda: _reachable(blocks.Settings.sam3_url))
        for camera, url in sorted((options.stereo_depth if options else {}).items()):
            check(f'stereo depth for {camera} {url}', lambda url=url: _reachable(url))
    if args.url:
        from .agent.remote import RemoteStation
        holder = {}

        def connect():
            holder['station'] = RemoteStation(args.url, timeout_s=30.0)
            return True, f'{args.url} answers with this token'

        if check('station server and token', connect):
            station = holder['station']

            def status():
                status = station._call('status')
                ok = bool(status.get('execute')) and not status.get('blocked')
                return ok, (f'execute={status.get("execute")} blocked={status.get("blocked")}'
                            + ('' if ok else ' (blocked: inspect, then clear_block; read-only: --execute)'))

            def arm():
                state = station.read()
                problems = [name for name, bad in (('protective stop', state.protective_stop),
                                                   ('fault', state.fault)) if bad]
                torque = 'joint torque reported' if state.effort is not None else 'no joint torque'
                return not problems, ', '.join(problems) or f'{len(state.q)} joints, {torque}'

            def cameras():
                if not station.cameras.names:
                    return True, 'none configured'
                frames = station.capture()
                empty = [name for name, frame in frames.items() if frame.rgb is None or not frame.rgb.size]
                return not empty, (f'empty: {empty}' if empty else
                                   ', '.join(f'{name} {frame.rgb.shape[1]}x{frame.rgb.shape[0]}'
                                             for name, frame in frames.items()))

            check('station accepts motion', status)
            check('arm state', arm)
            check('cameras deliver frames', cameras)
    if not results:
        print('give --task (config and services) and/or --url (a running station)')
        return 2
    width = max(len(name) for name, _, _ in results)
    for name, ok, detail in results:
        print(f'{"ok " if ok else "FAIL"} {name:<{width}}  {detail}')
    failed = sum(not ok for _, ok, _ in results)
    print(f'{len(results) - failed}/{len(results)} ready' + ('' if not failed else f'; {failed} to fix'))
    return 0 if not failed else 1


def cmd_station_reload(args) -> int:
    """Apply a running station's edited task config where that needs no restart."""
    from .agent.remote import RemoteStation

    report = RemoteStation(args.url).reload_options()
    print('applied:', ', '.join(report['applied']) or 'nothing changed')
    if report['needs_restart']:
        print('needs a restart:', ', '.join(report['needs_restart']))
    return 0


def cmd_calib_contact(args) -> int:
    """Collect free-motion torque samples on a station, or fit a contact model to them."""
    from .calibrate.contact import collect, fit

    if args.action == 'fit':
        fixed = {name: float(value) for name, value in (item.split('=', 1) for item in args.fixed)}
        fit(args.samples, args.out, urdf=args.urdf, joint_names=args.joints, fixed_joints=fixed,
            margin=args.margin, floor_nm=args.floor, dynamics=args.dynamics, payload=args.payload,
            accel_window=args.accel_window)
        return 0
    if not args.yes:
        print('collect moves the arm through free space: keep its workspace clear and pass --yes')
        return 2
    if args.url:
        from .agent.remote import RemoteStation
        station, sampler = RemoteStation(args.url), RemoteStation(args.url)
        collect(station, args.out, read=sampler.read, rate_hz=args.rate, min_height=args.min_height)
        return 0
    from .agent.station import Station
    station = Station.from_task(args.task).open(execute=True)
    try:
        collect(station, args.out, rate_hz=args.rate, min_height=args.min_height)
    finally:
        station.close()
    return 0


def cmd_calib_show(args) -> int:
    store = CalibrationStore(args.path)
    print(json.dumps(store.summary(), ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------- nudge
def _fresh_station_frame(station, camera: str, last_t, timeout_s: float):
    """Block until the camera publishes a frame newer than ``last_t``.

    A threaded camera keeps only the newest frame, so two immediate captures can
    return the same buffer. Colour work also needs a few frames for exposure to
    settle after the stream opens.
    """
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        frame = station.capture([camera])[camera]
        if last_t is None or frame.t != last_t:
            return frame
        time.sleep(0.01)
    raise TimeoutError(f'camera {camera!r} did not publish a new frame within {timeout_s} s')


def _open_station(args, *, mock: bool, execute: bool):
    """Local devices, or the station served by ``--station-url``/``ROBOT_STATION_URL``."""
    from .agent.remote import RemoteStation, remote_url

    url = remote_url(getattr(args, 'station_url', None))
    if url is not None:
        if getattr(args, 'mock', False):
            raise ValueError('--mock is local; a served station runs its own devices')
        return RemoteStation(url).open(execute=execute)
    from .agent.station import Station

    return Station.from_task(args.task, mock=mock).open(execute=execute)


def cmd_red_cube(args) -> int:
    """Report one colour-identified object's metric pose; never moves the robot."""
    from .perception.color_object import (GREEN_HSV_RANGES, RED_HSV_RANGES, color_mask,
                                          judge_in_box, judge_stack, localize_color_object,
                                          localize_scene)

    if (args.goal_lower is None) != (args.goal_upper is None):
        print('--goal-lower and --goal-upper must be given together', file=sys.stderr)
        return 2
    if args.stack_on_green and args.goal_lower is not None:
        print('--stack-on-green and a goal box are mutually exclusive', file=sys.stderr)
        return 2
    station = _open_station(args, mock=False, execute=False)
    try:
        args.camera = args.camera or station.camera_for('scene')
        last_t = None
        for _ in range(max(0, args.warmup)):
            last_t = _fresh_station_frame(station, args.camera, last_t, args.frame_timeout).t
        for index in range(max(1, args.repeats)):
            frame = _fresh_station_frame(station, args.camera, last_t, args.frame_timeout)
            last_t = frame.t
            if frame.depth_m is None or frame.K is None or frame.T_world_optical is None:
                print(f'camera {args.camera!r} needs depth, intrinsics and an '
                      'extrinsic transform', file=sys.stderr)
                return 1
            estimate = localize_color_object(
                frame.rgb, frame.depth_m, frame.K, frame.T_world_optical,
                min_area_px=args.min_area_px, max_area_px=args.max_area_px)
            record = {'frame': index, 'camera': args.camera,
                      'calibration_source': frame.calibration_source,
                      'frame_time_s': frame.t, 'estimate': estimate}
            if args.stack_on_green:
                scene = localize_scene(frame.rgb, frame.depth_m, frame.K, frame.T_world_optical,
                                       {'red': RED_HSV_RANGES, 'green': GREEN_HSV_RANGES},
                                       min_area_px=args.min_area_px)
                record['estimate'] = scene['objects']['red']
                record['green'] = scene['objects']['green']
                record['plane'] = scene['plane']
                record['stack'] = judge_stack(scene['objects']['red'], scene['objects']['green'],
                                              max_xy_m=args.max_xy_m)
            elif args.goal_lower is not None:
                record['goal'] = judge_in_box(estimate, args.goal_lower, args.goal_upper,
                                              tolerance_m=args.tolerance_m)
            print(json.dumps(record, ensure_ascii=False, indent=2))
            if args.save_dir:
                import cv2

                directory = Path(args.save_dir).expanduser()
                directory.mkdir(parents=True, exist_ok=True)
                suffix = '' if args.repeats == 1 else f'-{index}'
                cv2.imwrite(str(directory / f'rgb{suffix}.png'),
                            cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(directory / f'mask{suffix}.png'),
                            color_mask(frame.rgb))
                finite = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
                if np.any(finite):
                    low, high = (float(value) for value in
                                 np.percentile(frame.depth_m[finite], [1, 99]))
                    scaled = np.clip((frame.depth_m - low) / max(high - low, 1e-6), 0.0, 1.0)
                    scaled[~finite] = 1.0
                    cv2.imwrite(str(directory / f'depth{suffix}.png'),
                                (255 * (1.0 - scaled)).astype(np.uint8))
        return 0
    finally:
        station.close()


def cmd_nudge(args) -> int:
    """Move the station control point by centimetres along the world axes."""
    from .agent.remote import remote_url

    remote = remote_url(args.station_url)
    if args.mock and remote:
        print('--mock 是本地模拟；远程服务用它自己的设备，两者不能同时指定。', file=sys.stderr)
        return 2
    if not args.mock and not args.yes:
        print('这会向真机发送位移指令；确认工作区无人、急停在手后加 --yes 执行。',
              file=sys.stderr)
        return 2
    delta = np.array([args.x, args.y, args.z], dtype=float) / 100.0
    station = _open_station(args, mock=args.mock, execute=True)
    try:
        state = station.read()
        start = np.asarray(state.T_world_control, dtype=float).copy()
        print(f'start xyz_m {np.round(start[:3, 3], 4).tolist()}')
        print(f'delta_m {np.round(delta, 4).tolist()}')
        if args.mock:
            # A mock backend has no kinematics, so report the plan instead of
            # pretending the arm reached a pose it could not solve.
            print('mock: nothing sent to hardware')
            return 0
        target = start.copy()
        target[:3, 3] = start[:3, 3] + delta
        receipt = station.move_pose(target, gripper=state.gripper)
        print(f'accepted={receipt.accepted} outcome={receipt.outcome} reason={receipt.reason}')
        print(f'end xyz_m '
              f'{np.round(np.asarray(station.read().T_world_control)[:3, 3], 4).tolist()}')
        return 0
    finally:
        station.close()


def cmd_drag_envelope(args) -> int:
    """Record the safe workspace by hand: the operator drags the arm, we sample it."""
    import threading

    from .safety.envelope import SafetyEnvelope

    if not args.mock and not args.yes:
        print('这会把机械臂交给你手拖（不发送任何运动指令）；确认急停在手后加 --yes。',
              file=sys.stderr)
        return 2
    station = _open_station(args, mock=args.mock, execute=True)
    T_world_base = np.asarray(getattr(station, 'T_world_base', np.eye(4)), float)
    samples = []
    stopped = threading.Event()

    def wait_for_enter():
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            pass
        stopped.set()

    try:
        print(f'freedrive on: {station.freedrive(True)}', flush=True)
        print('请手拖机械臂走遍你允许它到达的范围（含最低点、左右最远处）。'
              '拖完按回车结束。', flush=True)
        threading.Thread(target=wait_for_enter, daemon=True).start()
        started = time.monotonic()
        period = 1.0 / max(1.0, float(args.rate))
        while not stopped.is_set():
            if args.seconds and time.monotonic() - started > float(args.seconds):
                break
            try:
                state = station.read()
                # WorkspaceGuard checks the FK TCP in the base frame, not the control point.
                tcp = invert_transform(T_world_base) @ np.asarray(station.tcp_pose(), float)
            except Exception as error:  # noqa: BLE001 - report and stop, never hang
                print(f'采样失败：{type(error).__name__}: {error}', file=sys.stderr)
                break
            samples.append((np.asarray(state.q, float), matrix_to_pose(tcp)))
            if args.verbose:
                print(f"   tcp_xyz_mm {np.round(tcp[:3, 3] * 1000, 1).tolist()}"
                      f'  q {np.round(state.q, 3).tolist()}', flush=True)
            time.sleep(period)
    finally:
        try:
            print(f'freedrive off: {station.freedrive(False)}', flush=True)
            if not args.leave_limp:
                print(f'prepare_motion: {station.prepare()}', flush=True)
        finally:
            station.close()

    if len(samples) < max(3, int(args.min_samples)):
        print(f'样本不足：{len(samples)}，至少需要 {max(3, int(args.min_samples))} 个。')
        return 3
    envelope = SafetyEnvelope.from_samples(samples, 0.0, float(args.margin_m))
    lower, upper = envelope.tcp_lower[:3], envelope.tcp_upper[:3]
    print(f'安全包络（{len(samples)} 个样本，边距 {args.margin_m * 1000:.0f} mm）')
    print(f'  TCP x  {lower[0]:+.3f} .. {upper[0]:+.3f} m')
    print(f'  TCP y  {lower[1]:+.3f} .. {upper[1]:+.3f} m')
    print(f'  TCP z  {lower[2]:+.3f} .. {upper[2]:+.3f} m')
    print(f'  关节下界  {np.round(envelope.q_lower, 3).tolist()}')
    print(f'  关节上界  {np.round(envelope.q_upper, 3).tolist()}')
    path = None
    if args.out:
        path = envelope.save(args.out)
        print(f'安全包络 -> {path}')
    for task_file in args.write_task or []:
        task_path = Path(task_file)
        data = json.loads(task_path.read_text(encoding='utf-8'))
        robot = data.setdefault('robot', {})
        workspace = robot.setdefault('limits', {}).setdefault('workspace', {})
        # envelope_path takes precedence over lower_m/upper_m, so repoint it instead.
        if 'envelope_path' in workspace and path is not None:
            workspace['envelope_path'] = str(Path(path).resolve())
        else:
            workspace['lower_m'] = [round(float(v), 4) for v in lower]
            workspace['upper_m'] = [round(float(v), 4) for v in upper]
            workspace.setdefault('margin_m', float(args.margin_m))
        calibrate = data.get('calibrate')
        if isinstance(calibrate, dict) and 'safety_path' in calibrate and path is not None:
            calibrate['safety_path'] = str(Path(path).resolve())
        task_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n',
                             encoding='utf-8')
        print(f'已写回安全范围 -> {task_path}')
    return 0


# ----------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='rtk', description='robot_toolkit: one command for tasks, the station, calibration and checks')
    parser.add_argument('--version', action='version', version=__version__)
    subparsers = parser.add_subparsers(dest='command')

    # Forwarded verbatim to their own CLIs (see main); listed here for --help.
    subparsers.add_parser('task', add_help=False,
                          help='run a task config: rtk task --list | rtk task <task> [mode] [--mock|--yes]')
    subparsers.add_parser('serve', add_help=False,
                          help='serve a station over HTTP: rtk serve <task> [--execute] [--port 8770]')

    info = subparsers.add_parser('info', help='print the shared contract')
    info.set_defaults(func=cmd_info)

    doctor = subparsers.add_parser('doctor', help='show installed optional dependencies')
    doctor.set_defaults(func=cmd_doctor)

    selftest = subparsers.add_parser('selftest', help='run dependency-free internal checks')
    selftest.add_argument('--json', help='write the check results to this file')
    selftest.set_defaults(func=cmd_selftest)

    piper = subparsers.add_parser('piper-check', help='read Piper X state over CAN (no motion)')
    piper.add_argument('--model', default='piper_x',
                       choices=['piper', 'piper_h', 'piper_l', 'piper_x'])
    piper.add_argument('--interface', default='auto', help='auto / agx_cando / socketcan / slcan')
    piper.add_argument('--channel', default='auto', help='auto / 0 / can0 / /dev/ttyACM0')
    piper.add_argument('--firmware', default='auto', choices=['auto', 'default', 'v183', 'v188', 'v189'])
    piper.add_argument('--speed-percent', type=int, default=50)
    piper.add_argument('--no-gripper', action='store_true')
    piper.add_argument('--mock', action='store_true', help='exercise the backend without CAN')
    piper.add_argument('--allow-writes', action='store_true',
                       help='允许发送配置帧（0x151 运动模式 + 固件查询）；主从示教时不要加')
    piper.set_defaults(func=cmd_piper_check)

    scan = subparsers.add_parser('piper-scan',
                                 help='passively list CAN IDs on a Piper bus (no motion)')
    scan.add_argument('--interface', default='auto', help='auto / agx_cando / socketcan / slcan')
    scan.add_argument('--channel', default='auto', help='auto / 0 / can0 / /dev/ttyACM0')
    scan.add_argument('--bitrate', type=int, default=1_000_000)
    scan.add_argument('--seconds', type=float, default=3.0, help='listen window (s)')
    scan.add_argument('--json', help='write the scan report to this file')
    scan.set_defaults(func=cmd_piper_scan)

    linkage = subparsers.add_parser('piper-linkage',
                                    help='restore master-slave teach mode with one 0x470 frame')
    linkage.add_argument('--role', required=True, choices=['leader', 'follower'])
    linkage.add_argument('--interface', default='auto', help='auto / agx_cando / socketcan / slcan')
    linkage.add_argument('--channel', default='auto', help='auto / 0 / can0 / /dev/ttyACM0')
    linkage.add_argument('--bitrate', type=int, default=1_000_000)
    linkage.add_argument('--yes', action='store_true', help='confirm the broadcast write')
    linkage.set_defaults(func=cmd_piper_linkage)

    demo = subparsers.add_parser('demo', help='run an offline teach/replay/collect demo')
    demo.add_argument('--out', help='output directory')
    demo.set_defaults(func=cmd_demo)

    handeye = subparsers.add_parser('calib-handeye', help='hand-eye calibration')
    handeye.add_argument('--demo', action='store_true', help='use synthetic pose pairs')
    handeye.add_argument('--samples', type=int, default=12)
    handeye.add_argument('--seed', type=int, default=3)
    handeye.add_argument('--out')
    handeye.set_defaults(func=cmd_calib_handeye)

    intrinsics = subparsers.add_parser('calib-intrinsics', help='camera intrinsics calibration')
    intrinsics.add_argument('--synthetic', action='store_true')
    intrinsics.add_argument('--seed', type=int, default=7)
    intrinsics.add_argument('--out')
    intrinsics.set_defaults(func=cmd_calib_intrinsics)

    station_check = subparsers.add_parser(
        'station-check', help='read-only readiness check of a station: config, services, devices')
    station_check.add_argument('--task', help='task config to build with mock devices, e.g. piper_agent')
    station_check.add_argument('--url', help='a running station to query (reads only, moves nothing)')
    station_check.set_defaults(func=cmd_station_check)

    station_reload = subparsers.add_parser(
        'station-reload', help='apply live-changeable options of an edited task config')
    station_reload.add_argument('--url', required=True)
    station_reload.set_defaults(func=cmd_station_reload)

    contact = subparsers.add_parser(
        'calib-contact', help='calibrate contact detection from joint torque (free motion, then fit)')
    contact_actions = contact.add_subparsers(dest='action', required=True)
    take = contact_actions.add_parser('collect', help='move through free poses and record joint torque')
    where = take.add_mutually_exclusive_group(required=True)
    where.add_argument('--url', help='a served station (python -m robot_toolkit.agent.remote serve ...)')
    where.add_argument('--task', help='open this task config in-process instead (it owns the hardware)')
    take.add_argument('--out', required=True, help='samples file (.npz)')
    take.add_argument('--rate', type=float, default=50.0, help='sampling rate (Hz)')
    take.add_argument('--min-height', type=float, default=0.2,
                      help='skip poses whose control point would pass below this world z (m); '
                           'objects on the table are not in the collision model')
    take.add_argument('--yes', action='store_true', help='confirm the arm may move')
    make = contact_actions.add_parser('fit', help='fit a contact model to recorded samples')
    make.add_argument('samples')
    make.add_argument('--out', required=True, help='calibration file (.json)')
    make.add_argument('--urdf', help='robot URDF (default: the bundled Piper X; a UR needs none)')
    make.add_argument('--joints', nargs='+', help='URDF joint names of the sampled columns')
    make.add_argument('--margin', type=float, default=1.5,
                      help='threshold = margin x 99.9th percentile of contact-free changes')
    make.add_argument('--floor', type=float, default=0.3, help='smallest threshold (N·m)')
    make.add_argument('--fixed', nargs='*', default=[], metavar='JOINT=VALUE',
                      help='positions of URDF joints outside the sample, e.g. gripper fingers')
    make.add_argument('--dynamics', choices=('gravity', 'rnea'), default='gravity',
                      help='rigid-body torque term: quasi-static gravity (default) or full RNEA')
    make.add_argument('--payload', metavar='JSON', default=None,
                      help='additional payload bodies on the URDF, JSON dict or list '
                           '(e.g. \'{"link":"link6","mass_kg":0.09,"com_m":[0,-0.004,0.22]}\')')
    make.add_argument('--accel-window', type=float, default=0.05,
                      help='centred quadratic-fit window (s) for qdd from recorded positions (rnea)')
    contact.set_defaults(func=cmd_calib_contact)

    show = subparsers.add_parser('calib-show', help='summarize a calibration store')
    show.add_argument('path')
    show.set_defaults(func=cmd_calib_show)

    nudge = subparsers.add_parser(
        'nudge', help='move a station control point by centimetres (world axes)')
    nudge.add_argument('task', help='task config name or path')
    nudge.add_argument('x', nargs='?', type=float, default=0.0)
    nudge.add_argument('y', nargs='?', type=float, default=0.0)
    nudge.add_argument('z', nargs='?', type=float, default=3.0)
    nudge.add_argument('--mock', action='store_true', help='no hardware; report the plan')
    nudge.add_argument('--yes', action='store_true', help='confirm real robot motion')
    nudge.add_argument('--station-url', default='',
                       help='drive a served station instead of local devices (or set ROBOT_STATION_URL)')
    nudge.set_defaults(func=cmd_nudge)

    red = subparsers.add_parser(
        'red-cube', help='localize a colour-identified object (read-only, no motion)')
    red.add_argument('task', help='task config name or path')
    red.add_argument('--camera', default='', help="camera name (default: the station's scene camera)")
    red.add_argument('--repeats', type=int, default=3, help='frames to sample back to back')
    red.add_argument('--warmup', type=int, default=5,
                     help='frames discarded after the stream opens so exposure settles')
    red.add_argument('--frame-timeout', type=float, default=3.0,
                     help='seconds to wait for each new frame')
    red.add_argument('--min-area-px', type=int, default=80,
                     help='smallest accepted colour component')
    red.add_argument('--max-area-px', type=int, default=None,
                     help='largest accepted colour component')
    red.add_argument('--goal-lower', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                     help='goal box lower corner in metres')
    red.add_argument('--goal-upper', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                     help='goal box upper corner in metres')
    red.add_argument('--tolerance-m', type=float, default=0.0,
                     help='inflate the goal box by this many metres')
    red.add_argument('--stack-on-green', action='store_true',
                     help='also localize the green block and judge the red-on-green stack')
    red.add_argument('--max-xy-m', type=float, default=0.03,
                     help='horizontal agreement required by --stack-on-green')
    red.add_argument('--save-dir', help='write rgb/mask/depth PNGs here for inspection')
    red.add_argument('--station-url', default='',
                     help='read a served station instead of local devices (or set ROBOT_STATION_URL)')
    red.set_defaults(func=cmd_red_cube)

    drag = subparsers.add_parser(
        'drag-envelope',
        help='hand-drag the arm and record the workspace you allow (freedrive sampling)')
    drag.add_argument('task', help='task config name or path')
    drag.add_argument('--mock', action='store_true', help='no hardware; exercise the loop')
    drag.add_argument('--yes', action='store_true', help='confirm handing the arm to freedrive')
    drag.add_argument('--station-url', default='',
                      help='drive a served station instead of local devices (or set ROBOT_STATION_URL)')
    drag.add_argument('--rate', type=float, default=20.0, help='samples per second')
    drag.add_argument('--seconds', type=float, default=0.0,
                      help='stop by itself after this long (0 = wait for Enter)')
    drag.add_argument('--min-samples', type=int, default=10)
    drag.add_argument('--margin-m', type=float, default=0.01,
                      help='shrink the recorded box by this much')
    drag.add_argument('--out', help='write the safety envelope JSON here')
    drag.add_argument('--write-task', action='append', default=[],
                      help='also point this task config at the new range (repeatable)')
    drag.add_argument('--leave-limp', action='store_true',
                      help='leave the arm out of freedrive but not enabled')
    drag.add_argument('--verbose', action='store_true', help='print every sample')
    drag.set_defaults(func=cmd_drag_envelope)
    return parser


_FORWARDED = {
    'task': ('robot_toolkit.tasks.cli', 'main'),
    'serve': ('robot_toolkit.agent.remote', 'serve'),
    'policy': ('robot_toolkit.policy.cli', 'main'),
}


def main(argv=None) -> int:
    # Output is partly Chinese; do not depend on the terminal code page.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in _FORWARDED:
        module, function = _FORWARDED[argv[0]]
        return int(getattr(importlib.import_module(module), function)(argv[1:]) or 0)
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, 'command', None):
        parser.print_help()
        return 0
    return int(args.func(args) or 0)


if __name__ == '__main__':
    raise SystemExit(main())
