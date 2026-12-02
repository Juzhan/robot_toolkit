"""Command-line client for a served robot_toolkit station (any arm, e.g. Piper X or UR5e).

Every command prints one JSON object. Motion commands need ``--yes``; the station plans,
checks and executes them and returns a receipt. Images and arrays are written under ``--out``.

    export ROBOT_STATION_URL=http://<robot host>:8770
    export ROBOT_STATION_TOKEN=...            # or ~/.config/robot_toolkit/station.token
    python station_cli.py describe
    python station_cli.py capture --out shots
    python station_cli.py point --camera external_camera --pixel 320 240
    python station_cli.py move --delta 0 0 -0.03 --yes
    python station_cli.py move --to 0.30 0.05 0.12 --gripper open --yes
    python station_cli.py look-back --sheet 10 --out shots
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _save_image(path: Path, rgb) -> str:
    """PNG with Pillow or OpenCV when available, otherwise a .npy array."""
    rgb = np.ascontiguousarray(np.asarray(rgb, np.uint8)[..., :3])
    try:
        from PIL import Image

        Image.fromarray(rgb).save(path.with_suffix('.png'))
        return str(path.with_suffix('.png'))
    except ImportError:
        pass
    try:
        import cv2

        cv2.imwrite(str(path.with_suffix('.png')), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return str(path.with_suffix('.png'))
    except ImportError:
        np.save(path.with_suffix('.npy'), rgb)
        return str(path.with_suffix('.npy'))


def _state(state) -> dict | None:
    if state is None:
        return None
    return {'joints_rad': np.round(state.q, 5).tolist(),
            'control_position_m': np.round(state.T_world_control[:3, 3], 5).tolist(),
            'control_rotation': np.round(state.T_world_control[:3, :3], 5).tolist(),
            'gripper_opening': round(float(state.gripper), 4),
            'gripper_width_m': None if state.gripper_width is None else round(float(state.gripper_width), 5)}


def _receipt(receipt) -> dict:
    return {'accepted': receipt.accepted, 'outcome': receipt.outcome, 'reason': receipt.reason,
            'stop_confirmed': receipt.stop_confirmed, 'requires_operator': receipt.requires_operator,
            'state': _state(receipt.state)}


def _opening(name):
    return None if name is None else {'open': 1.0, 'close': 0.0}[name]


def _task(value: str):
    """A packaged task name, or an inline task as JSON text or a path to a JSON file."""
    if value.lstrip().startswith('{'):
        return json.loads(value)
    if value.endswith('.json') and Path(value).is_file():
        return json.loads(Path(value).read_text())
    return value


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    root.add_argument('--url', default='', help='station URL (default ROBOT_STATION_URL)')
    commands = root.add_subparsers(dest='command', required=True)
    commands.add_parser('describe', help='robot, cameras, limits, control point, home, recording')
    commands.add_parser('state', help='joints, control pose and gripper now')
    capture = commands.add_parser('capture', help='save RGB, metric depth and calibration per camera')
    capture.add_argument('--cameras', nargs='*')
    capture.add_argument('--out', default='station_capture')
    point = commands.add_parser('point', help='world point of image pixels from a fresh depth frame')
    point.add_argument('--camera', required=True)
    point.add_argument('--pixel', nargs=2, type=float, action='append', required=True, metavar=('U', 'V'))
    point.add_argument('--radius', type=int, default=2)
    move = commands.add_parser('move', help='move the control point (planned and checked by the station)')
    target = move.add_mutually_exclusive_group(required=True)
    target.add_argument('--delta', nargs=3, type=float, metavar=('DX', 'DY', 'DZ'), help='world metres')
    target.add_argument('--to', nargs=3, type=float, metavar=('X', 'Y', 'Z'), help='world metres')
    move.add_argument('--rotate', nargs=3, type=float, default=[0, 0, 0], metavar=('RX', 'RY', 'RZ'),
                      help='world axis-angle rad applied to the current orientation')
    move.add_argument('--gripper', choices=('open', 'close'))
    move.add_argument('--yes', action='store_true')
    joints = commands.add_parser('joints', help='move to absolute joint targets (rad)')
    joints.add_argument('q', nargs='+', type=float)
    joints.add_argument('--gripper', choices=('open', 'close'))
    joints.add_argument('--yes', action='store_true')
    grip = commands.add_parser('gripper', help='open or close in place')
    grip.add_argument('action', choices=('open', 'close'))
    grip.add_argument('--yes', action='store_true')
    home = commands.add_parser('home', help='planned return to the configured home pose, gripper open')
    home.add_argument('--yes', action='store_true')
    commands.add_parser('stop', help='interrupt the motion in progress')
    look = commands.add_parser('look-back', help='frames from the continuous recording')
    look.add_argument('--seconds-ago', nargs='*', type=float)
    look.add_argument('--sheet', type=float, metavar='SECONDS', help='contact sheet over the last SECONDS')
    look.add_argument('--count', type=int, default=8)
    look.add_argument('--cameras', nargs='*')
    look.add_argument('--out', default='station_look_back')
    commands.add_parser('catalogue', help='goal predicates, packaged tasks and known objects')
    inventory = commands.add_parser('inventory', help='which known objects the camera sees now, and where')
    inventory.add_argument('--camera', default='external_camera')
    verdict = commands.add_parser('verdict', help="judge a task's goal from one frame (no motion)")
    verdict.add_argument('task', help='task name, inline JSON or a .json file')
    verdict.add_argument('--camera', default='external_camera')
    return root


def main(argv=None) -> int:
    options = parser().parse_args(argv)
    from robot_toolkit.agent.remote import RemoteStation, remote_url

    url = remote_url(options.url)
    if url is None:
        raise SystemExit('set ROBOT_STATION_URL or pass --url')
    moving = options.command in ('move', 'joints', 'gripper', 'home')
    if moving and not options.yes:
        raise SystemExit(f'{options.command} moves the robot; add --yes')
    station = RemoteStation(url).open(execute=moving)
    try:
        result = run(station, options)
    finally:
        station.close()
    print(json.dumps(_jsonable(result), indent=1))
    return 0


def run(station, args) -> dict:
    command = args.command
    if command == 'describe':
        return station.describe()
    if command == 'state':
        return {**_state(station.read()), 'blocked': station.blocked}
    if command == 'capture':
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        saved = {}
        for name, frame in station.capture_fresh(args.cameras or None).items():
            entry = {'rgb': _save_image(out / f'{name}_rgb', frame.rgb), 't': frame.t,
                     'K': frame.K, 'T_world_optical': frame.T_world_optical,
                     'calibration_source': frame.calibration_source}
            if frame.depth_m is not None:
                np.save(out / f'{name}_depth_m.npy', np.asarray(frame.depth_m, np.float32))
                entry['depth_m'] = str(out / f'{name}_depth_m.npy')
            saved[name] = entry
        (out / 'capture.json').write_text(json.dumps(_jsonable(saved), indent=1))
        return saved
    if command == 'point':
        frame = station.capture_fresh([args.camera])[args.camera]
        if frame.depth_m is None or frame.K is None or frame.T_world_optical is None:
            raise SystemExit(f'{args.camera} has no calibrated depth')
        depth, inverse, world = np.asarray(frame.depth_m), np.linalg.inv(frame.K), frame.T_world_optical
        points = []
        for u, v in args.pixel:
            row, col, radius = round(v), round(u), args.radius
            window = depth[max(0, row - radius):row + radius + 1, max(0, col - radius):col + radius + 1]
            valid = window[np.isfinite(window) & (window > 0)]
            if valid.size == 0:
                points.append({'pixel': [u, v], 'valid': False})
                continue
            optical = inverse @ np.array([u, v, 1.0]) * float(np.median(valid))
            points.append({'pixel': [u, v], 'valid': True,
                           'world_m': (world[:3, :3] @ optical + world[:3, 3]).tolist()})
        return {'camera': args.camera, 'image_size_wh': [depth.shape[1], depth.shape[0]], 'points': points}
    if command == 'move':
        from robot_toolkit.core.mathutils import rotvec_to_matrix

        current = np.asarray(station.read().T_world_control, float)
        target = current.copy()
        target[:3, 3] = (current[:3, 3] + np.asarray(args.delta) if args.delta is not None
                         else np.asarray(args.to, float))
        target[:3, :3] = rotvec_to_matrix(np.asarray(args.rotate, float)) @ current[:3, :3]
        return _receipt(station.move_pose(target, gripper=_opening(args.gripper)))
    if command == 'joints':
        return _receipt(station.move_joints(np.asarray(args.q, float), gripper=_opening(args.gripper)))
    if command == 'gripper':
        return _receipt(station.hold(gripper=_opening(args.action)))
    if command == 'home':
        return _receipt(station.home(gripper=1.0))
    if command == 'stop':
        return station.stop()
    if command == 'look-back':
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if args.sheet is not None:
            sheet = station.look_back(sheet_seconds=args.sheet, count=args.count, cameras=args.cameras)
            files = {name: _save_image(out / f'{name}_sheet', grid) for name, grid in sheet.pop('sheets').items()}
            return {**sheet, 'files': files}
        recorded = station.look_back(args.seconds_ago or [0.0], cameras=args.cameras)
        for index, frame in enumerate(recorded['frames']):
            frame['files'] = {name: _save_image(out / f'{index}_{name}_{frame["age_s"]:.1f}s', rgb)
                              for name, rgb in frame.pop('images', {}).items()}
        return recorded
    if command == 'catalogue':
        return station.task('catalogue')
    if command == 'inventory':
        return station.task('inventory', camera=args.camera)
    if command == 'verdict':
        return station.task('goal_verdict', _task(args.task), camera=args.camera)['verdict']
    raise SystemExit(f'unknown command {command}')


if __name__ == '__main__':
    sys.exit(main())
