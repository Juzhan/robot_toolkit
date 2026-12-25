"""One supervised lift from the verified UR5 nut pose. Default: preflight only."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from robot_toolkit.agent.station_client import StationClient
from robot_toolkit.config import load_json
from robot_toolkit.core.mathutils import rotation_angle
from robot_toolkit.examples.nut_pick import checked
from robot_toolkit.examples.nut_repeatability import centroid, fresh_frame, plane_xy

HELD_WIDTH_M = .016
HELD_TOLERANCE_M = .0015


def controller_check(state):
    from rtde_receive import RTDEReceiveInterface

    task = load_json(Path(__file__).resolve().parents[1] / 'configs' / 'tasks' / 'ur5e_agent.json')
    options = task['robot']['options']
    receiver = RTDEReceiveInterface(options['ip'], options['frequency'])
    try:
        if not np.max(abs(np.asarray(receiver.getActualQ()) - state['q'])) < .001:
            raise RuntimeError('RTDE joints differ from Station; check controller and stillness')
        running = bool(receiver.getRobotStatus() & 2)
        scaling = receiver.getSpeedScaling()
        fraction = receiver.getTargetSpeedFraction()
        print(f'RTDE program_running={running}, speed_scaling={scaling}, target_speed_fraction={fraction}')
        if not (running and 0 < scaling <= 1 and 0 < fraction <= 1):
            raise RuntimeError('UR controller not ready; inspect program and speed on pendant')
    finally:
        receiver.disconnect()


def check_held(station, taught):
    status = station.call('station.status')
    stationary = station.call('station.stationary')
    print(f"Station blocked={status['blocked']}, stationary={stationary}")
    if stationary is not True:
        raise RuntimeError('Station cannot confirm standstill')
    for _ in range(3):
        state = verify(station, np.asarray(taught['T_world_control']), HELD_WIDTH_M, HELD_TOLERANCE_M)
        print(f"gripper {state['gripper_width']*1000:.2f} mm, TCP Z {state['T_world_control'][2, 3]*1000:.2f} mm")
        time.sleep(.25)
    controller_check(state)
    if status['blocked'] is not None:
        raise RuntimeError('Station remains blocked; operator inspection required')


def verify(station, target, width, tolerance=.001):
    queue = station.queue_status()
    state = station.read()
    pose = state['T_world_control']
    if queue['running'] is not None or queue['waiting'] or state['protective_stop'] or state['fault']:
        raise RuntimeError('station busy or faulted')
    error = pose[:3, 3] - target[:3, 3]
    if not (np.linalg.norm(error) <= .0008 and np.linalg.norm(pose[:3, :3] - target[:3, :3]) <= .005):
        angle = rotation_angle(pose[:3, :3] @ target[:3, :3].T)
        raise RuntimeError(f'TCP outside tolerance: XYZ error mm {(error*1000).round(3)}, '
                           f'rotation {np.degrees(angle):.3f} deg, width {state["gripper_width"]} m')
    if not (state['gripper_measured'] and abs(state['gripper_width'] - width) <= tolerance):
        raise RuntimeError(f"unexpected gripper feedback: {state['gripper_width']} m")
    return state


def alignment(station, reference, *, max_offset=.0005, max_peak=.001):
    cal = reference['calibration']
    samples = []
    last = -np.inf
    deadline = time.monotonic() + 3
    for _ in range(21):
        f = fresh_frame(station, last)
        if time.monotonic() > deadline:
            raise ValueError('camera acquisition timed out')
        if not (np.array_equal(f['K'], cal['K']) and np.array_equal(f['T_world_optical'], cal['T'])):
            raise ValueError('changed camera calibration')
        last = f['t']
        samples.append(centroid(f['rgb'], reference_uv=reference['uv']))
    xy = plane_xy(np.vstack([reference['uv'], samples]), f['K'], f['T_world_optical'], cal['z'])
    delta = xy[1:] - xy[0]
    offset = np.linalg.norm(np.median(delta, axis=0))
    peak = np.max(np.linalg.norm(delta, axis=1))
    drift = np.linalg.norm(np.median(delta[-7:], axis=0) - np.median(delta[:7], axis=0))
    if not (offset <= max_offset and peak <= max_peak and drift <= .0005):
        raise ValueError(f'nut alignment failed: median {offset*1000:.3f}, peak {peak*1000:.3f}, '
                         f'drift {drift*1000:.3f} mm')
    return offset


def lift_path(station, joints):
    """Plan relative to the model at the measured joints, not the controller's absolute TCP."""
    q = np.asarray(joints, float)
    origin = station.control_pose(q)
    path = [q]
    for i in range(1, 6):
        jac = station.jacobian(q)
        if not np.isfinite(jac).all() or np.linalg.cond(jac) > 100:
            raise ValueError('ill-conditioned lift Jacobian')
        step = np.linalg.solve(jac, [0, 0, .002, 0, 0, 0])
        if not np.max(abs(step)) <= .01:
            raise ValueError('lift joint step too large')
        q = q + step
        predicted = station.control_pose(q)
        delta = predicted[:3, 3] - origin[:3, 3]
        if not (np.linalg.norm(delta - [0, 0, i * .002]) <= .0002
                and np.linalg.norm(predicted[:3, :3] - origin[:3, :3]) <= .001):
            raise ValueError('predicted lift deviates from vertical')
        path.append(q)
    station.call('station.check_joint_path', path)
    return np.stack(path[1:])


def return_path(station, state, taught):
    """Only retrace a short, open-gripper approach from directly above the taught pose."""
    target = np.asarray(taught['T_world_control'])
    current = state['T_world_control']
    delta = current[:3, 3] - target[:3, 3]
    if not (np.linalg.norm(delta[:2]) <= .002 and .008 <= delta[2] <= .012
            and np.linalg.norm(current[:3, :3] - target[:3, :3]) <= .012
            and np.max(abs(state['q'] - taught['q_rad'])) <= .035):
        raise ValueError('not at the expected open-gripper lift endpoint')
    path = np.linspace(state['q'], taught['q_rad'], 11)
    station.call('station.check_joint_path', path)
    first = station.control_pose(path[0])
    for fraction, joints in zip(np.linspace(.1, 1, 10), path[1:]):
        model = station.control_pose(joints)
        error = model[:3, 3] - first[:3, 3] + fraction * delta
        if not np.linalg.norm(error) <= .0004:
            raise ValueError('return path deviates from taught approach')
    return path[1:]


def trial(station, taught, reference, execute=False, *, return_to_teach=False, trust_taught=False):
    blocked = station.call('station.status')['blocked']
    if blocked is not None:
        raise RuntimeError(f'Station blocked: {blocked}; operator inspection required, no commands sent')
    info = station.describe()
    cal = reference['calibration']
    if not (info['robot_id'] == taught['robot_id'] == cal['robot'] == 'ur5e-lab'
            and info['control_site'] == taught['control_site'] and '2F-85' in info['control_site']
            and info['gripper']['max_width_m'] == .085 and cal['q'] == taught['q_rad']
            and taught['gripper_measured'] and taught['gripper_width_m'] >= .08):
        raise ValueError('wrong station, gripper or teaching reference')
    pose = np.asarray(taught['T_world_control'])
    if execute and not info['execute']:
        raise RuntimeError('station execution disabled')
    if return_to_teach:
        here = station.read()['T_world_control']
        state = verify(station, here, taught['gripper_width_m'])
        controller_check(state)
        approach = return_path(station, state, taught)
        lift_path(station, taught['q_rad'])
        if not execute:
            print('Return and lift paths checked. Image alignment must be checked at the taught pose.')
            return
        if station.call('station.stationary') is not True:
            raise RuntimeError('standstill not confirmed')
        controller_check(verify(station, here, taught['gripper_width_m']))
        checked(station.move_joints(approach, speed=.05, accel=.10))
    verify(station, pose, taught['gripper_width_m'])
    if trust_taught:
        offset = alignment(station, reference, max_offset=.004, max_peak=.005)
        print(f'operator-verified taught pose: visual offset {offset*1000:.3f} mm recorded')
    else:
        offset = alignment(station, reference)
    state = verify(station, pose, taught['gripper_width_m'])
    if not np.max(abs(state['q'] - taught['q_rad'])) < .001:
        raise ValueError('joint configuration changed')
    controller_check(state)
    start = state['T_world_control']
    lift = start.copy()
    lift[2, 3] += .010
    path = lift_path(station, state['q'])
    print(f'preflight passed: offset {offset*1000:.3f} mm, vertical 10 mm line reachable')
    if not execute:
        return
    controller_check(verify(station, start, taught['gripper_width_m']))
    # A manual opening leaves Station's last command at "closed" and can suppress the next close.
    previous = station.call('station.status').get('gripper_command')
    if previous is not None and previous < .5:
        checked(station.gripper(1.0))
        controller_check(verify(station, start, taught['gripper_width_m']))
    # Stop short of a full close even if the upper nut is missing.
    checked(station.gripper(.014 / .085))
    for _ in range(3):
        time.sleep(.25)
        held = verify(station, start, HELD_WIDTH_M, HELD_TOLERANCE_M)
    print(f"closed: {held['gripper_width']*1000:.2f} mm")
    controller_check(held)
    if not np.max(abs(held['q'] - state['q'])) < .001:
        raise RuntimeError('arm moved during closure; lift cancelled')
    checked(station.move_joints(path, speed=.05, accel=.10))
    for _ in range(5):
        time.sleep(.25)
        held = verify(station, lift, HELD_WIDTH_M, HELD_TOLERANCE_M)
    delta = (held['T_world_control'] - start)[:3, 3] * 1000
    print(f"TCP delta mm {delta.round(3)}, held width {held['gripper_width']*1000:.2f} mm")
    print('Holding. Verify visually that only the upper nut moved. No automatic release.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('taught', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--token-file')
    parser.add_argument('--return-to-teach', action='store_true',
                        help='start open at the previous 10 mm lift endpoint and return before checking alignment')
    parser.add_argument('--trust-taught', action='store_true',
                        help='record visual offset as a diagnostic for the operator-verified taught pose')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--check-held', action='store_true', help='read-only diagnostics after closure')
    args = parser.parse_args()
    if args.return_to_teach and args.check_held:
        parser.error('--return-to-teach requires an open gripper')
    taught = json.loads(args.taught.read_text(encoding='utf-8'))
    reference = json.loads(args.reference.read_text(encoding='utf-8'))
    if args.execute:
        if args.return_to_teach:
            print('This will first lower the open gripper to the taught joint pose. Check the entire path.')
        if not sys.stdin.isatty() or input(
            'Confirm exclusive control, clear workspace, verified nut alignment and force, '
            'E-stop in hand. Type LIFT to close and lift 10 mm: '
        ) != 'LIFT':
            parser.error('on-site confirmation required')
    with StationClient('http://127.0.0.1:8770', token_file=args.token_file) as station:
        if args.check_held:
            try:
                check_held(station, taught)
            except RuntimeError as exc:
                parser.exit(1, f'Not ready: {exc}\n')
        else:
            trial(station, taught, reference, args.execute, return_to_teach=args.return_to_teach,
                  trust_taught=args.trust_taught)


if __name__ == '__main__':
    main()
