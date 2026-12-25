"""Wrist-camera step servo onto the nut bore, then grasp and lift 10 mm. Default: no motion."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from robot_toolkit.agent.station_client import StationClient
from robot_toolkit.examples.nut_pick import checked
from robot_toolkit.examples.nut_repeatability import scene_translation
from robot_toolkit.examples.nut_scale_check import calibrate, projected_lines
from robot_toolkit.examples.nut_taught_lift import controller_check
from robot_toolkit.examples.nut_track import BoreTracker, reference_pixel

OPEN_M = .082
HELD_M = (.0145, .0195)


def straight_path(station, joints, delta, step=.002):
    """Constant-orientation world line from the measured joints, planned in the model frame."""
    q = np.asarray(joints, float)
    origin = station.control_pose(q)
    count = max(1, int(np.ceil(np.linalg.norm(delta) / step)))
    path = [q]
    for i in range(1, count + 1):
        target = origin[:3, 3] + np.asarray(delta) * i / count
        for _ in range(2):
            pose = station.control_pose(q)
            jac = station.jacobian(q)
            if not np.isfinite(jac).all() or np.linalg.cond(jac) > 100:
                raise ValueError('ill-conditioned Jacobian')
            rot = cv2.Rodrigues(origin[:3, :3] @ pose[:3, :3].T)[0].ravel()
            dq = np.linalg.solve(jac, np.r_[target - pose[:3, 3], rot])
            if not np.max(abs(dq)) <= .01:
                raise ValueError('joint step too large')
            q = q + dq
        pose = station.control_pose(q)
        if not (np.linalg.norm(pose[:3, 3] - target) <= .0002
                and np.linalg.norm(pose[:3, :3] - origin[:3, :3]) <= .001):
            raise ValueError('path deviates from straight constant-orientation line')
        path.append(q)
    station.call('station.check_joint_path', path)
    return np.stack(path[1:])


def ready(station, open_gripper=True):
    for _ in range(40):
        if station.call('station.stationary') is True:
            break
        time.sleep(.1)
    else:
        raise RuntimeError('arm did not settle')
    queue = station.queue_status()
    state = station.read()
    status = station.call('station.status')
    if (queue['running'] is not None or queue['waiting'] or state['fault'] or state['protective_stop']
            or status['blocked'] is not None or not state['gripper_measured']):
        raise RuntimeError(f'station not ready: {status["blocked"]}, fault {state["fault"]}')
    if open_gripper and not state['gripper_width'] >= OPEN_M:
        raise RuntimeError(f"gripper not open: {state['gripper_width']}")
    controller_check(state)
    return state


def observe(station, reference, cal, z, frames=7):
    tracker = BoreTracker()
    uv, goals = [], []
    q = station.read()['q']
    for _ in range(frames):
        frame = station.call('station.capture_fresh', ['wrist_camera'], warmup=1, timeout_s=1.)['wrist_camera']
        goal = reference_pixel(reference, cal, z, frame)
        status, center = tracker.observe(frame['rgb'], frame['t'], goal)
        if center is None:
            raise RuntimeError(status)
        uv.append(center)
        goals.append(goal)
    if not np.max(abs(station.read()['q'] - q)) < .0005:
        raise RuntimeError('arm moved during observation')
    spread = np.ptp(uv, axis=0).max()
    uv, goal = np.median(uv, axis=0), np.median(goals, axis=0)
    if np.max(np.linalg.norm(np.asarray(goals) - goal, axis=1)) > .5 or spread > 3:
        raise RuntimeError('unstable observation')
    T = frame['T_world_optical']
    xy = projected_lines(np.array([uv, goal]), np.repeat(T[None, :3, 3], 2, 0),
                         cal['K'], T[:3, :3], cal['dist'])
    world = xy[0] + xy[1] * z
    return uv, goal, world[0] - world[1]


def coarse_external(station, reference, z=.066):
    """Nut XY from the fixed external camera, as a TCP correction relative to the aligned grasp."""
    xs = []
    for _ in range(7):
        scene = station.call('station.capture_fresh', ['external_camera'], warmup=1, timeout_s=1.)['external_camera']
        xs.append(scene_translation(scene, reference['external_uv'], z))
    delta = np.median(xs, axis=0)
    if np.max(np.linalg.norm(np.asarray(xs) - delta, axis=1)) > .001:
        raise RuntimeError('unstable external observation')
    here = station.read()['T_world_control'][:2, 3]
    aligned = np.asarray(reference['aligned']['T_world_control'])[:2, 3]
    return aligned + delta - here


def servo(station, reference, cal, z, *, execute, step_cap, budget, label):
    start = station.read()['T_world_control'][:3, 3].copy()
    coarse = 0
    for i in range(12):
        try:
            uv, goal, delta = observe(station, reference, cal, z)
        except RuntimeError as exc:
            if label != 'high' or not str(exc).startswith('lost') or coarse >= 2:
                raise
            coarse += 1
            try:
                delta = coarse_external(station, reference)
            except (RuntimeError, ValueError) as missing:
                # The gripper can hide the block from the external camera: back off to the
                # known observation XY above the taught grasp at the same height, then search again.
                here = station.read()
                delta = np.asarray(reference['aligned']['T_world_control'])[:2, 3] - here['T_world_control'][:2, 3]
                print(f'{label} {i}: wrist {exc}; external {missing}; returning '
                      f'{(delta*1000).round(1)} mm to the observation pose', flush=True)
                if not execute:
                    return np.inf
                checked(station.move_joints(straight_path(station, here['q'], np.r_[delta, 0]),
                                            speed=.08, accel=.15))
                ready(station)
                start = station.read()['T_world_control'][:3, 3].copy()
                continue
            print(f'{label} {i}: wrist {exc}; external coarse correction {(delta*1000).round(2)} mm', flush=True)
            error = np.inf
        else:
            error = np.linalg.norm(uv - goal)
            print(f'{label} {i}: bore {uv.round(1)} goal {goal.round(1)} error {error:.2f} px, '
                  f'XY correction {(delta*1000).round(2)} mm', flush=True)
        if error <= 2:
            return error
        move = .8 * delta if error > 6 else delta
        if np.linalg.norm(move) > step_cap:
            move *= step_cap / np.linalg.norm(move)
        here = station.read()
        planned = here['T_world_control'][:3, 3] + np.r_[move, 0] - start
        if np.linalg.norm(planned[:2]) > budget:
            raise RuntimeError(f'{label}: correction exceeds {budget*1000:.0f} mm budget')
        path = straight_path(station, here['q'], np.r_[move, 0])
        if not execute:
            print(f'{label}: path checked; dry run stops here')
            return error
        checked(station.move_joints(path, speed=.08, accel=.15))
        ready(station)
    raise RuntimeError(f'{label}: no convergence')


def run(station, reference, cal, execute):
    z, held_out = calibrate(cal['samples'], cal['K'], cal['T'], cal['tcp'], cal['dist'])
    aligned = reference['aligned']
    info = station.describe()
    if not (max(held_out) <= .001 and info['robot_id'] == aligned['robot_id']
            and info['control_site'] == aligned['control_site'] and info['execute']):
        raise ValueError('incompatible station or calibration')
    state = ready(station)
    target_z = aligned['T_world_control'][2][3]
    rise = state['T_world_control'][2, 3] - target_z
    if not (.015 <= rise <= .045
            and np.linalg.norm(state['T_world_control'][:3, :3] - np.asarray(aligned['T_world_control'])[:3, :3]) < .01):
        raise RuntimeError('start 15-45 mm above the taught grasp height with the taught orientation')
    servo(station, reference, cal, z, execute=execute, step_cap=.025, budget=.15, label='high')
    if not execute:
        return
    state = ready(station)
    checked(station.move_joints(straight_path(station, state['q'],
                                              [0, 0, target_z - state['T_world_control'][2, 3]]),
                                speed=.05, accel=.10))
    state = ready(station)
    if abs(state['T_world_control'][2, 3] - target_z) > .001:
        raise RuntimeError('descent ended off the taught height')
    servo(station, reference, cal, z, execute=True, step_cap=.002, budget=.004, label='low')
    start = ready(station)
    checked(station.gripper(.014 / .085))
    time.sleep(1.)
    held = ready(station, open_gripper=False)
    width = held['gripper_width']
    print(f'closed: {width*1000:.2f} mm')
    if not HELD_M[0] <= width <= HELD_M[1]:
        checked(station.gripper(1.0))
        raise RuntimeError('no nut between fingers; reopened')
    checked(station.move_joints(straight_path(station, held['q'], [0, 0, .010]), speed=.05, accel=.10))
    for _ in range(8):
        time.sleep(.25)
        lifted = ready(station, open_gripper=False)
        if abs(lifted['gripper_width'] - width) > .001:
            raise RuntimeError(f"grip changed during lift: {lifted['gripper_width']}")
    delta = (lifted['T_world_control'] - start['T_world_control'])[:3, 3] * 1000
    print(f'lifted: TCP delta {delta.round(3)} mm, held {lifted["gripper_width"]*1000:.2f} mm. Holding.')


def release(station, rise=.0317):
    """Inverse of the lift: lower 10 mm, open, and back off to the observation height."""
    state = ready(station, open_gripper=False)
    if not HELD_M[0] <= state['gripper_width'] <= HELD_M[1]:
        raise RuntimeError('not holding a nut')
    # Open ~1 mm above the stack: opening while pressed down dragged the nut off in trial 2.
    checked(station.move_joints(straight_path(station, state['q'], [0, 0, -.009]), speed=.05, accel=.10))
    ready(station, open_gripper=False)
    checked(station.gripper(1.0))
    time.sleep(1.)
    state = ready(station)
    checked(station.move_joints(straight_path(station, state['q'], [0, 0, rise]), speed=.05, accel=.10))
    state = ready(station)
    print(f"released and retreated to Z {state['T_world_control'][2, 3]*1000:.2f} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--token-file')
    parser.add_argument('--execute', action='store_true', help='move the real arm and gripper')
    parser.add_argument('--release', action='store_true',
                        help='put a held nut back down and retreat (implies motion)')
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding='utf-8'))
    with np.load(args.calibration) as cal, StationClient(
            'http://127.0.0.1:8770', token_file=args.token_file, timeout_s=30) as station:
        if args.release:
            release(station, rise=.0307)
        else:
            run(station, reference, dict(cal), args.execute)


if __name__ == '__main__':
    main()
