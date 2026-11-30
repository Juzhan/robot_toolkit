"""Command one joint by a small, relative step and check what the arm reports.

This is the bus/SDK smoke test: every target is built from the *measured* joint
vector of that moment (relative move), so a stale reading cannot make one step
eventually overshoot. A step that arrives far from its target, or a feedback
timestamp that stops advancing, means the CAN link or the SDK state is not
trustworthy and real grasping must wait.

Dry-run by default; ``--yes`` moves the arm. The wrist joint (4) is used because
its sweep is the smallest at the station's current height.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from robot_toolkit.agent import Station

FINGERTIP_BELOW_CONTROL_M = 0.0158


def measured_q(station):
    return np.asarray(station.read().q, float)


def fingertip_z(robot, joints):
    pose = np.asarray(robot.forward_kinematics(joints), float)
    return float(pose[2]) - FINGERTIP_BELOW_CONTROL_M


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='piper_agent')
    parser.add_argument('--joint', type=int, default=4, help='1-based joint index')
    parser.add_argument('--step-rad', type=float, default=0.05)
    parser.add_argument('--cycles', type=int, default=4, help='out-and-back pairs')
    parser.add_argument('--tolerance-rad', type=float, default=0.02)
    parser.add_argument('--settle-timeout-s', type=float, default=25.0)
    parser.add_argument('--min-fingertip-m', type=float, default=0.0)
    parser.add_argument('--yes', action='store_true', help='send the steps')
    args = parser.parse_args(argv)

    index = args.joint - 1
    if not 1 <= args.joint <= 6:
        raise SystemExit('--joint must be 1..6')

    station = Station.from_task(args.task).open(execute=bool(args.yes))
    robot = station.robot
    rows = []
    try:
        base = measured_q(station)
        print(f'baseline q: {np.round(base, 3).tolist()}')
        if not args.yes:
            for cycle in range(args.cycles):
                sign = 1.0 if cycle % 2 == 0 else -1.0
                target = base.copy()
                target[index] += sign * args.step_rad
                print(f'cycle {cycle + 1}: would move joint {args.joint} '
                      f'{sign * args.step_rad:+.3f} rad -> {np.round(target, 3).tolist()}')
            print('dry run only; re-run with --yes to touch the arm')
            return 0

        prepared = robot.prepare_motion()
        print(f'prepare_motion: {prepared}')
        time.sleep(0.2)                      # let the mode switch settle
        base = measured_q(station)           # baseline after enable

        bad = 0
        for cycle in range(args.cycles):
            direction = 1.0 if cycle % 2 == 0 else -1.0
            before = measured_q(station)
            target = before.copy()
            target[index] += direction * args.step_rad
            if robot.guard.limits.violates(target):
                raise SystemExit('joint limit violated; stopping')
            try:
                robot.check_workspace_path(before, target)
            except Exception as error:  # noqa: BLE001
                raise SystemExit(f'workspace refused: {error}')
            clearance = fingertip_z(robot, target)
            if clearance < args.min_fingertip_m:
                raise SystemExit(f'finger tips would reach {clearance:.3f} m; stopping')

            started = time.monotonic()
            robot.move_j(target, use_native=True, wait=False, speed=0.05, accel=0.1)
            deadline = started + args.settle_timeout_s
            while True:
                now = measured_q(station)
                if float(np.max(np.abs(now - target))) <= args.tolerance_rad:
                    break
                if time.monotonic() > deadline:
                    break
                time.sleep(0.02)
            after = measured_q(station)
            commanded = float(target[index] - before[index])
            measured = float(after[index] - before[index])
            error = float(after[index] - target[index])
            overshoot = abs(measured) > 2.0 * abs(commanded) + 1e-3
            row = {'cycle': int(cycle) + 1, 'direction': float(direction),
                   'commanded_rad': commanded, 'measured_rad': measured,
                   'residual_rad': error,
                   'elapsed_s': round(float(time.monotonic() - started), 2),
                   'overshoot': bool(overshoot)}
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in row.items()}))
            if abs(error) > args.tolerance_rad or overshoot:
                bad += 1
                print('   -> step did not match the command; stopping', flush=True)
                break

        final = measured_q(station)
        print(f'final q: {np.round(final, 3).tolist()}')
        print('max |residual|:', round(max((abs(r['residual_rad']) for r in rows), default=0.0), 4),
              'rad | overshoots:', sum(1 for r in rows if r['overshoot']))
        return 0 if not bad else 1
    finally:
        # Keep a holding arm on failure; only close when nothing was sent.
        if not args.yes or not rows:
            station.close()
        else:
            print('leaving the arm enabled and holding; disable it explicitly')


if __name__ == '__main__':
    raise SystemExit(main())
