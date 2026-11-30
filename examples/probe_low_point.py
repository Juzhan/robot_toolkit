"""Record the lowest finger-tip height while an operator drags the arm.

Read-only: the station opens without an execute link, so nothing is commanded.
Drag the gripper straight down until the finger tips just touch the table, then
stop; the minimum seen during the window is the physical floor this setup must
respect. The finger tips are 1.58 cm beyond the control point along tool +z, so
the height is computed from the measured pose, not from a fixed z offset.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from robot_toolkit.agent import Station

FINGERTIP_BELOW_CONTROL_M = 0.0158


def fingertip_z(control_pose) -> float:
    matrix = np.asarray(control_pose, float)
    return float(matrix[2, 3] + matrix[2, 2] * FINGERTIP_BELOW_CONTROL_M)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='piper_agent')
    parser.add_argument('--seconds', type=float, default=120.0)
    parser.add_argument('--json', help='write the probe report here')
    parser.add_argument('--min-fingertip-m', type=float, default=None,
                        help='print a pass/fail line against this threshold')
    args = parser.parse_args(argv)

    station = Station.from_task(args.task).open(execute=False)
    try:
        samples = []
        deadline = time.monotonic() + max(1.0, args.seconds)
        while time.monotonic() < deadline:
            state = station.read()
            pose = np.asarray(state.T_world_control, float)
            samples.append({'t': time.time(), 'fingertip_z_m': fingertip_z(pose),
                            'control_xyz_m': [float(v) for v in pose[:3, 3]],
                            'tool_z': [float(v) for v in pose[:3, 2]],
                            'q': [float(v) for v in np.asarray(state.q, float)]})
            time.sleep(0.05)
    finally:
        station.close()

    lowest = min(samples, key=lambda item: item['fingertip_z_m'])
    z = lowest['fingertip_z_m']
    print(f'samples: {len(samples)} over {args.seconds:.0f} s')
    print(f'lowest fingertip z : {z:.4f} m')
    print(f'control xyz there  : {[round(v, 4) for v in lowest["control_xyz_m"]]}')
    print(f'tool z axis there  : {[round(v, 3) for v in lowest["tool_z"]]} '
          f'(tilt {np.degrees(np.arccos(np.clip(-lowest["tool_z"][2], -1, 1))):.0f} deg from vertical)')
    print(f'joints there       : {[round(v, 3) for v in lowest["q"]]}')
    if args.min_fingertip_m is not None:
        verdict = 'OK' if z >= args.min_fingertip_m else 'TOO LOW'
        print(f'against --min-fingertip-m {args.min_fingertip_m:.3f}: {verdict}')
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as stream:
            json.dump({'lowest': lowest, 'samples': len(samples),
                       'seconds': args.seconds}, stream, indent=2)
        print(f'written: {args.json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
