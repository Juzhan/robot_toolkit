"""Stack the red block on the green one, or ``--reset`` the blocks apart (robot_toolkit.agent.blocks).

Dry run by default (plans and checks the first approach, sends nothing); ``--yes`` moves the arm.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robot_toolkit.agent import Station, blocks
from robot_toolkit.agent.remote import RemoteStation, remote_url


class Timed:
    """Station proxy that totals wall time per method."""

    def __init__(self, inner):
        self._inner, self.spent = inner, {}

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def call(*a, **k):
            began = time.monotonic()
            try:
                return attr(*a, **k)
            finally:
                n, t = self.spent.get(name, (0, 0.0))
                self.spent[name] = (n + 1, t + time.monotonic() - began)
        return call


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='piper_agent')
    parser.add_argument('--station-url', default='')
    parser.add_argument('--camera', default='', help="scene camera (default: the station's)")
    parser.add_argument('--hover-m', type=float, default=0.10)
    parser.add_argument('--grasp-inset-m', type=float, default=0.015)
    parser.add_argument('--release-gap-m', type=float, default=0.002,
                        help='block bottom above the surface at release (it drops this far)')
    parser.add_argument('--max-xy-m', type=float, default=0.03)
    parser.add_argument('--sam3-url', default='http://127.0.0.1:6767')
    parser.add_argument('--seed', type=int, default=None, help='reset layout seed')
    parser.add_argument('--yes', action='store_true', help='move the arm')
    parser.add_argument('--reset', action='store_true',
                        help='spread all blocks on the table, apart, near where they are')
    options = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
    settings = blocks.Settings(reset=options.reset, yes=options.yes, seed=options.seed,
                               camera=options.camera, hover_m=options.hover_m,
                               grasp_inset_m=options.grasp_inset_m,
                               release_gap_m=options.release_gap_m, max_xy_m=options.max_xy_m,
                               sam3_url=options.sam3_url)
    began = time.monotonic()
    url = remote_url(options.station_url)
    station = Timed((RemoteStation(url) if url else Station.from_task(options.task))
                    .open(execute=options.yes))
    try:
        return blocks.run(station, settings)
    except blocks.Refused as refusal:
        print(f'stopped: {refusal}', flush=True)
        return 1
    finally:
        print(f'time: total {time.monotonic() - began:.1f} s, arm moving {settings.motion_s:.1f} s; '
              + ', '.join(f'{name} {n}x {t:.1f} s' for name, (n, t)
                          in sorted(station.spent.items(), key=lambda kv: -kv[1][1])),
              flush=True)
        # A stopped run keeps the arm enabled and holding; never drop it.
        if not options.yes:
            station.close()


if __name__ == '__main__':
    raise SystemExit(main())
