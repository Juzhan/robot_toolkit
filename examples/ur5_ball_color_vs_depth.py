"""Compare the colour-only and the depth ball position of a fixed camera (read-only, no motion).

Rest the ball at a few places on the paddle, near the policy's HOME, and run this for each:

    python -m robot_toolkit.examples.ur5_ball_color_vs_depth --deploy ur5e_pingpong_ext_low

Both detectors see the same frames. Depth measures the ball itself; colour assumes it rests on the
calibrated face. A difference of a few millimetres that stays the same across the face is fine for
``ball_measurement: color``; a large one, or one that changes with the place, means the camera or the
paddle mount (``T_tcp_blade``, ``camera_extrinsics_adjust``) needs calibrating again.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from ..agent.station_client import StationClient
from ..policy.ball import ColorBallDetector, RgbdBallDetector
from ..policy.runner import DeployConfig, external_frame, load_geometry

BLADE_RADIUS_M, BALL_RADIUS_M = 0.075, 0.02
FINE_MM = 6.0


def compare(station, deploy: DeployConfig, frames: int = 30) -> dict:
    """Median ball position (mm, blade frame) by both methods over ``frames`` captures."""
    geometry = load_geometry(deploy, 6)
    if geometry.camera_kind != "external":
        raise ValueError(f"{deploy.camera} is not a fixed camera")
    setup = (geometry.K, geometry.shape, BLADE_RADIUS_M, BALL_RADIUS_M, deploy.hsv_lo, deploy.hsv_hi)
    detectors = {"color": ColorBallDetector(*setup, rest_height_m=geometry.ball_rest_height_m),
                 "depth": RgbdBallDetector(*setup)}
    positions, seen = {name: [] for name in detectors}, dict.fromkeys(detectors, 0)
    for _ in range(frames):
        frame = external_frame(station, deploy.camera, geometry)
        T_world_blade = np.asarray(station.control_pose(station.read()["q"]), float) @ geometry.T_tcp_blade
        found = {}
        for name, detector in detectors.items():
            detector.set_pose(np.linalg.inv(frame["T_world_optical"]) @ T_world_blade, frame["T_world_optical"])
            result = detector.detect(frame["rgb"], frame["depth"])
            if result["status"] == "seen":
                seen[name] += 1
                found[name] = result["on_blade_m"]
        if len(found) == 2:
            for name, value in found.items():
                positions[name].append(value)
    report = {"frames": frames, "seen": seen, "view_angle_deg": detectors["color"].view_angle_deg()}
    if positions["color"]:
        color, depth = (np.median(np.asarray(positions[name]) * 1000, axis=0) for name in ("color", "depth"))
        report.update(color_mm=color, depth_mm=depth, difference_mm=math.hypot(*(color - depth)[:2]),
                      face_height_error_mm=float(depth[2] - BALL_RADIUS_M * 1000))
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--deploy", default="ur5e_pingpong_ext_low")
    parser.add_argument("--url", help="station URL (default: the deploy config's)")
    parser.add_argument("--frames", type=int, default=30)
    args = parser.parse_args(argv)
    deploy = DeployConfig.load(args.deploy)
    with StationClient(args.url or deploy.station_url) as station:
        report = compare(station, deploy, args.frames)
    print(f"seen: color {report['seen']['color']}, depth {report['seen']['depth']} of {report['frames']} frames; "
          f"view angle {report['view_angle_deg']:.0f} deg")
    if "difference_mm" not in report:
        print("no frame where both methods saw the ball")
        return 1
    print(f"color (u, w) = {np.round(report['color_mm'][:2], 1).tolist()} mm, "
          f"depth (u, w) = {np.round(report['depth_mm'][:2], 1).tolist()} mm")
    print(f"difference {report['difference_mm']:.1f} mm "
          f"({'fine' if report['difference_mm'] <= FINE_MM else 'TOO LARGE: check the calibration'}); "
          f"depth puts the ball {report['face_height_error_mm']:+.1f} mm off its calibrated height")
    return 0 if report["difference_mm"] <= FINE_MM else 1


if __name__ == "__main__":
    raise SystemExit(main())
