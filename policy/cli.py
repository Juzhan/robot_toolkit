"""``rtk policy``: deploy, cache and offline-check joint-delta policies from training checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from .ball import WristBallDetector, view_angle_deg
from .bundle import ManifestError
from .export import export_checkpoint, export_legacy
from .runner import DeployConfig, DeployError, load_geometry, mount_check_threshold
from .source import SnapshotError, load_policy


def _add_source_arguments(parser, required: bool = True) -> None:
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument("--checkpoint",
                       help="RLinf training checkpoint: <run>/<experiment>/checkpoints/global_step_N or a "
                            "full_weights.pt file")
    group.add_argument("--bundle", help="bundle directory cache (policy.json + actor.npz)")
    group.add_argument("--legacy-controller", help="legacy so101-piper controller .pt (needs --template)")
    parser.add_argument("--template", default=None,
                        help="legacy controller template (configs/policy/templates/, e.g. piper_joint_delta)")


def _run(args) -> int:
    from . import runner

    runner.install_sigterm()
    if (not math.isfinite(args.seconds)
            or not 1 <= args.seconds <= (3600 if args.standby else 60)):
        raise ValueError("seconds must be between 1 and 60 (3600 with --standby)")
    bundle = load_policy(checkpoint=args.checkpoint, bundle=args.bundle,
                         legacy_controller=args.legacy_controller, template=args.template)
    if args.live and not args.standby:
        print("LIVE: the robot will move (clamp/check, move home, stream servo targets)", flush=True)
    runner.run(bundle, args.deploy, live=args.live, seconds=args.seconds, standby=args.standby,
               url=args.url)
    return 0


def _export(args) -> int:
    if args.checkpoint:
        if args.template:
            raise ValueError("--template only applies to --legacy-controller")
        bundle = export_checkpoint(args.checkpoint, args.out)
    elif args.bundle:
        raise ValueError("--bundle is already a cache; export needs --checkpoint or --legacy-controller")
    else:
        if not args.template:
            raise ValueError("--legacy-controller requires --template")
        bundle = export_legacy(args.legacy_controller, args.template, args.out)
    print(json.dumps({"bundle": str(bundle.path), "layers": bundle.layers, "obs": bundle.describe_obs(),
                      "history_order": bundle.history_order, "source": bundle.manifest["source"]}, indent=2))
    return 0


def _source_line(manifest: dict) -> str:
    source = manifest.get("source", {})
    kind = source.get("kind", "unknown")
    path = source.get("weights") or source.get("path") or source.get("checkpoint") or "?"
    line = f"source: {kind} {path}"
    if source.get("snapshot"):
        line += f"  snapshot: {source['snapshot']}"
    return line


def _check(args) -> int:
    bundle = load_policy(checkpoint=args.checkpoint, bundle=args.bundle,
                         legacy_controller=args.legacy_controller, template=args.template)
    deploy = DeployConfig.load(args.deploy)
    geometry = load_geometry(deploy, bundle.joint_count)
    angle = view_angle_deg(geometry.T_camera_blade)
    print(_source_line(bundle.manifest))
    if bundle.path is not None:
        print(f"bundle: {bundle.path}")
    print(f"format: {bundle.format}  robot: {bundle.robot}  joints: {bundle.joint_count}  dt: {bundle.decision_dt_s:.6f} s")
    print(f"history_order: {bundle.history_order}")
    print(f"obs: {bundle.describe_obs()}")
    print(f"network: activation=tanh layers={bundle.layers}")
    print(f"action: step_rad={bundle.action['step_rad']} ema={bundle.action['ema']} "
          f"max_offset_rad={bundle.action['max_offset_rad']}")
    print(f"home_rad: {np.round(bundle.home_rad, 6).tolist()}  shift: {np.round(geometry.home_shift, 6).tolist()}")
    print(f"observation: blade_radius_m={bundle.observation['blade_radius_m']} "
          f"ball_radius_m={bundle.observation['ball_radius_m']} fd_alpha={bundle.observation['fd_alpha']} "
          f"action_history={bundle.observation['action_history']} "
          f"integral_tau_s={bundle.observation['integral_tau_s']}")
    print(f"deploy: {deploy.path}  camera: {deploy.camera}  calibration: {deploy.calibration}"
          + (f"  mount: {deploy.mount}" if deploy.mount else "  (T_tcp_blade)"))
    print("T_camera_blade:\n" + "\n".join("  " + " ".join(f"{v:+.6f}" for v in row)
                                          for row in geometry.T_camera_blade))
    refused = angle > deploy.max_view_angle_deg
    print(f"view angle: {angle:.2f} deg (max {deploy.max_view_angle_deg:.2f} deg) -> "
          + ("REFUSED: blade is edge-on to the camera; the ball cannot be located" if refused else "ok"))
    threshold = mount_check_threshold(deploy, geometry)
    print("mount check: " + (f"face={threshold[0]} min_iou={threshold[1]:.2f}" if threshold else "disabled"))
    detector = WristBallDetector(geometry.K, geometry.T_camera_blade, geometry.shape,
                                 bundle.observation["blade_radius_m"], bundle.observation["ball_radius_m"],
                                 deploy.hsv_lo, deploy.hsv_hi)
    print(f"detector: focal={detector.focal:.1f} px  image {geometry.shape[1]}x{geometry.shape[0]}  "
          f"blade_radius={detector.blade_radius} m  ball_radius={detector.ball_radius} m")
    status = 1 if refused else 0
    if args.image:
        import cv2

        image = cv2.imread(str(args.image))
        if image is None:
            print(f"error: cannot read image {args.image}", file=sys.stderr)
            return 2
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != geometry.shape:
            detector = WristBallDetector(geometry.K, geometry.T_camera_blade, rgb.shape[:2],
                                         bundle.observation["blade_radius_m"], bundle.observation["ball_radius_m"],
                                         deploy.hsv_lo, deploy.hsv_hi)
        detection = detector.detect(rgb)
        print("detection: " + json.dumps(detection))
        print(f"occluders: {detector.occluders(rgb)} px  face_coverage: {detector.face_coverage(rgb):.3f}")
        if threshold is not None:
            print(f"mount iou: {detector.face_iou(rgb, threshold[0]):.3f} (min {threshold[1]:.2f})")
        overlay_path = args.image.rsplit(".", 1)[0] + "_overlay.png" if "." in args.image else args.image + "_overlay.png"
        cv2.imwrite(overlay_path, detector.overlay(rgb, detection))
        print(f"overlay: {overlay_path}")
    else:
        print("no --image: skipping detection on a frame")
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="rtk policy",
        description="Run, cache and offline-check joint-delta policies from RLinf training checkpoints.")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run a policy on a station (dry run unless --live)")
    _add_source_arguments(run_parser)
    run_parser.add_argument("--deploy", required=True, help="deploy config name (configs/policy/) or path")
    run_parser.add_argument("--live", action="store_true", help="MOVE THE ROBOT (default: read-only dry run)")
    run_parser.add_argument("--seconds", type=float, default=8.0)
    run_parser.add_argument("--standby", action="store_true",
                            help="wait for the ball for the whole session; go home when lost, wait for the next")
    run_parser.add_argument("--url", default=None, help="station URL (overrides the deploy config)")
    run_parser.set_defaults(func=_run)

    export_parser = sub.add_parser("export", help="write a policy.json + actor.npz bundle cache")
    _add_source_arguments(export_parser)
    export_parser.add_argument("out", help="bundle output directory")
    export_parser.set_defaults(func=_export)

    check_parser = sub.add_parser("check", help="offline: derive/validate the policy spec and deploy geometry")
    _add_source_arguments(check_parser)
    check_parser.add_argument("--deploy", required=True)
    check_parser.add_argument("--image", default=None, help="optional wrist image to run the detector on")
    check_parser.set_defaults(func=_check)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ManifestError, SnapshotError, DeployError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
