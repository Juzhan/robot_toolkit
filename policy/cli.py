"""``rtk policy``: deploy, cache and offline-check joint-delta policies from training checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from .ball import WristBallDetector, view_angle_deg
from .bundle import ManifestError, observation_layout_name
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
    parser.add_argument("--estimation-source", default=None,
                        help="ball-estimator checkpoints: the training workspace's shared/estimation directory "
                             "(default: found above the run directory)")
    parser.add_argument("--allow-estimation-change", action="store_true",
                        help="accept shared/estimation files modified after the training run started")


def _load(args):
    return load_policy(checkpoint=args.checkpoint, bundle=args.bundle, legacy_controller=args.legacy_controller,
                       template=args.template, estimation_source=args.estimation_source,
                       allow_estimation_change=args.allow_estimation_change)


def _parse_segment_selection(values):
    """``--segment a --segment b,c`` -> ['a', 'b', 'c'] (None when no selection was given)."""
    if not values:
        return None
    names = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                names.append(part)
    if not names:
        raise ValueError("--segment needs one or more segment names")
    return names


def _require_single_source(args, option: str) -> None:
    sources = [bool(args.checkpoint), bool(args.bundle), bool(args.legacy_controller)]
    if sum(sources) != 1:
        raise ValueError(f"{option} needs exactly one of --checkpoint, --bundle or --legacy-controller "
                         "(or use --sequence <cfg>)")


def _run(args) -> int:
    from . import runner

    runner.install_sigterm()
    if (not math.isfinite(args.seconds)
            or not 1 <= args.seconds <= (3600 if args.standby else 60)):
        raise ValueError("seconds must be between 1 and 60 (3600 with --standby)")
    thresholds = None
    if args.contact_min_nm is not None:
        try:
            thresholds = [float(part) for part in args.contact_min_nm.split(",")]
        except ValueError as error:
            raise ValueError("--contact-min-nm must be comma-separated numbers, e.g. "
                             "2.5,4.5,3.5,2.0,1.2,1.2") from error
        if not thresholds or any(not math.isfinite(v) or v < 0 for v in thresholds):
            raise ValueError("--contact-min-nm values must be finite and non-negative")
    if args.live and not args.standby:
        print("LIVE: the robot will move (clamp/check, move home, stream servo targets)", flush=True)
    if args.sequence:
        if args.deploy or args.checkpoint or args.bundle or args.legacy_controller or args.template:
            raise ValueError("--sequence cannot be combined with --deploy or a bundle/checkpoint source")
        from .sequence import load_sequence, run_sequence

        selection = _parse_segment_selection(args.segment)
        sequence = load_sequence(args.sequence, select=selection)
        names = [seg.name for seg in sequence.segments]
        print(f"SEQUENCE {sequence.path}: segments {names} (one session, one station, one camera loop)"
              f"{' - single-bundle run' if len(names) == 1 else ''}", flush=True)
        run_sequence(sequence, live=args.live, seconds=args.seconds, standby=args.standby,
                     url=args.url, contact_min_threshold_nm=thresholds,
                     allow_smoothing_override=getattr(args, "allow_smoothing_override", False))
        return 0
    if args.segment:
        raise ValueError("--segment applies to --sequence")
    if not args.deploy:
        raise ValueError("run needs --sequence <cfg> or --deploy <cfg> with --checkpoint/--bundle/--legacy-controller")
    _require_single_source(args, "run")
    bundle = _load(args)
    runner.run(bundle, args.deploy, live=args.live, seconds=args.seconds, standby=args.standby,
               url=args.url, contact_min_threshold_nm=thresholds,
               allow_smoothing_override=getattr(args, "allow_smoothing_override", False))
    return 0


def _export(args) -> int:
    if args.checkpoint:
        if args.template:
            raise ValueError("--template only applies to --legacy-controller")
        bundle = export_checkpoint(args.checkpoint, args.out, args.estimation_source, args.allow_estimation_change)
    elif args.bundle:
        raise ValueError("--bundle is already a cache; export needs --checkpoint or --legacy-controller")
    else:
        if not args.template:
            raise ValueError("--legacy-controller requires --template")
        bundle = export_legacy(args.legacy_controller, args.template, args.out)
    report = {"bundle": str(bundle.path), "format": bundle.format, "layers": bundle.layers,
              "obs": bundle.describe_obs(), "history_order": bundle.history_order,
              "source": bundle.manifest["source"]}
    if bundle.estimator is not None:
        report["estimator"] = {"estimation": str(bundle.estimation_dir),
                               "files": bundle.estimator["code"]["files"],
                               "modified_after_training_start":
                                   bundle.estimator["code"].get("modified_after_training_start")}
    print(json.dumps(report, indent=2))
    return 0


def _source_line(manifest: dict) -> str:
    source = manifest.get("source", {})
    kind = source.get("kind", "unknown")
    path = source.get("weights") or source.get("path") or source.get("checkpoint") or "?"
    line = f"source: {kind} {path}"
    if source.get("snapshot"):
        line += f"  snapshot: {source['snapshot']}"
    return line


def _check_sequence(args) -> int:
    from .sequence import load_sequence, prepare_sequence

    selection = _parse_segment_selection(args.segment)
    sequence = load_sequence(args.sequence, select=selection)
    prepared = prepare_sequence(sequence, allow_smoothing_override=getattr(args, "allow_smoothing_override", False))
    names = [item.name for item in prepared.segments]
    print(f"sequence: {sequence.path}  segments: {names}  repeat: {sequence.repeat}")
    for item in prepared.segments:
        bundle = item.bundle
        print(f"--- segment {item.name}: bundle={bundle.path} seconds={item.seconds} "
              f"switch_when={item.switch_when} max_wait_s={item.max_wait_s} "
              f"ball_low_threshold_m={item.ball_low_threshold_m}")
        print("  " + _source_line(bundle.manifest))
        print(f"  format: {bundle.format}  layout: {observation_layout_name(bundle.manifest)}  "
              f"robot: {bundle.robot}  joints: {bundle.joint_count}  dt: {bundle.decision_dt_s:.6f} s")
        print(f"  obs: {bundle.describe_obs()}")
        print(f"  network: activation=tanh layers={bundle.layers}")
        if bundle.is_tool_delta:
            print(f"  action: step={np.round(bundle.action['step'], 5).tolist()} "
                  f"bounds={np.round(bundle.action['bounds'], 5).tolist()} ema={bundle.action['ema']}")
        elif bundle.action.get("mode") == "absolute_ema":
            print(f"  action: mode=absolute_ema window_rad={bundle.action['window_rad']} "
                  f"alpha={bundle.action['alpha']}")
        else:
            print(f"  action: step_rad={bundle.action['step_rad']} ema={bundle.action['ema']} "
                  f"max_offset_rad={bundle.action['max_offset_rad']}")
        if bundle.action_contract is not None:
            contract = bundle.action_contract
            print(f"  action_contract: form={contract['form']} ema={contract['ema']} "
                  f"step_rad={contract['step_rad']} target_lpf_s={contract['target_lpf_s']}")
        print(f"  home_rad: {np.round(bundle.home_rad, 6).tolist()}  "
              f"overrides: {json.dumps(item.overrides, sort_keys=True)}  target_lpf_s: {item.target_lpf_s}")
        if bundle.estimator is not None:
            spec = bundle.estimator
            print(f"  estimator: {spec['entity']} process={spec['process']} frame={spec['frame']} "
                  f"measurement_height={spec['measurement_height']} estimate_history={spec['estimate_history']} "
                  f"code={bundle.estimation_dir} (sha256 verified)")
            if spec["code"].get("modified_after_training_start"):
                print(f"  WARNING: estimation files changed after the run started: "
                      f"{spec['code']['modified_after_training_start']}")
            from .estimator import build_estimator

            build_estimator(spec, bundle.estimation_dir)
            print("  estimator: built (torch CPU, one row)")
        print("  controller: built (bundle validated against the shared geometry)")
    geometry = prepared.geometry
    base = sequence.base
    print(f"shared deploy: {sequence.path} (base {base.path})  camera: {base.camera}  "
          f"calibration: {base.calibration}" + (f"  mount: {base.mount}" if base.mount else "  (T_tcp_blade)"))
    print("T_camera_blade:\n" + "\n".join("  " + " ".join(f"{v:+.6f}" for v in row)
                                           for row in geometry.T_camera_blade))
    if geometry.camera_kind == "external":
        refused = False
        print(f"view angle: n/a offline (eye-to-hand {base.camera}; the runner measures the blade view angle "
              f"on the first frame, max {base.max_view_angle_deg:.2f} deg)")
    else:
        angle = view_angle_deg(geometry.T_camera_blade)
        refused = angle > base.max_view_angle_deg
        print(f"view angle: {angle:.2f} deg (max {base.max_view_angle_deg:.2f} deg) -> "
              + ("REFUSED: blade is edge-on to the camera; the ball cannot be located" if refused else "ok"))
    threshold = mount_check_threshold(base, geometry)
    print("mount check: " + (f"face={threshold[0]} min_iou={threshold[1]:.2f}" if threshold else "disabled"))
    print(f"detector: shared, flight_max_m={prepared.flight_max_m} (largest among the segments)  "
          f"blade_radius={prepared.blade_radius_m} m  ball_radius={prepared.ball_radius_m} m")
    print(f"home_rad: {np.round(prepared.home, 6).tolist()}  shift: {np.round(geometry.home_shift, 6).tolist()}")
    print("sequence validated: every bundle matches the shared geometry")
    return 1 if refused else 0


def _check(args) -> int:
    if args.sequence:
        if args.deploy or args.checkpoint or args.bundle or args.legacy_controller or args.template:
            raise ValueError("--sequence cannot be combined with --deploy or a bundle/checkpoint source")
        if args.image:
            raise ValueError("--image is not supported with --sequence")
        return _check_sequence(args)
    if args.segment:
        raise ValueError("--segment applies to --sequence")
    if not args.deploy:
        raise ValueError("check needs --sequence <cfg> or --deploy <cfg> with --checkpoint/--bundle/--legacy-controller")
    _require_single_source(args, "check")
    bundle = _load(args)
    deploy = DeployConfig.load(args.deploy)
    from .contract import ContractError, smoothing_from_contract

    explicit_lpf = (deploy.target_lpf_explicit if deploy.target_lpf_explicit is not None
                    else deploy.target_lpf_s != 0.0)
    try:
        _, smoothing_override, smoothing_message = smoothing_from_contract(
            bundle.action_contract, deploy.target_lpf_s, explicit_lpf,
            allow_override=getattr(args, "allow_smoothing_override", False))
    except ContractError as error:
        raise DeployError(str(error)) from error
    if smoothing_message:
        print("WARNING: " + smoothing_message, flush=True)
    geometry = load_geometry(deploy, bundle.joint_count)
    angle = view_angle_deg(geometry.T_camera_blade)
    print(_source_line(bundle.manifest))
    if bundle.path is not None:
        print(f"bundle: {bundle.path}")
    print(f"format: {bundle.format}  robot: {bundle.robot}  joints: {bundle.joint_count}  dt: {bundle.decision_dt_s:.6f} s")
    print(f"history_order: {bundle.history_order}")
    print(f"obs: {bundle.describe_obs()}")
    print(f"network: activation=tanh layers={bundle.layers}")
    if bundle.is_tool_delta:
        print(f"action: step={np.round(bundle.action['step'], 5).tolist()} "
              f"bounds={np.round(bundle.action['bounds'], 5).tolist()} ema={bundle.action['ema']}")
    elif bundle.action.get("mode") == "absolute_ema":
        print(f"action: mode=absolute_ema window_rad={bundle.action['window_rad']} alpha={bundle.action['alpha']}")
    else:
        print(f"action: step_rad={bundle.action['step_rad']} ema={bundle.action['ema']} "
              f"max_offset_rad={bundle.action['max_offset_rad']}")
    if bundle.action_contract is not None:
        contract = bundle.action_contract
        print(f"action_contract: form={contract['form']} ema={contract['ema']} step_rad={contract['step_rad']} "
              f"window_half_rad={None if contract['window'] is None else contract['window']['half_range_rad']} "
              f"target_lpf_s={contract['target_lpf_s']}")
    print(f"home_rad: {np.round(bundle.home_rad, 6).tolist()}  shift: {np.round(geometry.home_shift, 6).tolist()}")
    if bundle.estimator is None:
        print(f"observation: blade_radius_m={bundle.observation['blade_radius_m']} "
              f"ball_radius_m={bundle.observation['ball_radius_m']} fd_alpha={bundle.observation['fd_alpha']} "
              f"action_history={bundle.observation['action_history']} "
              f"integral_tau_s={bundle.observation['integral_tau_s']}")
    else:
        print("observation: " + " ".join(f"{key}={value}" for key, value in bundle.observation.items()))
        spec = bundle.estimator
        print(f"estimator: {spec['entity']} process={spec['process']} frame={spec['frame']} "
              f"measurement_height={spec['measurement_height']} estimate_history={spec['estimate_history']} "
              f"code={bundle.estimation_dir} (sha256 verified)")
        print(f"estimator ekf: {json.dumps(spec['ekf'], sort_keys=True)}")
        print(f"estimator noise: {json.dumps(spec['noise'] or spec['measurement'], sort_keys=True)}")
        if spec["code"].get("modified_after_training_start"):
            print(f"WARNING: estimation files changed after the run started: "
                  f"{spec['code']['modified_after_training_start']}")
        print(f"deploy estimator: max_blind_s={deploy.estimator.max_blind_s} "
              f"max_image_age_s={deploy.estimator.max_image_age_s} "
              f"fallback_image_age_s={deploy.estimator.fallback_image_age_s}")
        if geometry.T_control_blade is None:
            print("error: the calibration has no tcp_camera; the estimator needs the blade pose", file=sys.stderr)
            return 2
        from .estimator import build_estimator

        build_estimator(spec, bundle.estimation_dir)
        print("estimator: built (torch CPU, one row)")
        if bundle.is_tool_space:
            from .kinematics import SerialChain
            from .toolspace import ToolSpaceEkfController

            tool_space = bundle.manifest["tool_space"]
            chain = SerialChain([(link[0], link[1], link[2]) for link in tool_space["chain"]["links"]],
                                (tool_space["chain"]["tool"][0], tool_space["chain"]["tool"][1]))
            position, rotation = chain.pose(np.asarray(bundle.home_rad, float)[None])
            print(f"tool_space: chain links={len(chain.links)} dof={chain.dof} "
                  f"home_blade_m={np.round(position[0], 5).tolist()}")
            print(f"tool_space FK(HOME) vs manifest: pos {np.abs(position[0] - np.asarray(tool_space['home_position'], float)).max():.2e} m, "
                  f"rot {np.abs(rotation[0] - np.asarray(tool_space['home_rotation'], float)).max():.2e}")
            if bundle.is_tool_delta:
                print(f"l3: {json.dumps(bundle.manifest['l3'], sort_keys=True)}")
            # Controller construction validates the exported chain/HOME and parses the format.
            ToolSpaceEkfController(bundle, np.asarray([pair[0] for pair in tool_space["joint_limits"]], float),
                                   np.asarray([pair[1] for pair in tool_space["joint_limits"]], float),
                                   geometry.home_shift,
                                   T_control_blade=(geometry.T_control_blade if geometry.T_control_blade is not None
                                                    else np.eye(4)),
                                   max_blind_s=deploy.estimator.max_blind_s)
            print("tool_space: controller built (chain HOME verified)")
    print(f"deploy: {deploy.path}  camera: {deploy.camera}  calibration: {deploy.calibration}"
          + (f"  mount: {deploy.mount}" if deploy.mount else "  (T_tcp_blade)"))
    print("T_camera_blade:\n" + "\n".join("  " + " ".join(f"{v:+.6f}" for v in row)
                                          for row in geometry.T_camera_blade))
    if geometry.camera_kind == "external":
        refused = False
        print(f"view angle: n/a offline (eye-to-hand {deploy.camera}; the runner measures the blade view "
              f"angle on the first frame, max {deploy.max_view_angle_deg:.2f} deg)")
    else:
        refused = angle > deploy.max_view_angle_deg
        print(f"view angle: {angle:.2f} deg (max {deploy.max_view_angle_deg:.2f} deg) -> "
              + ("REFUSED: blade is edge-on to the camera; the ball cannot be located" if refused else "ok"))
    threshold = mount_check_threshold(deploy, geometry)
    print("mount check: " + (f"face={threshold[0]} min_iou={threshold[1]:.2f}" if threshold else "disabled"))
    detector = WristBallDetector(geometry.K, geometry.T_camera_blade, geometry.shape,
                                 bundle.observation["blade_radius_m"], bundle.observation["ball_radius_m"],
                                 deploy.hsv_lo, deploy.hsv_hi, flight_max_m=deploy.flight_max_m)
    print(f"detector: focal={detector.focal:.1f} px  image {geometry.shape[1]}x{geometry.shape[0]}  "
          f"blade_radius={detector.blade_radius} m  ball_radius={detector.ball_radius} m  "
          f"flight_max={detector.flight_max_m} m")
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
                                         deploy.hsv_lo, deploy.hsv_hi, flight_max_m=deploy.flight_max_m)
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
    _add_source_arguments(run_parser, required=False)
    run_parser.add_argument("--deploy", default=None, help="deploy config name (configs/policy/) or path")
    run_parser.add_argument("--sequence", default=None,
                            help="sequence config (one or several policies in one session); replaces --deploy")
    run_parser.add_argument("--segment", action="append", default=None, metavar="NAME[,NAME]",
                            help="with --sequence: run only the named segment(s) (repeatable or comma list)")
    run_parser.add_argument("--live", action="store_true", help="MOVE THE ROBOT (default: read-only dry run)")
    run_parser.add_argument("--seconds", type=float, default=8.0)
    run_parser.add_argument("--standby", action="store_true",
                            help="wait for the ball for the whole session; go home when lost, wait for the next")
    run_parser.add_argument("--url", default=None, help="station URL (overrides the deploy config)")
    run_parser.add_argument("--contact-min-nm", default=None, metavar="T1,T2,...",
                            help="opt-in per-joint minimum contact thresholds in N·m for this servo "
                                 "session (clamped by the station's policy_max_threshold_nm)")
    run_parser.add_argument("--allow-smoothing-override", action="store_true",
                            help="use an explicit deploy target_lpf_s that contradicts the bundle action_contract "
                                 "(logged)")
    run_parser.set_defaults(func=_run)

    export_parser = sub.add_parser("export", help="write a policy.json + actor.npz bundle cache (estimator "
                                   "policies: the full deploy bundle with estimator.json, estimation/, snapshot/, "
                                   "checkpoint/)")
    _add_source_arguments(export_parser)
    export_parser.add_argument("out", help="bundle output directory")
    export_parser.set_defaults(func=_export)

    check_parser = sub.add_parser("check", help="offline: derive/validate the policy spec and deploy geometry")
    _add_source_arguments(check_parser, required=False)
    check_parser.add_argument("--deploy", default=None)
    check_parser.add_argument("--sequence", default=None,
                              help="sequence config: validate every bundle against the shared geometry")
    check_parser.add_argument("--segment", action="append", default=None, metavar="NAME[,NAME]",
                              help="with --sequence: check only the named segment(s)")
    check_parser.add_argument("--image", default=None, help="optional wrist image to run the detector on")
    check_parser.add_argument("--allow-smoothing-override", action="store_true",
                              help="accept an explicit deploy target_lpf_s that contradicts the bundle "
                                   "action_contract (logged)")
    check_parser.set_defaults(func=_check)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ManifestError, SnapshotError, DeployError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
