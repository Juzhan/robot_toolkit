"""Read-only comparison of ball-on-blade detections from the wrist and fixed cameras (Piper ping-pong).

The arm is never commanded: the station is only read (``read``/``capture``/``control_pose``). Put a ball
on the paddle at HOME (or let it roll) and run for a few seconds. The wrist camera uses the calibrated
``T_camera_blade``; each fixed camera (``side_camera``, ``external_camera``) uses the blade pose at the
frame's capture time, ``FK(q_capture) @ T_tcp_blade``, and the RGB-D detector. Every camera reports the
ball in the blade frame, frame ages and view angles; the report adds detection rates, white noise,
bias against the wrist estimate and the relative lag from cross-correlating a rolling motion.

    python -m robot_toolkit.examples.piper_ball_camera_compare --seconds 10
    python -m robot_toolkit.examples.piper_ball_camera_compare --seconds 10 --cameras wrist_camera side_camera
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..agent.station_client import StationClient
from ..policy.ball import RgbdBallDetector, WristBallDetector, view_angle_deg
from ..policy.runner import frame_clock_offset, joint_at

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT.parent / "StrangeLoop/data/real-robot/pingpong/camera_compare"
SIDE_CONFIG = ROOT / "configs/policy/piper_pingpong_side.json"
EXT_CONFIG = ROOT / "configs/policy/piper_pingpong_ext.json"
WRIST_CONFIG = ROOT / "configs/policy/piper_pingpong.json"
BLADE_RADIUS_M = 0.08
BALL_RADIUS_M = 0.02


def _capture(station: StationClient, camera: str, depth: bool) -> tuple[dict, float, float]:
    began = time.perf_counter()
    frames = station.call("station.capture", [camera], depth=depth)
    receipt = time.perf_counter()
    frame = dict(frames[camera])
    if frame.get("depth_m") is None and frame.get("depth_mm") is not None:
        frame["depth_m"] = np.asarray(frame.pop("depth_mm"), np.float32) / 1000.0
    return frame, began, receipt


def _white_noise(samples: list[list[float]]) -> dict:
    """Per-axis and combined white noise (mm): 1.4826*MAD(diff)/sqrt(2) of consecutive positions."""
    arr = np.asarray(samples, float)
    if len(arr) < 4:
        return {"white_std_mm": None}
    diff = np.diff(arr, axis=0)
    mad = np.median(np.abs(diff - np.median(diff, axis=0)), axis=0)
    noise = 1.4826 * mad / math.sqrt(2.0) * 1000.0
    return {"white_std_mm": [float(v) for v in noise], "white_std_norm_mm": float(np.linalg.norm(noise)),
            "motion_std_mm": [float(v) for v in np.std(arr, axis=0) * 1000.0]}


def _pair_report(reference: dict, other: dict, grid_dt: float = 0.01, max_lag_s: float = 0.5) -> dict:
    """Bias of ``other`` against ``reference`` and relative lag from cross-correlating motion."""
    r_t, r_p = np.asarray(reference["t"]), np.asarray(reference["pos"], float)
    o_t, o_p = np.asarray(other["t"]), np.asarray(other["pos"], float)
    if len(r_t) < 4 or len(o_t) < 4:
        return {"bias_mm": None, "relative_lag_s": None, "reason": "too_few_detections"}
    lo, hi = max(r_t.min(), o_t.min()), min(r_t.max(), o_t.max())
    if hi - lo < 0.2:
        return {"bias_mm": None, "relative_lag_s": None, "reason": "short_overlap"}
    grid = np.arange(lo, hi, grid_dt)
    rp = np.column_stack([np.interp(grid, r_t, r_p[:, k]) for k in range(3)])
    op = np.column_stack([np.interp(grid, o_t, o_p[:, k]) for k in range(3)])
    delta = (op - rp) * 1000.0
    report = {"bias_mm": [float(v) for v in np.median(delta, axis=0)],
              "bias_norm_mm": float(np.linalg.norm(np.median(delta, axis=0))),
              "bias_std_mm": [float(v) for v in np.std(delta, axis=0)],
              "motion_std_mm": float(np.linalg.norm(np.std(rp, axis=0) * 1000.0)),
              "relative_lag_s": None}
    if report["motion_std_mm"] < 3.0:
        report["lag_reason"] = "ball_static"
        return report
    max_k = round(max_lag_s / grid_dt)
    n = len(grid)
    best = None
    for k in range(-max_k, max_k + 1):
        a0, a1 = max(0, -k), min(n, n - k)
        if a1 - a0 < max(20, n // 2):
            continue
        r_sub = rp[a0:a1]
        o_sub = op[a0 + k:a1 + k]
        r_sig = np.concatenate([r_sub[:, 0] - r_sub[:, 0].mean(), r_sub[:, 1] - r_sub[:, 1].mean()])
        o_sig = np.concatenate([o_sub[:, 0] - o_sub[:, 0].mean(), o_sub[:, 1] - o_sub[:, 1].mean()])
        denom = float(np.linalg.norm(r_sig) * np.linalg.norm(o_sig))
        corr = float(r_sig @ o_sig / denom) if denom > 0 else 0.0
        if best is None or corr > best[0]:
            best = (corr, k)
    if best is not None:
        # Positive lag: other's samples at later times match reference's earlier ones => other lags.
        report["relative_lag_s"] = float(best[1] * grid_dt)
        report["lag_correlation"] = float(best[0])
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8770")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--cameras", nargs="+", default=["wrist_camera", "side_camera", "external_camera"])
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 120:
        raise ValueError("--seconds must be between 1 and 120")
    side_cfg = json.loads(SIDE_CONFIG.read_text(encoding="utf-8"))
    wrist_cfg = json.loads(WRIST_CONFIG.read_text(encoding="utf-8"))
    calibration = json.loads((ROOT / side_cfg["calibration"]).read_text(encoding="utf-8"))
    mount = json.loads(Path(wrist_cfg["mount"]).read_text(encoding="utf-8"))
    ext_cfg = json.loads(EXT_CONFIG.read_text(encoding="utf-8")) if EXT_CONFIG.is_file() else side_cfg
    T_wrist_camera_blade = np.asarray(mount["T_camera_blade"], float)
    fixed_settings = {}
    for camera, cfg in (("side_camera", side_cfg), ("external_camera", ext_cfg)):
        wrist_camera_blade = None
        if cfg.get("wrist_mount") is not None:
            wrist_mount = json.loads(Path(cfg["wrist_mount"]).read_text(encoding="utf-8"))
            wrist_camera_blade = np.asarray(wrist_mount["T_camera_blade"], float)
        fixed_settings[camera] = {
            "T_tcp_blade": np.asarray(cfg["T_tcp_blade"], float),
            "adjust": (None if cfg.get("camera_extrinsics_adjust") is None
                       else np.asarray(cfg["camera_extrinsics_adjust"], float)),
            "T_wrist_camera_blade": wrist_camera_blade,
            "ball_rest_height_m": cfg.get("ball_rest_height_m"),
        }
    hsv_lo, hsv_hi = wrist_cfg["ball"]["hsv_lo"], wrist_cfg["ball"]["hsv_hi"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = {camera: [] for camera in args.cameras}
    overlays = {}
    with StationClient(args.url, timeout_s=20) as station:
        clock = time.perf_counter
        began = clock()
        station.read()
        read_rtt = clock() - began
        clock_offset = None
        joint_history: list[tuple[float, np.ndarray]] = []
        detectors = {}
        for camera in args.cameras:
            entry = calibration["cameras"].get(camera)
            if entry is None:
                raise ValueError(f"calibration has no camera {camera!r}")
            K = np.asarray(entry["intrinsics"], float)
            shape = (int(entry.get("height", 480)), int(entry.get("width", 640)))
            if camera == "wrist_camera":
                detectors[camera] = WristBallDetector(K, T_wrist_camera_blade, shape,
                                                      BLADE_RADIUS_M, BALL_RADIUS_M, hsv_lo, hsv_hi)
            else:
                if entry.get("base_camera") is None:
                    raise ValueError(f"{camera!r} is not eye-to-hand (no base_camera)")
                detector = RgbdBallDetector(K, shape, BLADE_RADIUS_M, BALL_RADIUS_M, hsv_lo, hsv_hi)
                settings = fixed_settings.get(camera)
                if (settings is not None and settings["T_wrist_camera_blade"] is not None
                        and settings["ball_rest_height_m"] is not None):
                    detector.set_wrist_measurement(settings["T_wrist_camera_blade"],
                                                   settings["ball_rest_height_m"])
                detectors[camera] = detector
        started = clock()
        while clock() - started < args.seconds:
            for camera in args.cameras:
                depth_wanted = camera != "wrist_camera"
                frame, capture_began, receipt = _capture(station, camera, depth_wanted)
                rgb = np.asarray(frame["rgb"], np.uint8)
                depth = frame.get("depth_m")
                depth = None if depth is None else np.asarray(depth, np.float32)
                state = station.read()
                joint_history.append((clock(), np.asarray(state["q"], float)))
                if clock_offset is None:
                    clock_offset = frame_clock_offset(station, clock, read_rtt, float(frame["t"]), receipt,
                                                      receipt - capture_began)
                t_local = float(frame["t"]) + clock_offset
                record = {"t": t_local, "age_s": receipt - t_local, "capture_s": receipt - capture_began}
                detector = detectors[camera]
                if camera == "wrist_camera":
                    detection = detector.detect(rgb)
                    record["view_angle_deg"] = detector.view_angle_deg()
                else:
                    q_capture = joint_at(joint_history, t_local)
                    settings = fixed_settings.get(camera)
                    T_world_optical = frame.get("T_world_optical")
                    T_world_optical = (np.asarray(calibration["cameras"][camera]["base_camera"], float)
                                       if T_world_optical is None else np.asarray(T_world_optical, float))
                    if settings is not None and settings["adjust"] is not None:
                        T_world_optical = settings["adjust"] @ T_world_optical
                    T_tcp_blade = (np.asarray(side_cfg["T_tcp_blade"], float) if settings is None
                                   else settings["T_tcp_blade"])
                    T_world_blade = np.asarray(station.control_pose(q_capture), float) @ T_tcp_blade
                    T_camera_blade = np.linalg.inv(T_world_optical) @ T_world_blade
                    detector.set_pose(T_camera_blade, T_world_optical)
                    detection = detector.detect(rgb, depth)
                    record["view_angle_deg"] = view_angle_deg(T_camera_blade)
                    record["q_capture"] = q_capture.tolist()
                record["status"] = detection.get("status")
                if detection.get("status") == "seen":
                    record["pos"] = detection["on_blade_m"]
                    record["pixel"] = detection["pixel"]
                    if "world_m" in detection:
                        record["world_m"] = detection["world_m"]
                if camera not in overlays:
                    overlays[camera] = detector.overlay(rgb, detection)
                records[camera].append(record)
                if record["status"] == "seen":
                    print(f"{camera}: seen pos={np.round(record['pos'], 4).tolist()} m "
                          f"age={record['age_s']*1000:.1f} ms view={record['view_angle_deg']:.1f} deg", flush=True)

    report = {"created": datetime.now().isoformat(timespec="seconds"), "seconds": args.seconds,
              "blade_radius_m": BLADE_RADIUS_M, "ball_radius_m": BALL_RADIUS_M, "cameras": {}}
    series = {}
    for camera, rows in records.items():
        seen = [r for r in rows if r["status"] == "seen"]
        ages = [r["age_s"] * 1000.0 for r in rows]
        caps = [r["capture_s"] * 1000.0 for r in rows]
        views = [r["view_angle_deg"] for r in rows]
        entry = {"frames": len(rows), "detections": len(seen),
                 "detection_rate": (len(seen) / len(rows)) if rows else 0.0,
                 "age_ms_p50": float(np.median(ages)) if ages else None,
                 "capture_ms_p50": float(np.median(caps)) if caps else None,
                 "view_angle_deg_p50": float(np.median(views)) if views else None}
        if seen:
            pos = [r["pos"] for r in seen]
            entry["pos_p50_mm"] = [float(v) for v in np.median(np.asarray(pos) * 1000.0, axis=0)]
            entry.update(_white_noise(pos))
            series[camera] = {"t": [r["t"] for r in seen], "pos": pos}
        report["cameras"][camera] = entry
        cv2.imwrite(str(out_dir / f"compare_{camera}.png"), overlays[camera])
    wrist = series.get("wrist_camera")
    if wrist is not None:
        for camera, data in series.items():
            if camera != "wrist_camera":
                report["cameras"][camera]["vs_wrist"] = _pair_report(wrist, data)
    if "side_camera" in series and "external_camera" in series:
        report["cameras"]["external_camera"]["vs_side_camera"] = _pair_report(
            series["side_camera"], series["external_camera"])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"compare_{stamp}.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(out_dir / f"compare_{stamp}.npz",
                        **{f"{cam}_{key}": np.asarray([r[key] for r in rows], float)
                           for cam, rows in records.items()
                           for key in ("t", "age_s", "capture_s", "view_angle_deg")},
                        **{f"{cam}_seen": np.asarray([r["status"] == "seen" for r in rows])
                           for cam, rows in records.items()})
    print(json.dumps(report, indent=2))
    print(f"saved: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
