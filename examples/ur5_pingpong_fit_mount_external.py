"""Fit the UR5 ping-pong paddle mount (T_tcp_blade) from a fixed external RGB-D camera. Read-only.

An eye-to-hand camera does not ride on the gripper, so the blade is placed from FK:
``T_world_blade = FK(q) @ T_tcp_blade``. The external camera gives the blade directly - the red
rubber face is a plane whose rim is a circle - while the station's ``T_world_control`` gives the
control site (Robotiq pinch centre). One camera frame therefore fixes ``T_tcp_blade``:

- red face pixels near the gripper are trimmed to a plane (normal pointing to the camera, rms);
- the face outline is projected onto that plane and fitted with a circle (centre, radius);
- the black gripper holding the paddle handle is the dark point cluster at the rim: its centroid
  on the handle centreline is the observed pinch point, which is identified with the station's
  control site. The difference between the two is a translation correction of the calibration's
  ``base_camera`` frame (the station's stored external calibration predates the current mount and
  sits ~0.44 m below the controller's base frame), reported as ``camera_extrinsics_adjust``;
- blade +z is the face normal (the side the ball bounces on), blade +x the handle direction
  (blade centre toward the pinch point) projected onto the face, blade +y = z x x.

The fit is repeated over ``--frames`` captures to report the spread. Nothing is commanded: the
station is only read (``station.status``/``read``, ``station.capture``).

    python -m robot_toolkit.examples.ur5_pingpong_fit_mount_external --url http://<station>:8770
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from ..agent.station_client import StationClient

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION = ROOT / "configs/calibration/ur5e_collect_cameras.json"
DEFAULT_OUTPUT = ROOT.parent / "StrangeLoop/data/real-robot/pingpong/ur5_ext_fit"

FACE_SEARCH_M = 0.16        # red pixels this close to the deepest red cluster are the paddle face
PLANE_INLIER_M = 0.004      # iterative trim of the red face plane
GRIPPER_DARK_V = 75         # Robotiq body/jaws are black
GRIPPER_PLANE_BAND_M = 0.015  # jaw points this close to the face plane give the pinch
GRIPPER_MIN_RADIUS_M = 0.03  # ignore dark pixels near the blade centre (shadow, ball shadow)
GRIPPER_MAX_RADIUS_M = 0.20
BALL_RADIUS_M = 0.020       # ping-pong ball


def token_from_environment() -> str | None:
    return (os.environ.get("ROBOT_STATION_TOKEN") or os.environ.get("UR5_TOKEN") or "").strip() or None


def backproject(depth, K, T_world_optical, mask):
    """World points (station base frame) of the ``mask`` pixels, plus their pixel indices."""
    ys, xs = np.nonzero(mask)
    z = depth[ys, xs].astype(float)
    ok = np.isfinite(z) & (z > 0.05) & (z < 2.0)
    ys, xs, z = ys[ok], xs[ok], z[ok]
    camera = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=1)
    world = camera @ T_world_optical[:3, :3].T + T_world_optical[:3, 3]
    return world, ys, xs


def fit_plane(points):
    """Iteratively trimmed plane fit; returns (mean, normal-up, rms_m, inlier points)."""
    mu = points.mean(axis=0)
    keep = points
    for _ in range(6):
        _, _, vt = np.linalg.svd(keep - mu, full_matrices=False)
        normal = vt[2]
        normal = normal if normal[2] > 0 else -normal
        residual = (keep - mu) @ normal
        chosen = np.abs(residual) < PLANE_INLIER_M
        if chosen.sum() < 100:
            break
        keep = keep[chosen]
        mu = keep.mean(axis=0)
    _, _, vt = np.linalg.svd(keep - mu, full_matrices=False)
    normal = vt[2]
    normal = normal if normal[2] > 0 else -normal
    rms = float(np.sqrt(np.mean(((keep - mu) @ normal) ** 2)))
    return mu, normal, rms, keep


def fit_circle(uv, start):
    """Robust circle through in-plane points ``uv``: (centre, radius, median residual)."""
    def residual(p):
        return np.hypot(uv[:, 0] - p[0], uv[:, 1] - p[1]) - p[2]

    result = least_squares(residual, start, loss="soft_l1", f_scale=0.003)
    return result.x[:2], float(abs(result.x[2])), float(np.median(np.abs(residual(result.x))))


def fit_frame(frame, state, camera_calib, *, rough_center_m=None):
    """One external RGB-D frame -> blade pose, pinch correction and residuals (in station world)."""
    rgb = np.asarray(frame["rgb"], np.uint8)
    depth = np.asarray(frame["depth_m"], np.float32)
    K = camera_calib["K"]
    pose = frame.get("T_world_optical")
    T_base_camera = np.asarray(camera_calib["base_camera"] if pose is None else pose, float)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, val = hsv[..., 0].astype(int), hsv[..., 2].astype(int)
    red = (((hue <= 8) | (hue >= 170))
           & (rgb[..., 0].astype(int) - np.maximum(rgb[..., 1], rgb[..., 2]).astype(int) > 25)
           & (val >= 50))
    world, ys, xs = backproject(depth, K, T_base_camera, red)
    if len(world) < 500:
        raise RuntimeError("no red paddle face in the frame")
    # The paddle face is the densest red cluster near the gripper; the station TCP is a prior.
    tcp = np.asarray(state["T_world_control"], float)[:3, 3]
    tcp_calib = np.linalg.inv(T_base_camera) @ np.r_[tcp, 1.0]
    tcp_calib = tcp_calib[:3]
    if rough_center_m is None:
        dist = np.linalg.norm(world - tcp_calib, axis=1)
        seed = world[dist < np.percentile(dist, 30)].mean(axis=0)
    else:
        seed = np.asarray(rough_center_m, float)
    face_mask = np.linalg.norm(world - seed, axis=1) < FACE_SEARCH_M
    face_world, face_ys, face_xs = world[face_mask], ys[face_mask], xs[face_mask]
    mu, normal, plane_rms, _ = fit_plane(face_world)
    basis_x = np.array([1.0, 0.0, 0.0])
    basis_x = basis_x - (basis_x @ normal) * normal
    basis_x /= np.linalg.norm(basis_x)
    basis_y = np.cross(normal, basis_x)

    # Circle from the face outline: the red mask contour near the face, projected to the plane.
    near = np.zeros(rgb.shape[:2], np.uint8)
    plane_offset = np.abs((face_world - mu) @ normal)
    near[face_ys[plane_offset < 0.02], face_xs[plane_offset < 0.02]] = 255
    near = cv2.morphologyEx(near, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(near, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    cz = depth[contour[:, 1].astype(int), contour[:, 0].astype(int)].astype(float)
    ok = np.isfinite(cz) & (cz > 0.05) & (cz < 2.0)
    contour = contour[ok]
    cz = cz[ok]
    camera = np.stack([(contour[:, 0] - K[0, 2]) / K[0, 0] * cz,
                       (contour[:, 1] - K[1, 2]) / K[1, 1] * cz, cz], axis=1)
    rim_world = camera @ T_base_camera[:3, :3].T + T_base_camera[:3, 3]
    rim_world = rim_world - np.outer((rim_world - mu) @ normal, normal)
    uv = np.stack([(rim_world - mu) @ basis_x, (rim_world - mu) @ basis_y], axis=1)
    hull = uv[ConvexHull(uv).vertices]
    a_mat = np.c_[2 * hull, np.ones(len(hull))]
    sol, *_ = np.linalg.lstsq(a_mat, (hull ** 2).sum(axis=1), rcond=None)
    start = [sol[0], sol[1], math.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 1e-6))]
    centre_uv, radius, circle_res = fit_circle(uv, start)
    centre = mu + centre_uv[0] * basis_x + centre_uv[1] * basis_y

    # Gripper: black points near the face plane at the rim; median on the handle centreline.
    dark = val < GRIPPER_DARK_V
    dark_world = backproject(depth, K, T_base_camera, dark)[0]
    rel = dark_world - centre
    u_d, v_d, w_d = rel @ basis_x, rel @ basis_y, rel @ normal
    radius_d = np.hypot(u_d, v_d)
    near_face = ((np.abs(w_d) <= GRIPPER_PLANE_BAND_M) & (radius_d > GRIPPER_MIN_RADIUS_M)
                 & (radius_d < GRIPPER_MAX_RADIUS_M))
    if near_face.sum() < 30:
        # Fall back to the wider jaw body when the tips are hidden behind the rim.
        near_face = ((np.abs(w_d) <= 0.03) & (radius_d > GRIPPER_MIN_RADIUS_M)
                     & (radius_d < GRIPPER_MAX_RADIUS_M))
    if near_face.sum() < 30:
        raise RuntimeError("no gripper points near the paddle face")
    angle = math.atan2(float(np.median(v_d[near_face])), float(np.median(u_d[near_face])))
    handle = math.cos(angle) * basis_x + math.sin(angle) * basis_y
    along = rel @ handle
    pinch_along = float(np.median(along[near_face]))
    pinch_width = float(np.median(w_d[near_face]))
    pinch_calib = centre + pinch_along * handle + pinch_width * normal

    # The calibration frame is offset: identify the observed pinch with the station TCP.
    tcp_station = tcp
    delta = tcp_station - pinch_calib
    T_station_calib = np.eye(4)
    T_station_calib[:3, 3] = delta
    T_world_optical = T_station_calib @ T_base_camera

    blade = centre + delta
    handle_station = T_station_calib[:3, :3] @ handle
    handle_station -= (handle_station @ normal) * normal
    handle_station /= np.linalg.norm(handle_station)
    blade_x = handle_station
    blade_y = np.cross(normal, blade_x)
    T_world_blade = np.eye(4)
    T_world_blade[:3, 0], T_world_blade[:3, 1], T_world_blade[:3, 2] = blade_x, blade_y, normal
    T_world_blade[:3, 3] = blade
    T_tcp_blade = np.linalg.inv(np.asarray(state["T_world_control"], float)) @ T_world_blade
    T_camera_blade = np.linalg.inv(T_world_optical) @ T_world_blade
    view_angle = math.degrees(math.acos(min(1.0, abs(float(T_camera_blade[2, 2])))))

    # Mount-check IoU: project the fitted disc into the image and compare with the red mask.
    from ..policy.ball import RgbdBallDetector

    detector = RgbdBallDetector(K, rgb.shape[:2], radius, BALL_RADIUS_M)
    detector.set_pose(T_camera_blade, T_world_optical)
    iou = detector.face_iou(rgb, "red", radius=radius)
    detection = detector.detect(rgb, depth)
    ball = detection if detection.get("status") == "seen" else None
    return {
        "T_tcp_blade": T_tcp_blade, "T_world_blade": T_world_blade, "T_world_optical": T_world_optical,
        "adjust_translation": delta, "view_angle_deg": view_angle, "plane_rms_m": plane_rms,
        "circle_residual_m": circle_res, "blade_radius_m": radius, "blade_centre_m": blade,
        "tcp_m": tcp_station, "tcp_offset_blade_m": blade - tcp_station,
        "pinch_along_m": pinch_along, "pinch_width_m": pinch_width, "face_iou": iou,
        "blade_normal_deg_from_up": math.degrees(math.acos(max(-1.0, min(1.0, float(normal[2]))))),
        "ball": ball, "rgb": rgb, "K": K, "detector": detector, "T_camera_blade": T_camera_blade,
        "T_world_optical_uncorrected": T_base_camera, "state": state,
    }


def nearest_rotation(matrices) -> np.ndarray:
    """SO(3) mean of rotation matrices: the SVD projection of their sum."""
    u_mat, _, vt_mat = np.linalg.svd(np.sum([np.asarray(m, float) for m in matrices], axis=0))
    rotation = u_mat @ vt_mat
    if np.linalg.det(rotation) < 0:
        u_mat[:, -1] *= -1
        rotation = u_mat @ vt_mat
    return rotation


def load_camera_calibration(path: Path, camera: str) -> dict:
    entry = json.loads(Path(path).read_text(encoding="utf-8"))["cameras"][camera]
    if entry.get("base_camera") is None:
        raise SystemExit(f"{path}: camera {camera!r} has no base_camera (not an external camera)")
    return {"K": np.asarray(entry["intrinsics"], float),
            "base_camera": np.asarray(entry["base_camera"], float),
            "distortion": np.asarray(entry.get("distortion", [0.0] * 5), float)}


def capture_external(station: StationClient, camera: str) -> dict:
    frame = station.call("station.capture", [camera], depth=True)[camera]
    depth = frame.get("depth_m")
    if depth is None and frame.get("depth_mm") is not None:  # the served station sends depth as uint16 mm
        depth = np.asarray(frame["depth_mm"], np.float32) / 1000.0
    return {"rgb": frame["rgb"], "depth_m": depth, "t": frame.get("t"),
            "T_world_optical": frame.get("T_world_optical"), "K": frame.get("K")}


def draw_overlay(result, path: Path) -> None:
    image = cv2.cvtColor(result["rgb"], cv2.COLOR_RGB2BGR)
    K, T_cb = result["K"], result["T_camera_blade"]
    radius = result["blade_radius_m"]
    points = []
    for angle in np.linspace(0, 2 * math.pi, 90, endpoint=False):
        point = T_cb @ np.array([radius * math.cos(angle), radius * math.sin(angle), 0.0, 1.0])
        if point[2] > 0.02:
            points.append((K @ point[:3])[:2] / point[2])
    if len(points) > 3:
        cv2.polylines(image, [np.round(np.array(points)).astype(np.int32)], True, (0, 255, 0), 2)
    centre = T_cb @ np.array([0.0, 0.0, 0.0, 1.0])
    if centre[2] > 0.02:
        cv2.drawMarker(image, tuple(int(v) for v in np.round((K @ centre[:3])[:2] / centre[2])),
                       (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
    if result["ball"] is not None:
        cv2.circle(image, tuple(int(v) for v in np.round(result["ball"]["pixel"])),
                   int(math.sqrt(result["ball"]["area_px"] / math.pi)), (0, 0, 255), 2)
    cv2.imwrite(str(path), image)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("ROBOT_STATION_URL", "http://127.0.0.1:8770"))
    parser.add_argument("--camera", default="external_camera")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config-out", type=Path, default=None, help="write a deploy config with the fit")
    parser.add_argument("--deploy-template", type=Path, default=None,
                        help="deploy config whose fields are copied into --config-out")
    parser.add_argument("--notes", default=None)
    parser.add_argument("--from-dir", type=Path, default=None,
                        help="fit a saved capture directory (external_camera.npz + state.json) instead of the station")
    args = parser.parse_args(argv)
    camera_calib = load_camera_calibration(args.calibration, args.camera)
    args.output.mkdir(parents=True, exist_ok=True)
    frames_and_states = []
    if args.from_dir is not None:
        saved = np.load(args.from_dir / "external_camera.npz")
        state = json.loads((args.from_dir / "state.json").read_text(encoding="utf-8"))
        frames_and_states.append(({"rgb": saved["rgb"], "depth_m": saved["depth_m"],
                                   "T_world_optical": saved["T_world_optical"]}, state))
    else:
        with StationClient(args.url, token=token_from_environment(), timeout_s=15) as station:
            state = station.read()
            for _ in range(args.frames):
                frames_and_states.append((capture_external(station, args.camera), state))
    fits = []
    for index, (frame, state) in enumerate(frames_and_states):
        result = fit_frame(frame, state, camera_calib,
                           rough_center_m=None if not fits else fits[-1]["blade_centre_m"])
        fits.append(result)
        if index == 0:
            np.save(args.output / "frame_rgb.npy", result["rgb"])
            draw_overlay(result, args.output / "mount_overlay.png")
        print(f"frame {index}: plane rms {result['plane_rms_m'] * 1000:.2f} mm, circle residual "
              f"{result['circle_residual_m'] * 1000:.2f} mm, radius {result['blade_radius_m']:.4f} m, "
              f"IoU {result['face_iou']:.2f}, view angle {result['view_angle_deg']:.1f} deg, "
              f"blade normal {result['blade_normal_deg_from_up']:.1f} deg from up", flush=True)
    first = fits[0]
    T_tcp_blade = np.eye(4)
    T_tcp_blade[:3, :3] = nearest_rotation([item["T_tcp_blade"][:3, :3] for item in fits])
    T_tcp_blade[:3, 3] = np.mean([item["T_tcp_blade"][:3, 3] for item in fits], axis=0)
    adjust = np.eye(4)
    adjust[:3, 3] = -np.mean([item["adjust_translation"] for item in fits], axis=0)
    radius = float(np.median([item["blade_radius_m"] for item in fits]))
    spread_translation = float(np.max([np.linalg.norm(item["T_tcp_blade"][:3, 3] - T_tcp_blade[:3, 3])
                                       for item in fits]))
    report = {
        "camera": args.camera,
        "frames": len(fits),
        "q_rad": [float(v) for v in state["q"]],
        "T_world_control": np.asarray(state["T_world_control"], float).tolist(),
        "T_tcp_blade": T_tcp_blade.tolist(),
        "camera_extrinsics_adjust": adjust.tolist(),
        "T_world_optical_corrected": first["T_world_optical"].tolist(),
        "blade_radius_m": radius,
        "blade_centre_m": first["blade_centre_m"].tolist(),
        "tcp_m": first["tcp_m"].tolist(),
        "tcp_to_blade_m": float(np.linalg.norm(first["tcp_offset_blade_m"])),
        "blade_normal_deg_from_up": float(np.mean([item["blade_normal_deg_from_up"] for item in fits])),
        "view_angle_deg": float(np.mean([item["view_angle_deg"] for item in fits])),
        "plane_rms_mm": float(1000 * np.mean([item["plane_rms_m"] for item in fits])),
        "circle_residual_mm": float(1000 * np.mean([item["circle_residual_m"] for item in fits])),
        "face_iou": float(np.mean([item["face_iou"] for item in fits])),
        "tcp_spread_m": spread_translation,
        "ball": first["ball"] and {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                   for k, v in first["ball"].items()},
    }
    (args.output / "mount_fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.config_out is not None:
        base = json.loads(args.deploy_template.read_text(encoding="utf-8")) if args.deploy_template else {}
        base.update({
            "camera": args.camera,
            "T_tcp_blade": [[round(float(v), 6) for v in row] for row in T_tcp_blade.tolist()],
            "camera_extrinsics_adjust": [[round(float(v), 6) for v in row] for row in adjust.tolist()],
        })
        if args.notes:
            base["notes"] = args.notes
        args.config_out.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.config_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
