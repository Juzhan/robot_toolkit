"""Fit the UR5 ping-pong paddle mount (T_tcp_blade) from live wrist RGB-D frames. Read-only.

The wrist camera and the paddle are rigid on the gripper, so one wrist frame gives the
camera->blade transform; with the wrist hand-eye calibration (``tcp_camera``, expressed
relative to the station's control site = Robotiq pinch centre) that gives the mount
``T_tcp_blade = tcp_camera @ T_camera_blade`` used by ``configs/policy/ur5e_pingpong.json``.

The paddle is a red rubber disc seen at a grazing angle (~78 deg) and the wrist image is
heavily overexposed, so the fit is:

- rectified to the calibration's pinhole K (older stations return raw driver frames);
- face normal and plane from a RANSAC plane fit of the depth pixels on the red face;
- blade centre and radius from the red-face outline with a projected circle model: contour
  points whose outside depth is background (the visible rim) initialise the circle, then the
  whole outline is fitted with a redescending loss so the occluded bottom edge (the handle
  and its wrap) does not pull it;
- blade +z is the face normal pointing toward the camera (the face the ball bounces on),
  blade +x the hand-eye tool axis projected onto the face (the handle direction), so the
  in-plane rotation follows the physical paddle;
- the wrist view is grazing, so the centre along the handle axis is refined with the
  eye-to-hand camera's dense depth on the same face (``--external``), when available.

Nothing is commanded: the station is only read (``read``, ``capture``).

    python -m robot_toolkit.examples.ur5_pingpong_fit_mount --url http://<station>:8770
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

from ..agent.station_client import StationClient
from ..policy.ball import face_iou, view_angle_deg

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION = ROOT / "configs/calibration/ur5e_collect_cameras.json"
DEFAULT_DEPLOY = ROOT / "configs/policy/ur5e_pingpong.json"

RED_HUE = 10                  # red rubber: hue 0..10 or 170..179 (the orange bracket is hue ~11)
RED_SATURATION = 60           # overexposed red face drops to s~100; the ball is s>=150
RED_VALUE = 120
DEPTH_RANGE_M = (0.1, 0.4)    # the blade is ~0.25 m from the wrist camera
PLANE_INLIER_M = 0.004
RIM_OUTSIDE_M = 0.01          # outside depth this much beyond the face is background (rim)
OCCLUDER_MARGIN_M = 0.02      # outside depth this much closer than the face is an occluder


def load_camera(path: Path, camera: str) -> dict:
    entry = json.loads(Path(path).read_text(encoding="utf-8"))["cameras"][camera]
    return {"K": np.asarray(entry["intrinsics"], float),
            "distortion": np.asarray(entry.get("distortion", [0.0] * 5), float),
            "tcp_camera": np.asarray(entry["tcp_camera"], float),
            "shape": (int(entry.get("height", 480)), int(entry.get("width", 640)))}


def token_from_environment() -> str | None:
    """Station token from the environment (StationClient also reads ROBOT_STATION_TOKEN / token file)."""
    return (os.environ.get("ROBOT_STATION_TOKEN") or os.environ.get("UR5_TOKEN") or "").strip() or None


def capture_wrist(station: StationClient, camera: str):
    frames = station.capture([camera])
    frame = frames[camera]
    rgb = np.asarray(frame["rgb"], np.uint8)
    depth = np.asarray(frame.get("depth_m"), np.float32) if frame.get("depth_m") is not None else None
    return rgb, depth, None if frame.get("K") is None else np.asarray(frame["K"], float)


def rectify(rgb, depth, K_frame, camera: dict):
    """Undistort a raw station frame (driver K) to the calibration's pinhole K, as newer stations do."""
    K_cal = camera["K"]
    if K_frame is None or np.abs(K_frame - K_cal).max() <= 0.5 or rgb.shape[:2] != camera["shape"]:
        return rgb, depth, K_cal
    height, width = camera["shape"]
    map_x, map_y = cv2.initUndistortRectifyMap(K_cal, camera["distortion"], None, K_cal, (width, height),
                                               cv2.CV_32FC1)
    rgb = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR)
    if depth is not None:
        depth = cv2.remap(depth, map_x, map_y, cv2.INTER_NEAREST)
    return rgb, depth, K_cal


def blade_mask(rgb):
    """The red rubber face: largest red component, filled (the white print and the ball leave holes)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = [hsv[..., i].astype(int) for i in range(3)]
    red = (((hue <= RED_HUE) | (hue >= 170)) & (saturation >= RED_SATURATION) & (value >= RED_VALUE)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red)
    if count < 2:
        raise RuntimeError("no red blade face found in the wrist frame")
    mask = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    contour = max(contours, key=len)[:, 0, :].astype(float)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, -1)  # fill the ball and print holes
    return filled, contour


def backproject(uv: np.ndarray, depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    return np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0] * depth,
                 (uv[:, 1] - K[1, 2]) / K[1, 1] * depth, depth]


def fit_plane(mask, depth, K, seed: int = 0):
    """RANSAC + PCA plane of the depth pixels on the red face; normal points away from the camera."""
    select = (mask > 0) & (depth > DEPTH_RANGE_M[0]) & (depth < DEPTH_RANGE_M[1])
    rows, cols = np.nonzero(select)
    points = backproject(np.c_[cols, rows].astype(float), depth[select].astype(float), K)
    if len(points) < 50:
        raise RuntimeError(f"only {len(points)} depth pixels on the blade; cannot fit the face plane")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(3000):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal /= norm
        offset = float(normal @ a)
        inside = np.abs(points @ normal - offset) < PLANE_INLIER_M
        if best is None or inside.sum() > best[0]:
            best = (int(inside.sum()), inside)
    inliers = points[best[1]]
    mean = inliers.mean(0)
    normal = np.linalg.svd(inliers - mean)[2][2]
    if normal @ mean < 0:
        normal = -normal
    offset = float(normal @ mean)
    rms = float(np.sqrt(np.mean((inliers @ normal - offset) ** 2)))
    return normal, offset, rms, int(best[0]), len(points)


def rim_points(contour, mask, depth, normal, offset, K):
    """Contour points whose outside is background (the visible blade rim), not an occluder or border."""
    height, width = mask.shape
    tangent = np.roll(contour, -5, axis=0) - np.roll(contour, 5, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    outward = np.c_[tangent[:, 1], -tangent[:, 0]]
    near = contour + 6.0 * outward
    far = contour - 6.0 * outward
    cols_near = np.clip(np.round(near[:, 0]).astype(int), 0, width - 1)
    rows_near = np.clip(np.round(near[:, 1]).astype(int), 0, height - 1)
    cols_far = np.clip(np.round(far[:, 0]).astype(int), 0, width - 1)
    rows_far = np.clip(np.round(far[:, 1]).astype(int), 0, height - 1)
    flip = mask[rows_near, cols_near].astype(float) > mask[rows_far, cols_far].astype(float)
    outward[flip] = -outward[flip]
    ray = np.c_[(contour[:, 0] - K[0, 2]) / K[0, 0], (contour[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(contour))]
    plane_depth = ray[:, 2] * (offset / (ray @ normal))
    step_px = np.clip(RIM_OUTSIDE_M * K[0, 0] / plane_depth, 4.0, 16.0)
    outside = contour + step_px[:, None] * outward
    cols = np.clip(np.round(outside[:, 0]).astype(int), 0, width - 1)
    rows = np.clip(np.round(outside[:, 1]).astype(int), 0, height - 1)
    outside_depth = depth[rows, cols]
    # The overexposed bracket in front of the blade has no depth, so "no depth" is ambiguous;
    # only a valid far background outside the edge marks the rim.
    background = outside_depth > plane_depth + 0.15
    occluder = (outside_depth > 0) & (outside_depth < plane_depth - OCCLUDER_MARGIN_M)
    edge = contour[:, 1] >= height - 3
    return background & ~occluder & ~edge


def fit_circle(contour, rim_select, normal, offset, K, e1, e2):
    """Fit the blade disc centre and radius to the red-face outline, in image space.

    The plane is fixed from depth. The algebraic circle through the rim (contour points whose
    outside is background) initialises (c1, c2, R) in the plane's (e1, e2) basis; the fit then
    minimises the image distance between the projected circle and the whole outline with a
    redescending (Cauchy) loss, so the occluded bottom edge and the handle wrap do not pull it.
    Working in the image avoids amplifying grazing-angle contour noise in the blade plane.
    """
    if int(rim_select.sum()) < 20:
        raise RuntimeError(f"only {int(rim_select.sum())} rim points; cannot fit the blade circle")
    u0, v0 = contour[:, 0], contour[:, 1]
    ray = np.c_[(u0 - K[0, 2]) / K[0, 0], (v0 - K[1, 2]) / K[1, 1], np.ones(len(u0))]
    points = ray * (offset / (ray @ normal))[:, None]
    plane_xy = np.c_[points @ e1, points @ e2]

    def algebraic(select):
        xy = plane_xy[select]
        design = np.c_[2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))]
        solution = np.linalg.lstsq(design, (xy ** 2).sum(1), rcond=None)[0]
        centre = solution[:2]
        return [centre[0], centre[1], math.sqrt(max(solution[2] + centre @ centre, 1e-8))]

    def project(c1, c2, radius, count=360):
        centre = offset * normal + c1 * e1 + c2 * e2
        angle = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
        circle = centre[None, :] + radius * (np.cos(angle)[:, None] * e1[None, :]
                                             + np.sin(angle)[:, None] * e2[None, :])
        uv = (K @ circle.T).T
        return uv[:, :2] / uv[:, 2:3], centre

    def residuals(parameters, select):
        uv, _ = project(*parameters)
        out = np.empty(int(select.sum()))
        uu, vv = u0[select], v0[select]
        for start in range(0, len(uu), 100):
            du = uu[start:start + 100, None] - uv[None, :, 0]
            dv = vv[start:start + 100, None] - uv[None, :, 1]
            out[start:start + 100] = np.sqrt((du ** 2 + dv ** 2).min(1))
        return out

    start = least_squares(lambda p: residuals(p, rim_select), algebraic(rim_select),
                          loss="soft_l1", f_scale=2.0, max_nfev=300)
    everything = np.ones(len(contour), bool)
    result = least_squares(lambda p: residuals(p, everything), start.x,
                           loss="cauchy", f_scale=1.5, max_nfev=400)
    centre = offset * normal + result.x[0] * e1 + result.x[1] * e2
    residual = residuals(result.x, everything)
    return centre, float(result.x[2]), float(np.median(residual)), float(np.percentile(residual, 90))


def fit_frame(rgb, depth, camera: dict, frame_index: int = 0) -> dict:
    K = camera["K"]
    mask, contour = blade_mask(rgb)
    normal, offset, plane_rms, plane_inliers, candidates = fit_plane(mask, depth, K, seed=frame_index)
    e1 = np.array([1.0, 0.0, 0.0]) - normal * normal[0]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    rim_mask = rim_points(contour, mask, depth, normal, offset, K)
    centre, radius, residual_median, residual_p90 = fit_circle(contour, rim_mask, normal, offset, K, e1, e2)
    T_camera_tcp = np.linalg.inv(camera["tcp_camera"])
    tool_axis = T_camera_tcp[:3, 2]                     # handle direction (out of the fingertips)
    z_axis = -normal                                    # bounce face points toward the camera
    x_axis = tool_axis - (tool_axis @ z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    T_camera_blade = np.eye(4)
    T_camera_blade[:3, :3] = np.c_[x_axis, y_axis, z_axis]
    T_camera_blade[:3, 3] = centre
    return {"T_camera_blade": T_camera_blade, "T_tcp_blade": camera["tcp_camera"] @ T_camera_blade,
            "normal": normal, "centre": centre, "radius": radius, "plane_rms": plane_rms,
            "plane_inliers": plane_inliers, "plane_candidates": candidates, "rim_points": int(rim_mask.sum()),
            "residual_median_px": residual_median, "residual_p90_px": residual_p90,
            "view_angle": view_angle_deg(T_camera_blade), "mask": mask, "rim": contour[rim_mask]}


def combine(fits: list[dict], camera: dict) -> dict:
    """Average the per-frame fits (normals via SVD, centres by median) into one T_tcp_blade."""
    normals = np.array([fit["normal"] for fit in fits])
    normal = np.linalg.svd(normals)[2][0]  # mean normal: largest-eigenvalue direction of sum n n^T
    if normal @ np.median([fit["centre"] for fit in fits], axis=0) < 0:
        normal = -normal
    normal /= np.linalg.norm(normal)
    centre = np.median([fit["centre"] for fit in fits], axis=0)
    radius = float(np.median([fit["radius"] for fit in fits]))
    T_camera_tcp = np.linalg.inv(camera["tcp_camera"])
    tool_axis = T_camera_tcp[:3, 2]
    z_axis = -normal
    x_axis = tool_axis - (tool_axis @ z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    T_camera_blade = np.eye(4)
    T_camera_blade[:3, :3] = np.c_[x_axis, y_axis, z_axis]
    T_camera_blade[:3, 3] = centre
    return {"T_camera_blade": T_camera_blade, "T_tcp_blade": camera["tcp_camera"] @ T_camera_blade,
            "normal": normal, "centre": centre, "radius": radius, "view_angle": view_angle_deg(T_camera_blade)}


def refine_with_external(ext_frame, ext_calibration, T_world_blade):
    """Cross-check the blade centre on the eye-to-hand camera's dense depth on the same face.

    The wrist view is a ~78 deg grazing view, so the blade centre along the handle axis is its
    least constrained coordinate; the external camera sees the face at ~55 deg with dense depth.
    The red face points are compared with the wrist-derived blade frame; a robust circle through
    the face outline (the red handle wrap behind the rim is dropped) gives the in-plane offset
    of the true face centre. Returns (offset_world, radius, rms_m) or None.
    """
    rgb = np.asarray(ext_frame["rgb"], np.uint8)
    depth = None if ext_frame.get("depth_m") is None else np.asarray(ext_frame["depth_m"], np.float32)
    if depth is None:
        return None
    T_world_optical = np.asarray(ext_frame["T_world_optical"], float)
    K = np.asarray(ext_calibration["K"], float)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = [hsv[..., i].astype(int) for i in range(3)]
    red = (((hue <= 8) | (hue >= 170)) & (saturation >= 50) & (value >= 60)) & (depth > 0.05)
    rows, cols = np.nonzero(red)
    z = depth[rows, cols]
    camera_points = np.c_[(cols - K[0, 2]) / K[0, 0] * z, (rows - K[1, 2]) / K[1, 1] * z, z]
    world = (T_world_optical[:3, :3] @ camera_points.T).T + T_world_optical[:3, 3]
    relative = world - T_world_blade[:3, 3]
    on_face = np.abs(relative @ T_world_blade[:3, 2]) < 0.012
    relative = relative[on_face]
    if len(relative) < 500:
        return None
    blade_xy = np.c_[relative @ T_world_blade[:3, 0], relative @ T_world_blade[:3, 1]]
    near = np.hypot(blade_xy[:, 0], blade_xy[:, 1]) < 0.12
    blade_xy = blade_xy[near & (blade_xy[:, 0] > -0.085)]  # the red handle wrap continues behind the rim
    if len(blade_xy) < 500:
        return None
    from scipy.optimize import least_squares
    from scipy.spatial import ConvexHull

    hull = blade_xy[ConvexHull(blade_xy).vertices]

    def residuals(parameters):
        return np.hypot(hull[:, 0] - parameters[0], hull[:, 1] - parameters[1]) - parameters[2]

    result = least_squares(residuals, [0.0, 0.0, 0.078], loss="soft_l1", f_scale=0.002)
    offset = result.x[0] * T_world_blade[:3, 0] + result.x[1] * T_world_blade[:3, 1]
    rms = float(np.sqrt(np.mean(residuals(result.x) ** 2)))
    return offset, float(result.x[2]), rms, int(len(blade_xy))


def overlay(rgb, K, T_camera_blade, radius, rim) -> np.ndarray:
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    angle = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    circle = T_camera_blade[:3, 3][None, :] + radius * (
        np.cos(angle)[:, None] * T_camera_blade[:3, 0] + np.sin(angle)[:, None] * T_camera_blade[:3, 1])
    uv = (K @ circle.T).T
    uv = np.round(uv[:, :2] / uv[:, 2:3]).astype(np.int32)
    cv2.polylines(image, [uv], True, (0, 255, 0), 1)
    for u, v in rim[::3]:
        cv2.circle(image, (int(u), int(v)), 1, (0, 255, 255), -1)
    centre = T_camera_blade @ np.array([0.0, 0.0, 0.0, 1.0])
    pixel = (K @ centre[:3])[:2] / centre[2]
    cv2.drawMarker(image, tuple(int(x) for x in np.round(pixel)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    return image


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.environ.get("ROBOT_STATION_URL", "http://127.0.0.1:8770"))
    parser.add_argument("--calibration", default=str(DEFAULT_CALIBRATION))
    parser.add_argument("--camera", default="wrist_camera")
    parser.add_argument("--deploy", default=str(DEFAULT_DEPLOY),
                        help="deploy config whose T_tcp_blade is compared with the fit")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--external", default="external_camera",
                        help="eye-to-hand camera for the centre cross-check ('' to skip)")
    parser.add_argument("--output", default=str(ROOT / "outputs/policy_runs/ur5_mount_fit"))
    args = parser.parse_args(argv)
    camera = load_camera(Path(args.calibration), args.camera)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fits = []
    external_frame = None
    T_world_control = None
    with StationClient(args.url, token=token_from_environment()) as station:
        for index in range(args.frames):
            rgb, depth, K_frame = capture_wrist(station, args.camera)
            rgb, depth, _ = rectify(rgb, depth, K_frame, camera)
            if depth is None:
                raise RuntimeError("the station returned no depth; wrist depth is required for the face plane")
            fit = fit_frame(rgb, depth, camera, index)
            fits.append(fit)
            print(f"frame {index}: view {fit['view_angle']:.2f} deg  plane rms {fit['plane_rms'] * 1000:.2f} mm "
                  f"({fit['plane_inliers']}/{fit['plane_candidates']})  rim {fit['rim_points']} pts "
                  f"residual median {fit['residual_median_px']:.2f} / p90 {fit['residual_p90_px']:.2f} px "
                  f"R {fit['radius']:.4f} m", flush=True)
            if index == 0:
                cv2.imwrite(str(output / "wrist_rim_fit.png"),
                            overlay(rgb, camera["K"], fit["T_camera_blade"], fit["radius"], fit["rim"]))
                np.savez(output / "wrist_frame.npz", rgb=rgb, depth_m=depth, K=camera["K"])
        if args.external:
            try:
                T_world_control = np.asarray(station.read()["T_world_control"], float)
                external_frame = station.capture([args.external])[args.external]
            except Exception as error:  # noqa: BLE001 - the cross-check is optional
                print(f"external cross-check unavailable: {error}")
                external_frame = None
    combined = combine(fits, camera)
    angles = [fit["view_angle"] for fit in fits]
    radii = [fit["radius"] for fit in fits]
    print(f"\nview angle: {combined['view_angle']:.2f} deg (frames {np.round(angles, 2).tolist()})")
    print(f"blade radius: {combined['radius']:.4f} m (frames {np.round(radii, 4).tolist()}; "
          f"BLADE_RADIUS 0.075, paddle mesh 0.0766)")
    print("T_camera_blade:\n" + "\n".join("  " + " ".join(f"{v:+.6f}" for v in row)
                                            for row in combined["T_camera_blade"]))
    print("T_tcp_blade:\n" + "\n".join("  " + " ".join(f"{v:+.6f}" for v in row)
                                         for row in combined["T_tcp_blade"]))
    external_info = None
    if external_frame is not None and T_world_control is not None and Path(args.calibration).is_file():
        try:
            external = load_camera(Path(args.calibration), args.external)
            T_world_blade = T_world_control @ camera["tcp_camera"] @ combined["T_camera_blade"]
            refined = refine_with_external(external_frame, external, T_world_blade)
            if refined is not None:
                offset, radius_ext, rms_ext, count = refined
                T_world_blade_new = T_world_blade.copy()
                T_world_blade_new[:3, 3] += offset
                T_tcp_refined = np.linalg.inv(T_world_control) @ T_world_blade_new
                print(f"external cross-check: face points {count}  hull circle R {radius_ext:.4f} m "
                      f"(rms {rms_ext * 1000:.2f} mm)  centre offset {np.round(offset * 1000, 2)} mm "
                      f"({np.linalg.norm(offset) * 1000:.1f} mm)")
                print("T_tcp_blade (centre refined by the external face depth):\n"
                      + "\n".join("  " + " ".join(f"{v:+.6f}" for v in row) for row in T_tcp_refined))
                combined = dict(combined)
                combined["T_tcp_blade"] = T_tcp_refined
                combined["T_camera_blade"] = np.linalg.inv(camera["tcp_camera"]) @ T_tcp_refined
                combined["view_angle"] = view_angle_deg(combined["T_camera_blade"])
                combined["radius"] = radius_ext
                external_info = {"offset_mm": (offset * 1000).tolist(), "radius_m": radius_ext,
                                 "rms_m": rms_ext, "points": count}
        except Exception as error:  # noqa: BLE001 - the cross-check is optional
            print(f"external cross-check failed: {type(error).__name__}: {error}")
    rgb = np.load(output / "wrist_frame.npz")["rgb"]
    iou = face_iou(rgb, camera["K"], combined["T_camera_blade"])
    print(f"mount IoU (red face vs calibration ellipse model): {iou:.3f}")
    deploy_path = Path(args.deploy)
    if deploy_path.is_file():
        deploy = json.loads(deploy_path.read_text(encoding="utf-8"))
        if deploy.get("T_tcp_blade") is not None:
            T_old = np.asarray(deploy["T_tcp_blade"], float)
            T_old_camera = np.linalg.inv(camera["tcp_camera"]) @ T_old
            print(f"deploy {deploy_path.name}: view angle {view_angle_deg(T_old_camera):.2f} deg, "
                  f"face_iou {face_iou(rgb, camera['K'], T_old_camera):.3f}")
            print("T_tcp_blade now:\n" + "\n".join("  " + " ".join(f"{v:+.6f}" for v in row) for row in T_old))
    result = {"view_angle_deg": combined["view_angle"], "radius_m": combined["radius"],
              "T_camera_blade": combined["T_camera_blade"].tolist(), "T_tcp_blade": combined["T_tcp_blade"].tolist(),
              "frames": [{"view_angle_deg": fit["view_angle"], "radius_m": fit["radius"],
                          "plane_rms_m": fit["plane_rms"], "residual_median_px": fit["residual_median_px"],
                          "residual_p90_px": fit["residual_p90_px"]} for fit in fits],
              "mount_iou": iou, "external_crosscheck": external_info}
    (output / "fit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
