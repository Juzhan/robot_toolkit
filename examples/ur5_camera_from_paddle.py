"""Re-calibrate a fixed camera and the paddle mount together, using the gripped paddle as the target.

``ur5_pingpong_fit_mount_external`` fits one pose and can only shift the stored camera pose. After the
camera was moved it is also rotated, so this visits a few poses around the policy's HOME, fits the red
face (plane and circle, in the camera frame) at each, and solves for both unknowns at once:

    T_world_camera @ (face centre, normal)_camera  =  FK(q) @ (face centre, normal)_tcp

    python -m robot_toolkit.examples.ur5_camera_from_paddle --bundle DIR            # checks the poses only
    python -m robot_toolkit.examples.ur5_camera_from_paddle --bundle DIR --yes      # THE ARM MOVES, no ball

    python -m robot_toolkit.examples.ur5_camera_from_paddle --bundle DIR --level-here   # nothing moves

The D435 sees planes tilted by several degrees, and the face normal comes from it, so afterwards level the
paddle by hand (jog joints 4 and 6 until a spirit level, or the ball, says so) and run ``--level-here``: it
takes the present pose as HOME and as level.

It writes a copy of the deploy config with the new ``T_tcp_blade`` and ``camera_extrinsics_adjust``;
the calibration file itself is left alone. Residuals are a check of the result: each pose should be
reproduced within a few millimetres and a degree.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..agent.station_client import StationClient
from ..core.mathutils import matrix_to_rotvec, rotvec_to_matrix
from ..policy.bundle import PolicyBundle
from ..policy.runner import DeployConfig, external_frame, load_geometry

# Offsets from HOME (rad): tilts about different axes separate the camera's rotation from the mount's.
OFFSETS = [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0.2, 0, 0], [0, 0, 0, -0.2, 0, 0], [0, 0, 0, 0, 0, 0.25],
           [0, 0, 0, 0, 0, -0.25], [0.08, 0, 0, 0.12, 0.25, 0.15], [-0.03, 0, 0, -0.1, -0.2, -0.12],
           [0, 0.06, -0.06, 0.12, 0.2, -0.2], [0, -0.04, 0.06, -0.15, -0.2, 0.2], [0, 0, 0, 0, 0, 0]]
# Then straight moves of the paddle (m, world) at HOME's orientation. The directions in which the camera
# sees it go fix the camera's rotation by themselves, without the few-tenths-to-1 deg error of the measured
# normals: from tilts alone (2026-12-30) that rotation, and so what counts as level, was off by degrees.
SHIFTS_M = [[0.10, 0, 0], [-0.05, 0, 0], [0, 0.10, 0], [0, -0.10, 0], [0, 0, 0.05], [0, 0, -0.10],
            [0.08, 0.08, -0.06], [0.08, -0.08, -0.06], [-0.04, 0.06, -0.08], [0, 0, 0]]
FACE_RADIUS_M = 0.0785
ARM_M = 0.075          # one radian of normal error weighs as much as this many metres of position error


def measure_face(rgb, depth, K):
    """Centre, normal (towards the camera) and radius of the red face in the camera frame (m)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r, other = rgb[..., 0].astype(int), np.maximum(rgb[..., 1], rgb[..., 2]).astype(int)
    red = ((hsv[..., 0] <= 8) | (hsv[..., 0] >= 170)) & (r - other > 25) & (hsv[..., 2] >= 50)
    red &= np.isfinite(depth) & (depth > 0.15) & (depth < 1.5)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    if count < 2:
        raise RuntimeError("no red paddle face in the image")
    face = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    v, u = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
    rays = np.dstack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(face.shape)])
    points = rays[face] * depth[face][:, None]
    centre = np.median(points, axis=0)
    keep = np.ones(len(points), bool)
    for tolerance in (0.02, 0.008, 0.004, 0.003, 0.003):
        centre = points[keep].mean(axis=0)
        normal = np.linalg.svd(points[keep] - centre, full_matrices=False)[2][2]
        keep = np.abs((points - centre) @ normal) < tolerance
        if keep.sum() < 500:
            raise RuntimeError("the red region is not a flat face")
    normal = -normal if normal @ centre > 0 else normal
    # Only pixels on the face plane: the paddle's red side edge would pull the outline down.
    on_face = np.zeros(face.shape, np.uint8)
    on_face[face] = keep
    on_face = cv2.morphologyEx(on_face, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contour = max(cv2.findContours(on_face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    column, row = contour[:, 0, 0], contour[:, 0, 1]
    inside = (column > 4) & (column < face.shape[1] - 5) & (row > 4) & (row < face.shape[0] - 5)
    if inside.sum() < 0.6 * len(contour):
        raise RuntimeError("the paddle is mostly outside the image")
    ray = rays[row[inside], column[inside]]                 # the image border is not the paddle's edge
    rim = ray * ((centre @ normal) / (ray @ normal))[:, None] - centre
    x = np.cross(normal, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(normal, x)
    uv = np.c_[rim @ x, rim @ y]
    fit = least_squares(lambda p: np.hypot(uv[:, 0] - p[0], uv[:, 1] - p[1]) - p[2],
                        [*uv.mean(axis=0), FACE_RADIUS_M], loss="soft_l1", f_scale=0.002)
    return centre + fit.x[0] * x + fit.x[1] * y, normal, float(fit.x[2])


def solve(centres, normals, T_world_tcp, T_world_camera, T_tcp_blade):
    """``(T_world_camera, face centre in TCP, face normal in TCP, position errors m, angle errors rad)``."""
    centres, normals, poses = np.asarray(centres), np.asarray(normals), np.asarray(T_world_tcp, float)
    start = np.r_[matrix_to_rotvec(T_world_camera[:3, :3]), T_world_camera[:3, 3],
                  T_tcp_blade[:3, 3], T_tcp_blade[:3, 2]]

    def errors(p):
        R = rotvec_to_matrix(p[:3])
        normal = p[9:12] / np.linalg.norm(p[9:12])
        position = centres @ R.T + p[3:6] - (np.einsum("nij,j->ni", poses[:, :3, :3], p[6:9]) + poses[:, :3, 3])
        return position, normals @ R.T - np.einsum("nij,j->ni", poses[:, :3, :3], normal)

    def cost(p):
        position, direction = errors(p)
        return np.r_[position.ravel(), ARM_M * direction.ravel(), 1e-3 * (np.linalg.norm(p[9:12]) - 1)]

    p = least_squares(cost, start, loss="soft_l1", f_scale=0.004, x_scale="jac").x
    position, direction = errors(p)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotvec_to_matrix(p[:3]), p[3:6]
    return (T, p[6:9], p[9:12] / np.linalg.norm(p[9:12]),
            np.linalg.norm(position, axis=1), np.linalg.norm(direction, axis=1))


def rotation_from_shifts(centres, T_world_tcp):
    """Camera rotation from straight moves alone: observed against commanded displacements."""
    seen = np.asarray(centres) - np.mean(centres, axis=0)
    moved = np.asarray(T_world_tcp)[:, :3, 3] - np.mean(np.asarray(T_world_tcp)[:, :3, 3], axis=0)
    u, _, vt = np.linalg.svd(moved.T @ seen)
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


def mount_for_level(T_world_tcp, centre, up):
    """``T_tcp_blade`` for a paddle seen to be level (normal ``up``, world) at ``T_world_tcp``."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    return blade_frame(np.asarray(centre, float), np.asarray(T_world_tcp, float)[:3, :3].T @ up)


def centre_from_outline(rgb, K, T_camera_blade, radius=0.077, edge=0.006):
    """Face centre (camera frame, m) of a paddle whose normal is known, from its colour outline.

    ``T_camera_blade`` is the guess: its z is the known normal, its centre may be a few cm off. The side
    facing the camera ends at the paddle's lower edge, ``edge`` below the face. Returns the centre and the
    median outline error in pixels.
    """
    T, normal = np.asarray(T_camera_blade, float), np.asarray(T_camera_blade, float)[:3, 2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r, other = rgb[..., 0].astype(int), np.maximum(rgb[..., 1], rgb[..., 2]).astype(int)
    red = ((hsv[..., 0] <= 8) | (hsv[..., 0] >= 170)) & (r - other > 25) & (hsv[..., 2] >= 50)
    red = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    if count < 2:
        raise RuntimeError("no red paddle face in the image")
    face = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    pixels = max(cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(K).T
    centre = T[:3, 3]

    def outline_error(centre, rays, pixels, front):
        origin = centre - np.where(front, edge, 0.0)[:, None] * normal
        offset = rays * (origin @ normal / (rays @ normal))[:, None] - origin
        rim = (origin + offset * (radius / np.linalg.norm(offset, axis=1))[:, None]) @ K.T
        return (np.linalg.norm(rim[:, :2] / rim[:, 2:] - pixels, axis=1)
                * np.sign(np.linalg.norm(offset, axis=1) - radius))

    for _ in range(4):
        offset = rays * (centre @ normal / (rays @ normal))[:, None] - centre
        offset /= np.linalg.norm(offset, axis=1)[:, None]
        toward = -centre + (centre @ normal) * normal
        side = offset @ (toward / np.linalg.norm(toward))
        keep = (offset @ T[:3, 0] < 0.7) & (np.abs(side) > 0.15)        # not the handle, not the turning points
        fit = least_squares(outline_error, centre, loss="soft_l1", f_scale=0.5,
                            args=(rays[keep], pixels[keep], side[keep] > 0))
        centre = fit.x
    return centre, float(np.median(np.abs(outline_error(centre, rays[keep], pixels[keep], side[keep] > 0))))


def level_here(station, deploy, geometry, home) -> dict:
    """The deploy config's data with the arm's present pose as a level HOME."""
    state = station.read()
    shift = np.asarray(state["q"], float) - home
    if np.abs(shift).max() > 0.45:
        raise RuntimeError(f"the arm is {np.abs(shift).max():.2f} rad from the bundle's HOME; jog it closer")
    up = np.array([0.0, 0.0, 1.0]) if deploy.up_world is None else deploy.up_world
    pose = np.asarray(state["T_world_control"], float)
    T = mount_for_level(pose, geometry.T_tcp_blade[:3, 3], up)
    # Levelling may have moved the paddle in the jaws: find its centre again with the normal now known.
    frame = external_frame(station, deploy.camera, geometry, depth=False)
    to_camera = np.linalg.inv(frame["T_world_optical"]) @ pose
    centre, error = centre_from_outline(frame["rgb"], geometry.K, to_camera @ T)
    centre = (np.linalg.inv(to_camera) @ np.r_[centre, 1.0])[:3]
    print(f"face centre moved {np.linalg.norm(centre - T[:3, 3]) * 1000:.0f} mm in the jaws "
          f"(outline error {error:.1f} px)")
    if error > 3.0:
        raise RuntimeError("the paddle's outline does not fit a level disc: is it level, and the camera unmoved?")
    T = mount_for_level(pose, centre, up)
    turned = np.degrees(np.arccos(np.clip(T[:3, 2] @ geometry.T_tcp_blade[:3, 2], -1, 1)))
    print(f"the paddle's normal was {turned:.1f} deg off in the config; HOME is now the present pose")
    data = json.loads(Path(deploy.path).read_text(encoding="utf-8"))
    data["T_tcp_blade"], data["home_shift_rad"] = np.round(T, 6).tolist(), np.round(shift, 4).tolist()
    data["notes"] = (f"Levelled by hand {time.strftime('%Y-%m-%d %H:%M')} (--level-here): T_tcp_blade's normal and "
                     "home_shift_rad come from that pose. " + data.get("notes", ""))
    return data


def level_shift(blade, home, shift, up):
    """``home_shift_rad`` that makes the blade normal ``up`` and keeps the blade where ``shift`` has it.

    ``blade(q)`` is its world pose. Joints 2-4 set height, reach and one tilt, joint 6 the other.
    """
    up = np.asarray(up, float) / np.linalg.norm(up)
    place = lambda T: np.array([T[2, 3], np.hypot(T[0, 3], T[1, 3])])
    keep = place(blade(home + shift))
    full = lambda x: np.array([shift[0], x[0], x[1], x[2], shift[4], x[3]])

    def cost(x):
        T = blade(home + full(x))
        return np.r_[np.cross(T[:3, 2], up), 5 * (place(T) - keep)]

    result = least_squares(cost, np.asarray(shift, float)[[1, 2, 3, 5]], diff_step=1e-4)
    if np.linalg.norm(result.fun) > 5e-3:
        raise RuntimeError("no level pose near HOME")
    return full(result.x)


def blade_frame(centre, normal):
    """``T_tcp_blade``: z out of the face, x from its centre towards the jaws (the TCP origin)."""
    x = -centre - (-centre @ normal) * normal
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(normal, x), normal, centre
    return T


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, required=True, help="policy bundle (its HOME is the centre pose)")
    parser.add_argument("--deploy", default="ur5e_pingpong_ext_low", help="deploy config to start from")
    parser.add_argument("--out", type=Path, help="new deploy config (default: overwrite --deploy)")
    parser.add_argument("--captures", type=Path, default=Path("outputs/paddle_calibration"))
    parser.add_argument("--url")
    parser.add_argument("--speed", type=float, default=0.2, help="joint speed between poses (rad/s)")
    parser.add_argument("--yes", action="store_true", help="MOVE THE ARM: no ball, area clear, hand at the e-stop")
    parser.add_argument("--level-here", action="store_true",
                        help="the paddle is level now: record this pose as HOME (nothing moves)")
    args = parser.parse_args(argv)
    deploy = DeployConfig.load(args.deploy)
    geometry = load_geometry(deploy, 6)
    home = np.asarray(PolicyBundle.load(args.bundle).home_rad, float) + geometry.home_shift
    if args.level_here:
        with StationClient(args.url or deploy.station_url) as station:
            data = level_here(station, deploy, geometry, home - geometry.home_shift)
        out = args.out or Path(deploy.path)
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}: home_shift_rad {data['home_shift_rad']}")
        return 0
    targets = [home + offset for offset in OFFSETS]
    with StationClient(args.url or deploy.station_url) as station:
        q = np.asarray(station.read()["q"], float)
        at_home = np.asarray(station.control_pose(home), float)
        seed = home
        for shift in SHIFTS_M:
            goal = at_home.copy()
            goal[:3, 3] += shift
            seed = np.asarray(station.solve(goal, seed=home), float)
            if np.abs(seed - home).max() > 0.6:
                raise RuntimeError(f"shift {shift} needs another arm configuration")
            targets.append(seed)
        station.call("station.check_joint_path", [q, *targets])
        travel = [np.asarray(station.control_pose(t), float) @ geometry.T_tcp_blade for t in targets]
        spread = np.ptp([T[:3, 3] for T in travel], axis=0) * 100
        print(f"{len(targets)} poses pass the path check; first move {np.abs(home - q).max():.2f} rad, "
              f"paddle travels {np.round(spread, 1).tolist()} cm (x, y, z)")
        if not args.yes:
            print("nothing moved; add --yes to run")
            return 0
        args.captures.mkdir(parents=True, exist_ok=True)
        centres, normals, poses, straight = [], [], [], []
        for index, target in enumerate(targets):
            receipt = station.move_joints(target, speed=args.speed, accel=0.5)
            if receipt["outcome"] != "completed":
                print(f"pose {index}: {receipt['outcome']} ({receipt['reason']}); stopping here")
                return 1
            time.sleep(0.5)
            frames = [external_frame(station, deploy.camera, geometry) for _ in range(8)]
            depth = np.nanmedian([np.where(f["depth"] > 0, f["depth"], np.nan) for f in frames], axis=0)
            pose = np.asarray(station.read()["T_world_control"], float)
            np.savez_compressed(args.captures / f"{index:02d}.npz", rgb=frames[-1]["rgb"], depth=depth, pose=pose)
            try:
                centre, normal, radius = measure_face(frames[-1]["rgb"], depth, geometry.K)
            except RuntimeError as error:
                print(f"pose {index}: skipped ({error})")
                continue
            print(f"pose {index}: face radius {radius * 1000:.1f} mm")
            centres.append(centre), normals.append(normal), poses.append(pose)
            straight.append(index >= len(OFFSETS))
    if len(centres) < 12 or sum(straight) < 6:
        print("too few usable poses")
        return 1
    T_old = geometry.adjust @ geometry.T_camera_blade if geometry.adjust is not None else geometry.T_camera_blade
    T_camera, centre, normal, position, angle = solve(centres, normals, poses, T_old, geometry.T_tcp_blade)
    T_blade = blade_frame(centre, normal)
    moved = np.linalg.inv(T_old) @ T_camera
    print(f"camera moved {np.linalg.norm(moved[:3, 3]) * 100:.1f} cm, "
          f"{np.degrees(np.linalg.norm(matrix_to_rotvec(moved[:3, :3]))):.1f} deg since the last calibration")
    print(f"residuals: position mean {position.mean() * 1000:.1f} max {position.max() * 1000:.1f} mm, "
          f"angle mean {np.degrees(angle.mean()):.2f} max {np.degrees(angle.max()):.2f} deg")
    chosen = np.flatnonzero(straight)
    by_shifts = rotation_from_shifts([centres[i] for i in chosen], [poses[i] for i in chosen])
    disagreement = np.degrees(np.linalg.norm(matrix_to_rotvec(by_shifts.T @ T_camera[:3, :3])))
    print(f"camera rotation: all poses and the straight moves alone differ by {disagreement:.1f} deg")
    if position.max() > 0.008 or np.degrees(angle.max()) > 2.0:
        print("NOT written: the poses disagree (did the paddle slip, or was something red in view?)")
        return 1
    source = Path(deploy.path)
    data = json.loads(source.read_text(encoding="utf-8"))
    data["T_tcp_blade"] = np.round(T_blade, 6).tolist()
    data["camera_extrinsics_adjust"] = np.round(T_camera @ np.linalg.inv(geometry.T_camera_blade), 6).tolist()
    data["notes"] = (f"Camera and paddle re-solved {time.strftime('%Y-%m-%d %H:%M')} by ur5_camera_from_paddle: "
                     f"{len(centres)} poses, position max {position.max() * 1000:.1f} mm, angle max "
                     f"{np.degrees(angle.max()):.2f} deg. Older fit figures below are superseded. "
                     + data.get("notes", ""))
    out = args.out or source
    up = np.array([0.0, 0.0, 1.0]) if deploy.up_world is None else deploy.up_world
    with StationClient(args.url or deploy.station_url) as station:
        blade = lambda q: np.asarray(station.control_pose(q), float) @ T_blade
        tilt = np.degrees(np.arccos(min(1.0, blade(home)[:3, 2] @ up)))
        shift = level_shift(blade, home - geometry.home_shift, geometry.home_shift, up)
    data["home_shift_rad"] = np.round(shift, 4).tolist()
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}; the paddle was {tilt:.1f} deg from level at HOME, home_shift_rad now levels it: "
          f"{data['home_shift_rad']}")
    print("level it by hand next and run --level-here: the measured normal can be several degrees off")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
