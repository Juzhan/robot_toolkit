"""Coloured-block tasks on a station: stack one block on another, or spread them out (reset).

Stacking takes three looks and three moves:

    1. external camera  -> where the blocks are          -> tool goes above the block to move
    2. wrist camera     -> its top face (centre, normal, edge direction)
                        -> one straight descent onto it, close, lift
    3. external camera  -> held block vs the target (same camera: biases cancel)
                        -> move over it, lower, release

Reset spreads the red, green and blue blocks over the table, SPACING_M apart: a stack is
first pushed over with the closed gripper, then each crowded block is picked and moved. Blocks are
found by SAM3 text prompts; depth, joint speed and acceleration come from the station.
The command line is ``examples/stack_blocks.py``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.mathutils import matrix_to_pose, matrix_to_rotvec, pose_error, rotvec_to_matrix
from ..perception.color_object import (RED_HSV_RANGES, judge_stack, localize_color_object,
                                       localize_scene)
from ..perception.external_tools import Sam3Client, ToolRuntime
from .station import JOINT_MARGIN_RAD

_log = logging.getLogger(__name__)

# Finger tips sit this far beyond the control point along the tool axis (measured 2026-11-27).
FINGERTIP_M = 0.0158
TABLE_Z_M = -0.0065
PARK_M = (0.26, 0.00, 0.36)
# Reset hands over here: low enough for a near-vertical tool (straight down needs z < ~0.15 m).
READY_M = (0.30, 0.00, 0.20)
# A larger joint change between 5 mm line samples means IK switched branch.
BRANCH_JUMP_RAD = 0.1
DOWN = np.array([0.0, 0.0, -1.0])
# Text prompts for the segmenter; colour thresholds failed when sun bleached the red top face.
QUERIES = {'red': 'red cube', 'green': 'green cube', 'blue': 'blue cube'}
# Reset spreads these on the table, at least SPACING_M apart.
BLOCKS = ('red', 'green', 'blue')
SPACING_M = 0.10
# Reset only needs the block somewhere free: drop it from this height, no camera servo.
RESET_DROP_M = 0.015
# Gripper fully open: every grasp starts from here.
GRIPPER_MAX_M = 0.08
# Finger cross-section seen from above, as a radius around the finger's centre line.
FINGER_RADIUS_M = 0.008


class Segmenter:
    """Object masks by name from SAM3."""

    def __init__(self, url, queries: dict | None = None):
        self.queries = dict(QUERIES if queries is None else queries)
        self.client = Sam3Client(ToolRuntime('sam3', root=Path.home() / '.local/share/robot-toolkit-tools',
                                             endpoint=url, enabled=True, timeout_s=30.0))
        self.calls = 0

    def __call__(self, frame, camera, names=('red', 'green')) -> dict:
        masks = {}
        for name in names:
            self.calls += 1
            result = self.client.segment(frame.rgb, self.queries[name], camera=camera,
                                         observation_id=f'{camera}-{self.calls}')
            best = max(result.detections, key=lambda d: d.score, default=None)
            masks[name] = (best.mask if best is not None
                           else np.zeros(frame.rgb.shape[:2], dtype=bool))
        return masks


# ------------------------------------------------------------------ motion
class Refused(RuntimeError):
    """The task stopped before or between motions; the arm is left holding still."""


@dataclass
class Settings:
    """One block task; ``yes=False`` plans and checks the first approach and sends nothing."""

    reset: bool = False
    yes: bool = True
    seed: int | None = None
    camera: str = 'external_camera'
    hover_m: float = 0.10
    grasp_inset_m: float = 0.015
    release_gap_m: float = 0.002
    max_xy_m: float = 0.03
    gap_range_m: tuple = (-0.01, 0.03)
    sam3_url: str = 'http://127.0.0.1:6767'
    floor_z: float = TABLE_Z_M + 0.005
    motion_s: float = 0.0
    segment: Segmenter | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.segment is None:
            self.segment = Segmenter(self.sam3_url)


def stable_q(station):
    """Joints after the feedback timestamp moved: the first reading after enable can be stale."""
    last, seen, deadline = None, 0, time.monotonic() + 2.0
    while time.monotonic() < deadline:
        state = station.read()
        if state.t != last:
            last, seen = state.t, seen + 1
            if seen >= 3:
                return np.asarray(state.q, float)
        time.sleep(0.01)
    raise Refused('robot feedback is not refreshing')


def reachable(station, target, seed):
    """Joints for ``target`` clear of the joint limits, or None."""
    try:
        q = station.solve(target, seed=seed)
    except Exception:  # noqa: BLE001 - no IK solution
        return None
    limits = station.joint_limits()
    if limits['lower'] is not None and (np.any(q < limits['lower'] + JOINT_MARGIN_RAD)
                                        or np.any(q > limits['upper'] - JOINT_MARGIN_RAD)):
        return None
    return q


def check(station, waypoints, floor_z):
    """Finger tips above the floor along the joint path, and the station's own guard."""
    path = [a + (b - a) * t for a, b in zip(waypoints[:-1], waypoints[1:])
            for t in np.linspace(0.0, 1.0, max(2, int(np.ceil(np.max(np.abs(b - a)) / 0.05)) + 1))]
    for joints in path[::max(1, len(path) // 24)] + [path[-1]]:
        T = station.control_pose(joints)
        tip_z = float(T[2, 3] + FINGERTIP_M * T[2, 2])
        if tip_z < floor_z:
            raise Refused(f'finger tips would reach z={tip_z:.3f} m; nothing sent')
    try:
        station.check_joint_path(path)
    except Exception as error:  # noqa: BLE001 - report the guard's own words
        raise Refused(f'workspace guard refused the path: {error}')


def move(station, target, args, *, straight):
    """Straight line (approach/retreat) or joint move (transfer) to a control pose.

    Only the geometry is chosen here; the station times every path with its one profile.
    """
    began = time.monotonic()
    start_q = stable_q(station)
    goal = reachable(station, target, start_q)
    if goal is None:
        raise Refused(f'target {np.round(target[:3, 3], 3).tolist()} is not reachable')
    if straight:
        start = np.asarray(station.read().T_world_control, float)
        dp, angle = pose_error(matrix_to_pose(start), matrix_to_pose(target))
        knots = max(2, int(np.ceil(max(dp / 0.005, angle / 0.02))))
        turn = matrix_to_rotvec(target[:3, :3] @ start[:3, :3].T)
        waypoints, seed = [], start_q
        for s in np.linspace(0.0, 1.0, knots + 1)[1:]:
            step = np.eye(4)
            step[:3, :3] = rotvec_to_matrix(turn * s) @ start[:3, :3]
            step[:3, 3] = start[:3, 3] + (target[:3, 3] - start[:3, 3]) * s
            try:
                q = station.solve(step, seed=seed)
            except Exception as error:  # noqa: BLE001 - no IK along the line
                raise Refused(f'no IK along the straight line ({error}); nothing sent')
            if float(np.max(np.abs(q - seed))) > BRANCH_JUMP_RAD:
                raise Refused('IK switched branch on the straight line; nothing sent')
            waypoints.append(q)
            seed = q
    else:
        waypoints = [goal]
    check(station, [start_q, *waypoints], args.floor_z)
    if not args.yes:
        return
    receipt = station.move_joints(np.stack(waypoints))
    if not receipt.accepted:
        raise Refused(f"move stopped: {receipt.reason} {receipt.diagnostics.get('execution', {}).get('error') or ''}")
    args.motion_s += time.monotonic() - began


def gripper(station, opening, args):
    if args.yes:
        receipt = station.hold(gripper=opening)
        if not receipt.accepted:
            raise Refused(f'gripper refused: {receipt.reason}')
        time.sleep(0.2)
    return station.read().gripper_width


def pose(position, rotation):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, position
    return T


def tool_rotation(down, jaw):
    """Tool frame with its axis along ``down`` and the jaws closing along ``jaw``."""
    z = np.asarray(down, float) / np.linalg.norm(down)
    x = np.asarray(jaw, float) - np.dot(jaw, z) * z
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def jaw_heading(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


# --------------------------------------------------------------- perception
def look_external(station, args, names=('red', 'green'), frames=3):
    """Median top-face centre and height range of the named blocks from the external camera."""
    bounds = station.workspace_bounds()
    roi = {} if bounds is None else {'roi_lower_m': np.asarray(bounds[0]) - 0.10,
                                     'roi_upper_m': np.asarray(bounds[1]) + 0.10}
    found = {name: [] for name in names}
    for _ in range(frames):
        frame = station.capture_fresh([args.camera], warmup=2)[args.camera]
        scene = localize_scene(frame.rgb, frame.depth_m, frame.K, frame.T_world_optical,
                               {name: RED_HSV_RANGES for name in names},
                               masks=args.segment(frame, args.camera, names), **roi)
        for name, estimate in scene['objects'].items():
            if estimate.get('ok'):
                found[name].append(estimate)
    result = {}
    for name, rows in found.items():
        if len(rows) < 2:
            raise Refused(f'the external camera does not see the {name} block reliably')
        result[name] = dict(rows[0],
                            top_center_world_m=np.median([r['top_center_world_m'] for r in rows], 0),
                            robust_z_range_m=np.median([r['robust_z_range_m'] for r in rows], 0))
    return result


def look_wrist(station, args, name, frames=3):
    """Top face of the named block seen from the wrist: centre, upward normal, edge direction, size.

    ``partial`` (with only a rough centre) when the block runs off the image edge.
    """
    readings, partial = [], []
    for _ in range(frames):
        frame = station.capture_fresh(['wrist_camera'], warmup=1)['wrist_camera']
        here = np.asarray(station.read().T_world_control, float)[:3, 3]
        roi = {'roi_lower_m': here - [0.10, 0.10, 0.20], 'roi_upper_m': here + [0.10, 0.10, 0.01]}
        # The top face is sliced along its own normal, so tilted blocks keep a whole face.
        estimate = localize_color_object(frame.rgb, frame.depth_m, frame.K, frame.T_world_optical,
                                         hsv_ranges=RED_HSV_RANGES, plane_filter=False,
                                         allow_ambiguous=True, allow_clipped=True,
                                         object_mask=args.segment(frame, 'wrist_camera', (name,))[name],
                                         **roi)
        if not estimate.get('ok'):
            continue
        if estimate.get('clipped') or estimate.get('footprint_yaw_rad') is None:
            partial.append(estimate['top_center_world_m'])
        else:
            readings.append(estimate)
    if len(readings) < 2:
        if partial:
            return {'partial': True, 'centre': np.median(partial, axis=0)}
        raise Refused(f'the wrist camera does not see the {name} block')
    normal = np.array([0.0, 0.0, 1.0])
    normals = [r['top_normal_world'] for r in readings
               if r.get('top_normal_world') is not None and r.get('top_plane_fraction', 0) > 0.3]
    if normals:
        candidate = np.median(normals, axis=0)
        candidate /= np.linalg.norm(candidate)
        tilt = np.degrees(np.arccos(np.clip(candidate[2], -1.0, 1.0)))
        if 6.0 <= tilt <= 30.0:
            normal = candidate
    yaws = np.array([r['footprint_yaw_rad'] for r in readings])
    yaw = float(np.angle(np.mean(np.exp(4j * yaws))) / 4.0)   # 90 deg symmetric mean
    return {'partial': False,
            'centre': np.median([r['top_face_center_world_m'] for r in readings], 0),
            'normal': normal, 'yaw': yaw,
            'size': float(np.median([r['footprint_short_m'] for r in readings]))}


def look_wrist_whole(station, args, name):
    """Wrist look, sliding the hover over the visible part until the whole block is in view."""
    for _ in range(3):
        face = look_wrist(station, args, name)
        if not face['partial']:
            return face
        here = np.asarray(station.read().T_world_control, float)
        shift = face['centre'][:2] - here[:2, 3]
        _log.info(f'   block runs off the wrist image; sliding {np.round(shift * 1000, 0).tolist()} mm')
        position = [*face['centre'][:2], here[2, 3]]
        heading = jaw_heading(here[:3, :3])
        yaws = sorted(np.radians(np.arange(0, 360, 15)),
                      key=lambda a: abs(np.angle(np.exp(4j * (a - heading)))))
        seed = stable_q(station)
        target = next((pose(position, R) for R in orientations(DOWN, yaws, (0.0, 10.0, 20.0, 30.0))
                       if reachable(station, pose(position, R), seed) is not None), None)
        if target is None:
            raise Refused(f'no pose over the visible block at {np.round(position, 3).tolist()} is reachable')
        move(station, target, args, straight=False)
    raise Refused(f'the wrist camera never sees the whole {name} block')


# ---------------------------------------------------------------------- run
def orientations(down, yaws, tilts=(0.0, 10.0, 20.0)):
    """Tool rotations near ``down`` with the jaws along ``yaws``, least tilted first.

    Straight down needs j4 near its limit over much of this table, so small tilts about a
    horizontal axis are often the only reachable way in.
    """
    for tilt in tilts:
        for yaw in yaws:
            R = tool_rotation(down, [np.cos(yaw), np.sin(yaw), 0.0])
            for azimuth in ((0.0,) if tilt == 0 else (0.0, 90.0, 180.0, 270.0)):
                a = np.radians(azimuth)
                axis = np.cos(a) * R[:, 0] + np.sin(a) * R[:, 1]
                yield rotvec_to_matrix(axis * np.radians(tilt)) @ R


def grasp_poses(station, face, args, neighbours=()):
    """Pre-grasp and grasp control poses on the measured face, first reachable orientation
    whose fingers stay clear of ``neighbours``.

    Neighbours are ``(xy offset from this block, top z, edge)`` from the external camera: its
    bias (~25 mm in x here) is common to all blocks, so offsets placed on the wrist's face
    centre stay consistent where absolute external positions would not.
    """
    inset = min(args.grasp_inset_m, 0.5 * face['size'])
    tip = face['centre'] - face['normal'] * inset
    half_open = 0.5 * GRIPPER_MAX_M
    seed = stable_q(station)
    here = jaw_heading(np.asarray(station.read().T_world_control, float)[:3, :3])
    yaws = [face['yaw'] + k * np.pi / 2 for k in range(4)]
    yaws.sort(key=lambda a: abs(np.angle(np.exp(1j * (a - here)))))
    for R in orientations(-face['normal'], yaws):
        fingers = [tip[:2] + side * half_open * R[:2, 0] for side in (-1, 1)]
        # A neighbour whose top is below the finger tips cannot be hit from above.
        if any(np.hypot(*(finger - face['centre'][:2] - offset)) < 0.71 * edge + FINGER_RADIUS_M
               for finger in fingers for offset, top, edge in neighbours if top > tip[2] - 0.005):
            continue
        grasp = pose(tip - R[:, 2] * FINGERTIP_M, R)
        above = pose(grasp[:3, 3] - R[:, 2] * 0.06, R)
        q = reachable(station, above, seed)
        if q is not None and reachable(station, grasp, q) is not None:
            return above, grasp
    raise Refused('no reachable jaw orientation keeps the fingers clear of the other blocks')


def run(station, args):
    if args.yes:
        station.prepare()
    start = np.asarray(station.read().T_world_control, float)
    if start[2, 3] < TABLE_Z_M + 0.12:
        # A run that stopped mid-grasp leaves the hand among the blocks: leave straight up first.
        seed = stable_q(station)
        for lift in (0.08, 0.05, 0.03):
            up = start.copy()
            up[2, 3] += lift
            if reachable(station, up, seed) is not None:
                move(station, up, args, straight=True)
                start = up
                break
    park = start
    if float(np.linalg.norm(start[:3, 3] - PARK_M)) > 0.02:
        # Parking only clears the external view, so any tilt that reaches it will do.
        seed = stable_q(station)
        yaws = [jaw_heading(start[:3, :3]) + np.radians(a) for a in range(0, 360, 15)]
        park = next((pose(PARK_M, R) for R in orientations(DOWN, yaws, (0.0, 10.0, 20.0, 30.0, 45.0))
                     if reachable(station, pose(PARK_M, R), seed) is not None), None)
        if park is None:
            raise Refused(f'the park pose {PARK_M} is not reachable')
        move(station, park, args, straight=False)

    if args.reset:
        result = spread(station, args, start, park)
        if result == 0 and args.yes:
            ready(station, args)
        return result
    blocks = look_external(station, args)
    red, green = blocks['red'], blocks['green']
    green_xy = np.asarray(green['top_center_world_m'][:2], float)
    if judge_stack(red, green, max_xy_m=args.max_xy_m).get('success'):
        _log.info('already stacked')
        return 0
    held = pick(station, args, red, start, 'red', neighbours_of(blocks, 'red'))
    if held is None:
        return 0
    place(station, args, green_xy, float(green['robust_z_range_m'][1]), held)
    move(station, park, args, straight=False)
    return judge(station, args, green)


def ready(station, args):
    """Hand over at READY_M with the least tool tilt: delta controls keep the start orientation,
    and the 45 deg park tilt sent an agent's grasp past the block."""
    heading = jaw_heading(np.asarray(station.read().T_world_control, float)[:3, :3])
    yaws = sorted(np.radians(np.arange(0, 360, 15)),
                  key=lambda a: abs(np.angle(np.exp(4j * (a - heading)))))
    seed = stable_q(station)
    target = next((pose(READY_M, R) for R in orientations(DOWN, yaws, (0.0, 10.0, 20.0))
                   if reachable(station, pose(READY_M, R), seed) is not None), None)
    if target is None:
        _log.info('reset: the ready pose is not reachable; staying parked')
        return
    move(station, target, args, straight=False)
    _log.info(f'reset: ready at {list(READY_M)}, tool tilt '
              f'{np.degrees(np.arccos(-target[2, 2])):.0f} deg')


def neighbours_of(blocks, name):
    """(xy offset from ``name``, top z, edge) of every other block, external camera.

    The edge is the longer footprint side: occlusion shortens the other, and blocks differ
    in size (a 50 mm block measured 43 mm short and was clipped by a finger).
    """
    here = np.asarray(blocks[name]['top_center_world_m'][:2], float)
    return [(np.asarray(b['top_center_world_m'][:2], float) - here,
             float(b['robust_z_range_m'][1]),
             max(float(b['footprint_short_m']), float(b.get('footprint_long_m') or 0.0)))
            for n, b in blocks.items() if n != name]


def spread(station, args, start, park, rounds=6, pushes=3):
    """Spread all blocks on the table, SPACING_M apart, near where they are now.

    A stack is pushed apart first, one top layer per push (up to ``pushes``): grasping on
    a stack fails far more often than on the table. Then each round moves one block: the
    highest crowded one goes to a free table spot. The region is fixed from the first look
    so blocks do not wander away.
    """
    region = None
    for _ in range(rounds + pushes):
        blocks = look_external(station, args, BLOCKS)
        xy = {n: np.asarray(b['top_center_world_m'][:2], float) for n, b in blocks.items()}
        top = {n: float(b['robust_z_range_m'][1]) for n, b in blocks.items()}
        if region is None:
            points = np.stack(list(xy.values()))
            centre = (points.min(0) + points.max(0)) / 2
            half = np.maximum((points.max(0) - points.min(0)) / 2 + 0.08, 0.15)
            lower, upper = (np.asarray(b, float)[:2] for b in station.workspace_bounds())
            region = (np.maximum(centre - half, lower + 0.05), np.minimum(centre + half, upper - 0.05))
        edge = float(np.median([b['footprint_short_m'] for b in blocks.values()]))
        stacked = [n for n in BLOCKS if top[n] > min(top.values()) + 0.5 * edge]
        if stacked and pushes > 0:
            pushes -= 1
            if push_over(station, args, blocks, start, max(stacked, key=lambda n: top[n]), region):
                move(station, park, args, straight=False)
                start = park
                continue
            pushes = 0
        # Stacked blocks are crowded too; moving the highest first unstacks them top down.
        crowded = [n for n in BLOCKS if any(np.hypot(*(xy[n] - xy[m])) < SPACING_M
                                            for m in BLOCKS if m != n)]
        if not crowded:
            _log.info('verdict: ' + ', '.join(f'{n} at {np.round(xy[n], 3).tolist()}' for n in BLOCKS)
                      + ': reset')
            return 0
        name = max(crowded, key=lambda n: top[n])
        _log.info(f'reset: moving {name}')
        held = pick(station, args, blocks[name], start, name, neighbours_of(blocks, name))
        if held is None:
            return 0
        others = [xy[n] for n in BLOCKS if n != name]
        place(station, args, free_spot(station, args, others, held, region), TABLE_Z_M, held,
              precise=False)
        move(station, park, args, straight=False)
        start = park
    _log.info('verdict: not reset within the round limit')
    return 1


def push_over(station, args, blocks, start, name, region):
    """Push the top block ``name`` off its stack with the closed gripper; False if no push fits.

    The wrist measures its top face first: blocks differ in size, and a push height taken
    from the external camera ran below a 50 mm base and moved the whole stack. The tips run
    at the block's mid-height, half an edge above the block below. The push heads where the
    block lands inside ``region``, farthest from the other blocks.
    """
    hover_over(station, args, blocks[name], start, name)
    if not args.yes:
        _log.info('dry run: the push needs the wrist view')
        return False
    gripper(station, 1.0, args)
    face = look_wrist_whole(station, args, name)
    column, size = face['centre'][:2], face['size']
    tip_z = float(face['centre'][2]) - 0.5 * size
    clear_z = float(face['centre'][2]) + 0.06
    here = np.asarray(blocks[name]['top_center_world_m'][:2], float)
    # Other blocks as external offsets placed on the wrist centre: the camera bias cancels.
    others = [column + np.asarray(b['top_center_world_m'][:2], float) - here
              for n, b in blocks.items() if n != name]
    standoff, overshoot = 0.71 * size + FINGER_RADIUS_M + 0.02, 0.5 * size + 0.04
    lower, upper = region
    candidates = []
    for angle in np.radians(np.arange(0, 360, 30)):
        d = np.array([np.cos(angle), np.sin(angle)])
        begin, landing = column - d * standoff, column + d * (overshoot + 0.03)
        if np.any(landing < lower) or np.any(landing > upper):
            continue
        # The stack below shares the column; only blocks elsewhere can be landed on.
        apart = [o for o in others if np.hypot(*(o - column)) > 0.5 * size]
        if any(np.hypot(*(begin - o)) < 0.71 * 0.05 + FINGER_RADIUS_M + 0.01 for o in apart):
            continue
        room = min((np.hypot(*(landing - o)) for o in apart), default=1.0)
        candidates.append((room, angle, d, begin))
    seed = stable_q(station)
    for _, angle, d, begin in sorted(candidates, key=lambda c: -c[0]):
        # Jaws across the push: the closed fingers meet the block with their full width.
        for R in orientations(DOWN, [angle + np.pi / 2, angle - np.pi / 2]):
            lift = FINGERTIP_M * R[:, 2]
            end = column + d * overshoot
            waypoints = [pose([*begin, clear_z], R), pose([*begin, tip_z], R),
                         pose([*end, tip_z], R), pose([*end, clear_z], R)]
            waypoints = [pose(w[:3, 3] - lift, R) for w in waypoints]
            q = seed
            for w in waypoints:
                q = reachable(station, w, q)
                if q is None:
                    break
            if q is None:
                continue
            _log.info(f'reset: pushing {name} ({size * 1000:.0f} mm, top z {face["centre"][2]:.3f} m) '
                      f'toward {np.degrees(angle):.0f} deg at tip z {tip_z:.3f} m')
            gripper(station, 0.0, args)
            args.floor_z = TABLE_Z_M + 0.005
            for w in waypoints:
                move(station, w, args, straight=True)
            return True
    _log.info('reset: no reachable push; picking the stack apart instead')
    return False


def hover_over(station, args, block, start, name):
    """Move above an externally located block, high enough for the wrist to see it whole."""
    block_top = float(block['robust_z_range_m'][1])
    here = jaw_heading(start[:3, :3])
    if block.get('footprint_yaw_rad') is not None and float(block.get('footprint_fill') or 0) >= 0.7:
        here = float(block['footprint_yaw_rad'])
    yaws = sorted(np.radians(np.arange(0, 360, 15)),
                  key=lambda a: abs(np.angle(np.exp(4j * (a - here)))))
    seed = stable_q(station)
    for tilt in (0.0, 10.0, 20.0):
        for lift in (args.hover_m, 0.07, 0.05):
            for R in orientations(DOWN, yaws, tilts=(tilt,)):
                candidate = pose([*block['top_center_world_m'][:2],
                                  block_top + FINGERTIP_M + lift], R)
                if reachable(station, candidate, seed) is not None:
                    _log.info(f'1. above {name} at {np.round(candidate[:3, 3], 3).tolist()}')
                    args.floor_z = TABLE_Z_M + 0.005
                    move(station, candidate, args, straight=False)
                    return candidate
    raise Refused(f'no pose above the {name} block is reachable')


def pick(station, args, block, start, name, neighbours=()):
    """Hover over the named block, read its top face from the wrist, grasp and lift it."""
    hover_over(station, args, block, start, name)
    if not args.yes:
        _log.info('dry run: the approach is planned and checked; the rest needs the wrist view')
        return None
    gripper(station, 1.0, args)

    face = look_wrist_whole(station, args, name)
    above, grasp = grasp_poses(station, face, args, neighbours)
    move(station, above, args, straight=True)
    face = look_wrist_whole(station, args, name)      # closer view, one refinement
    above, grasp = grasp_poses(station, face, args, neighbours)
    tilt = np.degrees(np.arccos(face['normal'][2]))
    _log.info(f'2. {name} face {np.round(face["centre"], 3).tolist()} tilt {tilt:.0f} deg, '
              f'edge {face["size"] * 1000:.0f} mm')
    move(station, above, args, straight=True)
    gripper(station, 1.0, args)
    args.floor_z = float(face['centre'][2]) - face['size'] + 0.005
    move(station, grasp, args, straight=True)
    width = gripper(station, 0.0, args)
    if width is None or not 0.02 <= width <= face['size'] + 0.015:
        gripper(station, 1.0, args)
        # Leave straight up: a missed grasp may rest the fingers on the block.
        move(station, above, args, straight=True)
        raise Refused(f'closed at {width} m: not gripping a {face["size"] * 1000:.0f} mm block')
    gripped = np.asarray(station.read().T_world_control, float)
    held_tool = gripped[:3, :3].T @ (face['centre'] - gripped[:3, 3])
    held_tool[2] = 0.0
    move(station, above, args, straight=True)
    return {'name': name, 'face': face, 'grasp': grasp, 'held_tool': held_tool}


def place_pose(station, args, target_xy, surface_z, held, gap_m):
    """Pose over ``target_xy`` that releases the held block ``gap_m`` above ``surface_z``."""
    face = held['face']
    release_z = surface_z + gap_m + face['size'] - min(args.grasp_inset_m,
                                                       0.5 * face['size']) + FINGERTIP_M
    seed = stable_q(station)
    # Level the held block again: the jaws turned with the face, so straight down puts it flat.
    yaws = [jaw_heading(held['grasp'][:3, :3]) + k * np.pi / 2 for k in range(4)]
    for R in orientations(DOWN, yaws):
        offset = (R @ held['held_tool'])[:2]
        over = pose([*(np.asarray(target_xy) - offset), release_z + 0.04], R)
        low = over.copy()
        low[2, 3] = release_z
        q = reachable(station, over, seed)
        if q is not None and reachable(station, low, q) is not None:
            return over, release_z
    return None


def place(station, args, target_xy, surface_z, held, *, precise=True):
    """Carry the held block over ``target_xy`` and release it.

    ``precise`` servos it there with the external camera and releases ``release_gap_m``
    above the surface; otherwise it is dropped from ``RESET_DROP_M`` where the arm put it.
    """
    target_xy = np.asarray(target_xy, float)
    gap = args.release_gap_m if precise else RESET_DROP_M
    found = place_pose(station, args, target_xy, surface_z, held, gap)
    if found is None:
        raise Refused(f'no pose over {np.round(target_xy, 3).tolist()} is reachable with the block')
    over, release_z = found
    args.floor_z = surface_z + 0.005
    move(station, over, args, straight=False)
    for attempt in range(3 if precise else 0):
        held_now = held_block(station, args, target_xy, surface_z, held['face']['size'], held['name'])
        if held_now is None:
            _log.info('   the external camera cannot see the held block; releasing as planned')
            break
        error = target_xy - held_now
        _log.info(f'3. held block vs target {attempt}: {np.round(error * 1000, 1).tolist()} mm')
        if float(np.hypot(*error)) <= 0.004:
            break
        over[:2, 3] += error * min(1.0, 0.03 / float(np.hypot(*error)))
        move(station, over, args, straight=True)
    low = over.copy()
    low[2, 3] = release_z
    move(station, low, args, straight=True)
    gripper(station, 1.0, args)
    move(station, over, args, straight=True)


def free_spot(station, args, others_xy, held, region, half_m=0.05):
    """A random reachable spot in ``region`` (xy lower, upper), SPACING_M from ``others_xy``,
    whose ``half_m`` neighbourhood the external camera sees as bare table."""
    frame = station.capture_fresh([args.camera], warmup=1)[args.camera]
    d, K, T = frame.depth_m, np.asarray(frame.K, float), np.asarray(frame.T_world_optical, float)
    rows, cols = np.nonzero(np.isfinite(d) & (d > 0.05))
    z = d[rows, cols]
    points = np.stack([(cols - K[0, 2]) / K[0, 0] * z, (rows - K[1, 2]) / K[1, 1] * z, z], 1) \
        @ T[:3, :3].T + T[:3, 3]
    rng = np.random.default_rng(args.seed)
    for _ in range(80):
        xy = rng.uniform(*region)
        if any(np.hypot(*(xy - other)) < SPACING_M for other in others_xy):
            continue
        near = points[np.all(np.abs(points[:, :2] - xy) < half_m, axis=1), 2]
        # Measured 98th percentiles: bare table 5-11 mm (stereo noise), bowl/blocks 45-65 mm.
        if len(near) < 200 or np.percentile(near, 98) > TABLE_Z_M + 0.018:
            continue
        if place_pose(station, args, xy, TABLE_Z_M, held, RESET_DROP_M):
            return xy
    raise Refused(f'no free, visible and reachable table spot for the {held["name"]} block')


def held_block(station, args, target_xy, surface_z, size, name):
    """Centre of the held block: its camera-facing face plus half the measured edge.

    The gripper hides the held block's top, so its visible "top" is the upper rim of the
    face toward the camera; that read half a block (21 mm) toward the camera and the servo
    released the block hanging off the back of the green one.
    """
    readings = []
    for _ in range(3):
        frame = station.capture_fresh([args.camera], warmup=1)[args.camera]
        mask = args.segment(frame, args.camera, (name,))[name]
        rows, cols = np.nonzero(mask & np.isfinite(frame.depth_m) & (frame.depth_m > 0.05))
        z = frame.depth_m[rows, cols]
        K, T = np.asarray(frame.K, float), np.asarray(frame.T_world_optical, float)
        rays = np.stack([(cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones_like(z)], 1)
        points = (rays * z[:, None]) @ T[:3, :3].T + T[:3, 3]
        keep = (np.all(np.abs(points[:, :2] - target_xy) < 0.08, axis=1)
                & (points[:, 2] > surface_z + 0.01) & (points[:, 2] < surface_z + 0.15))
        points = points[keep]
        if len(points) < 100:
            continue
        toward = points[:, :2].mean(axis=0) - T[:2, 3]
        toward /= np.linalg.norm(toward)
        side = np.array([-toward[1], toward[0]])
        along = points[:, :2] @ toward
        front = float(np.percentile(along, 5))
        lateral = float(np.median(points[:, :2] @ side))
        readings.append(toward * (front + size / 2.0) + side * lateral)
    return np.median(readings, axis=0) if len(readings) >= 2 else None


def judge(station, args, green_before):
    """Vote over five frames; the arm and the stack occlude single frames.

    The green block is mostly hidden under the red one now, so its position comes from the
    look before the pick.
    """
    bounds = station.workspace_bounds()
    roi = {} if bounds is None else {'roi_lower_m': np.asarray(bounds[0]) - 0.10,
                                     'roi_upper_m': np.asarray(bounds[1]) + 0.10}
    votes = []
    seen = {}
    for _ in range(5):
        frame = station.capture_fresh([args.camera], warmup=2)[args.camera]
        scene = localize_scene(frame.rgb, frame.depth_m, frame.K, frame.T_world_optical,
                               {'red': RED_HSV_RANGES, 'green': RED_HSV_RANGES},
                               masks=args.segment(frame, args.camera), **roi)
        votes.append(judge_stack(scene['objects']['red'], green_before, max_xy_m=args.max_xy_m,
                                 gap_range_m=args.gap_range_m))
        for name in ('red', 'green'):
            if scene['objects'][name].get('ok'):
                seen.setdefault(name, []).append(scene['objects'][name]['top_center_world_m'][:2])
    _log.info('   after release: ' + ', '.join(
        f'{name} at {np.round(np.median(rows, axis=0), 3).tolist()}' for name, rows in seen.items()))
    decided = [v for v in votes if v.get('decided')]
    wins = sum(1 for v in decided if v.get('success'))
    ok = len(decided) >= 3 and wins * 2 > len(decided)
    xy = [v['xy_distance_m'] for v in decided if v.get('xy_distance_m') is not None]
    _log.info(f'verdict: {wins}/{len(decided)} frames say stacked; xy '
              f'{np.median(xy) * 1000 if xy else float("nan"):.1f} mm')
    return 0 if ok else 1
