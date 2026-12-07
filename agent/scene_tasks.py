"""Declarative tabletop tasks: named objects and a goal over perception predicates.

Like LIBERO's BDDL files, a task is data, not code: ``configs/scene_tasks/<name>.json``
names the objects (each with a segmenter text query), a goal and its tolerances, and
the instruction an agent reads. This module only loads, validates and evaluates them,
so a new task (another colour pair, a three-block tower, other objects) is a new file.

Goal grammar (JSON); positions are in the world frame, heights above the table plane::

    {"on": [a, b]}                    a rests on top of b (horizontal centre distance and
                                      vertical gap within the task tolerances)
    {"in": [a, b]}                    a's centre lies within b's footprint and a's bottom is
                                      below b's rim (a container such as a bowl or a box)
    {"near": [a, b, distance_m]}      horizontal centre distance at most distance_m
    {"in_region": [a, {"lower_m": [x, y], "upper_m": [x, y]}]}
                                      a's centre lies in that horizontal box
    {"lifted": [a, height_m]}         a's bottom is at least height_m above the table
    {"all": [goal, ...]}              every goal holds
    {"any": [goal, ...]}              at least one goal holds
    {"not": goal}                     the goal does not hold

Every predicate is three-valued: an object that the camera cannot measure well
enough makes the predicate undecided (``decided: False``), never a failure.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TASK_DIR = Path(__file__).resolve().parents[1] / 'configs' / 'scene_tasks'
OBJECTS_FILE = TASK_DIR.parent / 'scene_objects.json'
DEFAULT_TOLERANCES = {'max_xy_m': 0.03, 'gap_range_m': [-0.01, 0.03]}


def task_names() -> list[str]:
    return sorted(path.stem for path in TASK_DIR.glob('*.json'))


PREDICATES = {
    'on': 'a rests on top of b',
    'in': 'a is inside container b',
    'near': 'a and b are horizontally within distance_m',
    'in_region': 'a lies in a horizontal world box',
    'lifted': 'a is at least height_m above the table',
}
OPERATORS = ('all', 'any', 'not')
# Reference objects (containers) may look larger than blocks.
_CONTAINER_SPREAD_M = 0.25


def _number(value, name, low, high) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= float(value) <= high:
        raise ValueError(f'{name} must be a number in [{low}, {high}]')
    return float(value)


def _objects_in(goal) -> set[str]:
    if not isinstance(goal, dict) or len(goal) != 1:
        raise ValueError(f'a goal is one object with a single operator, got {goal!r}')
    (operator, value), = goal.items()
    if operator in ('on', 'in'):
        if (not isinstance(value, list) or len(value) != 2 or not all(isinstance(v, str) for v in value)
                or value[0] == value[1]):
            raise ValueError(f'"{operator}" takes two different object names')
        return set(value)
    if operator == 'near':
        if (not isinstance(value, list) or len(value) != 3 or not all(isinstance(v, str) for v in value[:2])
                or value[0] == value[1]):
            raise ValueError('"near" takes two different object names and a distance in metres')
        _number(value[2], 'near distance_m', 0.005, 1.0)
        return set(value[:2])
    if operator == 'in_region':
        region = value[1] if isinstance(value, list) and len(value) == 2 else None
        if (not isinstance(value[0] if isinstance(value, list) and value else None, str)
                or not isinstance(region, dict) or set(region) != {'lower_m', 'upper_m'}):
            raise ValueError('"in_region" takes an object name and {"lower_m": [x, y], "upper_m": [x, y]}')
        lower, upper = region['lower_m'], region['upper_m']
        if (not isinstance(lower, list) or not isinstance(upper, list) or len(lower) != 2 or len(upper) != 2
                or any(_number(lo, 'region lower_m', -2, 2) >= _number(hi, 'region upper_m', -2, 2)
                       for lo, hi in zip(lower, upper))):
            raise ValueError('"in_region" bounds are two [x, y] lists with lower < upper')
        return {value[0]}
    if operator == 'lifted':
        if not isinstance(value, list) or len(value) != 2 or not isinstance(value[0], str):
            raise ValueError('"lifted" takes an object name and a height in metres')
        _number(value[1], 'lifted height_m', 0.005, 1.0)
        return {value[0]}
    if operator in ('all', 'any'):
        if not isinstance(value, list) or not value:
            raise ValueError(f'"{operator}" takes a nonempty list of goals')
        return set().union(*(_objects_in(item) for item in value))
    if operator == 'not':
        return _objects_in(value)
    raise ValueError(f'unknown goal operator {operator!r}; use {", ".join([*PREDICATES, *OPERATORS])}')


def validate_task(task: dict) -> dict:
    """Check a task definition and fill default tolerances; returns a new dict."""
    if not isinstance(task, dict) or set(task) - {'instruction', 'objects', 'goal', 'tolerances'}:
        raise ValueError('a scene task has instruction, objects, goal and optional tolerances')
    if not isinstance(task.get('instruction'), str) or not task['instruction'].strip():
        raise ValueError('a scene task needs a nonempty instruction')
    objects = task.get('objects')
    if not isinstance(objects, dict) or not objects:
        raise ValueError('a scene task names at least one object')
    for name, spec in objects.items():
        if (not isinstance(name, str) or not name or not isinstance(spec, dict) or set(spec) != {'query'}
                or not isinstance(spec['query'], str) or not spec['query'].strip()):
            raise ValueError(f'object {name!r} needs exactly one nonempty segmenter "query"')
    missing = _objects_in(task.get('goal')) - set(objects)
    if missing:
        raise ValueError(f'the goal names undeclared objects: {sorted(missing)}')
    tolerances = {**DEFAULT_TOLERANCES, **(task.get('tolerances') or {})}
    if set(tolerances) != set(DEFAULT_TOLERANCES):
        raise ValueError(f'tolerances accept {sorted(DEFAULT_TOLERANCES)}')
    low, high = (float(value) for value in tolerances['gap_range_m'])
    if not 0 < float(tolerances['max_xy_m']) <= 0.2 or not -0.05 <= low <= high <= 0.1:
        raise ValueError('tolerances must satisfy 0 < max_xy_m <= 0.2 and -0.05 <= gap low <= high <= 0.1')
    return {'instruction': task['instruction'].strip(),
            'objects': {name: {'query': spec['query'].strip()} for name, spec in objects.items()},
            'goal': json.loads(json.dumps(task['goal'])),
            'tolerances': {'max_xy_m': float(tolerances['max_xy_m']), 'gap_range_m': [low, high]}}


def resolve_task(task) -> tuple[str, dict]:
    """``(identity, validated task)`` for a packaged task name or an inline task definition.

    An inline task (a dict as in the files) lets a caller compose a new goal over this
    workcell's objects without adding a file; its identity is a content hash, so equal
    definitions are the same task.
    """
    if isinstance(task, str):
        return task, load_task(task)
    validated = validate_task(task)
    digest = hashlib.sha256(json.dumps(validated, sort_keys=True).encode()).hexdigest()[:12]
    return f'inline-{digest}', validated


def catalogue() -> dict:
    """What a task may be composed of here: the predicates, operators, packaged task names and
    the workcell's known objects (``configs/scene_objects.json``: name -> segmenter query)."""
    objects = json.loads(OBJECTS_FILE.read_text(encoding='utf-8')) if OBJECTS_FILE.is_file() else {}
    return {'predicates': dict(PREDICATES), 'operators': list(OPERATORS), 'tasks': task_names(),
            'objects': {name: {'query': spec['query']} for name, spec in objects.items()},
            'tolerances': dict(DEFAULT_TOLERANCES)}


def load_task(name: str) -> dict:
    """The validated task ``configs/scene_tasks/<name>.json``."""
    if not isinstance(name, str) or not name or Path(name).name != name or name.startswith('.'):
        raise ValueError(f'invalid scene task name {name!r}')
    path = TASK_DIR / f'{name}.json'
    if not path.is_file():
        raise ValueError(f'unknown scene task {name!r}; available: {task_names()}')
    return validate_task(json.loads(path.read_text(encoding='utf-8')))


# --------------------------------------------------------------- evaluation
def evaluate(goal: dict, estimates: dict, tolerances: dict) -> dict:
    """Evaluate a goal over per-object estimates (``localize_scene`` objects); no I/O."""
    from ..perception.color_object import judge_stack

    (operator, value), = goal.items()
    if operator == 'on':
        top, base = value
        verdict = judge_stack(estimates.get(top, {}), estimates.get(base, {}),
                              max_xy_m=tolerances['max_xy_m'], gap_range_m=tolerances['gap_range_m'])
        # judge_stack names its two arguments red and green; report the task's names.
        rename = {'red': top, 'green': base}
        result = {'goal': goal, 'decided': verdict['decided'], 'success': verdict['success'],
                  'reason': verdict['reason']}
        if 'object' in verdict:
            result['object'], result['detail'] = rename[verdict['object']], verdict.get('detail')
        for key in ('xy_distance_m', 'vertical_gap_m'):
            if key in verdict:
                result[key] = verdict[key]
        return result
    if operator in ('in', 'near', 'in_region', 'lifted'):
        return _geometric(operator, value, goal, estimates)
    if operator == 'not':
        inner = evaluate(value, estimates, tolerances)
        return {'goal': goal, 'decided': inner['decided'],
                'success': None if not inner['decided'] else not inner['success'], 'parts': [inner]}
    parts = [evaluate(item, estimates, tolerances) for item in value]
    decided = [part for part in parts if part['decided']]
    if operator == 'all':
        if any(not part['success'] for part in decided):
            success = False
        else:
            success = True if len(decided) == len(parts) else None
    else:
        if any(part['success'] for part in decided):
            success = True
        else:
            success = False if len(decided) == len(parts) else None
    return {'goal': goal, 'decided': success is not None, 'success': success, 'parts': parts}


def _gate(estimate, max_spread_m: float = 0.08) -> str | None:
    """Why an estimate cannot be trusted (as ``judge_stack`` gates blocks), or None."""
    if not isinstance(estimate, dict) or not estimate.get('ok'):
        return 'not_detected'
    if float(estimate.get('spread_m', float('inf'))) > max_spread_m:
        return 'mask_spread'
    if float(estimate.get('depth_mad_m', float('inf'))) > 0.02:
        return 'depth_noise'
    return None


def _geometric(operator: str, value: list, goal: dict, estimates: dict) -> dict:
    """``in``, ``near``, ``in_region`` and ``lifted`` over measured centres and height ranges."""
    names = value[:2] if operator in ('in', 'near') else value[:1]
    for name in names:
        # The reference object of in/near may be a large container; the moved object is gated as a block.
        problem = _gate(estimates.get(name), _CONTAINER_SPREAD_M if name == names[-1] and len(names) == 2
                        else 0.08)
        if problem is not None:
            return {'goal': goal, 'decided': False, 'success': None,
                    'reason': 'not_detected' if problem == 'not_detected' else 'quality_gate',
                    'object': name, 'detail': problem}
    a = estimates[names[0]]
    point = np.asarray(a['point_world_m'], float)
    bottom, _ = (float(v) for v in a.get('robust_z_range_m', a.get('z_range_m')))
    if operator == 'lifted':
        return {'goal': goal, 'decided': True, 'success': bottom >= float(value[1]), 'bottom_z_m': bottom}
    if operator == 'in_region':
        lower, upper = np.asarray(value[1]['lower_m'], float), np.asarray(value[1]['upper_m'], float)
        inside = bool(np.all(point[:2] >= lower) and np.all(point[:2] <= upper))
        return {'goal': goal, 'decided': True, 'success': inside, 'xy_m': point[:2].tolist()}
    b = estimates[names[1]]
    distance = float(np.linalg.norm(point[:2] - np.asarray(b['point_world_m'], float)[:2]))
    if operator == 'near':
        return {'goal': goal, 'decided': True, 'success': distance <= float(value[2]), 'xy_distance_m': distance}
    # in: the container's measured footprint (or visible spread) bounds the centre distance.
    radius = 0.5 * float(b.get('footprint_long_m') or 0.0) or float(b.get('spread_m', 0.0))
    rim = float(b.get('robust_z_range_m', b.get('z_range_m'))[1])
    success = distance <= radius and bottom < rim
    return {'goal': goal, 'decided': True, 'success': success, 'xy_distance_m': distance,
            'container_radius_m': radius, 'bottom_below_rim_m': rim - bottom}


def _measure(station, task: dict, camera: str, segment) -> tuple[dict, float]:
    from ..perception.color_object import RED_HSV_RANGES, localize_scene

    names = tuple(task['objects'])
    frame = station.capture_fresh([camera])[camera]
    bounds = station.workspace_bounds()
    roi = {} if bounds is None else {'roi_lower_m': np.asarray(bounds[0]) - 0.10,
                                     'roi_upper_m': np.asarray(bounds[1]) + 0.10}
    # Masks come from the segmenter's text queries; the HSV ranges are only placeholders.
    scene = localize_scene(frame.rgb, frame.depth_m, frame.K, frame.T_world_optical,
                           {name: RED_HSV_RANGES for name in names},
                           masks=segment(frame, camera, names), **roi)
    return scene['objects'], float(frame.t)


def goal_verdict(station, task: dict, segment, *, camera: str | None = None,
                 anchors: dict | None = None) -> dict:
    """One-frame judgement of ``task``'s goal (no motion).

    ``anchors`` maps object names to their last confident estimates; an object hidden
    in this frame (a stacked block covers the one below) is measured from its anchor.
    """
    camera = camera or station.camera_for('scene')
    estimates, frame_time = _measure(station, task, camera, segment)
    for name, anchor in (anchors or {}).items():
        if name in estimates and not estimates[name].get('ok') and isinstance(anchor, dict) and anchor.get('ok'):
            estimates[name] = dict(anchor, reason='anchor_last_seen')
    verdict = evaluate(task['goal'], estimates, task['tolerances'])
    verdict['frame_time_s'] = frame_time
    return {'verdict': verdict, 'objects': estimates}


def locate(station, task: dict, segment, *, camera: str | None = None) -> dict:
    """One-frame top-face centres and footprints of the task's objects in the world frame (no motion).

    ``footprint.yaw_rad`` is the direction of the object's shorter horizontal side from
    world +x, in [-pi/4, pi/4) (a square face is symmetric under quarter turns).
    """
    camera = camera or station.camera_for('scene')
    estimates, frame_time = _measure(station, task, camera, segment)
    found = {}
    for name, estimate in estimates.items():
        if not estimate.get('ok'):
            found[name] = {'seen': False, 'reason': estimate.get('reason')}
            continue
        found[name] = {'seen': True,
                       'top_center_world_m': np.asarray(estimate['top_center_world_m']).tolist(),
                       'z_range_m': np.asarray(estimate['robust_z_range_m']).tolist()}
        if estimate.get('footprint_yaw_rad') is not None:
            # Minimum-area rectangle seen from above: direction of its short side from world +x,
            # in [-pi/4, pi/4); fill near 1 means a whole face, low fill an unreliable outline.
            found[name]['footprint'] = {key: float(estimate[f'footprint_{key}'])
                                        for key in ('yaw_rad', 'short_m', 'long_m', 'fill')}
    return {'camera': camera, 'frame_time_s': frame_time, 'objects': found}


def inventory(station, segment, objects: dict, *, camera: str | None = None) -> dict:
    """Which of ``objects`` (name -> {'query'}) one scene-camera frame shows, and where (no motion)."""
    return locate(station, {'objects': objects}, segment, camera=camera)
