"""Declarative tabletop tasks: named objects and a goal over perception predicates.

Like LIBERO's BDDL files, a task is data, not code: ``configs/scene_tasks/<name>.json``
names the objects (each with a segmenter text query), a goal and its tolerances, and
the instruction an agent reads. This module only loads, validates and evaluates them,
so a new task (another colour pair, a three-block tower, other objects) is a new file.

Goal grammar (JSON)::

    {"on": [a, b]}            a rests on top of b (horizontal centre distance and
                              vertical gap within the task tolerances)
    {"all": [goal, ...]}      every goal holds
    {"any": [goal, ...]}      at least one goal holds
    {"not": goal}             the goal does not hold

Every predicate is three-valued: an object that the camera cannot measure well
enough makes the predicate undecided (``decided: False``), never a failure.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TASK_DIR = Path(__file__).resolve().parents[1] / 'configs' / 'scene_tasks'
DEFAULT_TOLERANCES = {'max_xy_m': 0.03, 'gap_range_m': [-0.01, 0.03]}


def task_names() -> list[str]:
    return sorted(path.stem for path in TASK_DIR.glob('*.json'))


def _objects_in(goal) -> set[str]:
    if not isinstance(goal, dict) or len(goal) != 1:
        raise ValueError(f'a goal is one object with a single operator, got {goal!r}')
    (operator, value), = goal.items()
    if operator == 'on':
        if (not isinstance(value, list) or len(value) != 2 or not all(isinstance(v, str) for v in value)
                or value[0] == value[1]):
            raise ValueError('"on" takes two different object names')
        return set(value)
    if operator in ('all', 'any'):
        if not isinstance(value, list) or not value:
            raise ValueError(f'"{operator}" takes a nonempty list of goals')
        return set().union(*(_objects_in(item) for item in value))
    if operator == 'not':
        return _objects_in(value)
    raise ValueError(f'unknown goal operator {operator!r}; use on, all, any or not')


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


def goal_verdict(station, task: dict, segment, *, camera: str = 'external_camera',
                 anchors: dict | None = None) -> dict:
    """One-frame judgement of ``task``'s goal (no motion).

    ``anchors`` maps object names to their last confident estimates; an object hidden
    in this frame (a stacked block covers the one below) is measured from its anchor.
    """
    estimates, frame_time = _measure(station, task, camera, segment)
    for name, anchor in (anchors or {}).items():
        if name in estimates and not estimates[name].get('ok') and isinstance(anchor, dict) and anchor.get('ok'):
            estimates[name] = dict(anchor, reason='anchor_last_seen')
    verdict = evaluate(task['goal'], estimates, task['tolerances'])
    verdict['frame_time_s'] = frame_time
    return {'verdict': verdict, 'objects': estimates}


def locate(station, task: dict, segment, *, camera: str = 'external_camera') -> dict:
    """One-frame top-face centres and footprints of the task's objects in the world frame (no motion).

    ``footprint.yaw_rad`` is the direction of the object's shorter horizontal side from
    world +x, in [-pi/4, pi/4) (a square face is symmetric under quarter turns).
    """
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
