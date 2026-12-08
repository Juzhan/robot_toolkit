"""Station-side action queue: the arm keeps moving while a client (an agent) decides what is next.

An *action* is a short named list of motion steps, sent as data::

    {"name": "lift", "steps": [{"op": "gripper", "opening": 1.0},
                               {"op": "move_pose", "pose": T_above},
                               {"op": "move_line", "pose": T_grasp, "speed": 0.5},
                               {"op": "gripper", "opening": 0.0},
                               {"op": "nudge", "delta_m": [0, 0, 0.08]}]}

``queue`` returns at once; a worker thread runs the actions one after another through the
station's own motion calls (the same planning, checks, contact stop and receipts as a direct
command). When an action ends its report (every step's receipt summary, the arm and gripper
after it, the queue) becomes an event; ``events(since, timeout)`` returns new ones, waiting
up to ``timeout`` for the next. A refused or failed step ends its action as ``error`` and
drops everything queued behind it: the arm holds where it stopped and the client re-plans.
At most ``max_waiting`` actions wait behind the running one.

While actions run or wait, direct motion commands are refused (``Station._admit``), so the
queue is the one mover. ``stop`` (or ``Station.stop``) interrupts the running step and drops
the queue; ``flush`` drops only the waiting ones. ``planned_end`` estimates the joints the
queue leaves the arm at, for ``Station.reachable(start=...)`` checks of the next action.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections import deque

import numpy as np

OPS = {
    'move_pose': ('pose',), 'move_line': ('pose',), 'move_path': ('poses',), 'move_joints': ('joints',),
    'nudge': (), 'gripper': ('opening',), 'home': (), 'wait': ('seconds',),
}
_OPTIONAL = {
    'move_pose': {'gripper', 'speed', 'accel'}, 'move_line': {'gripper', 'speed', 'accel'},
    'move_path': {'gripper', 'speed', 'accel'}, 'move_joints': {'gripper', 'speed', 'accel'},
    'nudge': {'delta_m', 'rotate_rad', 'frame', 'gripper', 'speed', 'accel'},
    'gripper': {'wait'}, 'home': {'gripper', 'speed', 'accel'}, 'wait': set(),
}


def validate_steps(steps) -> list[dict]:
    """Structural check of an action's steps (names and fields); the station checks the motion."""
    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError('an action needs a nonempty list of steps')
    checked = []
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or step.get('op') not in OPS:
            raise ValueError(f'step {index}: op must be one of {sorted(OPS)}')
        op = step['op']
        fields = set(step) - {'op'}
        missing = set(OPS[op]) - fields
        unknown = fields - set(OPS[op]) - _OPTIONAL[op]
        if missing or unknown:
            raise ValueError(f'step {index} ({op}): missing {sorted(missing)}, unknown {sorted(unknown)}')
        if op == 'wait' and not 0 <= float(step['seconds']) <= 30:
            raise ValueError(f'step {index}: wait seconds must be in [0, 30]')
        checked.append(dict(step))
    return checked


def _summary(receipt) -> dict:
    entry = {'accepted': receipt.accepted, 'outcome': receipt.outcome, 'reason': receipt.reason}
    for key in ('position_error_m', 'position_offset_m', 'contact', 'gripper'):
        if key in receipt.diagnostics:
            entry[key] = receipt.diagnostics[key]
    return entry


class ActionQueue:
    def __init__(self, station, lock=None, max_waiting: int = 3, history: int = 200):
        self.station = station
        self.lock = lock if lock is not None else threading.RLock()
        self.max_waiting = int(max_waiting)
        self._ids = itertools.count(1)
        self._seq = itertools.count(1)
        self._waiting: deque = deque()
        self._running: dict | None = None
        self._events: deque = deque(maxlen=history)
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._closed = False
        self.worker = threading.Thread(target=self._loop, name='station-actions', daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------ client calls
    def queue(self, actions, *, replace_from: int | None = None) -> dict:
        """Append one action (``{"name", "steps", "ends"?}``) or a list of them; returns their ids.

        ``replace_from`` first drops the waiting action with that id and every one after it."""
        actions = [actions] if isinstance(actions, dict) else list(actions)
        prepared = []
        for action in actions:
            if not isinstance(action, dict) or set(action) - {'name', 'steps'}:
                raise ValueError('an action is {"name": str, "steps": [...]}')
            prepared.append({'name': str(action.get('name') or 'action'),
                             'steps': validate_steps(action.get('steps'))})
        with self._cond:
            if self._closed:
                raise RuntimeError('the action queue is closed')
            if replace_from is not None:
                ids = [entry['id'] for entry in self._waiting]
                if replace_from not in ids:
                    raise ValueError(f'no waiting action {replace_from} to replace (waiting: {ids})')
                kept = list(itertools.takewhile(lambda entry: entry['id'] != replace_from, self._waiting))
                dropped = [entry['id'] for entry in self._waiting][len(kept):]
                self._waiting = deque(kept)
                self._emit('dropped', ids=dropped, why='replaced')
            if len(self._waiting) + len(prepared) > self.max_waiting:
                raise ValueError(f'at most {self.max_waiting} actions may wait; {len(self._waiting)} are waiting')
            queued = []
            for action in prepared:
                action.update(id=next(self._ids), queued_at=time.time())
                self._waiting.append(action)
                queued.append(action['id'])
            self._cond.notify_all()
        return {'queued': queued, **self.status()}

    def flush(self) -> dict:
        """Drop the waiting actions; the running one finishes."""
        with self._cond:
            dropped = [entry['id'] for entry in self._waiting]
            self._waiting.clear()
            if dropped:
                self._emit('dropped', ids=dropped, why='flush')
        return {'dropped': dropped, **self.status()}

    def stop(self) -> dict:
        """Interrupt the running step and drop the queue (the arm holds where it stops)."""
        with self._cond:
            dropped = [entry['id'] for entry in self._waiting]
            self._waiting.clear()
            running = self._running is not None
            if running:
                self._stop.set()
            if dropped:
                self._emit('dropped', ids=dropped, why='stop')
        if running:
            self.station._abort.set()
        return {'dropped': dropped, 'interrupted': running}

    @property
    def busy(self) -> bool:
        with self._cond:
            return self._running is not None or bool(self._waiting)

    def status(self) -> dict:
        with self._cond:
            running = None
            if self._running is not None:
                action = self._running
                running = {'id': action['id'], 'name': action['name'], 'step': action.get('step', 0),
                           'steps': len(action['steps']), 'elapsed_s': round(time.time() - action['started_at'], 2)}
            return {'running': running,
                    'waiting': [{'id': entry['id'], 'name': entry['name'], 'steps': len(entry['steps'])}
                                for entry in self._waiting],
                    'last_event': self._events[-1]['seq'] if self._events else 0}

    def events(self, since: int = 0, timeout: float = 0.0) -> dict:
        """Events after ``since``; waits up to ``timeout`` s (at most 30) for one when there are none."""
        deadline = time.monotonic() + min(max(float(timeout), 0.0), 30.0)
        with self._cond:
            while True:
                new = [event for event in self._events if event['seq'] > since]
                remaining = deadline - time.monotonic()
                if new or remaining <= 0:
                    break
                self._cond.wait(remaining)
        return {'events': new, **self.status()}

    def planned_end(self):
        """Joints the running and waiting actions should leave the arm at (an estimate).

        Joint targets are taken as given, home as configured and pose targets by IK from the
        previous one; a step whose end cannot be estimated (a nudge after an unknown pose) is
        skipped. ``None`` when nothing runs or waits."""
        with self._cond:
            actions = ([self._running] if self._running is not None else []) + list(self._waiting)
            start = self._running.get('step', 0) if self._running is not None else 0
        if not actions:
            return None
        station = self.station
        joints = np.asarray(station.read().q, float)
        pose = np.asarray(station.control_pose(joints), float)
        for index, action in enumerate(actions):
            for step in action['steps'][start if index == 0 else 0:]:
                op = step['op']
                try:
                    if op == 'move_joints':
                        joints = np.asarray(step['joints'], float).reshape(-1, joints.size)[-1]
                        pose = np.asarray(station.control_pose(joints), float)
                    elif op == 'home' and station.home_joints is not None:
                        joints = np.asarray(station.home_joints, float)
                        pose = np.asarray(station.control_pose(joints), float)
                    elif op in ('move_pose', 'move_line', 'move_path'):
                        target = np.asarray(step['poses'][-1] if op == 'move_path' else step['pose'], float)
                        joints = station.solve(target, seed=joints)
                        pose = target
                    elif op == 'nudge':
                        target = pose.copy()
                        target[:3, 3] += np.asarray(step.get('delta_m', (0, 0, 0)), float) if step.get(
                            'frame', 'world') == 'world' else pose[:3, :3] @ np.asarray(step.get('delta_m', (0, 0, 0)), float)
                        joints = station.solve(target, seed=joints)
                        pose = target
                except Exception:  # noqa: BLE001 - an estimate: keep the last known end
                    continue
        return joints

    def close(self) -> None:
        self.stop()
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self.worker.join(timeout=5.0)

    # ------------------------------------------------------------------ worker
    def _emit(self, kind: str, **fields) -> None:
        """Record an event; the caller holds ``self._cond``."""
        self._events.append({'seq': next(self._seq), 'type': kind, 't': time.time(), **fields})
        self._cond.notify_all()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._waiting and not self._closed:
                    self._cond.wait()
                if self._closed:
                    return
                action = self._waiting.popleft()
                action.update(started_at=time.time(), step=0)
                self._running = action
                self._stop.clear()
            status, results, error = 'done', [], None
            for index, step in enumerate(action['steps']):
                action['step'] = index
                if self._stop.is_set():
                    status = 'stopped'
                    break
                try:
                    with self.lock:
                        receipt = self._run_step(step)
                except Exception as exc:  # noqa: BLE001 - a refused step is the action's outcome
                    results.append({'op': step['op'], 'accepted': False, 'outcome': 'none',
                                    'reason': f'{type(exc).__name__}: {exc}'})
                    status, error = 'error', results[-1]['reason']
                    break
                if receipt is not None:
                    results.append({'op': step['op'], **_summary(receipt)})
                    if not (receipt.accepted and receipt.outcome == 'completed'):
                        status = 'stopped' if self._stop.is_set() else 'error'
                        error = receipt.reason
                        break
                elif self._stop.is_set():
                    results.append({'op': step['op'], 'accepted': True, 'outcome': 'partial', 'reason': 'stopped'})
                    status = 'stopped'
                    break
                else:
                    results.append({'op': step['op'], 'accepted': True, 'outcome': 'completed'})
            state = None
            try:
                current = self.station.read()
                state = {'joints_rad': np.round(current.q, 4).tolist(),
                         'control_position_m': np.round(current.T_world_control[:3, 3], 4).tolist(),
                         'gripper_width_m': (None if current.gripper_width is None
                                             else round(float(current.gripper_width), 4))}
            except Exception as exc:  # noqa: BLE001
                state = {'error': f'{type(exc).__name__}: {exc}'}
            with self._cond:
                self._running = None
                dropped = []
                if status != 'done' and self._waiting:
                    dropped = [entry['id'] for entry in self._waiting]
                    self._waiting.clear()
                self._emit('action', id=action['id'], name=action['name'], status=status, error=error,
                           duration_s=round(time.time() - action['started_at'], 2), steps=results,
                           state=state, dropped=dropped)

    def _run_step(self, step):
        station, op = self.station, step['op']
        if op == 'wait':
            self._stop.wait(float(step['seconds']))   # a stop ends the wait early
            return None
        profile = {key: step[key] for key in ('speed', 'accel') if key in step}
        if op == 'move_pose':
            return station.move_pose(np.asarray(step['pose'], float), step.get('gripper'), **profile)
        if op == 'move_line':
            return station.move_line(np.asarray(step['pose'], float), step.get('gripper'), **profile)
        if op == 'move_path':
            return station.move_path([np.asarray(pose, float) for pose in step['poses']], step.get('gripper'),
                                     **profile)
        if op == 'move_joints':
            return station.move_joints(np.asarray(step['joints'], float), step.get('gripper'), **profile)
        if op == 'nudge':
            return station.nudge(step.get('delta_m', (0.0, 0.0, 0.0)), step.get('rotate_rad', (0.0, 0.0, 0.0)),
                                 frame=step.get('frame', 'world'), gripper=step.get('gripper'), **profile)
        if op == 'gripper':
            return station.hold(float(step['opening']), wait=bool(step.get('wait', True)))
        if op == 'home':
            return station.home(step.get('gripper'), **profile)
        raise ValueError(f'unknown op {op}')
