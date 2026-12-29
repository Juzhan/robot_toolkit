"""Contact-detection calibration: free-motion torque samples -> ``control.contact.ContactModel``.

``collect`` moves an arm through joint poses spread around its home while sampling
joints and measured joint torque; nothing may touch the arm meanwhile. ``fit`` turns
the samples into the calibration file a task config names as
``agent.contact_calibration``. ``python -m robot_toolkit.cli calib-contact`` runs both.

Poses are offsets from home within the joint limits; the station plans and
collision-checks every move and refuses unsafe ones. Objects on the table are not in
the collision model, so a pose whose control point would pass below ``min_height``
is skipped.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from ..control.contact import measured_torque

# Offsets from home (rad) for joints 1..5; each row is visited in order and back home.
_OFFSETS = [
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.6, 0.0, 0.0, 0.0, 0.0], [-0.6, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.3, 0.0, 0.0, 0.0], [0.0, 0.3, 0.15, 0.0, 0.0], [0.0, -0.2, 0.3, -0.4, 0.0],
    [0.3, 0.2, 0.2, -0.5, 0.5], [-0.3, 0.2, 0.2, -0.5, -0.5],
    [0.0, 0.0, 0.0, -0.6, 0.6], [0.0, 0.0, 0.0, -0.6, -0.6],
    [0.4, 0.25, 0.15, -0.3, 0.3], [-0.4, 0.25, 0.15, -0.3, -0.3],
    [0.0, -0.3, -0.2, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0],
]


def _signal(state) -> str:
    """The contact signal this arm reports (see ``control.contact``)."""
    for signal in ('external_effort', 'effort'):
        if measured_torque(state, signal) is not None:
            return signal
    raise ValueError('this arm does not report joint torque '
                     '(RobotState.effort, or external_effort_nm on a UR with joint_torque_per_amp)')


def _sampler(read, stop, rows, period, signal):
    while not stop.is_set():
        started = time.monotonic()
        try:
            state = read()
        except Exception:
            continue
        torque = measured_torque(state, signal)
        if torque is not None:
            rows.append((time.monotonic(), np.asarray(state.q, float), np.asarray(torque, float)))
        stop.wait(max(0., period - (time.monotonic() - started)))


def _clear_path(station, start, target):
    """Lowest control-point height (m) along the straight joint path, from forward kinematics."""
    return min(float(np.asarray(station.control_pose(start + (target - start) * a), float)[2, 3])
               for a in np.linspace(0., 1., 15))


def collect(station, out, read=None, rate_hz=50.0, offsets=None, min_height=0.2):
    """Move ``station`` through the poses, sampling joints and torque; returns the sample count.

    ``station`` is a ``Station`` or ``RemoteStation`` (``read``, ``move_joints``, ``home``,
    ``joint_limits``, ``control_pose``, ``describe``); ``read`` samples concurrently with
    the motion (for a remote station, a second connection's ``read``).

    The collision model knows only configured obstacles (a table), not objects on it, so
    a pose whose control point would pass below ``min_height`` (world z, m) on the way
    is skipped rather than risk sweeping through them.
    """
    home = np.asarray(station.describe().get('home_joints_rad') or station.options.home_joints_rad, float)
    if home.size == 0:
        raise ValueError('the station has no home pose (agent.home_joints_rad)')
    limits = station.joint_limits()
    lower = np.asarray(limits['lower'], float) + 0.15
    upper = np.asarray(limits['upper'], float) - 0.15
    signal = _signal(station.read())
    rows, stop = [], threading.Event()
    sampler = threading.Thread(target=_sampler, args=(read or station.read, stop, rows, 1. / rate_hz, signal),
                               daemon=True)
    sampler.start()
    visited = 0
    try:
        for offset in offsets or _OFFSETS:
            target = home.copy()
            target[:len(offset)] += offset
            target = np.clip(target, lower, upper)
            lowest = _clear_path(station, np.asarray(station.read().q, float), target)
            if lowest < min_height:
                print(f'pose {np.round(target, 2).tolist()}: skipped (control point down to '
                      f'{lowest:.3f} m < {min_height} m)', flush=True)
                continue
            receipt = station.move_joints(target)
            print(f'pose {np.round(target, 2).tolist()}: {receipt.outcome} ({receipt.reason})', flush=True)
            if receipt.accepted:
                visited += 1
                time.sleep(0.5)                       # rest samples: friction at zero speed
    finally:
        stop.set()
        sampler.join(timeout=2.)
        station.home()
    if visited < 3 or len(rows) < 200:
        raise ValueError(f'too little data: {visited} poses, {len(rows)} samples')
    t = np.array([row[0] for row in rows])
    q = np.stack([row[1] for row in rows])
    effort = np.stack([row[2] for row in rows])
    # Central differences of the sampled joints; the station does not report velocity.
    qd = np.gradient(q, t, axis=0)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    names = list(station.describe().get('joint_names') or [])
    np.savez(out, t=t, q=q, qd=qd, effort=effort, signal=signal, joint_names=names)
    print(f'{len(rows)} samples over {visited} poses -> {out}')
    return len(rows)


def fit(samples, out, urdf=None, joint_names=None, fixed_joints=None, margin=1.5, floor_nm=0.3,
        dynamics='gravity', payload=None, accel_window=0.05):
    from ..control.contact import ContactModel, offline_acceleration

    data = np.load(samples)
    signal = str(data['signal']) if 'signal' in data else 'effort'
    package = Path(__file__).resolve().parents[1]
    recorded = [] if 'joint_names' not in data else [str(name) for name in data['joint_names']]
    if signal == 'effort':
        urdf = urdf or package / 'assets' / 'piperx_assets' / 'assets' / 'piper_x.urdf'
        recorded = []                    # these must be the URDF's names, not the station's
    if isinstance(payload, str):
        payload = json.loads(payload)
    names = list(joint_names or recorded or [f'joint{i + 1}' for i in range(data['q'].shape[1])])
    model = ContactModel(urdf, names, fixed_joints=fixed_joints, signal=signal,
                         dynamics=dynamics, payload=payload)
    # Drop samples where the finite-difference speed is implausible (sampling jitter).
    keep = np.all(np.abs(data['qd']) < 3.0, axis=1)
    qdd = None
    if dynamics == 'rnea':
        if 'qdd' in data:
            qdd = np.asarray(data['qdd'], float)
        else:
            if 't' not in data:
                raise ValueError('fitting rnea dynamics needs sample timestamps (t) or qdd')
            qdd = offline_acceleration(data['t'], data['q'], window_s=accel_window)
        qdd = qdd[keep]
    report = model.fit(data['q'][keep], data['qd'][keep], data['effort'][keep], qdd=qdd,
                       margin=margin, floor_nm=floor_nm)
    relative = None if urdf is None else Path(urdf)
    try:
        relative = None if relative is None else relative.resolve().relative_to(package.parent)
    except ValueError:
        pass
    Path(out).write_text(json.dumps(model.to_dict(urdf=relative, samples=int(keep.sum()),
                                                  fit=report), indent=2) + '\n')
    for name, row in report.items():
        print(f'{name}: k={row["k"]:.3f} rms={row["residual_rms_nm"]:.3f} N·m '
              f'threshold={row["threshold_nm"]:.3f} N·m')
    print(f'-> {out}')
    return report
