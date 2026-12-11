"""ArUco visual servoing against a served robot_toolkit station, whatever the arm is.

The station already owns the robot model (FK and Jacobian), the hand-eye calibration and
the servo stream, so this client speaks HTTP only: ``--url`` picks whichever task is being
served (``ur5e_agent``, ``piper_agent``, a mock) and nothing below knows which arm that is.
Marker detection and the IBVS algebra come from ``examples/piper_aruco_servo``.

Read-only by default; motion needs both ``--execute`` and ``--yes``.

    python station_aruco_servo.py --read-only
    python station_aruco_servo.py --execute --yes --control ibvs
    python station_aruco_servo.py --execute --yes --control pbvs --distance .30

Two control laws are offered because joints are the only motion they share:

* ``ibvs`` streams joint rates from the image error, so it never needs IK. This is the
  one that suits a CB3 UR, where the controller blocks its IK for minutes if asked while
  a servo stream is running.
* ``pbvs`` is stop-and-move: solve the marker pose, aim, step, repeat. Each step is a
  planned ``move_joints``, so the station's own guards and collision model apply.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'piper_aruco_servo'))

import piper_aruco_real_probe as shared  # noqa: E402  (detector + IBVS algebra)

from robot_toolkit.agent.station_client import StationClient, StationError  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', default=None,
                        help='station URL; defaults to ROBOT_STATION_URL')
    parser.add_argument('--token', default=None,
                        help='station token; defaults to ROBOT_STATION_TOKEN or the token file')
    parser.add_argument('--camera', default=None,
                        help='camera name; defaults to the station wrist role')
    parser.add_argument('--control', choices=['ibvs', 'pbvs'], default='ibvs')
    parser.add_argument('--stream-mode', choices=['velocity', 'native', 'position'], default='velocity',
                        help='station velocity reference, UR native speedJ, or legacy client position integration')
    parser.add_argument('--marker-id', type=int, default=0)
    parser.add_argument('--marker-length', type=float, default=.06,
                        help='marker side length in metres: the black square, not the white board'
                             ' (the lab board is 60 mm black on an 80 mm sheet)')
    parser.add_argument('--dictionary', default='DICT_4X4_50')
    parser.add_argument('--distance', type=float, default=.30,
                        help='IBVS standoff / PBVS look-back distance in metres')
    parser.add_argument('--roll', type=float, default=0.,
                        help='desired in-plane marker roll in degrees (same meaning as the Piper probe)')
    parser.add_argument('--servo-rate-hz', type=float, default=100.0,
                        help='station joint-stream rate; at least twice the client update rate')
    parser.add_argument('--control-hz', type=float, default=30.0,
                        help='client loop rate; the station cameras publish at 30 fps')
    parser.add_argument('--duration', type=float, default=30.0,
                        help='seconds to run; 0 = until Ctrl-C')
    parser.add_argument('--gain', type=float, default=2.0, help='IBVS proportional gain')
    parser.add_argument('--feedforward', type=float, default=0.,
                        help='marker velocity feedforward gain (Piper preset .9); velocity/native modes only')
    parser.add_argument('--ff-window', type=float, default=.15, help='velocity fit window in seconds')
    parser.add_argument('--ff-deadband', type=float, default=.02, help='marker velocity deadband, m/s')
    parser.add_argument('--ff-max-speed', type=float, default=.15,
                        help='maximum estimated marker speed before feedforward gain, m/s')
    parser.add_argument('--damping', type=float, default=.05)
    parser.add_argument('--max-joint-speed', type=float, default=.5,
                        help='rad/s; capped by the station limits.max_velocity (0.5 here)')
    parser.add_argument('--max-joint-accel', type=float, default=4.0,
                        help='rad/s^2; station reference acceleration cap, matching Piper')
    parser.add_argument('--max-joint-jerk', type=float, default=30.,
                        help='rad/s^3; velocity-mode station reference jerk cap, matching Piper')
    parser.add_argument('--max-linear-speed', type=float, default=.15, help='m/s')
    parser.add_argument('--max-angular-speed', type=float, default=.8, help='rad/s')
    parser.add_argument('--stop-px', type=float, default=3.0)
    parser.add_argument('--resume-px', type=float, default=6.0)
    parser.add_argument('--lost-timeout', type=float, default=.4,
                        help='stop the stream after this long without a detection')
    parser.add_argument('--step-m', type=float, default=.02,
                        help='PBVS: largest translation per step')
    parser.add_argument('--read-only', action='store_true', default=True,
                        help='detect and report only (default)')
    parser.add_argument('--execute', dest='read_only', action='store_false',
                        help='allow motion; also needs --yes')
    parser.add_argument('--yes', action='store_true', help='confirm motion')
    parser.add_argument('--no-stop-prediction', action='store_true',
                        help='velocity IBVS: act on the captured error, not the error expected once '
                             'the motion in flight has stopped (overshoots at high speed)')
    parser.add_argument('--detect', choices=['station', 'client', 'shm'], default='station',
                        help='velocity IBVS: where ArUco is detected. station = on the station, '
                             'only corners cross HTTP (default); client = full image over HTTP '
                             '(~1 MB/frame, slow); shm = image read from the shared-memory channel '
                             '(station served with --image-channels, same computer), detected here')
    parser.add_argument('--log', default=None, help='jsonl log path')
    args = parser.parse_args(argv)
    if not args.read_only and not args.yes:
        parser.error('motion needs --yes as well as --execute')
    for name in ('marker_length', 'distance', 'control_hz', 'servo_rate_hz', 'gain',
                 'max_joint_speed', 'max_joint_accel', 'max_joint_jerk', 'max_linear_speed', 'max_angular_speed', 'stop_px',
                 'resume_px', 'lost_timeout', 'step_m', 'ff_window', 'ff_max_speed'):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f'--{name.replace("_", "-")} must be finite and positive')
    for name in ('feedforward', 'ff_deadband'):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f'--{name.replace("_", "-")} must be finite and nonnegative')
    if args.feedforward > 1.5:
        parser.error('--feedforward must not exceed 1.5')
    if not args.read_only and args.feedforward > 0 and args.stream_mode == 'position':
        parser.error('position mode has no capture-time camera pose; marker feedforward needs '
                     '--stream-mode velocity or native')
    if args.feedforward > 0 and args.ff_window < 3.0 / args.control_hz:
        parser.error('--ff-window must span at least four nominal client samples')
    if args.servo_rate_hz < 2.0 * args.control_hz:
        parser.error('--servo-rate-hz must be at least twice --control-hz')
    if args.max_joint_accel > 200.:
        parser.error('--max-joint-accel must not exceed the station maximum of 200 rad/s^2')
    if args.max_joint_jerk > 10000.:
        parser.error('--max-joint-jerk must not exceed 10000 rad/s^3')
    if args.resume_px <= args.stop_px:
        parser.error('--resume-px must be larger than --stop-px')
    return args


def make_detector(args):
    """Same detector wiring the Piper probe uses, driven by a tiny namespace."""
    return shared.make_detector(argparse.Namespace(dictionary=args.dictionary,
                                                  marker_length=args.marker_length))


def detect(cv2, detector, object_points, frame, intrinsics, distortion, marker_id):
    """Marker pose in the camera frame; ``None`` when nothing usable is visible."""
    return shared.detect_marker(cv2, detector, object_points, frame['rgb'], intrinsics,
                                distortion, marker_id=marker_id)


def marker_roll_deg(T_camera_marker):
    """In-plane rotation of the marker seen by the camera, in degrees."""
    rotation = np.asarray(T_camera_marker, float)[:3, :3]
    return float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))


def open_camera(args, client):
    """Camera name, intrinsics/distortion and the mount transform, all from the station."""
    camera = args.camera
    if camera is None:
        roles = (client.describe() or {}).get('camera_roles') or {}
        camera = roles.get('wrist') or roles.get('scene')
    if camera is None:
        raise SystemExit('the station has no camera; pass --camera')
    entry = client.camera_extrinsics(camera)
    if entry.get('intrinsics') is None:
        raise SystemExit(f'camera {camera!r} has no intrinsics in the station calibration')
    if entry.get('tcp_camera') is None:
        raise SystemExit(f'camera {camera!r} is not eye-in-hand (no tcp_camera); '
                         'visual servoing needs a wrist camera')
    return camera, np.asarray(entry['intrinsics'], float), entry.get('distortion'), \
        np.asarray(entry['tcp_camera'], float)


def run_read_only(client, args, cv2, camera, intrinsics, distortion, detector, object_points):
    """Detect and report; never commands motion."""
    started = time.perf_counter()
    seen = 0
    while True:
        if args.duration and time.perf_counter() - started > args.duration:
            break
        frame = client.capture([camera])[camera]
        detection = detect(cv2, detector, object_points, frame, intrinsics, distortion,
                           args.marker_id)
        if detection is None:
            print('marker not visible', flush=True)
        else:
            seen += 1
            T_world_camera = np.asarray(frame['T_world_optical'], float)
            T_world_marker = T_world_camera @ detection['T_camera_marker']
            print(f"marker {args.marker_id}: reproj {detection['reprojection_error_px']:.2f} px"
                  f"  centre {detection['center_uv'].round(1).tolist()}"
                  f"  roll {marker_roll_deg(detection['T_camera_marker']):.1f} deg"
                  f"  world {T_world_marker[:3, 3].round(4).tolist()}", flush=True)
        time.sleep(1.0 / max(args.control_hz, 1e-3))
    print(f'read-only finished; marker seen in {seen} frames', flush=True)


def marker_feedforward(estimator, frame, detection, gain):
    camera = np.asarray(frame['T_world_optical'], float)
    marker = np.asarray(detection['T_camera_marker'], float)
    stamp = float(frame['t'])
    if (camera.shape != (4, 4) or marker.shape != (4, 4)
            or not np.isfinite(camera).all() or not np.isfinite(marker).all()
            or not np.isfinite(stamp)):
        raise ValueError('marker feedforward requires finite calibrated camera and marker poses')
    if estimator.samples and stamp <= estimator.samples[-1][0]:
        estimator.reset()
        estimator.held = None
    world_marker = camera @ marker
    estimate = estimator.update(stamp, world_marker[:3, 3])
    times = [sample[0] for sample in estimator.samples]
    short = len(times) < 4 or times[-1] - times[0] < estimator.window / 2
    held = getattr(estimator, 'held', None)
    if short and held is not None and stamp - held[0] <= max(estimator.window, .15):
        # One skipped frame leaves a short window too few samples; dropping the
        # feedforward to zero for that tick made the arm lurch. Keep the last estimate.
        estimate = held[1]
    elif not short:
        estimator.held = (stamp, estimate)
    world_speed = gain * estimate
    twist = np.concatenate((camera[:3, :3].T @ world_speed, np.zeros(3)))
    return twist, world_speed


def integrate_reference(reference, measured, velocity, dt, max_lead):
    reference, measured, velocity = (np.asarray(value, float)
                                     for value in (reference, measured, velocity))
    if (reference.ndim != 1 or reference.shape != measured.shape
            or reference.shape != velocity.shape
            or not all(np.isfinite(value).all() for value in (reference, measured, velocity))
            or not np.isfinite(dt) or dt <= 0
            or not np.isfinite(max_lead) or max_lead <= 0):
        raise ValueError('invalid joint reference integration input')
    lead = reference - measured
    worst_lead = float(np.max(np.abs(lead)))
    if worst_lead > max_lead + 1e-9:
        raise ValueError('joint reference exceeds measured tracking limit '
                         f'({worst_lead:.6f} > {max_lead:.6f} rad); stopping')
    increment = velocity * dt
    room = np.maximum(0., max_lead - np.sign(increment) * lead)
    fractions = np.divide(room, np.abs(increment), out=np.ones_like(increment),
                          where=increment != 0.)
    scale = float(np.clip(np.min(fractions), 0., 1.))
    return reference + scale * increment, scale


def predict_stop_error(error, interaction, frame, marker_velocity, intrinsics, max_delta_rad=.3):
    """Feature error expected once the motion already in flight has braked to rest.

    The station reports ``q_stop``: where its jerk-limited reference stops if commanded
    zero now. Acting on that instead of the captured error means the arm eases off
    before reaching the target rather than overshooting and pulling back. The marker
    is assumed to keep its estimated world velocity over the same horizon, so steady
    tracking of a moving marker is unaffected.
    Returns ``(error, pixel_rms)``; ``(error, None)`` when no prediction is available.
    """
    error = np.asarray(error, float)
    scale = np.asarray(intrinsics, float)[:2, :2]
    q_stop = frame.get('q_stop')
    if q_stop is None:
        return error, None
    delta = np.asarray(q_stop, float) - np.asarray(frame['q'], float)
    if not np.isfinite(delta).all() or np.max(np.abs(delta)) > max_delta_rad:
        return error, None
    camera_motion = np.asarray(frame['camera_jacobian'], float) @ delta
    horizon = float(frame.get('stop_s') or 0.) + float(frame.get('age_s') or 0.)
    rotation = np.asarray(frame['T_world_optical'], float)[:3, :3]
    camera_motion[:3] -= rotation.T @ np.asarray(marker_velocity, float) * horizon
    predicted = error + np.asarray(interaction, float) @ camera_motion
    pixels = predicted.reshape(-1, 2) @ scale.T
    return predicted, float(np.sqrt(np.mean(np.sum(pixels ** 2, axis=1))))


def run_ibvs(client, args, cv2, camera, intrinsics, distortion, tcp_camera, detector,
             object_points):
    if args.stream_mode == 'position':
        return run_ibvs_position(client, args, cv2, camera, intrinsics, distortion,
                                 tcp_camera, detector, object_points)
    return run_ibvs_velocity(client, args, cv2, camera, intrinsics, distortion,
                             detector, object_points)


def run_ibvs_velocity(client, args, cv2, camera, intrinsics, distortion, detector, object_points):
    """Image updates command velocities; only station integrates the joint reference."""
    record = open_log(args.log, settings={name: getattr(args, name) for name in (
        'gain', 'damping', 'distance', 'control_hz', 'servo_rate_hz', 'max_joint_speed',
        'max_joint_accel', 'max_joint_jerk', 'max_linear_speed', 'max_angular_speed',
        'feedforward', 'ff_window', 'ff_deadband', 'ff_max_speed', 'stream_mode', 'detect')})
    started_session = False
    estimator = shared.MarkerVelocity(args.ff_window, args.ff_deadband,
                                      args.ff_max_speed, args.lost_timeout)
    started = next_tick = last_observation = time.perf_counter()
    locked = False
    marker = {'dictionary': args.dictionary, 'id': args.marker_id}
    reader = None
    try:
        session = client.servo_start(
            mode=args.stream_mode, rate_hz=args.servo_rate_hz, max_speed_rad_s=args.max_joint_speed,
            max_accel_rad_s2=args.max_joint_accel, max_jerk_rad_s3=args.max_joint_jerk,
            hold_timeout_s=min(.2, args.lost_timeout))
        started_session = True
        write_log(record, {'status': 'session', 'session': session})
        last_seq = 0
        if args.detect == 'shm':
            from robot_toolkit.camera.shm import FrameReader

            channel = (client.image_channels() or {}).get(camera)
            if channel is None:
                raise SystemExit('--detect shm needs a station served with --image-channels '
                                 'on this computer')
            reader = FrameReader(channel['name'])
        while True:
            if reader is None:
                delay = next_tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            now = time.perf_counter()
            next_tick = now + 1. / args.control_hz
            if args.duration and now - started > args.duration:
                break
            if reader is not None:
                # Event-driven: act on each new camera frame as soon as it is published.
                image = reader.wait(last_seq, timeout=min(.1, args.lost_timeout))
                now = time.perf_counter()
                if image is None:
                    frame = {'ready': False, 'reason': 'no_new_frame'}
                else:
                    last_seq = image[1]['seq']
                    frame = client.servo_observe(camera, stamp=image[1]['capture_t'])
                    frame['rgb'] = image[0]
            else:
                frame = (client.servo_observe(camera) if args.detect == 'client' else
                         client.servo_observe(camera, marker=marker))
            observed = time.perf_counter()
            if not frame['ready']:
                write_log(record, {'t': now, 'status': 'unready', 'reason': frame['reason']})
                if observed - last_observation > args.lost_timeout:
                    print(f"no aligned observation: {frame['reason']}; stopping", flush=True)
                    break
                continue
            last_observation = observed
            if args.detect in ('client', 'shm'):
                detection = detect(cv2, detector, object_points, frame, intrinsics, distortion,
                                   args.marker_id)
            else:
                detection = shared.marker_from_corners(cv2, object_points, frame['corners'],
                                                       intrinsics, distortion)
            reprojection = None if detection is None else float(detection['reprojection_error_px'])
            reason = 'not_detected' if detection is None else None
            if reprojection is not None and (not np.isfinite(reprojection) or reprojection > 2.):
                detection, reason = None, 'reprojection_rejected'
            velocity = np.zeros_like(frame['q'], dtype=float)
            marker_speed = np.zeros(3)
            pixel_rms = predicted_px = None
            if detection is None:
                estimator.reset()
                estimator.held = None
                locked = False
                status = 'lost'
            else:
                error, interaction, pixel_rms = shared.ibvs_features(
                    cv2, detection, object_points, intrinsics, distortion, args.distance, args.roll)
                feedforward = None
                if args.feedforward > 0:
                    feedforward, marker_speed = marker_feedforward(estimator, frame, detection, args.feedforward)
                control_px = pixel_rms
                if not args.no_stop_prediction:
                    marker_velocity = marker_speed / args.feedforward if args.feedforward > 0 else np.zeros(3)
                    error, predicted_px = predict_stop_error(error, interaction, frame, marker_velocity,
                                                             intrinsics)
                    if predicted_px is not None:
                        control_px = predicted_px
                locked = control_px < args.resume_px if locked else control_px <= args.stop_px
                status = 'holding' if locked and not np.any(marker_speed) else 'tracking'
                if status == 'tracking':
                    velocity = shared.ibvs_joint_velocity(
                        error, interaction, np.asarray(frame['camera_jacobian'], float), args.gain,
                        args.damping, args.max_joint_speed, args.max_linear_speed,
                        args.max_angular_speed, feedforward)
            solved = time.perf_counter()
            if solved - now > min(.2, args.lost_timeout):
                write_log(record, {'t': now, 'status': 'control_timeout'})
                break
            # A lost frame sends nothing: the station keeps the last rate for hold_timeout_s,
            # then decelerates within its jerk limit, instead of braking on every blurred frame.
            receipt = None if status == 'lost' else client.servo_velocity(velocity, frame['observation'])
            twist = np.asarray(frame['camera_jacobian']) @ velocity
            world_camera = np.asarray(frame['T_world_optical'], float)
            marker_world = (None if detection is None else
                            (world_camera @ detection['T_camera_marker'])[:3, 3].tolist())
            write_log(record, {'t': now, 'frame_t': frame['t'], 'status': status, 'lost_reason': reason,
                               'camera_world': world_camera[:3, 3].tolist(), 'marker_world': marker_world,
                               'q': np.asarray(frame['q']).tolist(), 'velocity': velocity.tolist(),
                               'pixel_rms': pixel_rms, 'predicted_px': predicted_px,
                               'reprojection_error_px': reprojection,
                               'stop_s': frame.get('stop_s'),
                               'marker_ff_mps': marker_speed.tolist(), 'alignment': frame['alignment'],
                               'image_age_s': frame['age_s'], 'observation_ms': (observed - now) * 1000.,
                               'detect_ms': frame.get('detect_ms'),
                               'solve_ms': (solved - observed) * 1000.,
                               'cycle_ms': (time.perf_counter() - now) * 1000., 'receipt': receipt,
                               'camera_linear_mps': float(np.linalg.norm(twist[:3])),
                               'camera_angular_rad_s': float(np.linalg.norm(twist[3:]))})
    except Exception as exc:
        write_log(record, {'status': 'fault', 'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        try:
            if started_session:
                summary = client.servo_stop()
                write_log(record, {'status': 'stopped', 'summary': summary})
                print('velocity stream:', summary, flush=True)
        finally:
            if reader is not None:
                reader.close()
            if record is not None:
                record.close()


def run_ibvs_position(client, args, cv2, camera, intrinsics, distortion, tcp_camera, detector,
                      object_points):
    """Image-space error -> camera twist -> joint rates, streamed to the station."""
    record = open_log(args.log, settings={name: getattr(args, name) for name in (
        'gain', 'damping', 'distance', 'control_hz', 'servo_rate_hz', 'max_joint_speed',
        'max_joint_accel', 'max_linear_speed', 'max_angular_speed', 'feedforward',
        'ff_window', 'ff_deadband', 'ff_max_speed', 'lost_timeout')})
    client.servo_start(rate_hz=args.servo_rate_hz, max_speed_rad_s=args.max_joint_speed,
                       max_accel_rad_s2=args.max_joint_accel)
    holding = False
    locked = False
    marker_velocity = shared.MarkerVelocity(args.ff_window, args.ff_deadband,
                                            args.ff_max_speed, args.lost_timeout)
    lost_since = None
    steps = 0
    last = None
    last_target = None
    hold_target = None
    last_frame = None
    period = 1.0 / args.control_hz
    max_reference_lead = min(.05, max(.004, 2.0 * args.max_joint_speed * period))
    roll = args.roll
    started = time.perf_counter()
    next_tick = started
    last_frame_at = started
    try:
        while True:
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            now = time.perf_counter()
            next_tick = now + period
            if args.duration and now - started > args.duration:
                break
            state = client.read()
            read_at = time.perf_counter()
            q = np.asarray(state['q'], float)
            T_world_control = np.asarray(state['T_world_control'], float)
            frame = client.capture([camera])[camera]
            captured_at = time.perf_counter()
            sample = {'t': now, 'frame_t': frame['t'], 'q': q.tolist(),
                      'read_ms': (read_at - now) * 1000.,
                      'capture_ms': (captured_at - read_at) * 1000.}
            if captured_at - now > args.lost_timeout:
                write_log(record, {**sample, 'status': 'capture_timeout'})
                print('observation timed out; stopping the stream', flush=True)
                break
            if frame['t'] == last_frame:
                write_log(record, {**sample, 'status': 'duplicate'})
                if time.perf_counter() - last_frame_at > args.lost_timeout:
                    print('camera stopped publishing; stopping the stream', flush=True)
                    break
                continue
            last_frame = frame['t']
            last_frame_at = time.perf_counter()
            detection = detect(cv2, detector, object_points, frame, intrinsics, distortion,
                               args.marker_id)
            detected_at = time.perf_counter()
            sample['detect_ms'] = (detected_at - captured_at) * 1000.
            sample['marker_detected'] = detection is not None
            sample['reprojection_error_px'] = (None if detection is None
                                                else float(detection['reprojection_error_px']))
            lost_reason = 'not_detected' if detection is None else None
            if (args.feedforward > 0 and detection is not None
                    and (not np.isfinite(detection['reprojection_error_px'])
                         or detection['reprojection_error_px'] > 2.)):
                detection = None
                lost_reason = 'reprojection_rejected'
            if detection is None:
                marker_velocity.reset()
                marker_velocity.held = None
                locked = False
                if lost_since is None:
                    hold_target = q.copy()
                client.servo_target(joints=hold_target)
                last_target = None
                last = None
                holding = False
                write_log(record, {**sample, 'status': 'lost', 'lost_reason': lost_reason,
                                   'target': hold_target.tolist(),
                                   'cycle_ms': (time.perf_counter() - now) * 1000.})
                lost_since = lost_since or time.perf_counter()
                if time.perf_counter() - lost_since > args.lost_timeout:
                    print('marker lost; stopping the stream', flush=True)
                    break
                continue
            lost_since = None
            error, interaction, pixel_rms = shared.ibvs_features(
                cv2, detection, object_points, intrinsics, distortion, args.distance, roll)
            feedforward, marker_speed = None, np.zeros(3)
            if args.feedforward > 0:
                feedforward, marker_speed = marker_feedforward(
                    marker_velocity, frame, detection, args.feedforward)
            sample['marker_ff_mps'] = marker_speed.tolist()
            locked = pixel_rms < args.resume_px if locked else pixel_rms <= args.stop_px
            if locked and not np.any(marker_speed):
                if not holding:
                    print(f'converged ({pixel_rms:.1f} px); holding', flush=True)
                    hold_target = q.copy()
                holding = True
                client.servo_target(joints=hold_target)
                last_target = None
                last = None
                write_log(record, {**sample, 'status': 'holding', 'pixel_rms': pixel_rms,
                                   'target': hold_target.tolist(),
                                   'cycle_ms': (time.perf_counter() - now) * 1000.})
                continue
            holding = False
            solve_at = time.perf_counter()
            jacobian = client.jacobian(q)
            jacobian_at = time.perf_counter()
            camera_jacobian = shared.camera_jacobian(jacobian, T_world_control, tcp_camera)
            velocity = shared.ibvs_joint_velocity(
                error, interaction, camera_jacobian, args.gain, args.damping,
                args.max_joint_speed, args.max_linear_speed, args.max_angular_speed, feedforward)
            camera_velocity = camera_jacobian @ velocity
            updated = time.perf_counter()
            if updated - now > args.lost_timeout:
                write_log(record, {**sample, 'status': 'control_timeout'})
                print('control update timed out; stopping the stream', flush=True)
                break
            dt = period if last is None else min(updated - last, 2.0 * period)
            last = updated
            base = q if last_target is None else last_target
            try:
                target, reference_scale = integrate_reference(
                    base, q, velocity, dt, max_reference_lead)
            except ValueError as exc:
                write_log(record, {**sample, 'status': 'reference_fault', 'error': str(exc),
                                   'reference': base.tolist(), 'lead_rad': (base - q).tolist(),
                                   'max_reference_lead_rad': max_reference_lead,
                                   'pixel_rms': pixel_rms, 'velocity': velocity.tolist(), 'dt': dt})
                raise
            client.servo_target(joints=target)
            sent_at = time.perf_counter()
            last_target = np.array(target, float)
            steps += 1
            write_log(record, {**sample, 'status': 'tracking', 'pixel_rms': pixel_rms,
                               'target': target.tolist(), 'velocity': velocity.tolist(), 'dt': dt,
                               'reference_scale': reference_scale,
                               'max_reference_lead_rad': max_reference_lead,
                               'camera_linear_mps': float(np.linalg.norm(camera_velocity[:3])),
                               'camera_angular_rad_s': float(np.linalg.norm(camera_velocity[3:])),
                               'jacobian_ms': (jacobian_at - solve_at) * 1000.,
                               'solve_ms': (updated - jacobian_at) * 1000.,
                               'target_ms': (sent_at - updated) * 1000.,
                               'cycle_ms': (sent_at - now) * 1000.})
    finally:
        try:
            summary = client.servo_stop()
            write_log(record, {'status': 'stopped', 'summary': summary})
        finally:
            if record is not None:
                record.close()
        if isinstance(summary, dict):
            print('servo stream:', {key: summary.get(key) for key in
                                    ('ticks', 'rate_hz', 'max_tracking_error_rad', 'reason',
                                     'targets', 'stream')}, flush=True)
        print(f'ibvs finished after {steps} streamed targets', flush=True)


def run_pbvs(client, args, cv2, camera, intrinsics, distortion, tcp_camera, detector,
             object_points):
    """Look, solve, step: each correction is one planned joint move."""
    record = open_log(args.log)
    steps = 0
    roll = args.roll
    started = time.perf_counter()
    try:
        while True:
            if args.duration and time.perf_counter() - started > args.duration:
                break
            frame = client.capture([camera])[camera]
            detection = detect(cv2, detector, object_points, frame, intrinsics, distortion,
                               args.marker_id)
            if detection is None:
                print('marker lost; stopping', flush=True)
                break
            state = client.read()
            T_world_camera = np.asarray(frame['T_world_optical'], float)
            T_world_marker = T_world_camera @ detection['T_camera_marker']
            desired = shared.desired_camera_pose(T_world_marker, T_world_camera,
                                                 args.distance, roll)
            T_world_control = np.asarray(state['T_world_control'], float)
            # camera target -> control target through the mount transform the station gave us
            target_control = desired @ np.linalg.inv(tcp_camera)
            direction = target_control[:3, 3] - T_world_control[:3, 3]
            length = float(np.linalg.norm(direction))
            if length < 1e-3:
                print('converged; stopping', flush=True)
                break
            if length > args.step_m:  # one bounded step per iteration
                target_control = target_control.copy()
                target_control[:3, 3] = T_world_control[:3, 3] + direction * (args.step_m / length)
            joints = client.solve(target_control, seed=np.asarray(state['q'], float))
            receipt = client.move_joints(joints)
            steps += 1
            write_log(record, {'t': time.perf_counter(),
                               'reprojection_px': detection['reprojection_error_px'],
                               'error_m': length, 'outcome': receipt.get('outcome'),
                               'marker_world': T_world_marker[:3, 3].tolist()})
            if receipt.get('outcome') != 'completed':
                print(f"step stopped: {receipt.get('outcome')} {receipt.get('reason', '')}",
                      flush=True)
                break
    finally:
        if record is not None:
            record.close()
        print(f'pbvs finished after {steps} steps', flush=True)


def open_log(path, *, settings=None):
    if not path:
        return None
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    record = target.open('w', encoding='utf-8')
    write_log(record, {'status': 'runtime', 'executable': sys.executable,
                       'python': sys.version, 'clock': vars(time.get_clock_info('perf_counter')),
                       'settings': settings})
    return record


def write_log(record, payload):
    if record is not None:
        record.write(json.dumps(payload, default=float) + '\n')
        record.flush()


def main(argv=None):
    args = parse_args(argv)
    with StationClient(args.url, args.token) as client:
        info = client.describe()
        print(f"station: {info.get('robot')} via {info.get('backend')}"
              f"  execute={info.get('execute')}", flush=True)
        camera, intrinsics, distortion, tcp_camera = open_camera(args, client)
        print(f'camera: {camera}  K fx={intrinsics[0, 0]:.1f}  standoff {args.distance:.2f} m',
              flush=True)
        cv2, detector, object_points = make_detector(args)
        if args.read_only:
            print('read-only: no motion command will be sent', flush=True)
            run_read_only(client, args, cv2, camera, intrinsics, distortion, detector,
                          object_points)
        elif args.control == 'ibvs':
            run_ibvs(client, args, cv2, camera, intrinsics, distortion, tcp_camera, detector,
                     object_points)
        else:
            run_pbvs(client, args, cv2, camera, intrinsics, distortion, tcp_camera, detector,
                     object_points)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
