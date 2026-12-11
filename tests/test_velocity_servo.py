import numpy as np
import pytest
import threading
import time
from types import SimpleNamespace

from robot_toolkit.core.reference import VelocityReference
from robot_toolkit.agent.servo import VelocityServoSession
from robot_toolkit.control.stream import StreamAbort
from robot_toolkit.agent import Rejected
from robot_toolkit.calibrate.store import CameraCalibration
from robot_toolkit.camera.base import CameraFrame
from .station_support import make_station

pytest.importorskip('ruckig')


def make_session():
    session = VelocityServoSession(None, rate_hz=100, max_speed_rad_s=.5,
                                   max_accel_rad_s2=4., max_jerk_rad_s3=30.,
                                   hold_timeout_s=.2, abort=threading.Event())
    session.generator = VelocityReference([0.], dt=.01, speed=.5, acceleration=4., jerk=30.)
    session.commanded = np.zeros(1)
    session.velocity = np.zeros(1)
    session._block_low = session._block_high = np.zeros(1, dtype=bool)
    return session


def test_velocity_reference_reversal_and_stop_are_jerk_limited():
    pytest.importorskip('ruckig')
    reference = VelocityReference(np.zeros(2), dt=.01, speed=.5, acceleration=4., jerk=30.)
    velocities, accelerations = [reference.v.copy()], [reference.a.copy()]
    for target in ([.3, -.2], [-.3, .2], [0., 0.]):
        for _ in range(100):
            reference.step(target)
            velocities.append(reference.v.copy())
            accelerations.append(reference.a.copy())
    assert np.max(np.abs(velocities)) <= .5 + 1e-9
    assert np.max(np.abs(accelerations)) <= 4. + 1e-9
    assert np.max(np.abs(np.diff(accelerations, axis=0))) / .01 <= 30. + 1e-7
    assert reference.stopped
    held = reference.q.copy()
    np.testing.assert_allclose(reference.step([0., 0.]), held)


@pytest.mark.parametrize('velocity', [[np.nan], [.6], [0., 0.]])
def test_velocity_reference_rejects_bad_commands(velocity):
    pytest.importorskip('ruckig')
    reference = VelocityReference([0.], speed=.5)
    with pytest.raises(ValueError):
        reference.step(velocity)


def test_velocity_timeout_brakes_without_reanchoring(monkeypatch):
    session = make_session()
    monkeypatch.setattr('robot_toolkit.agent.servo.time.perf_counter', lambda: 10.)
    session.set_velocity([.2], 10.)
    positions, accelerations = [], []
    measured = np.zeros(1)
    for index in range(120):
        measured = session._tick(10. + index * .01, measured)
        positions.append(measured[0])
        accelerations.append(session.generator.a.copy())
    assert session.holding and session.generator.stopped
    assert np.min(np.diff(positions)) >= -1e-10
    assert np.max(np.abs(np.diff(accelerations, axis=0))) / .01 <= 30. + 1e-7
    np.testing.assert_allclose(positions[-20:], positions[-1])


def test_velocity_commands_reject_delayed_duplicate_and_out_of_order(monkeypatch):
    session = make_session()
    monkeypatch.setattr('robot_toolkit.agent.servo.time.perf_counter', lambda: 10.)
    session.set_velocity([.2], 9.95)
    for stamp in [9.95, 9.94, 9.7, 10.1, np.nan]:
        with pytest.raises(ValueError):
            session.set_velocity([.2], stamp)
    assert session.targets == 1


def test_velocity_history_interpolates_only_bracketed_fresh_samples():
    session = make_session()
    for stamp, value in [(10., 0.), (10.01, .01), (10.02, .02), (10.2, .2)]:
        session._record_state(stamp, SimpleNamespace(t=stamp, q=[value]))
    np.testing.assert_allclose(session.state_at(10.005), [.005])
    assert session.state_at(9.9) is None
    assert session.state_at(10.3) is None
    assert session.state_at(10.1) is None


def test_stopping_prediction_matches_jerk_limited_braking():
    for steps in (5, 15, 60):     # still accelerating, nearly at speed, cruising
        generator = VelocityReference([0., 0.], dt=.008, speed=1., acceleration=8., jerk=80.)
        for _ in range(steps):
            generator.step([.8, -.4])
        offset, seconds = generator.stopping()
        start, ticks = generator.q.copy(), 0
        while not generator.stopped:
            generator.step([0., 0.])
            ticks += 1
        np.testing.assert_allclose(offset, generator.q - start, rtol=.1, atol=2e-3)
        assert seconds == pytest.approx(ticks * .008, rel=.25, abs=.03)
    assert np.allclose(VelocityReference([0.], dt=.008, speed=1., acceleration=8.,
                                         jerk=80.).stopping()[0], 0.)


def test_velocity_history_waits_briefly_for_feedback_after_a_fresh_frame():
    session = make_session()
    session._record_state(10., SimpleNamespace(t=10., q=[0.]))
    session._record_state(10.01, SimpleNamespace(t=10.01, q=[.01]))
    timer = threading.Timer(.005, session._record_state, (10.02, SimpleNamespace(t=10.02, q=[.02])))
    timer.start()
    try:
        np.testing.assert_allclose(session.state_at(10.015, wait_s=.5), [.015])
    finally:
        timer.join()
    assert session.state_at(10.03, wait_s=.01) is None


def test_velocity_stops_for_tracking_error_instead_of_resetting_reference():
    session = make_session()
    with pytest.raises(StreamAbort, match='tracking_error'):
        session._tick(10., np.array([-.2]))


def test_velocity_reference_brakes_before_joint_limit():
    session = make_session()
    session.generator = VelocityReference([0.], dt=.01, speed=.5, acceleration=4., jerk=30.,
                                           lower=[-.2], upper=[.2])
    session.velocity[:] = .4
    session.target_at = 100.
    measured = np.zeros(1)
    for index in range(200):
        measured = session._tick(index * .01, measured)
        assert measured[0] < .2
    assert session.generator.stopped


def test_observation_tokens_are_single_use_and_session_scoped(monkeypatch):
    session = make_session()
    monkeypatch.setattr('robot_toolkit.agent.servo.time.perf_counter', lambda: 10.)
    observation = session.observe(9.95)
    assert session.observe(9.95) is None
    session.command([.1], observation)
    with pytest.raises(ValueError, match='consumed'):
        session.command([.1], observation)
    with pytest.raises(ValueError, match='previous-session'):
        make_session().command([.1], observation)


@pytest.mark.parametrize('control_offset', [0., .12])
def test_servo_observation_uses_capture_pose_and_correct_control_offset(monkeypatch, control_offset):
    control = np.eye(4)
    control[2, 3] = control_offset
    station = make_station(T_tcp_control=control.tolist())
    mount = np.eye(4)
    mount[:3, 3] = [.05, 0., -.1]
    station.calibrations['wrist'] = CameraCalibration(
        'wrist', intrinsics=np.diag([100., 100., 1.]), tcp_camera=mount)
    try:
        station.servo_start(mode='velocity', max_accel_rad_s2=4., max_jerk_rad_s3=30.)
        joints = station.read().q.copy()
        stamp = time.perf_counter() - .02
        frame = CameraFrame(rgb=np.zeros((24, 32, 3), np.uint8), t=stamp + .01,
                            meta={'color': {'capture_t': stamp}})
        monkeypatch.setattr(station.cameras['wrist'], 'snapshot', lambda depth=True: frame)
        requested = []
        monkeypatch.setattr(station._servo, 'state_at',
                            lambda at, wait_s=0.: (requested.append(at), joints)[1])
        observation = station.servo_observe('wrist')
        assert observation['ready'] and requested == [stamp]
        np.testing.assert_allclose(observation['T_world_optical'][:3, 3], [1.35, 2., .2])
        np.testing.assert_allclose(observation['camera_jacobian'][:3, :3], np.eye(3), atol=1e-8)
        expected = -np.cross(mount[:3, 3], np.eye(3)).T
        np.testing.assert_allclose(observation['camera_jacobian'][:3, 3:], expected, atol=1e-8)
        assert station.servo_observe('wrist')['reason'] == 'duplicate_image'
        assert station.servo_velocity(np.zeros(6), observation['observation'])['active']
        with pytest.raises(Rejected, match='consumed'):
            station.servo_velocity(np.zeros(6), observation['observation'])
        with pytest.raises(Rejected, match='not servo_target'):
            station.servo_target(joints=joints)
        frame.meta = {}
        assert station.servo_observe('wrist')['reason'] == 'capture_clock_unavailable'
        frame.meta = {'color': {'capture_t': time.perf_counter() - 1.}}
        assert station.servo_observe('wrist')['reason'] == 'stale_image'
        cv2 = pytest.importorskip('cv2')
        tag = cv2.aruco.generateImageMarker(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 3, 60)
        rgb = np.full((120, 160, 3), 255, np.uint8)
        rgb[30:90, 50:110] = tag[..., None]
        for wanted, offset in ((3, .015), (4, .01)):
            marked = CameraFrame(rgb=rgb, meta={'color': {'capture_t': time.perf_counter() - offset}})
            monkeypatch.setattr(station.cameras['wrist'], 'snapshot', lambda depth=True: marked)
            seen = station.servo_observe('wrist', marker={'dictionary': 'DICT_4X4_50', 'id': wanted})
            assert seen['ready'] and 'rgb' not in seen
            if wanted == 3:
                np.testing.assert_allclose(seen['corners'], [[50, 30], [109, 30], [109, 89], [50, 89]],
                                           atol=1.5)
            else:
                assert seen['corners'] is None
        held = time.perf_counter() - .005
        by_stamp = station.servo_observe('wrist', stamp=held)
        assert by_stamp['ready'] and by_stamp['t'] == held
        assert 'rgb' not in by_stamp and 'corners' not in by_stamp
        with pytest.raises(Rejected, match='marker or stamp'):
            station.servo_observe('wrist', marker={'id': 0}, stamp=held)
    finally:
        report = station.servo_stop()
        station.close()
    assert report['stop_confirmed'] and report['reason'] == 'stopped'


def test_real_session_stops_after_velocity_and_preserves_jerk_limit():
    station = make_station()
    try:
        station.servo_start(mode='velocity', max_speed_rad_s=.15,
                            max_accel_rad_s2=2., max_jerk_rad_s3=20.)
        session = station._servo
        for _ in range(8):
            token = session.observe(time.perf_counter() - .001)
            station.servo_velocity([.08, 0., 0., 0., 0., 0.], token)
            time.sleep(.025)
        report = station.servo_stop()
        assert report['reason'] == 'stopped' and report['stop_confirmed']
        np.testing.assert_allclose(report['reference_velocity'], 0., atol=1e-8)
        np.testing.assert_allclose(report['reference_acceleration'], 0., atol=1e-8)
    finally:
        station.close()


def replay_delayed_visual_loop(monkeypatch, feedforward):
    cv2 = pytest.importorskip('cv2')
    from robot_toolkit.examples.piper_aruco_servo import piper_aruco_real_probe as visual

    clock = [0.]
    monkeypatch.setattr('robot_toolkit.agent.servo.time.perf_counter', lambda: clock[0])
    session = VelocityServoSession(None, rate_hz=100, max_speed_rad_s=.5,
                                   max_accel_rad_s2=4., max_jerk_rad_s3=30.,
                                   hold_timeout_s=.2, abort=threading.Event())
    session.generator = VelocityReference(np.zeros(6), dt=.01, speed=.5, acceleration=4., jerk=30.)
    session.commanded = session.velocity = np.zeros(6)
    session._block_low = session._block_high = np.zeros(6, dtype=bool)
    estimator = visual.MarkerVelocity(.15, .02, .15, .4)
    intrinsics = np.array([[600., 0., 320.], [0., 600., 240.], [0., 0., 1.]])
    points = np.array([[-.03, .03, 0.], [.03, .03, 0.], [.03, -.03, 0.], [-.03, -.03, 0.]])
    camera_jacobian = np.zeros((6, 6))
    camera_jacobian[:3, :3] = np.eye(3)
    measured = np.zeros(6)
    positions, accelerations, errors, holding = [], [], [], []
    next_frame, event, replays_rejected = 0, 0, 0

    def marker_position(stamp):
        if stamp < .5:
            return 0.
        if stamp < 2.:
            return .06 * (stamp - .5)
        if stamp < 3.5:
            return .09 - .06 * (stamp - 2.)
        return 0.

    for tick in range(650):
        now = clock[0] = tick * .01
        measured = measured + (session.commanded - measured) * (1 - np.exp(-.01 / .04))
        session._record_state(now, SimpleNamespace(t=now, q=measured))
        if tick >= next_frame and now < 6.:
            next_frame = tick + [3, 4, 3, 5][event % 4]
            stamp = now - [.04, .06, .05][event % 3]
            event += 1
            captured = session.state_at(stamp)
            if captured is not None and not 2.2 <= now < 2.65:
                marker = np.eye(4)
                marker[:3, :3] = np.diag([1., -1., -1.])
                marker[:3, 3] = np.array([marker_position(stamp), 0., .3]) - captured[:3]
                corners, _ = cv2.projectPoints(points, np.array([np.pi, 0., 0.]),
                                                marker[:3, 3], intrinsics, None)
                detection = {'corners': corners.reshape(4, 2), 'T_camera_marker': marker}
                error, interaction, _ = visual.ibvs_features(
                    cv2, detection, points, intrinsics, None, .3, 0.)
                marker_speed = estimator.update(stamp, captured[:3] + marker[:3, 3])
                twist = np.concatenate((feedforward * marker_speed, np.zeros(3)))
                velocity = visual.ibvs_joint_velocity(
                    error, interaction, camera_jacobian, 2., .05, .5, .15, .8, twist)
                token = session.observe(stamp)
                if token is not None:
                    session.command(velocity, token)
                    if event % 9 == 0:
                        with pytest.raises(ValueError):
                            session.command(velocity, token)
                        replays_rejected += 1
        session.commanded = session._tick(now, measured)
        positions.append(session.commanded.copy())
        accelerations.append(session.generator.a.copy())
        errors.append(abs(measured[0] - marker_position(now)))
        holding.append(session.holding)
    positions = np.asarray(positions)
    assert np.max(np.abs(np.diff(positions, axis=0) / .01)) <= .5 + 1e-8
    assert np.max(np.abs(accelerations)) <= 4. + 1e-8
    assert np.max(np.abs(np.diff(accelerations, axis=0) / .01)) <= 30. + 1e-6
    assert any(holding[250:265])
    assert session.generator.stopped and session.holding
    assert replays_rejected > 0
    assert errors[599] < .003
    return float(np.mean(errors[100:195]))


def test_delayed_visual_loop_tracks_reverses_drops_frames_and_rejects_replays(monkeypatch):
    feedback_error = replay_delayed_visual_loop(monkeypatch, 0.)
    feedforward_error = replay_delayed_visual_loop(monkeypatch, .9)
    assert feedforward_error < .8 * feedback_error


def test_velocity_stream_stops_on_guard_rejection(monkeypatch):
    from robot_toolkit.errors import SafetyViolation

    station = make_station()
    stopped = threading.Event()
    original_stop = station.robot.stop_motion

    def reject(joints, dt):
        raise SafetyViolation('test workspace boundary')

    def stop():
        result = original_stop()
        stopped.set()
        return result

    monkeypatch.setattr(station.robot, 'servo_j', reject)
    monkeypatch.setattr(station.robot, 'stop_motion', stop)
    try:
        station.servo_start(mode='velocity', max_accel_rad_s2=4.)
        assert stopped.wait(1.)
        result = station.servo_stop()
        assert result['reason'] == 'SafetyViolation'
        assert 'workspace boundary' in result['error']
    finally:
        station.close()


def test_unterminated_servo_blocks_station_even_if_robot_looks_stationary(monkeypatch):
    station = make_station()
    session = SimpleNamespace(active=True, reason='stop_timeout', error='', targets=1,
                               stop=lambda: None, summary=lambda: {'active': True})
    station._servo = session
    monkeypatch.setattr(station, 'stationary', lambda: True)
    try:
        result = station.servo_stop()
        assert result['stop_confirmed'] is False
        assert result['blocked'] == 'servo_stop_timeout'
        assert station._servo is session
    finally:
        station._servo = None
        station.close()


def test_feedback_clock_reset_invalidates_observation_history():
    session = make_session()
    session._record_state(10., SimpleNamespace(t=100., q=[0.]))
    token = session.observe(10.)
    session._record_state(10.01, SimpleNamespace(t=1., q=[.01]))
    assert session.state_at(10.005) is None
    with pytest.raises(ValueError, match='previous-session'):
        session.command([.1], token)


class SpeedArm:
    """Controller-integrated joint velocity, like UR speedJ."""

    def __init__(self, q=(0.,)):
        self.q = np.asarray(q, float)
        self.qd = np.zeros_like(self.q)
        self.t, self.sent, self.stops, self.reloads, self.watchdog = 0., [], 0, 0, None
        self.lock = threading.Lock()

    def state(self):
        with self.lock:
            self.t += 1.
            return SimpleNamespace(t=self.t, q=self.q.copy(), qd=self.qd.copy(), protective_stop=False)

    def speed_j(self, velocity, acceleration, horizon_s=None):
        with self.lock:
            self.qd = np.asarray(velocity, float)
            self.q = self.q + self.qd * .008
            self.sent.append(self.qd.copy())
        return True

    def speed_stop(self, deceleration=4.):
        self.stops += 1
        self.qd[:] = 0.
        return True

    def stop_motion(self, deceleration=2.):
        self.motion_stops = getattr(self, 'motion_stops', 0) + 1
        return True

    def arm_watchdog(self, frequency):
        self.watchdog = frequency
        return True

    def restart_control(self):
        self.reloads += 1
        return True


def native_session(arm, **kwargs):
    from robot_toolkit.agent.servo import NativeVelocitySession
    return NativeVelocitySession(arm, rate_hz=125, max_speed_rad_s=.5, max_accel_rad_s2=4.,
                                 hold_timeout_s=.2, abort=threading.Event(), **kwargs)


def test_native_session_refreshes_holds_when_stale_and_reloads_script_on_stop():
    arm = SpeedArm()
    session = native_session(arm)
    session.start()
    try:
        assert arm.watchdog == 5. and arm.motion_stops == 1
        for _ in range(50):
            session.set_velocity([.3], time.perf_counter())
            time.sleep(.01)
        assert arm.sent[-1][0] == pytest.approx(.3)
        time.sleep(.8)
        assert arm.sent[-1][0] == pytest.approx(0., abs=1e-9) and session.holding
    finally:
        session.stop()
    steps = np.abs(np.diff([sent[0] for sent in arm.sent]))
    assert np.max(steps) <= 4. / 125 + 1e-9
    assert session.reason == 'stopped' and not session.active
    assert arm.stops == 0 and arm.reloads == 1
    assert session.summary()['stream']['speed_commands'] > 20


def test_native_session_fault_uses_speed_stop_before_reload():
    arm = SpeedArm()
    session = native_session(arm)
    session.start()
    session._abort.set()
    session._thread.join(1.)
    assert session.reason == 'aborted'
    assert arm.stops == 1 and arm.reloads == 1


def test_native_session_brakes_before_joint_limit():
    session = native_session(SpeedArm(), lower=np.array([-.2]), upper=np.array([.2]))
    session.generator = VelocityReference([0.], dt=.008, speed=.5, acceleration=4., jerk=30.,
                                          lower=-1e5, upper=1e5)
    session.velocity = np.array([.4])
    session.target_at = 100.
    session._block_low = session._block_high = np.zeros(1, dtype=bool)
    assert session._tick(100., np.array([.0]), np.array([0.]))[0] > 0.
    for _ in range(100):
        session._tick(100., np.array([.185]), np.array([0.]))
    assert session.generator.stopped
    session.velocity = np.array([-.4])
    assert session._tick(100., np.array([.185]), np.array([0.]))[0] < 0.


def test_safe_robot_checks_native_velocity_ahead_and_stops_on_rejection():
    from robot_toolkit.core.conventions import RobotSpec
    from robot_toolkit.errors import SafetyViolation
    from robot_toolkit.robot.mock import MockRobot
    from robot_toolkit.robot.safety import SafeRobot
    from robot_toolkit.safety.limits import JointLimits, SafetyGuard

    inner = MockRobot(RobotSpec.generic(1))
    calls = []
    inner.speed_j = lambda velocity, acceleration: calls.append(('speed', velocity[0])) or True
    inner.speed_stop = lambda deceleration=4.: calls.append(('stop',)) or True
    robot = SafeRobot(inner, SafetyGuard(JointLimits([-.2], [.2], .5)))
    assert robot.speed_j([.3], 4., .2)
    with pytest.raises(SafetyViolation, match='hardware limit'):
        robot.speed_j([.6], 4., .2)
    with pytest.raises(SafetyViolation, match='joint limits'):
        robot.speed_j([.3], 4., 1.)
    assert calls == [('speed', .3), ('stop',)]