"""Recovery without a restart: controller script lost after a protective stop, gripper latched."""

import socketserver
import sys
import threading
import time
import types

import numpy as np
import pytest

from robot_toolkit.agent import Rejected
from robot_toolkit.errors import RobotUnavailable
from robot_toolkit.gripper import RobotiqConfig, RobotiqGripper
from robot_toolkit.robot.ur_rtde import UrRtdeConfig, UrRtdeRobot

from .station_support import make_station


# ------------------------------------------------------------------ Robotiq URCap
class UrcapServer(socketserver.ThreadingTCPServer):
    """GET/SET registers; a latched fault ignores everything until ACT goes 0 -> 1."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self):
        super().__init__(('127.0.0.1', 0), _UrcapHandler)
        self.reg = dict(ACT=1, GTO=1, STA=3, OBJ=3, FLT=0, POS=3, PRE=0, SPE=0, FOR=0, ATR=0)
        self.latched = False
        self.mute = 0
        self.sent = []
        self.links = []
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def answer(self, line):
        verb, name, *value = line.split()
        if verb == 'GET':
            return f'{name} {self.reg[name]:02d}' if name == 'FLT' else f'{name} {self.reg[name]}'
        self.sent.append((name, int(value[0])))
        if name == 'ACT':
            if int(value[0]) == 0:
                self.latched = False
                self.reg.update(ACT=0, STA=0, FLT=0)
            elif not self.latched:
                self.reg.update(ACT=1, STA=3, POS=3)
        elif not self.latched:
            self.reg['PRE' if name == 'POS' else name] = int(value[0])
            if self.reg['GTO']:
                self.reg['POS'] = self.reg['PRE']
        return 'ack'

    def drop_links(self):
        for link in self.links:
            link.close()
        self.links.clear()


class _UrcapHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.server.links.append(self.connection)
        try:
            for raw in self.rfile:
                if self.server.mute:
                    self.server.mute -= 1
                    continue
                self.wfile.write((self.server.answer(raw.decode()) + '\n').encode())
        except (OSError, ValueError):
            pass


@pytest.fixture
def urcap():
    server = UrcapServer()
    gripper = RobotiqGripper(RobotiqConfig(backend='urcap_socket', ip='127.0.0.1',
                                           urcap_port=server.server_address[1]))
    gripper.connect()
    yield server, gripper
    gripper.disconnect()
    server.shutdown()
    server.server_close()


def _measure(gripper):
    gripper._measured = gripper._width(gripper.get_position())
    gripper._measured_at = time.perf_counter()


def test_latched_fault_is_reported_and_reset_restores_commands(urcap):
    server, gripper = urcap
    server.reg.update(FLT=14, POS=130, PRE=255)
    server.latched = True
    assert 'FLT=14' in gripper.command_fault(refresh=True)
    gripper.move(0.085)
    assert server.reg['POS'] == 130

    server.sent.clear()
    report = gripper.reset()
    assert report['before']['flt'] == 14 and report['after']['flt'] == 0
    # GTO off before activation, so the fingers do not run on to the old target afterwards.
    assert [name for name, _ in server.sent][:2] == ['GTO', 'ACT']
    assert gripper.command_fault(refresh=True) is None
    gripper.move(0.0)
    assert server.reg['POS'] == 255


def test_reset_that_does_not_clear_the_fault_asks_for_a_power_cycle(urcap, monkeypatch):
    server, gripper = urcap
    monkeypatch.setattr(server, 'answer', lambda line, real=server.answer: (
        'ack' if line.startswith('SET') else real(line)))
    monkeypatch.setattr(gripper, '_wait_status', lambda wanted, timeout: False)
    with pytest.raises(RobotUnavailable, match='断电'):
        gripper.reset()


def test_opening_without_motion_is_flagged_even_without_a_fault_code(urcap, monkeypatch):
    server, gripper = urcap
    server.reg['POS'] = 130
    server.latched = True
    _measure(gripper)
    gripper.move(0.085)
    assert gripper.stalled() is None                    # too early to tell
    monkeypatch.setattr('robot_toolkit.gripper.robotiq._STALL_AFTER_S', 0.0)
    _measure(gripper)
    assert '没有生效' in gripper.stalled()
    # Closing onto an object also stops the fingers, legitimately.
    gripper.move(0.0)
    _measure(gripper)
    assert gripper.stalled() is None


def test_urcap_link_survives_a_drop_and_a_missing_reply(urcap):
    server, gripper = urcap
    server.drop_links()
    assert gripper.get_position() == 3
    server.mute = 1
    assert gripper._urcap_cmd('GET POS', timeout=0.1) == ''
    assert gripper._urcap_int('STA') == 3               # not the late answer to GET POS


def test_a_pendant_command_is_noticed(urcap):
    server, gripper = urcap
    gripper.move(0.0)
    assert not gripper.target_overridden()
    server.reg['PRE'] = 0
    assert gripper.target_overridden()


# ------------------------------------------------------------------ UR controller
class Controller:
    """Shared state behind fake RTDE interfaces: a protective stop ends the control script."""

    def __init__(self):
        self.safety, self.mode, self.running, self.clock, self.online = 1, 7, False, 0.0, True
        self.uploads = 0

    def protective_stop(self):
        self.safety, self.running = 3, False


def _install(monkeypatch, box):
    class Receive:
        def __init__(self, *_):
            self.online, self.last = True, 0.0
            box.receive = self

        def getTimestamp(self):
            if self.online:
                box.clock += 0.008
                self.last = box.clock
            return self.last

        getRobotStatus = lambda self: 1 | (2 if box.running else 0)
        getSafetyMode = lambda self: box.safety
        getRobotMode = lambda self: box.mode
        getActualQ = getActualQd = getActualTCPPose = lambda self: [0.0] * 6
        isConnected = lambda self: self.online
        isProtectiveStopped = lambda self: box.safety == 3
        getSpeedScaling = lambda self: 1.0 if box.running else 0.0
        disconnect = lambda self: None

    class Control:
        def __init__(self, *_):
            if box.safety != 1:
                raise RuntimeError('refused')
            box.uploads += 1
            box.running = True

        isConnected = lambda self: True
        isJointsWithinSafetyLimits = lambda self, q: box.running
        servoJ = lambda self, *a: box.running
        stopScript = disconnect = setPayload = setTcp = servoStop = lambda self, *a: box.running

    monkeypatch.setitem(sys.modules, 'rtde_control', types.SimpleNamespace(RTDEControlInterface=Control))
    monkeypatch.setitem(sys.modules, 'rtde_receive', types.SimpleNamespace(RTDEReceiveInterface=Receive))
    monkeypatch.setattr('robot_toolkit.robot.ur_rtde.time.sleep', lambda s: None)


@pytest.fixture
def ur(monkeypatch):
    box = Controller()
    _install(monkeypatch, box)
    robot = UrRtdeRobot(UrRtdeConfig(ip='127.0.0.1'), mock=False).connect()
    return box, robot


def test_control_is_recovered_after_the_operator_unlocks_a_protective_stop(ur):
    box, robot = ur
    assert robot.motion_fault() is None and robot.recover_control()['script_reloaded'] is False
    box.protective_stop()
    with pytest.raises(RobotUnavailable, match='保护性停止'):
        robot.recover_control()                          # never unlocked from here
    assert box.uploads == 1 and box.safety == 3

    box.safety = 1                                       # unlocked at the pendant: script still gone
    assert '控制脚本已停止' in robot.motion_fault()
    assert robot.joints_within_safety([0.0] * 6) is False
    with pytest.raises(RobotUnavailable, match='控制脚本已停止'):
        robot.servo_j([0.0] * 6, 0.01)                   # not "raise the speed slider"
    assert robot.recover_control()['script_reloaded'] is True
    assert robot.motion_fault() is None and robot.servo_j([0.0] * 6, 0.01)


def test_control_is_recovered_after_the_controller_restarted(ur):
    box, robot = ur
    dead = box.receive
    dead.online, box.running = False, False
    robot.motion_fault()
    robot._feedback_seen = (dead.last, time.monotonic() - 1.0)
    assert '反馈已中断' in robot.motion_fault()
    box.mode = 5                                         # brakes not released yet
    with pytest.raises(RobotUnavailable, match='robot_mode=5'):
        robot.recover_control()
    box.mode = 7
    robot.recover_control()
    assert robot.receive is not dead and robot.motion_fault() is None


# ------------------------------------------------------------------ station
@pytest.fixture
def station():
    station = make_station()
    station.robot.fault = None
    station.robot.motion_fault = lambda: station.robot.fault
    yield station
    station.close()


def test_station_refuses_motion_without_the_script_and_recovers_in_place(station):
    calls = []

    def recover():
        if station.robot.fault == 'protective stop':
            raise RobotUnavailable('protective stop')
        calls.append('recover')
        station.robot.fault = None
        return {'script_reloaded': True}

    station.robot.recover_control = recover
    here = station.read()
    station.robot.fault, station.blocked = 'protective stop', 'servo_protective_stop'
    with pytest.raises(Rejected, match='protective stop'):
        station.recover()
    assert station.blocked == 'servo_protective_stop'

    station.robot.fault, station.blocked = 'script stopped', None
    with pytest.raises(Rejected, match='station.recover'):
        station.move_joints(here.q)
    with pytest.raises(Rejected, match='station.recover'):
        station.servo_start()
    assert station.hold(0.0).outcome == 'completed'      # the gripper does not need the arm script

    station.blocked = 'stream_error'
    report = station.recover()
    assert calls == ['recover'] and report['cleared_block'] == 'stream_error'
    assert station.blocked is None and station.gripper_command is None
    np.testing.assert_allclose(station.read().q, here.q)
    assert station.move_joints(here.q + 0.01).outcome == 'completed'


def test_gripper_fault_refuses_gripper_commands_but_not_the_arm(station):
    station.gripper.command_fault = lambda refresh=False: 'FLT=14'
    here = station.read()
    with pytest.raises(Rejected, match='reset_gripper'):
        station.hold(0.0)
    with pytest.raises(Rejected, match='reset_gripper'):
        station.move_joints(here.q + 0.01, gripper=0.0)
    np.testing.assert_allclose(station.read().q, here.q)
    assert station.blocked is None
    assert station.move_joints(here.q + 0.01).outcome == 'completed'
    station.gripper.reset = lambda: {'after': 'ok'}
    assert station.reset_gripper()['reset'] is True


def test_a_failed_or_overridden_gripper_command_is_sent_again(station, monkeypatch):
    real, sent = station.gripper.move, []
    monkeypatch.setattr(station.gripper, 'move', lambda width, **kw: sent.append(width) or real(width, **kw))
    station.hold(0.0)
    assert station.hold(0.0).diagnostics['gripper']['status'] == 'unchanged' and len(sent) == 1
    station.gripper.target_overridden = lambda: True     # opened from the pendant meanwhile
    assert station.hold(0.0).diagnostics['gripper']['status'] == 'commanded' and len(sent) == 2

    def broken(width, **kw):
        raise RobotUnavailable('no reply')

    monkeypatch.setattr(station.gripper, 'move', broken)
    assert station.hold(1.0).reason == 'gripper_failed'
    assert station.gripper_command is None


def test_recovery_ends_a_dead_servo_session(station):
    station.robot.recover_control = lambda: {}
    station.servo_start()
    assert station._servo is not None
    station.recover()
    assert station._servo is None
    station.servo_start()
    station.servo_stop()
