"""A camera whose cable was pulled comes back on its own once it is plugged in again."""

import threading
import time
import types

import numpy as np
import pytest

from robot_toolkit.camera import realsense
from robot_toolkit.camera.realsense import RealSenseCamera


class Usb:
    """Fake pyrealsense2: a pipeline never delivers again after its device was unplugged."""

    def __init__(self):
        self.plugged, self.epoch, self.starts, self.resets, self.mute = True, 0, 0, 0, False

    def unplug(self):
        self.plugged, self.epoch = False, self.epoch + 1

    def module(usb):
        class Color:
            number = 0

            def __init__(self):
                Color.number += 1
                self.n = Color.number

            get_frame_number = lambda self: self.n
            get_data = lambda self: np.zeros((4, 4, 3), np.uint8)
            get_timestamp = lambda self: time.time() * 1000
            get_frame_timestamp_domain = lambda self: 2

        class Pipeline:
            epoch = None

            def start(self, config):
                if not usb.plugged:
                    raise RuntimeError('No device connected')
                usb.starts += 1
                self.epoch = usb.epoch
                return 'profile'

            def wait_for_frames(self, _ms):
                time.sleep(0.002)
                if self.epoch != usb.epoch or not usb.plugged or usb.mute:
                    raise RuntimeError("Frame didn't arrive within 2000")
                return types.SimpleNamespace(get_color_frame=Color)

            stop = lambda self: None

        device = types.SimpleNamespace(get_info=lambda _: 'S1')
        return types.SimpleNamespace(
            pipeline=Pipeline, camera_info=types.SimpleNamespace(serial_number=0),
            context=lambda: types.SimpleNamespace(query_devices=lambda: [device] if usb.plugged else []))


def _until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, 'timed out'
        time.sleep(0.005)


@pytest.fixture
def camera(monkeypatch):
    usb = Usb()
    rs = usb.module()
    monkeypatch.setattr(realsense, '_import_realsense', lambda: rs)
    camera = RealSenseCamera('wrist', serial='S1')

    def connect():
        camera._pipeline = rs.pipeline()
        camera._start_pipeline(rs, None)
        camera._color_number = None

    def reset():
        usb.resets += 1
        usb.starts_at_reset = usb.starts
        usb.mute = False

    monkeypatch.setattr(camera, '_connect', connect)
    monkeypatch.setattr(camera, 'hardware_reset', reset)
    monkeypatch.setattr(camera, 'RETRY_S', 0.01)
    camera.open()
    _until(lambda: camera.frames_seen > 2)
    yield usb, camera
    camera.close()


def test_replugged_camera_delivers_again_on_the_same_sinks(camera):
    usb, cam = camera
    seen = []
    cam.sinks.append(lambda rgb, meta: seen.append(meta['frame_number']))
    usb.unplug()
    _until(lambda: 'not found' in cam.error)
    assert cam.lost(after_s=0.0)
    seen.clear()
    usb.plugged = True
    _until(lambda: len(seen) > 2)
    assert usb.starts == 2 and cam.lost() is None and cam.error == ''


def test_reconnecting_waits_until_the_arm_is_at_rest(camera):
    usb, cam = camera
    resting = threading.Event()
    cam.may_reconnect = resting.is_set
    usb.unplug()
    usb.plugged = True
    _until(lambda: 'arm is at rest' in cam.error)
    assert usb.starts == 1
    resting.set()
    _until(lambda: usb.starts == 2 and cam.error == '')


def test_a_stream_that_stays_silent_after_rebuilds_gets_a_usb_reset(camera):
    usb, cam = camera
    usb.mute = True
    _until(lambda: usb.resets == 1)
    assert usb.starts_at_reset == 1 + cam.RESET_AFTER
    before = cam.frames_seen
    _until(lambda: cam.frames_seen > before)


def test_close_ends_the_reconnect_loop(camera):
    usb, cam = camera
    usb.unplug()
    _until(lambda: 'not found' in cam.error)
    cam.close()
    usb.plugged = True
    time.sleep(0.05)
    assert usb.starts == 1
