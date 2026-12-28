"""Intel RealSense colour + aligned depth capture via ``pyrealsense2``."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .base import ThreadedCamera


def _import_realsense():
    try:
        import pyrealsense2 as rs
        return rs
    except ImportError:
        fallback = Path(os.path.expandvars(r'%LOCALAPPDATA%/RealSense-Diagnostics/python-sdk'))
        if fallback.exists():
            sys.path.insert(0, str(fallback))
            import pyrealsense2 as rs
            return rs
        raise ImportError('RealSense 相机需要 pyrealsense2：pip install pyrealsense2') from None


class _AlignedDepth:
    """Depth of one frameset aligned to colour, computed on first use and cached.

    ``rs.align.process`` holds the GIL for several ms per frame; aligning every
    frame on the capture thread starved the 100 Hz servo loop (≈27 Hz with two
    cameras), while most readers (servo observation, recorder) need only RGB.
    """

    def __init__(self, align, lock, frames):
        frames.keep()   # outlive the pipeline's frame pool until aligned or superseded
        self._align, self._lock, self._frames, self._depth = align, lock, frames, None

    def __call__(self):
        with self._lock:
            if self._frames is not None:
                depth = self._align.process(self._frames).get_depth_frame()
                self._depth = np.asanyarray(depth.get_data()).copy() if depth else None
                self._frames = None
            return self._depth


class RealSenseCamera(ThreadedCamera):
    def __init__(self, name: str = 'camera', serial: str = '', width: int = 640,
                 height: int = 480, fps: int = 30, depth: bool = False,
                 exposure_ms: float | None = None, gain: float | None = None,
                 infrared: bool = False):
        super().__init__(name, width, height, fps, depth)
        # Left/right IR (Y8) pair for on-demand stereo depth (perception.StereoDepthClient).
        self.infrared = bool(infrared)
        self._ir_pair = None
        self.ir_calibration = None
        self.serial = str(serial)
        # 手动曝光（毫秒）：短曝光可减少运动拖影；None = 自动曝光
        self.exposure_ms = exposure_ms
        self.gain = gain
        self._pipeline = None
        self._align = None
        self._align_lock = threading.Lock()
        self._color_number = None
        self.depth_scale = 0.001
        self.distortion = np.zeros(5, dtype=float)
        # Raw depth (depth-sensor grid, uint16, unaligned) sinks: ``sink(raw, meta)``.
        self.depth_sinks: list = []
        self.depth_sink_error = ''
        # Plain-list calibration (K_depth, K_color, T_color_depth, depth_scale,
        # depth_size, color_size, distortion_color, distortion_depth) or None.
        self.depth_calibration = None

    # A device released by a process that just exited stays busy for several seconds
    # (EBUSY from VIDIOC_S_FMT); starting retries this long before giving up.
    BUSY_RETRY_S = 45.0

    # A stream silent for this many 2 s waits is rebuilt; so many rebuilds without a single frame
    # and the device gets a USB reset.
    LOST_WAITS, RESET_AFTER = 2, 2
    RETRY_S = 3.0
    _reconnecting = threading.Lock()     # one device at a time

    def _start_pipeline(self, rs, config):
        deadline = time.monotonic() + self.BUSY_RETRY_S
        while True:
            try:
                return self._pipeline.start(config)
            except RuntimeError as exc:
                if 'busy' not in str(exc).lower() or time.monotonic() > deadline:
                    raise
                print(f'{self.name}: camera busy ({exc}); retrying', file=sys.stderr, flush=True)
                time.sleep(3.0)
                self._pipeline = rs.pipeline()

    def open(self):
        self._connect()
        self._stop.clear()
        self._start_worker()
        self._opened = True
        return self

    def _connect(self):
        """Start the device's streams and read its calibration."""
        rs = _import_realsense()
        config = rs.config()
        if self.serial:
            config.enable_device(self.serial)
        config.enable_stream(rs.stream.color, self.width, self.height,
                             rs.format.rgb8, int(self.fps))
        if self.depth_enabled:
            config.enable_stream(rs.stream.depth, self.width, self.height,
                                 rs.format.z16, int(self.fps))
        if self.infrared:
            for index in (1, 2):
                config.enable_stream(rs.stream.infrared, index, self.width, self.height,
                                     rs.format.y8, int(self.fps))
        self._pipeline = rs.pipeline()
        profile = self._start_pipeline(rs, config)
        self._apply_color_options(rs, profile.get_device().first_color_sensor())
        if self.depth_enabled:
            self._align = rs.align(rs.stream.color)
            self.depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
            self.depth_calibration = self._depth_calibration(rs, profile, self.depth_scale)
        color = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = np.array([[color.fx, 0.0, color.ppx],
                                    [0.0, color.fy, color.ppy],
                                    [0.0, 0.0, 1.0]])
        self.distortion = np.asarray(color.coeffs, dtype=float)[:5]
        if self.infrared:
            self.ir_calibration = self._ir_calibration(rs, profile)
        self._color_number = None

    def _present(self) -> bool:
        rs = _import_realsense()
        try:
            return any(not self.serial or device.get_info(rs.camera_info.serial_number) == self.serial
                       for device in rs.context().query_devices())
        except RuntimeError:             # enumeration fails while a device is coming or going
            return False

    def _reconnect(self, rebuilds: int) -> bool:
        """Rebuild the streams of a device that went silent; True when they were started.

        A pipeline whose device was unplugged never delivers again, even with the cable back.
        """
        if not self.may_reconnect():
            self.error = 'camera lost; reconnecting once the arm is at rest'
            return False
        with self._reconnecting:
            if not self._present():
                self.error = 'camera not found on USB (cable?)'
                return False
            try:
                self._pipeline.stop()
            except Exception:
                pass
            try:
                if rebuilds >= self.RESET_AFTER:
                    self.hardware_reset()
                self._connect()
            except Exception as exc:
                self.error = f'reconnect failed: {exc}'
                return False
            if self._stop.is_set():      # closed meanwhile: nobody else would stop these streams
                self._pipeline.stop()
                return False
        self.error = 'reconnected; waiting for frames'
        return True

    @staticmethod
    def _intrinsics_matrix(intr):
        return np.array([[intr.fx, 0., intr.ppx], [0., intr.fy, intr.ppy], [0., 0., 1.]])

    @staticmethod
    def _extrinsics_transform(extrinsics):
        """4x4 transform from pyrealsense2 extrinsics (rotation is column-major)."""
        T = np.eye(4)
        T[:3, :3] = np.asarray(extrinsics.rotation, float).reshape(3, 3).T
        T[:3, 3] = extrinsics.translation
        return T

    @classmethod
    def _ir_calibration(cls, rs, profile):
        left = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        right = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        color = profile.get_stream(rs.stream.color)
        T_right_left = cls._extrinsics_transform(left.get_extrinsics_to(right))
        return {'K_left': cls._intrinsics_matrix(left.get_intrinsics()),
                'K_right': cls._intrinsics_matrix(right.get_intrinsics()),
                'baseline_m': float(abs(T_right_left[0, 3])),
                'T_color_left': cls._extrinsics_transform(left.get_extrinsics_to(color))}

    @classmethod
    def _depth_calibration(cls, rs, profile, depth_scale):
        """JSON-serialisable depth->colour calibration (lists), used by depth_align."""
        color = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        depth_intr = depth.get_intrinsics()
        T = cls._extrinsics_transform(depth.get_extrinsics_to(profile.get_stream(rs.stream.color)))
        return {'K_depth': cls._intrinsics_matrix(depth_intr).tolist(),
                'K_color': cls._intrinsics_matrix(color).tolist(),
                'T_color_depth': T.tolist(),
                'depth_scale': float(depth_scale),
                'depth_size': [int(depth_intr.width), int(depth_intr.height)],
                'color_size': [int(color.width), int(color.height)],
                'distortion_color': [float(v) for v in color.coeffs[:5]],
                'distortion_depth': [float(v) for v in depth_intr.coeffs[:5]]}

    def stereo_pair(self):
        """Latest ``(left, right, ir_calibration, meta)`` uint8 IR images, or ``None``.

        ``meta``: the left frame's ``frame_number``, ``host_time`` (``perf_counter`` at
        receipt) and ``capture_t`` (capture on the ``perf_counter`` clock, or ``None``).
        """
        with self._lock:
            pair = self._ir_pair
        if pair is None:
            return None
        return pair[0].copy(), pair[1].copy(), dict(self.ir_calibration), dict(pair[2])

    def _apply_color_options(self, rs, sensor):
        if self.exposure_ms is not None:
            sensor.set_option(rs.option.enable_auto_exposure, 0)
            # UVC 彩色曝光单位为 100 µs
            sensor.set_option(rs.option.exposure, float(np.clip(round(self.exposure_ms * 10), 1, 10000)))
        if self.gain is not None:
            sensor.set_option(rs.option.gain, float(self.gain))

    def _loop(self):
        silent = rebuilds = 0
        while not self._stop.is_set():
            try:
                frames = self._pipeline.wait_for_frames(2000)
            except Exception as exc:
                silent += 1
                if silent < self.LOST_WAITS:
                    self.error = str(exc)
                    self._stop.wait(0.05)
                elif self._reconnect(rebuilds):
                    silent, rebuilds = 0, rebuilds + 1
                    print(f'{self.name}: camera reconnected', file=sys.stderr, flush=True)
                else:
                    self._stop.wait(self.RETRY_S)
                continue
            silent = rebuilds = 0
            if self.infrared:
                left, right = frames.get_infrared_frame(1), frames.get_infrared_frame(2)
                if left and right:
                    meta = {'frame_number': int(left.get_frame_number()), 'host_time': time.perf_counter(),
                            'capture_t': capture_time(float(left.get_timestamp()),
                                                      int(left.get_frame_timestamp_domain()))}
                    pair = (np.asanyarray(left.get_data()).copy(),
                            np.asanyarray(right.get_data()).copy(), meta)
                    with self._lock:
                        self._ir_pair = pair
            color = frames.get_color_frame()
            if not color:
                continue
            number = int(color.get_frame_number())
            if number == self._color_number:
                # A frameset completed by a new depth/IR frame repeats the old colour
                # frame; republishing it would look like a new capture to readers.
                continue
            self._color_number = number
            rgb = np.asanyarray(color.get_data()).copy()
            depth = None
            depth_meta = {}
            color_meta = {'hw_time_ms': float(color.get_timestamp()),
                          'time_domain': int(color.get_frame_timestamp_domain()),
                          'frame_number': int(color.get_frame_number())}
            capture_t = capture_time(color_meta['hw_time_ms'], color_meta['time_domain'])
            if capture_t is not None:
                color_meta['capture_t'] = capture_t   # perf_counter clock, like frame.t
            if self.depth_enabled:
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    depth = _AlignedDepth(self._align, self._align_lock, frames)
                    depth_meta = {'depth_scale': self.depth_scale,
                                  'hw_time_ms': float(depth_frame.get_timestamp()),
                                  'time_domain': int(depth_frame.get_frame_timestamp_domain()),
                                  'frame_number': int(depth_frame.get_frame_number())}
                    sinks = list(self.depth_sinks)
                    if sinks:
                        # Raw unaligned copy only (a memcpy on the camera thread); alignment
                        # happens in a separate process over shared memory.
                        raw_depth = np.asanyarray(depth_frame.get_data()).copy()
                        sink_meta = {
                            'frame_number': depth_meta['frame_number'],
                            'capture_t': capture_time(depth_meta['hw_time_ms'],
                                                      depth_meta['time_domain']),
                            'host_time': time.perf_counter(),
                            'color_frame_number': number}
                        for sink in sinks:
                            try:
                                sink(raw_depth, sink_meta)
                            except Exception as exc:  # noqa: BLE001 - a sink must not stop the camera
                                self.depth_sink_error = f'{type(exc).__name__}: {exc}'
            self.error = ''
            self._publish(rgb, depth, color_meta, depth_meta)

    def close(self):
        super().close()
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None

    def hardware_reset(self, wait_s: float = 15.0) -> bool:
        """Power-cycle this device over USB and wait until it enumerates again."""
        rs = _import_realsense()
        if not self.serial:
            return False
        devices = [d for d in rs.context().query_devices()
                   if d.get_info(rs.camera_info.serial_number) == self.serial]
        if not devices:
            return False
        devices[0].hardware_reset()
        time.sleep(3.0)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if any(d.get_info(rs.camera_info.serial_number) == self.serial
                   for d in rs.context().query_devices()):
                time.sleep(1.0)
                return True
            time.sleep(0.5)
        return False


def capture_time(hw_time_ms, time_domain, now_perf=None, now_wall=None):
    """Frame capture time on the host ``perf_counter`` clock, or ``None``.

    RealSense ``global_time`` (2) and ``system_time`` (1) timestamps are host wall
    clock milliseconds of the frame (the device clock mapped to the host for
    global time). The frame's age is measured on the wall clock and subtracted
    from ``perf_counter``. A ``hardware_clock`` (0) stamp has no host meaning.
    """
    if int(time_domain) not in (1, 2):
        return None
    now_perf = time.perf_counter() if now_perf is None else now_perf
    now_wall = time.time() if now_wall is None else now_wall
    age = now_wall - float(hw_time_ms) / 1000.
    if not 0. <= age < 1.:        # clock jump or bogus metadata: do not trust it
        return None
    return now_perf - age


def list_devices():
    """Return ``[(name, serial), ...]`` for connected RealSense cameras."""
    rs = _import_realsense()
    devices = []
    for device in rs.context().query_devices():
        devices.append((device.get_info(rs.camera_info.name),
                        device.get_info(rs.camera_info.serial_number)))
    return devices
