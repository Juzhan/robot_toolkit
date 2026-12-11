"""Latest camera frames in shared memory, for algorithms on the same computer.

The station process writes every new frame of a camera into a small ring of slots; any
local process opens the ring by name and copies the newest frame without an RPC, without
encoding and without taking the station's GIL. Remote algorithms keep using HTTP.

Layout (one ``SharedMemory`` block per camera)::

    header  float64[8]   magic, version, slots, height, width, channels, latest_seq, -
    slot i  float64[8]   seq_begin, seq_end, frame_number, capture_t, host_t, -, -, -
            uint8[h*w*c] image

A slot is a seqlock: the writer stamps ``seq_begin``, copies the image and metadata, then
stamps ``seq_end`` and publishes ``latest_seq``. A reader accepts a slot only if both
stamps equal the sequence it asked for before and after copying, so a torn frame is
retried, never returned. ``capture_t``/``host_t`` are ``time.perf_counter`` seconds, which
is the same system-wide clock in every process (QueryPerformanceCounter /
CLOCK_MONOTONIC), so a reader can compare them with its own ``perf_counter``.
"""

from __future__ import annotations

import time
from multiprocessing import shared_memory

import numpy as np

MAGIC = 0x52544B53484D  # "RTKSHM"
VERSION = 1
_HEADER = 8
_META = 8


def _layout(height, width, channels):
    image = int(height) * int(width) * int(channels)
    slot = _META * 8 + image
    slot += (-slot) % 64
    return image, slot


def _open(name, create=False, size=0):
    kwargs = {'name': name, 'create': create}
    if create:
        kwargs['size'] = size
    try:
        # A reader must not let Python's resource tracker unlink the writer's block.
        return shared_memory.SharedMemory(**kwargs, track=create)
    except TypeError:  # Python < 3.13 has no ``track``
        return shared_memory.SharedMemory(**kwargs)


class FrameRing:
    """Writer side: ``write(rgb, meta)`` from the camera thread; ``close()`` on shutdown."""

    def __init__(self, name: str, height: int, width: int, channels: int = 3, slots: int = 3):
        self.name, self.shape, self.slots = name, (int(height), int(width), int(channels)), int(slots)
        self._image, self._slot = _layout(*self.shape)
        size = _HEADER * 8 + self._slot * self.slots
        try:
            self._shm = _open(name, create=True, size=size)
        except FileExistsError:
            # A crashed station can leave its block behind on POSIX; take it over.
            stale = _open(name)
            stale.close()
            try:
                stale.unlink()
            except FileNotFoundError:
                pass
            self._shm = _open(name, create=True, size=size)
        self._header = np.ndarray((_HEADER,), np.float64, self._shm.buf, 0)
        self._header[:] = [MAGIC, VERSION, self.slots, *self.shape, 0, 0]
        self._seq = 0
        self.writes = self.skipped = 0

    def _views(self, index):
        offset = _HEADER * 8 + index * self._slot
        meta = np.ndarray((_META,), np.float64, self._shm.buf, offset)
        image = np.ndarray(self.shape, np.uint8, self._shm.buf, offset + _META * 8)
        return meta, image

    def write(self, rgb, meta=None) -> bool:
        rgb = np.asarray(rgb)
        if rgb.shape != self.shape or rgb.dtype != np.uint8:
            self.skipped += 1
            return False
        meta = meta or {}
        seq = self._seq + 1
        slot_meta, image = self._views(seq % self.slots)
        slot_meta[0] = seq
        image[...] = rgb
        capture = meta.get('capture_t')
        slot_meta[2:5] = [float(meta.get('frame_number', -1)),
                          float('nan') if capture is None else float(capture),
                          float(meta.get('host_time', time.perf_counter()))]
        slot_meta[1] = seq
        self._header[6] = seq
        self._seq = seq
        self.writes += 1
        return True

    def describe(self) -> dict:
        return {'name': self.name, 'shape': list(self.shape), 'slots': self.slots,
                'latest_seq': self._seq}

    def close(self) -> None:
        shm, self._shm = getattr(self, '_shm', None), None
        if shm is None:
            return
        self._header = None
        shm.close()
        try:
            shm.unlink()
        except FileNotFoundError:
            pass


class FrameReader:
    """Reader side: ``latest()`` returns ``(rgb, meta)`` of the newest whole frame or ``None``."""

    def __init__(self, name: str):
        self._shm = _open(name)
        header = np.ndarray((_HEADER,), np.float64, self._shm.buf, 0)
        if int(header[0]) != MAGIC or int(header[1]) != VERSION:
            self._shm.close()
            raise ValueError(f'{name!r} is not a robot_toolkit frame ring')
        self._header = header
        self.slots = int(header[2])
        self.shape = tuple(int(v) for v in header[3:6])
        self._image, self._slot = _layout(*self.shape)

    @property
    def latest_seq(self) -> int:
        return int(self._header[6])

    def latest(self, newer_than: int = 0, retries: int = 5):
        """Copy of the newest frame with ``seq > newer_than``; ``None`` if none (yet)."""
        for _ in range(retries):
            seq = int(self._header[6])
            if seq <= newer_than or seq == 0:
                return None
            offset = _HEADER * 8 + (seq % self.slots) * self._slot
            meta = np.ndarray((_META,), np.float64, self._shm.buf, offset)
            if int(meta[1]) != seq:
                continue
            image = np.ndarray(self.shape, np.uint8, self._shm.buf, offset + _META * 8).copy()
            values = meta.copy()
            if int(values[0]) == seq and int(values[1]) == seq:
                capture = float(values[3])
                return image, {'seq': seq, 'frame_number': int(values[2]),
                               'capture_t': None if np.isnan(capture) else capture,
                               'host_time': float(values[4])}
        return None

    def wait(self, newer_than: int, timeout: float = 1.0, poll_s: float = 5e-4):
        """Block (polling) until a frame newer than ``newer_than`` arrives, up to ``timeout``."""
        deadline = time.perf_counter() + timeout
        while True:
            frame = self.latest(newer_than)
            if frame is not None or time.perf_counter() >= deadline:
                return frame
            time.sleep(poll_s)

    def close(self) -> None:
        shm, self._shm = getattr(self, '_shm', None), None
        if shm is not None:
            self._header = None
            shm.close()
