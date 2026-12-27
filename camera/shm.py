"""Latest camera frames in shared memory, for algorithms on the same computer.

The station process writes every new frame of a camera into a small ring of slots; any
local process opens the ring by name and copies the newest frame without an RPC, without
encoding and without taking the station's GIL. Remote algorithms keep using HTTP.

Layout (one ``SharedMemory`` block per camera)::

    header  float64[8]   magic, version, slots, height, width, channels, latest_seq,
                         dtype code (0 = uint8, 1 = uint16)
    slot i  float64[8]   seq_begin, seq_end, frame_number, capture_t, host_t, -, -, -
            dtype[h*w*c] image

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
_DTYPE_CODES = {0: np.uint8, 1: np.uint16}
_DTYPE_TO_CODE = {np.dtype(np.uint8): 0, np.dtype(np.uint16): 1}


def _layout(height, width, channels, itemsize=1):
    image = int(height) * int(width) * int(channels) * int(itemsize)
    slot = _META * 8 + image
    slot += (-slot) % 64
    return image, slot


def _shape(header):
    """Return ``(shape, channels, dtype)`` described by a ring header."""
    height, width, channels = (int(v) for v in header[3:6])
    dtype = _DTYPE_CODES.get(int(header[7]))
    if dtype is None:
        raise ValueError(f'unknown frame dtype code {int(header[7])}')
    shape = (height, width) if channels == 1 else (height, width, channels)
    return shape, channels, np.dtype(dtype)


def _open(name, create=False, size=0):
    kwargs = {'name': name, 'create': create}
    if create:
        kwargs['size'] = size
    try:
        # A reader must not let Python's resource tracker unlink the writer's block.
        return shared_memory.SharedMemory(**kwargs, track=create)
    except TypeError:  # Python < 3.13 has no ``track``: every open registers with the tracker
        shm = shared_memory.SharedMemory(**kwargs)
        if not create:
            # Without this, the tracker unlinks the station's block when a reader (or an attached
            # writer such as the depth aligner) exits: later readers then cannot open it.
            from multiprocessing import resource_tracker
            try:
                resource_tracker.unregister(shm._name, 'shared_memory')
            except Exception:  # noqa: BLE001 - only the tracker bookkeeping, never the mapping
                pass
        return shm


class FrameRing:
    """Writer side: ``write(image, meta)`` from the camera thread; ``close()`` on shutdown.

    ``dtype`` is ``np.uint8`` or ``np.uint16``. A ``channels=1`` ring stores a 2-D
    ``(H, W)`` image; ``write`` also accepts ``(H, W, 1)`` and readers return ``(H, W)``.
    The dtype code lives in header slot 7 (0 = uint8, the value old uint8 rings have),
    so the version stays 1 and header slots 0..6 keep their meaning.
    """

    def __init__(self, name: str, height: int, width: int, channels: int = 3, slots: int = 3,
                 dtype=np.uint8):
        dtype = np.dtype(dtype)
        code = _DTYPE_TO_CODE.get(dtype)
        if code is None:
            raise ValueError(f'unsupported frame dtype {dtype}')
        channels = int(channels)
        if channels < 1:
            raise ValueError('channels must be >= 1')
        height, width, slots = int(height), int(width), int(slots)
        self.name, self.channels, self.dtype = name, channels, dtype
        self.shape = (height, width) if channels == 1 else (height, width, channels)
        self.slots = slots
        self._image, self._slot = _layout(height, width, channels, dtype.itemsize)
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
        self._owns_shm = True
        self._header = np.ndarray((_HEADER,), np.float64, self._shm.buf, 0)
        self._header[:] = [MAGIC, VERSION, self.slots, height, width, channels, 0, code]
        self._seq = 0
        self.writes = self.skipped = 0

    @classmethod
    def attach(cls, name: str) -> 'FrameRing':
        """Open an existing ring as a writer without creating or unlinking it.

        The creating process owns the block and its lifetime; a worker process (e.g.
        the depth aligner) attaches by name and calls ``close()`` to drop its mapping.
        """
        ring = cls.__new__(cls)
        ring.name = name
        ring._owns_shm = False
        ring._shm = _open(name)
        header = np.ndarray((_HEADER,), np.float64, ring._shm.buf, 0)
        if int(header[0]) != MAGIC or int(header[1]) != VERSION:
            ring._shm.close()
            raise ValueError(f'{name!r} is not a robot_toolkit frame ring')
        try:
            shape, channels, dtype = _shape(header)
        except ValueError:
            ring._shm.close()
            raise
        ring._header = header
        ring.slots = int(header[2])
        ring.channels, ring.dtype, ring.shape = channels, dtype, shape
        height, width = shape[:2]
        ring._image, ring._slot = _layout(height, width, channels, dtype.itemsize)
        ring._seq = int(header[6])
        ring.writes = ring.skipped = 0
        return ring

    def _views(self, index):
        offset = _HEADER * 8 + index * self._slot
        meta = np.ndarray((_META,), np.float64, self._shm.buf, offset)
        image = np.ndarray(self.shape, self.dtype, self._shm.buf, offset + _META * 8)
        return meta, image

    def write(self, image, meta=None) -> bool:
        image = np.asarray(image)
        if self.channels == 1 and image.shape == (self.shape[0], self.shape[1], 1):
            image = image.reshape(self.shape)
        if image.shape != self.shape or image.dtype != self.dtype:
            self.skipped += 1
            return False
        meta = meta or {}
        seq = self._seq + 1
        slot_meta, view = self._views(seq % self.slots)
        slot_meta[0] = seq
        view[...] = image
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
                'dtype': self.dtype.name,
                # From the header: an attached writer (another process) may be the one publishing.
                'latest_seq': int(self._header[6]) if self._header is not None else self._seq}

    def close(self) -> None:
        shm, self._shm = getattr(self, '_shm', None), None
        if shm is None:
            return
        self._header = None
        shm.close()
        if getattr(self, '_owns_shm', True):
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


class FrameReader:
    """Reader side: ``latest()`` returns ``(image, meta)`` of the newest whole frame or ``None``."""

    # Header slot 7 was written as 0 before dtype support, so old rings read as uint8.

    def __init__(self, name: str):
        self._shm = _open(name)
        header = np.ndarray((_HEADER,), np.float64, self._shm.buf, 0)
        if int(header[0]) != MAGIC or int(header[1]) != VERSION:
            self._shm.close()
            raise ValueError(f'{name!r} is not a robot_toolkit frame ring')
        try:
            self.shape, self.channels, self.dtype = _shape(header)
        except ValueError:
            self._shm.close()
            raise
        self._header = header
        self.slots = int(header[2])
        height, width = self.shape[:2]
        self._image, self._slot = _layout(height, width, self.channels, self.dtype.itemsize)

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
            image = np.ndarray(self.shape, self.dtype, self._shm.buf, offset + _META * 8).copy()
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
