"""Continuous recording of a station's cameras and arm, to look back at what happened.

A background thread samples every camera (RGB only; no stereo depth) and the arm state at
``fps`` while the station is open. The last ``window_s`` seconds stay in memory as JPEG, so a
look back never touches the devices and answers while a motion runs. With ``directory`` every
sample is also written for later review::

    <directory>/<UTC YYYYmmddTHHMM>/<camera>/<t_ms>.jpg
    <directory>/<UTC YYYYmmddTHHMM>/robot.jsonl          one arm record per sample

Minute folders older than ``keep_s`` are removed. Requires OpenCV (cv2) on the station.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_log = logging.getLogger(__name__)


@dataclass
class RecordingOptions:
    fps: float = 5.0
    window_s: float = 300.0
    # Longest image side kept; frames are downscaled by an integer stride.
    width: int = 320
    jpeg_quality: int = 80
    directory: str = ''
    keep_s: float = 3600.0

    def __post_init__(self):
        if not 0 < self.fps <= 30 or not 1 <= self.window_s <= 3600:
            raise ValueError('recording.fps must be in (0, 30] and recording.window_s in [1, 3600]')
        if not 32 <= int(self.width) <= 1920 or not 10 <= int(self.jpeg_quality) <= 100:
            raise ValueError('recording.width must be in [32, 1920] and jpeg_quality in [10, 100]')
        if self.keep_s < self.window_s:
            raise ValueError('recording.keep_s must cover recording.window_s')


@dataclass
class _Sample:
    t: float
    jpegs: dict
    robot: dict


class Recorder:
    """Sliding window of ``(time, JPEG per camera, arm record)`` samples.

    ``capture`` returns ``({camera: rgb uint8}, arm record)`` for the current instant; the
    station supplies it from cached camera buffers and its feedback, never by moving anything.
    """

    def __init__(self, capture, options: RecordingOptions, *, clock=time.time):
        self.capture, self.options, self.clock = capture, options, clock
        self._samples: deque[_Sample] = deque()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.errors = 0
        self.last_error = ''

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name='station-recorder', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _loop(self) -> None:
        period = 1.0 / self.options.fps
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                self.sample()
            except Exception as exc:  # noqa: BLE001 - a missed sample must not end the recording
                self.errors += 1
                self.last_error = f'{type(exc).__name__}: {exc}'
            next_t += period
            delay = next_t - time.monotonic()
            if delay < 0:
                next_t, delay = time.monotonic(), 0.0
            self._stop.wait(delay)

    # -------------------------------------------------------------- record
    def sample(self) -> None:
        """Record one sample now (the thread calls this; tests call it directly)."""
        import cv2

        images, robot = self.capture()
        t = float(self.clock())
        jpegs = {}
        for name, rgb in images.items():
            rgb = np.asarray(rgb, np.uint8)
            stride = max(1, -(-max(rgb.shape[:2]) // int(self.options.width)))
            small = np.ascontiguousarray(rgb[::stride, ::stride, :3])
            ok, data = cv2.imencode('.jpg', cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                                    [cv2.IMWRITE_JPEG_QUALITY, int(self.options.jpeg_quality)])
            if ok:
                jpegs[name] = data.tobytes()
        sample = _Sample(t, jpegs, robot)
        with self._lock:
            self._samples.append(sample)
            while self._samples and self._samples[0].t < t - self.options.window_s:
                self._samples.popleft()
        if self.options.directory:
            self._write(sample)

    def _write(self, sample: _Sample) -> None:
        root = Path(self.options.directory).expanduser()
        minute = root / time.strftime('%Y%m%dT%H%M', time.gmtime(sample.t))
        t_ms = round(sample.t * 1000)
        for name, data in sample.jpegs.items():
            folder = minute / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f'{t_ms}.jpg').write_bytes(data)
        with (minute / 'robot.jsonl').open('a') as stream:
            stream.write(json.dumps({'t_ms': t_ms, **sample.robot}) + '\n')
        oldest = time.strftime('%Y%m%dT%H%M', time.gmtime(sample.t - self.options.keep_s))
        for folder in root.iterdir():
            if folder.is_dir() and len(folder.name) == 13 and folder.name < oldest:
                shutil.rmtree(folder, ignore_errors=True)

    # ---------------------------------------------------------------- read
    def describe(self) -> dict:
        with self._lock:
            span = (self._samples[-1].t - self._samples[0].t) if self._samples else 0.0
        return {'fps': self.options.fps, 'window_s': self.options.window_s, 'recorded_s': round(span, 2),
                'image_width': int(self.options.width), 'archived': bool(self.options.directory),
                'errors': self.errors}

    def _snapshot(self) -> list[_Sample]:
        with self._lock:
            return list(self._samples)

    @staticmethod
    def _decode(data: bytes) -> np.ndarray:
        import cv2

        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def look_back(self, seconds_ago=(0.0,), cameras=None) -> dict:
        """Frames nearest to each requested age, with the arm record of the same sample.

        Output: ``{'now': t, 'frames': [{'seconds_ago', 'age_s', 't', 'robot',
        'images': {camera: rgb uint8}}]}``; an age with no sample within one period is
        reported with ``'missing'`` instead.
        """
        samples, now = self._snapshot(), float(self.clock())
        frames = []
        tolerance = max(1.0 / self.options.fps, 0.25) + 0.05
        for age in seconds_ago:
            age = float(age)
            if not 0 <= age <= self.options.window_s:
                raise ValueError(f'seconds_ago must be within the recorded window [0, {self.options.window_s}] s')
            target = now - age
            best = min(samples, key=lambda s: abs(s.t - target), default=None)
            if best is None or abs(best.t - target) > tolerance:
                frames.append({'seconds_ago': age, 'missing': 'no recorded sample near that time'})
                continue
            names = list(best.jpegs) if cameras is None else [name for name in cameras if name in best.jpegs]
            frames.append({'seconds_ago': age, 'age_s': round(now - best.t, 2), 't': best.t, 'robot': best.robot,
                           'images': {name: self._decode(best.jpegs[name]) for name in names}})
        return {'now': now, 'frames': frames}

    def sheet(self, seconds: float, count: int = 8, cameras=None, columns: int = 4) -> dict:
        """One contact sheet per camera: ``count`` evenly spaced frames over the last ``seconds``,
        each labelled with its age, plus the arm records at the first and last of them."""
        import cv2

        seconds = min(float(seconds), self.options.window_s)
        count = int(min(max(count, 2), 16))
        samples, now = self._snapshot(), float(self.clock())
        span = [s for s in samples if s.t >= now - seconds]
        if not span:
            return {'now': now, 'seconds': seconds, 'sheets': {}, 'missing': 'nothing recorded in that span'}
        picked = [span[round(i)] for i in np.linspace(0, len(span) - 1, min(count, len(span)))]
        names = list(picked[-1].jpegs) if cameras is None else list(cameras)
        sheets, ages = {}, [round(now - s.t, 1) for s in picked]
        for name in names:
            tiles = []
            for sample, age in zip(picked, ages):
                if name not in sample.jpegs:
                    continue
                tile = np.ascontiguousarray(self._decode(sample.jpegs[name]))
                for colour, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                    cv2.putText(tile, f'-{age:.1f}s', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, thickness)
                tiles.append(tile)
            if not tiles:
                continue
            height, width = tiles[0].shape[:2]
            tiles = [t if t.shape[:2] == (height, width) else cv2.resize(t, (width, height)) for t in tiles]
            rows = -(-len(tiles) // columns)
            grid = np.zeros((rows * height, min(columns, len(tiles)) * width, 3), np.uint8)
            for index, tile in enumerate(tiles):
                r, c = divmod(index, columns)
                grid[r * height:(r + 1) * height, c * width:(c + 1) * width] = tile
            sheets[name] = grid
        return {'now': now, 'seconds': seconds, 'frame_ages_s': ages, 'sheets': sheets,
                'robot': {'first': picked[0].robot, 'last': picked[-1].robot}}

    def video(self, seconds: float, camera: str) -> dict:
        """The last ``seconds`` of one camera as an MP4 (bytes) at the recording rate.

        Each frame is labelled with its age; returns ``{'mp4', 'frames', 'fps', 'seconds'}``.
        """
        import tempfile

        import cv2

        seconds = min(float(seconds), self.options.window_s)
        samples, now = self._snapshot(), float(self.clock())
        frames = [(s.t, s.jpegs[camera]) for s in samples if s.t >= now - seconds and camera in s.jpegs]
        if not frames:
            raise ValueError(f'nothing recorded from {camera!r} in the last {seconds} s')
        first = self._decode(frames[0][1])
        height, width = first.shape[:2]
        with tempfile.TemporaryDirectory(prefix='station-video-') as directory:
            path = Path(directory) / 'clip.mp4'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), float(self.options.fps),
                                     (width, height))
            try:
                for t, data in frames:
                    image = np.ascontiguousarray(self._decode(data))
                    if image.shape[:2] != (height, width):
                        image = cv2.resize(image, (width, height))
                    for colour, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                        cv2.putText(image, f'{camera} -{now - t:.1f}s', (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5, colour, thickness)
                    writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            data = path.read_bytes()
        return {'camera': camera, 'mp4': data, 'frames': len(frames), 'fps': float(self.options.fps),
                'seconds': round(now - frames[0][0], 2)}

