"""Continuous recording: look back at frames and arm records, locally and over HTTP."""

import time

import numpy as np
import pytest

from robot_toolkit.agent import Rejected, RemoteStation
from robot_toolkit.agent.recording import Recorder, RecordingOptions
from robot_toolkit.agent.remote import build_server

from .station_support import make_station


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _recorder(tmp_path=None, **options):
    clock = _Clock()
    frame = np.zeros((48, 64, 3), np.uint8)

    def capture():
        frame[:] = int(clock.t) % 256              # the frame's brightness encodes its time
        return {'scene': frame.copy()}, {'t_s': clock.t}

    settings = {'fps': 2.0, 'window_s': 10.0, 'width': 32}
    if tmp_path is not None:
        settings.update(directory=str(tmp_path), keep_s=60.0)
    return Recorder(capture, RecordingOptions(**{**settings, **options}), clock=clock), clock


def test_look_back_returns_the_sample_nearest_each_age_and_forgets_past_the_window(tmp_path):
    recorder, clock = _recorder(tmp_path)
    for _ in range(30):                            # 15 s at 2 Hz; the window keeps 10 s
        recorder.sample()
        clock.t += 0.5
    clock.t -= 0.5
    result = recorder.look_back([0.0, 3.0, 9.9])
    assert [frame['robot']['t_s'] for frame in result['frames']] == [1014.5, 1011.5, 1004.5]
    image = result['frames'][1]['images']['scene']
    assert image.shape == (24, 32, 3)              # downscaled to the configured width
    assert abs(int(image.mean()) - 1011 % 256) <= 2
    with pytest.raises(ValueError, match='window'):
        recorder.look_back([11.0])
    clock.t += 30.0
    assert recorder.look_back([0.0])['frames'][0]['missing']
    minutes = list(tmp_path.iterdir())
    assert len(minutes) == 1 and len(list((minutes[0] / 'scene').glob('*.jpg'))) == 30
    assert len((minutes[0] / 'robot.jsonl').read_text().splitlines()) == 30


def test_a_contact_sheet_tiles_evenly_spaced_frames_with_their_ages():
    recorder, clock = _recorder()
    for _ in range(9):
        recorder.sample()
        clock.t += 0.5
    sheet = recorder.sheet(4.0, count=4)
    assert sheet['frame_ages_s'] == [4.0, 3.0, 1.5, 0.5]
    assert sheet['sheets']['scene'].shape == (24, 4 * 32, 3)
    assert sheet['robot']['first']['t_s'] == 1000.5 and sheet['robot']['last']['t_s'] == 1004.0


def test_a_station_records_when_configured_and_answers_over_http():
    plain = make_station()
    with pytest.raises(Rejected, match='does not record'):
        plain.look_back()
    assert plain.describe()['recording'] is None
    plain.close()

    station = make_station(recording={'fps': 20.0, 'window_s': 5.0, 'width': 32})
    server = build_server(station, 'token')
    host, port = server.start('127.0.0.1', 0)
    remote = RemoteStation(f'http://{host}:{port}', token='token').open(execute=True)
    try:
        deadline = time.monotonic() + 5.0
        while station.describe()['recording']['recorded_s'] < 0.3 and time.monotonic() < deadline:
            time.sleep(0.05)
        frame = remote.look_back([0.0], cameras=['scene'])['frames'][0]
        assert set(frame['images']) == {'scene'} and frame['images']['scene'].dtype == np.uint8
        assert len(frame['robot']['q']) == 6 and 'control_position_m' in frame['robot']
        sheet = remote.look_back(sheet_seconds=1.0, count=3)
        assert set(sheet['sheets']) == {'scene', 'wrist'}
        with pytest.raises(Rejected, match='unknown cameras'):
            remote.look_back(cameras=['nope'])
    finally:
        remote.close()
        server.stop()
        station.close()
    assert station.recorder is None


def test_a_recording_exports_as_an_mp4_clip_locally_and_over_http(tmp_path):
    recorder, clock = _recorder()
    for _ in range(6):
        recorder.sample()
        clock.t += 0.5
    clip = recorder.video(10.0, 'scene')
    assert clip['frames'] == 6 and clip['mp4'][4:8] == b'ftyp'
    station = make_station(recording={'fps': 20.0, 'window_s': 5.0, 'width': 32})
    server = build_server(station, 'token')
    host, port = server.start('127.0.0.1', 0)
    remote = RemoteStation(f'http://{host}:{port}', token='token').open()
    try:
        deadline = time.monotonic() + 5.0
        while station.describe()['recording']['recorded_s'] < 0.3 and time.monotonic() < deadline:
            time.sleep(0.05)
        served = remote.look_back_video(1.0, 'scene')
        assert served['frames'] >= 2 and served['mp4'][4:8] == b'ftyp'
        with pytest.raises(Rejected, match='unknown camera'):
            remote.look_back_video(1.0, 'nope')
    finally:
        remote.close()
        server.stop()
        station.close()
