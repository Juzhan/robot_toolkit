import os
import threading

import numpy as np

from robot_toolkit.camera.base import ThreadedCamera
from robot_toolkit.camera.shm import FrameReader, FrameRing


def ring_name():
    return f'rtk_test_{os.getpid()}_{threading.get_ident() % 10000}'


def test_reader_gets_the_newest_whole_frame_and_its_capture_time():
    ring = FrameRing(ring_name(), 4, 6, slots=3)
    reader = FrameReader(ring.name)
    try:
        assert reader.latest() is None and reader.shape == (4, 6, 3)
        for value in range(1, 6):           # wraps the 3-slot ring
            ring.write(np.full((4, 6, 3), value, np.uint8),
                       {'frame_number': 100 + value, 'capture_t': 10. + value, 'host_time': 20.})
        image, meta = reader.latest()
        assert np.all(image == 5) and meta == {'seq': 5, 'frame_number': 105, 'capture_t': 15.,
                                               'host_time': 20.}
        assert reader.latest(newer_than=5) is None
        image[...] = 0                      # a copy, not a view of the shared block
        assert np.all(reader.latest()[0] == 5)
        assert not ring.write(np.zeros((2, 2, 3), np.uint8)) and ring.skipped == 1
    finally:
        reader.close()
        ring.close()


def test_torn_slot_is_never_returned():
    ring = FrameRing(ring_name(), 2, 2, slots=2)
    reader = FrameReader(ring.name)
    try:
        ring.write(np.ones((2, 2, 3), np.uint8))
        meta, _ = ring._views(2 % ring.slots)
        meta[0] = 2                         # writer started seq 2 in its slot but not finished
        ring._header[6] = 2
        assert reader.latest() is None
    finally:
        reader.close()
        ring.close()


def test_camera_sinks_receive_frames_and_a_failing_sink_is_contained():
    camera = ThreadedCamera('wrist')
    seen = []
    camera.sinks += [lambda rgb, meta: seen.append(meta['frame_number']),
                     lambda rgb, meta: 1 / 0]
    camera._publish(np.zeros((2, 2, 3), np.uint8), None, {'frame_number': 7})
    assert seen == [7] and 'ZeroDivisionError' in camera.sink_error
    assert camera.read().rgb is not None


def test_station_mirrors_cameras_into_shared_memory():
    from .station_support import make_station

    station = make_station()
    camera = station.cameras['wrist']
    camera.sinks = []                       # MockCamera has no publisher thread; act as one
    try:
        channels = station._open_image_channels(ring_name())
        assert list(channels) == ['wrist']
        reader = FrameReader(channels['wrist']['name'])
        try:
            for sink in camera.sinks:
                sink(np.full((camera.height, camera.width, 3), 9, np.uint8),
                     {'frame_number': 3, 'capture_t': 1.5})
            image, meta = reader.latest()
            assert np.all(image == 9) and meta['capture_t'] == 1.5
        finally:
            reader.close()
    finally:
        station.close()
    assert station.image_channels() == {} and camera.sinks == []


def test_uint16_single_channel_ring_round_trip_and_attach_writer():
    ring = FrameRing(ring_name(), 3, 5, channels=1, slots=3, dtype=np.uint16)
    reader = FrameReader(ring.name)
    writer = None
    try:
        assert reader.shape == (3, 5) and reader.dtype == np.uint16 and reader.channels == 1
        image = np.arange(15, dtype=np.uint16).reshape(3, 5) * 100
        assert ring.write(image, {'frame_number': 4, 'capture_t': 1.25})   # 2-D accepted
        assert ring.write(image[:, :, None], {'frame_number': 5})          # (H, W, 1) accepted
        got, meta = reader.latest()
        assert got.dtype == np.uint16 and got.shape == (3, 5) and np.array_equal(got, image)
        assert meta['frame_number'] == 5 and meta['seq'] == 2
        writer = FrameRing.attach(ring.name)                               # joins at latest_seq
        assert writer.write(image + 1, {'frame_number': 9})
        got, meta = reader.latest(newer_than=2)
        assert meta['frame_number'] == 9 and np.array_equal(got, image + 1)
        assert not ring.write(np.zeros((3, 5), np.uint8))                  # dtype mismatch
        assert not ring.write(np.zeros((4, 5), np.uint16))                 # shape mismatch
        assert ring.skipped == 2
        writer.close()
        writer = None
        probe = FrameReader(ring.name)
        try:
            assert probe.latest(newer_than=2)[1]['frame_number'] == 9  # attach close kept the block
        finally:
            probe.close()
    finally:
        if writer is not None:
            writer.close()
        reader.close()
        ring.close()


def test_uint8_ring_header_dtype_code_is_zero_and_uint8_round_trip():
    ring = FrameRing(ring_name(), 2, 3, slots=2)
    reader = FrameReader(ring.name)
    try:
        assert int(ring._header[7]) == 0 and reader.dtype == np.uint8
        assert ring.describe()['dtype'] == 'uint8'
        ring.write(np.full((2, 3, 3), 7, np.uint8))
        image, _ = reader.latest()
        assert image.dtype == np.uint8 and np.all(image == 7)
        assert not ring.write(np.zeros((2, 3), np.uint16))
        assert ring.skipped == 1
    finally:
        reader.close()
        ring.close()


def test_station_depth_channels_and_aligner_lifecycle():
    from .station_support import make_station

    station = make_station()
    camera = station.cameras['scene']                    # MockCamera depth=True
    camera.sinks = []
    camera.depth_calibration = {
        'K_depth': [[20., 0., 3.5], [0., 20., 2.5], [0., 0., 1.]],
        'K_color': [[20., 0., 3.5], [0., 20., 2.5], [0., 0., 1.]],
        'T_color_depth': np.eye(4).tolist(),
        'depth_scale': 0.001,
        'depth_size': [8, 6], 'color_size': [8, 6],
        'distortion_color': [0.] * 5, 'distortion_depth': [0.] * 5,
    }
    channels = station._open_image_channels(ring_name())
    process = None
    readers = []
    try:
        assert {'scene', 'scene_depth', 'scene_depth_raw'} <= set(channels)
        assert channels['scene_depth']['units'] == 'mm'
        assert channels['scene_depth']['aligned_to'] == 'color'
        assert channels['scene_depth']['shape'] == [6, 8] and channels['scene_depth']['dtype'] == 'uint16'
        assert channels['scene_depth_raw']['aligned_to'] == 'depth'
        assert channels['scene_depth_raw']['calibration'] == camera.depth_calibration
        assert channels['scene_depth']['alive'] is True
        process = station._depth_aligners['scene'][0]
        raw = np.full((6, 8), 1234, np.uint16)
        for sink in camera.depth_sinks:
            sink(raw, {'frame_number': 5, 'capture_t': 3.5})
        aligned_reader = FrameReader(channels['scene_depth']['name'])
        readers.append(aligned_reader)
        frame = aligned_reader.wait(0, timeout=10.0)
        assert frame is not None
        image, meta = frame
        assert image.dtype == np.uint16 and np.all(image == 1234)
        assert meta['frame_number'] == 5 and meta['capture_t'] == 3.5
    finally:
        station._close_image_channels()
        for reader in readers:
            reader.close()
        if process is not None and process.is_alive():
            process.terminate()
            process.join(timeout=2.0)
    assert station.image_channels() == {} and camera.depth_sinks == []
    assert process is not None and not process.is_alive()
    station.close()



def test_a_reader_process_exiting_does_not_unlink_the_ring():
    """An independent reader process (its own resource tracker, e.g. a policy runner) exits."""
    import subprocess
    import sys
    from pathlib import Path

    ring = FrameRing(ring_name() + '_keep', 2, 3)
    try:
        ring.write(np.ones((2, 3, 3), np.uint8))
        root = str(Path(__file__).resolve().parents[2])
        code = ("import sys; sys.path.insert(0, %r)\n"
                "from robot_toolkit.camera.shm import FrameReader\n"
                "r = FrameReader(%r); assert r.latest() is not None; r.close()\n") % (root, ring.name)
        subprocess.run([sys.executable, '-c', code], check=True, timeout=60)
        reader = FrameReader(ring.name)       # still there after the other process's tracker exited
        assert np.all(reader.latest()[0] == 1)
        reader.close()
    finally:
        ring.close()
