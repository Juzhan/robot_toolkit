import pytest

from robot_toolkit.camera.realsense import RealSenseCamera


class _Pipeline:
    def __init__(self, failures):
        self.failures = failures

    def start(self, config):
        if self.failures:
            raise RuntimeError(self.failures.pop(0))
        return 'profile'


class _Rs:
    def __init__(self, failures):
        self.failures = list(failures)
        self.made = 0

    def pipeline(self):
        self.made += 1
        return _Pipeline(self.failures)


def test_a_busy_device_is_retried_until_the_previous_owner_lets_go(monkeypatch):
    monkeypatch.setattr('time.sleep', lambda s: None)
    busy = 'xioctl(VIDIOC_S_FMT) failed, errno=16 Last Error: Device or resource busy'
    rs = _Rs([busy, busy])
    camera = RealSenseCamera('wrist')
    camera._pipeline = rs.pipeline()
    assert camera._start_pipeline(rs, config=None) == 'profile'
    assert rs.made == 3                              # a fresh pipeline per attempt


def test_other_start_errors_are_not_retried(monkeypatch):
    monkeypatch.setattr('time.sleep', lambda s: None)
    rs = _Rs(['No device connected'])
    camera = RealSenseCamera('wrist')
    camera._pipeline = rs.pipeline()
    with pytest.raises(RuntimeError, match='No device'):
        camera._start_pipeline(rs, config=None)
