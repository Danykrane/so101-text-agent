"""Камера, пропавшая на ходу: старый кадр не отдаем, вернулась = открылась сама, в том числе в другом порту хаба.
Процессы захвата настоящие, вместо камеры кадры шлет скрипт."""
import subprocess
import sys
import time

import cameras

FEED = """
import os, struct, sys, time
n = int(sys.argv[1])
while n:
    os.write(1, struct.pack("<HH", 4, 4) + bytes(48)); time.sleep(0.01); n -= 1
time.sleep(60 if sys.argv[2] == "hang" else 0)
"""
PORT2, PORT4, OTHER = "0x1120000012345678", "0x1140000012345678", "0x1110000012340000"


def wait(pred, seconds=8.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not pred():
        time.sleep(0.01)
    return pred()


def test_usb_uid_changes_with_the_port():
    cams = [{"index": 0, "uid": OTHER}, {"index": 1, "uid": PORT4}]
    assert cameras.find_index(PORT4, cams) == 1
    assert cameras.find_index(PORT2, cams) == 1
    assert cameras.find_index(PORT2, cams[:1]) is None
    assert cameras.find_index(PORT2, cams + [{"index": 2, "uid": "0x1130000012345678"}]) is None  # две одинаковых: не гадаем


def test_lost_camera_gives_no_old_frame_and_comes_back(monkeypatch):
    for name, value in (("STALE_S", 0.4), ("LOST_S", 0.3), ("RETRY_S", 0.05)):
        monkeypatch.setattr(cameras, name, value)
    plugged, opened, log = [], [], []
    monkeypatch.setattr(cameras, "list_cameras", lambda: list(plugged))
    plan = iter([("30", "hang"), ("30", "exit"), ("-1", "")])  # зависла, процесс умер, работает

    def spawn(self, index):
        opened.append(index)
        return subprocess.Popen([sys.executable, "-c", FEED, *next(plan)], stdout=subprocess.PIPE, bufsize=0)

    monkeypatch.setattr(cameras.Grabber, "_spawn", spawn)
    g = cameras.Grabber(0, PORT2, log.append)
    g.start()
    try:
        assert wait(lambda: g.jpeg() is not None)
        assert wait(lambda: g.jpeg() is None and g.error)
        plugged.append({"index": 3, "uid": PORT4})
        assert wait(lambda: len(opened) == 3 and g.jpeg() is not None and not g.error)
        assert opened == [0, 3, 3] and g.drops == 2 and len(log) == 4
    finally:
        g.stop()
    assert not g.is_alive()


def test_capture_process_dies_with_its_reader():
    """robotd убит: процесс захвата не остается держать камеру."""
    code = "import sys, numpy as np, cameras\nclass C:\n isOpened = lambda s: True\n read = lambda s: (True, np.zeros((480, 640, 3), np.uint8))\ncameras.cv2.VideoCapture = lambda *a: C()\ncameras.grab(0)"
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    assert p.stdout.read(4)
    p.stdout.close()
    assert p.wait(5) == 0
