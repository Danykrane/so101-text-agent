"""Камеры: список устройств macOS и захват OpenCV/AVFoundation, отдельный процесс на камеру.

Почему процесс: камера гриппера пропадает с USB на доли секунды (журнал ядра, docs/camera_drop.md). AVFoundation
такую камеру не возвращает, а список устройств в процессе без главного цикла событий не обновляется. Новый процесс
видит все заново, а зависший просто убиваем.

Без Qt: используют и окно, и robotd. Логика захвата взята из so101_camera_monitor и упрощена.
Доступ к камере macOS выдает приложению, из которого запущен процесс (Terminal), а не Python.
"""

from __future__ import annotations

import json
import os
import platform
import select
import signal
import struct
import subprocess
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np


def list_cameras() -> list[dict]:
    """Камеры в порядке индексов OpenCV: AVFoundation-бэкенд OpenCV сортирует устройства по
    uniqueID, system_profiler дает имя и uniqueID. Пустой список, если узнать не удалось."""
    if platform.system() != "Darwin":
        return []
    try:
        out = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"], capture_output=True, text=True, timeout=10
        ).stdout
        items = json.loads(out).get("SPCameraDataType", [])
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return []
    cams = sorted(
        ({"name": c.get("_name", "?"), "uid": c.get("spcamera_unique-id", "")} for c in items),
        key=lambda c: c["uid"],
    )
    for i, c in enumerate(cams):
        c["index"] = i
        c["builtin"] = "facetime" in c["name"].lower()
    return cams


STALE_S = 1.5  # с: кадр старше не отдаем, камера зависла
LOST_S = 0.5  # с: столько нет кадров = камера пропала, открываем заново; в норме пауза до 0.06 с
OPEN_S = 8.0  # с: столько ждем первый кадр после открытия
RETRY_S = 1.0  # с: как часто искать пропавшую камеру
HEAD = struct.Struct("<HH")  # высота, ширина; дальше кадр BGR


def find_index(uid: str, cams: list[dict]) -> int | None:
    """Номер камеры по uniqueID. У USB-камеры он = место на шине + модель (последние 8 цифр): в другом порту хаба место
    другое, тогда берем камеру той же модели, если она одна."""
    same = [c["index"] for c in cams if c["uid"] == uid]
    if not same and uid.startswith("0x"):
        same = [c["index"] for c in cams if c["uid"].startswith("0x") and c["uid"][-8:] == uid[-8:]]
    return same[0] if len(same) == 1 else None


class Grabber(threading.Thread):
    """Захват одной камеры. Последний кадр (BGR) и FPS читаются из любого потока.
    uid: пропавшая камера откроется снова сама, под любым номером и в любом порту. drops: сколько раз пропадала."""

    def __init__(self, index: int, uid: str = "", on_log=None):
        super().__init__(name=f"camera-{index}", daemon=True)
        self.index, self.uid = index, uid
        self.on_log = on_log or (lambda msg: None)
        self.at = 0.0  # time.monotonic() последнего кадра
        self.fps = 0.0
        self.drops = 0
        self.error = ""
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._lock = threading.Lock()
        self._halt = threading.Event()

    def stop(self, timeout: float = 3.0) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(timeout)

    def latest(self) -> tuple[int, np.ndarray | None]:
        """(номер кадра, кадр BGR); номер растет с каждым новым кадром."""
        with self._lock:
            return self._seq, self._frame

    def jpeg(self, width: int | None = None, quality: int = 85) -> bytes | None:
        _, frame = self.latest()
        if frame is None or time.monotonic() - self.at > STALE_S:
            return None
        if width and frame.shape[1] > width:
            frame = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def run(self) -> None:
        index = self.index
        while True:
            self._capture(index)
            if self._halt.is_set():
                return
            self.fps = 0.0
            if not self.at:
                self.error = f"камера #{self.index} не открылась (индекс, доступ к камере у Terminal, занята?)"
            elif not self.error:
                self.drops += 1
                self.error = f"камера #{self.index} пропала с USB, открываю заново"
                self.on_log(f"Камера #{self.index} пропала с USB, открываю заново")
            if not self.uid:  # без uid номер мог достаться другой камере
                return
            while (index := find_index(self.uid, list_cameras())) is None:
                if self._halt.wait(RETRY_S):
                    return
            if self._halt.wait(0.1 if self.at else 5 * RETRY_S):
                return

    def _spawn(self, index: int) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, os.path.abspath(__file__), str(index)], stdout=subprocess.PIPE, bufsize=0)

    def _capture(self, index: int) -> None:
        """Читать кадры процесса захвата, пока они идут."""
        child = self._spawn(index)
        fd, limit = child.stdout.fileno(), OPEN_S
        times: deque[float] = deque(maxlen=30)

        def read(n: int) -> bytearray | None:
            buf, got = bytearray(n), 0
            end = time.monotonic() + limit
            while got < n:
                if self._halt.is_set() or time.monotonic() > end:
                    return None
                if select.select([fd], [], [], 0.1)[0]:
                    k = os.readv(fd, [memoryview(buf)[got:]])
                    if not k:
                        return None
                    got += k
            return buf

        try:
            while (head := read(HEAD.size)) is not None:
                h, w = HEAD.unpack(head)
                if (data := read(h * w * 3)) is None:
                    return
                limit, now = LOST_S, time.monotonic()
                if self.error and self.at:
                    self.on_log(f"Камера #{self.index} снова работает, кадров не было {now - self.at:.1f} с")
                self.error, self.at = "", now
                times.append(now)
                if len(times) > 1:
                    self.fps = (len(times) - 1) / (times[-1] - times[0])
                with self._lock:
                    self._frame, self._seq = np.frombuffer(data, np.uint8).reshape(h, w, 3), self._seq + 1
        finally:
            child.kill()
            child.stdout.close()
            child.wait()


def grab(index: int) -> None:
    """Процесс захвата: кадры в stdout. Кадров нет или читать некому = выход."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C в Terminal приходит всей группе, закрывает нас Grabber
    out = os.dup(1)
    os.dup2(2, 1)  # чужая печать не должна попасть между кадрами
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY)
    while cap.isOpened():
        ok, bgr = cap.read()
        if not ok or bgr is None:  # AVFoundation ждет кадр 1 с
            return
        data = memoryview(HEAD.pack(*bgr.shape[:2]) + bgr.tobytes())
        try:
            while data:
                data = data[os.write(out, data):]
        except BrokenPipeError:
            return


if __name__ == "__main__":
    grab(int(sys.argv[1]))
