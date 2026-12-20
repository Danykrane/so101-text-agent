"""RemoteDriver: клиент robotd с тем же API, что у RobotDriver, плюс teleop и камера через robotd.

Окно в режиме «robotd» смотрит на робота и управляет им, пока порт держит robotd. Так окно,
robotctl и Claude (MCP) работают с одним роботом одновременно. Без Qt.

Каналы:
- UDP 127.0.0.1:8766, 60 Гц: состояние и teleop (скорость EE). Пакет уходит сразу при нажатии
  клавиши, ответ robotd = состояние. Отдельный поток, HTTP его не задерживает.
- HTTP 127.0.0.1:8765: редкие команды (момент, цель суставов, скорость, стоп), лог, диагностика.
Закрытие клиента не трогает ни момент, ни robotd.
"""

from __future__ import annotations

import http.client
import json
import queue
import socket
import threading
import time
import urllib.error
import urllib.request
from collections import deque

import cv2
import numpy as np

from driver import Diagnostics, RobotState
from kinematics import JOINTS
from safety import Limits

URL = "http://127.0.0.1:8765"
UDP = ("127.0.0.1", 8766)
ZERO_REPEAT = 3  # после отпускания клавиш нулевая скорость уходит несколько раз: UDP может потерять пакет


def robotd_alive(url: str = URL, timeout: float = 0.3) -> bool:
    """Запущен ли robotd (тогда порт робота занят им и окно подключается через него)."""
    try:
        with urllib.request.urlopen(url + "/state", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _arr(values) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


class RemoteDriver:
    mode = "remote"
    hz = 60.0

    def __init__(self, url: str = URL, udp=UDP, on_state=None, on_log=None, on_diag=None):
        self.port, self.udp = url, udp
        self.on_state = on_state or (lambda s: None)
        self.on_log = on_log or (lambda m: None)
        self.on_diag = on_diag or (lambda d: None)
        self.speed_arm, self.speed_gripper = 20.0, 40.0
        self.state: RobotState | None = None
        self.latency: dict[str, float] = {}  # от robotd: мс от нажатия до приема, цели, записи, движения
        self.rtt_ms = float("nan")  # UDP туда-обратно
        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._v = np.zeros(5)
        self._grip: float | None = None
        self._t_key: float | None = None
        self._zero_left = 0
        self._threads: list[threading.Thread] = []
        self._limits: Limits | None = None
        self.path_id: int | None = None  # своя траектория: UDP-пакеты подтверждают robotd, что клиент жив (lease)

    # --- API как у RobotDriver ---

    def start(self) -> None:
        self._threads = [threading.Thread(target=self._run_udp, name="remote-udp", daemon=True),
                         threading.Thread(target=self._run_http, name="remote-http", daemon=True)]
        for t in self._threads:
            t.start()

    def close(self, release: bool = False, timeout: float = 3.0) -> None:
        self._stop.set()
        self._wake.set()
        for t in self._threads:
            t.join(timeout)

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def jog(self, delta) -> None:
        joints = {n: float(d) for n, d in zip(JOINTS, delta) if d}
        if joints:
            self._q.put(("/move", {"joints": joints, "relative": True, "wait": False}))

    def set_target(self, target) -> None:
        joints = {n: float(v) for n, v in zip(JOINTS, target) if not np.isnan(v)}
        if joints:
            self._q.put(("/move", {"joints": joints, "wait": False}))

    def hold(self, quiet: bool = False) -> None:
        self.teleop(np.zeros(5))
        threading.Thread(target=self._post, args=("/stop", {}), daemon=True).start()  # мимо очереди, не блокируя окно

    def enable_torque(self) -> None:
        self._q.put(("/torque", {"on": True}))

    def disable_torque(self) -> None:
        self._q.put(("/torque", {"on": False}))

    def set_speed(self, arm_deg_s: float, gripper_pct_s: float) -> None:
        self._q.put(("/speed", {"arm": arm_deg_s, "gripper": gripper_pct_s}))

    def teleop(self, v, grip: float | None = None, t_key: float | None = None) -> None:
        """Скорость EE [vx, vy, vz мм/с, vpitch, vroll °/с]; уходит в robotd сразу и потом 60 Гц."""
        with self._lock:
            v = np.asarray(v, dtype=float)[:5]
            if np.any(self._v) and not np.any(v):
                self._zero_left = ZERO_REPEAT
            self._v = v.copy()
            if grip is not None:
                self._grip = float(grip)
            if t_key is not None:
                self._t_key = float(t_key)
        self._wake.set()

    # --- HTTP: редкие команды и лог ---

    def call(self, path: str, body: dict | None = None, timeout: float = 2.0) -> dict:
        """Запрос с ответом (для агента). Отказ robotd или обрыв связи → RuntimeError с понятным текстом."""
        try:
            return self._req(path, body, timeout)
        except urllib.error.HTTPError as e:
            raise RuntimeError(json.loads(e.read() or b"{}").get("error", str(e))) from e
        except (OSError, ValueError) as e:
            raise RuntimeError(f"robotd не отвечает: {e}") from e

    def follow(self, points, scale=None, speed: float | None = None, lease: float = 0.5) -> dict:
        """Траектория без остановок в точках, см. POST /trajectory. Пока клиент жив, она идет; пропал = удержание."""
        points = [[None if np.isnan(v) else round(float(v), 3) for v in p] for p in points]
        out = self.call("/trajectory", {"points": points, "scale": None if scale is None else list(map(float, scale)),
                                        "speed": speed, "lease": lease})
        self.path_id = out["id"]
        return out

    def frame(self, index: int, width: int = 960) -> tuple[np.ndarray, float, np.ndarray]:
        """(кадр BGR, время кадра, поза руки в этот момент)."""
        try:
            with urllib.request.urlopen(f"{self.port}/camera/{index}.jpg?w={width}", timeout=1.0) as r:
                data, t, q = r.read(), float(r.headers["X-Time"]), r.headers["X-Q"]
        except (OSError, TypeError, ValueError) as e:
            raise RuntimeError(f"камера {index}: {e}") from e
        return (cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), t,
                np.array([float(v) for v in q.split(",")]))

    def _req(self, path: str, body: dict | None = None, timeout: float = 2.0):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.port + path, data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def _post(self, path: str, body: dict) -> None:
        try:
            self._req(path, body, timeout=5.0)
        except urllib.error.HTTPError as e:
            self.on_log("robotd: " + json.loads(e.read() or b"{}").get("error", str(e)))
        except (urllib.error.URLError, OSError) as e:
            self.on_log(f"robotd не отвечает: {e}")

    def _run_http(self) -> None:
        try:
            d = self._req("/diag")
            self.on_diag(Diagnostics(f"robotd {d.get('port', '')}", bool(d.get("ok")), d.get("message", ""), d.get("rows", [])))
            self.on_log(f"robotd {self.port}: подключено, {d.get('message', '')}")
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.on_log(f"robotd не отвечает на {self.port}: {e}. Запустите ./robotd.command")
            self._stop.set()
            return
        seen: list[str] = []
        next_log = 0.0
        while not self._stop.is_set():
            try:
                path, body = self._q.get(timeout=0.1)
                self._post(path, body)
            except queue.Empty:
                pass
            if time.monotonic() >= next_log:  # лог robotd в окно, 2 Гц
                next_log = time.monotonic() + 0.5
                try:
                    lines = self._req("/log?n=20")["log"]
                    for ln in (ln for ln in lines if ln not in seen):
                        self.on_log("robotd: " + ln.split("  ", 1)[-1])
                    seen = lines
                except (urllib.error.URLError, OSError, ValueError, KeyError):
                    pass

    # --- UDP: состояние и teleop ---

    def _to_state(self, s: dict) -> RobotState:
        lower, upper = _arr(s["limits"]["lower"]), _arr(s["limits"]["upper"])
        if self._limits is None or not (np.array_equal(self._limits.lower, lower) and np.array_equal(self._limits.upper, upper)):
            self._limits = Limits(lower, upper)  # тот же объект, пока лимиты не менялись: окно не пересобирает слайдеры
        self.speed_arm, self.speed_gripper = s["speed"]["arm"], s["speed"]["gripper"]
        return RobotState(
            t=s["t"], mode="remote", connected=bool(s["connected"] and s.get("running", True)),
            torque=np.array(s["torque"], bool), present=_arr(s["present"]), command=_arr(s["command"]),
            target=_arr(s["target"]), limits=self._limits, load=_arr(s["load"]), temperature=_arr(s["temperature"]),
            voltage=float(s["voltage"] if s["voltage"] is not None else np.nan), loop_hz=float(s["loop_hz"] or 0),
            error=s.get("error", ""), bias=_arr(s.get("bias", [0.0] * 6)), t_write=float(s.get("t_write", 0.0)), path=s.get("path") or {},
        )

    def _packet(self, seq: int) -> dict:
        with self._lock:
            v, grip, t_key = self._v.copy(), self._grip, self._t_key
            self._grip = self._t_key = None
            send_zero = self._zero_left > 0
            if send_zero and not np.any(v):
                self._zero_left -= 1
        if np.any(v) or grip is not None or send_zero:
            return {"type": "teleop", "seq": seq, "v": v.tolist(), "grip": grip, "t_key": t_key}
        return {"type": "state", "seq": seq, "path": self.path_id}

    def _run_udp(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(self.udp)
        sock.settimeout(0.1)
        period, seq, fails = 1.0 / self.hz, 0, 0
        rtts: deque[float] = deque(maxlen=30)
        while not self._stop.is_set():
            t0 = time.monotonic()
            seq += 1
            reply = None
            try:
                t_send = time.time()
                sock.send(json.dumps(self._packet(seq)).encode())
                while reply is None:
                    r = json.loads(sock.recv(65535))
                    if r.get("seq") == seq:  # старые ответы (после потерь) пропускаем
                        reply = r
                rtts.append((time.time() - t_send) * 1000)
                self.rtt_ms = float(np.median(rtts))
                if reply.get("error"):
                    self.on_log("robotd: " + reply["error"])
                else:
                    self.latency = reply.get("latency") or self.latency
                    self.state = self._to_state(reply)
                    self.on_state(self.state)
                if fails >= 10:
                    self.on_log("robotd снова на связи")
                fails = 0
            except (OSError, ValueError, KeyError) as e:  # timeout, robotd не запущен (ICMP refused), мусор
                fails += 1
                if fails == 1:
                    self.on_log(f"robotd не отвечает по UDP ({e or 'таймаут'}), жду: перезапуск robotd подхватится сам")
                if fails == 10 and self.state is not None:
                    self.on_state(self._offline(self.state))
            self._wake.wait(max(0.0, period - (time.monotonic() - t0)))
            self._wake.clear()
        sock.close()
        if self.state is not None:
            self.state = self._offline(self.state)
            self.on_state(self.state)

    @staticmethod
    def _offline(s: RobotState) -> RobotState:
        return RobotState(s.t, s.mode, False, s.torque, s.present, s.command, s.target, s.limits,
                          s.load, s.temperature, s.voltage, 0.0, s.error, s.bias, s.t_write, s.path)


class HttpGrabber(threading.Thread):
    """Кадры камеры, которую держит robotd: тот же API, что у cameras.Grabber (latest, fps, error, stop)."""

    def __init__(self, index: int, url: str = URL, width: int = 640, hz: float = 25.0):
        super().__init__(name=f"robotd-camera-{index}", daemon=True)
        self.index, self.width, self.period = index, width, 1.0 / hz
        self.host, self.http_port = url.removeprefix("http://").split(":")
        self.fps, self.error = 0.0, ""
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._lock = threading.Lock()
        self._halt = threading.Event()

    def stop(self, timeout: float = 2.0) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(timeout)

    def latest(self):
        with self._lock:
            return self._seq, self._frame

    def run(self) -> None:
        conn = http.client.HTTPConnection(self.host, int(self.http_port), timeout=2.0)  # keep-alive
        times: deque[float] = deque(maxlen=20)
        fails = 0
        while not self._halt.is_set():
            t0 = time.monotonic()
            try:
                conn.request("GET", f"/camera/{self.index}.jpg?w={self.width}")
                r = conn.getresponse()
                data = r.read()
                if r.status != 200:
                    raise RuntimeError(json.loads(data or b"{}").get("error", f"HTTP {r.status}"))
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                with self._lock:
                    self._frame, self._seq = frame, self._seq + 1
                times.append(time.monotonic())
                if len(times) > 1:
                    self.fps = (len(times) - 1) / (times[-1] - times[0])
                fails = 0
            except (OSError, RuntimeError, http.client.HTTPException) as e:
                fails += 1
                conn.close()
                if fails > 20:
                    self.error = f"камера {self.index} через robotd: {e}"
                    return
            self._halt.wait(max(0.0, self.period - (time.monotonic() - t0)))
        conn.close()
