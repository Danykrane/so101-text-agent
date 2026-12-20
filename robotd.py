#!/usr/bin/env python3
"""robotd: держит порт SO-101 и камеры, принимает команды по HTTP на 127.0.0.1:8765.

Клиенты: robotctl.py (CLI), robot_mcp.py (MCP для Claude), окно app.py в режиме «robotd».
Правила те же, что в driver.py: подключение только читает, момент включается только командой
(Goal = Present, потом Torque_Enable), цель клипуется по лимитам, скорость ограничена.
При выходе (Ctrl+C, закрытие окна Terminal, /shutdown) момент не трогается, если не попросить release.

Запускать из Terminal (`./robotd.command`): доступ к камере macOS выдает приложению-родителю.

API, JSON:
  GET  /state                  суставы, момент, телеметрия, поза EE
  GET  /diag                   диагностика моторов при подключении
  GET  /log?n=50               последние сообщения
  GET  /cameras                список камер
  GET  /camera/<i>.jpg?w=640   снимок камеры; заголовки X-Time (время кадра) и X-Q (поза руки в этот момент)
  POST /torque     {"on": true}
  POST /stop                   цель = текущая позиция, удержание
  POST /move       {"joints": {"elbow_flex": 10}, "relative": false, "wait": true, "timeout": 20}
                   {"pose": "rest"} = поза покоя (config/rest_pose.json, пишется при подключении без момента)
  POST /cartesian  {"dx": мм, "dy": мм, "dz": мм, "dpitch": °, "droll": °, "wait": true}
                   или абсолютно {"x": мм, "y": мм, "z": мм, "pitch": °, "roll": °}
  POST /speed      {"arm": °/с, "gripper": %/с}
  POST /trajectory {"points": [[5 суставов °, гриппер % | null], ...], "scale": [доля скорости, ...] | null,
                    "speed": °/с | null, "lease": с | null} → {"id", "duration"} сразу, без ожидания.
                   Проходит точки без остановок, подменяет текущую траекторию на лету. Ход: state.path.
                   lease: клиент должен напоминать о себе (UDP {"type": "state", "path": id} или
                   GET /state?path=id), иначе удержание. Потолок скорости = /speed, "speed" только снижает.
  GET/POST /sim    только с --scene: сцена с предметами и помехи, см. agent/sim.py
  POST /shutdown   {"release": false}

Быстрый канал окна, UDP 127.0.0.1:8766 (JSON в датаграмме, ответ = состояние как /state + seq, t_rx):
  {"type": "teleop", "seq": n, "v": [vx, vy, vz мм/с, vpitch, vroll °/с], "grip": % | null, "t_key": time.time() | null}
  {"type": "state", "seq": n}
Teleop (teleop.py): скорость EE → IK на 100 Гц, отпускание = стоп, нет пакетов 200 мс = стоп.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from cameras import STALE_S, Grabber, list_cameras
from driver import FeetechDriver, SimDriver, find_ports
from kinematics import HERE, JOINTS, JointMap, Robot, plan_cartesian
from safety import Limits, roll_out
from teleop import Teleop

HOST, PORT, UDP_PORT = "127.0.0.1", 8765, 8766
REST_PATH = HERE / "config" / "rest_pose.json"  # сложенная поза: робот лежит без момента
ALIASES = {
    "pan": "shoulder_pan", "lift": "shoulder_lift", "shoulder": "shoulder_lift", "elbow": "elbow_flex",
    "wrist": "wrist_flex", "flex": "wrist_flex", "roll": "wrist_roll", "grip": "gripper",
}
TOLERANCE = np.array([1.0] * 5 + [3.0])  # «дошел»: ° и %; провисание под весом снимает I-контур драйвера
STALL_S = 1.5  # команда дошла до цели, а ошибка не уменьшается столько секунд = упор или предмет


class Busy(Exception):
    """Команду нельзя выполнить сейчас (момент выключен, нет связи): HTTP 409."""


def _num(x, nd=2):
    x = float(x)
    return None if math.isnan(x) else round(x, nd)


def _arr(a, nd=2):
    return [_num(v, nd) for v in np.asarray(a, dtype=float)]


class StampedGrabber(Grabber):
    """Grabber, который помнит время последнего кадра: номер кадра меняется ровно при его приходе."""

    t = 0.0

    @property
    def _seq(self) -> int:
        return self.__dict__.get("seq", 0)

    @_seq.setter
    def _seq(self, value: int) -> None:
        self.__dict__["seq"] = value
        self.t = time.time()


def pick_cameras(spec: str, cams: list[dict]) -> list[int]:
    """«0,FaceTime» → индексы: число или часть имени. Имена надежнее: индексы меняются, когда виден iPhone."""
    out = []
    for item in (x.strip() for x in spec.split(",") if x.strip()):
        found = [int(item)] if item.isdigit() else [c["index"] for c in cams if item.lower() in c["name"].lower()]
        if not found:
            raise ValueError(f"нет камеры {item!r}; есть {', '.join(c['name'] for c in cams) or 'ни одной'}")
        out += found
    return list(dict.fromkeys(out))


class Robotd:
    def __init__(self, sim: bool, port: str | None, cams: list[int], z_min_mm: float, hz: float | None = None,
                 scene=None):
        self.robot, self.jmap = Robot(), JointMap.load()
        self.logs: deque[str] = deque(maxlen=500)
        self.diag = None
        self.z_min = z_min_mm / 1000.0
        self.motion = threading.Lock()  # одна команда движения за раз
        urdf_limits = Limits(*self.jmap.motor_limits(self.robot))
        cb = dict(on_log=self.log, on_diag=self._on_diag)
        self.scene = scene  # agent.sim.Scene: предметы для проверки агента без железа
        self.history: deque = deque(maxlen=300)  # (t, present): поза руки в момент кадра
        cb["on_state"] = lambda s: self.history.append((s.t, s.present)) if s.connected else None
        if scene is not None:
            self.driver = scene.make_driver(urdf_limits, **cb)
        else:
            self.driver = SimDriver(urdf_limits, **cb) if sim else FeetechDriver(port, urdf_limits, **cb)
        if hz:
            self.driver.hz = float(hz)
        self.teleop = Teleop(self.driver, self.robot, self.jmap, z_min_m=self.z_min, on_log=self.log)
        self.port = "sim" if sim else port
        self.camera_list = list_cameras()
        self.grabbers: dict[int, Grabber] = {
            i: StampedGrabber(i, next((c["uid"] for c in self.camera_list if c["index"] == i), ""), self.log) for i in cams}

    # --- служебное ---

    def log(self, msg: str) -> None:
        line = f"{datetime.now():%H:%M:%S}  {msg}"
        self.logs.append(line)
        print(line, flush=True)

    def _on_diag(self, d) -> None:
        self.diag = d

    def start(self) -> None:
        names = ", ".join(f"{c['index']}={c['name']}" for c in self.camera_list)
        self.log(f"Камеры: {names or 'нет'}, открываю {sorted(self.grabbers) or 'ни одной'}")
        for g in self.grabbers.values():
            g.start()
        self.driver.start()
        end = time.time() + 15
        while time.time() < end and self.driver.state is None:
            time.sleep(0.05)
        self.teleop.start()
        s = self.driver.state
        if s is not None and s.connected and s.mode == "real" and not s.torque.any():
            pose = {n: round(float(v), 1) for n, v in zip(JOINTS, s.present)}
            REST_PATH.write_text(json.dumps(pose, indent=1) + "\n", encoding="utf-8")
            self.log(f"Поза покоя записана в {REST_PATH.name}: {list(pose.values())}")

    def rest_pose(self) -> np.ndarray:
        if not REST_PATH.exists():
            raise Busy("позы покоя нет: она записывается, когда robotd подключается к роботу без момента")
        data = json.loads(REST_PATH.read_text(encoding="utf-8"))
        return np.array([float(data[n]) for n in JOINTS])

    def close(self, release: bool = False) -> None:
        self.teleop.stop()
        self.driver.close(release=release)
        for g in self.grabbers.values():
            g.stop()

    @property
    def state(self):
        return self.driver.state

    def _ready(self):
        s = self.state
        if not (self.driver.running and s and s.connected):
            raise Busy("робот не подключен")
        if not s.torque_on:
            raise Busy("момент выключен: сначала POST /torque {\"on\": true}")
        return s

    def _pose(self, q_motor) -> dict:
        p = self.robot.task(self.jmap.to_urdf(q_motor)[:5])
        return {"x": _num(p[0] * 1000, 1), "y": _num(p[1] * 1000, 1), "z": _num(p[2] * 1000, 1),
                "pitch": _num(math.degrees(p[3]), 1), "roll": _num(math.degrees(p[4]), 1)}

    # --- ответы ---

    def state_json(self) -> dict:
        s = self.state
        if s is None:
            return {"connected": False, "port": self.port}
        return {
            "t": s.t, "mode": s.mode, "port": self.port, "connected": s.connected, "running": self.driver.running,
            "torque_on": s.torque_on, "torque": [bool(v) for v in s.torque], "joints": list(JOINTS),
            "present": _arr(s.present), "target": _arr(s.target), "command": _arr(s.command),
            "limits": {"lower": _arr(s.limits.lower), "upper": _arr(s.limits.upper)},
            "load": _arr(s.load, 0), "temperature": _arr(s.temperature, 0), "voltage": _num(s.voltage, 1),
            "loop_hz": _num(s.loop_hz, 1), "error": s.error, "bias": _arr(s.bias),
            "path": s.path, "t_write": s.t_write, "teleop": self.teleop.active, "latency": self.teleop.latency, "speed": {"arm": self.driver.speed_arm, "gripper": self.driver.speed_gripper},
            "ee": self._pose(s.present), "ee_target": self._pose(s.target),
        }

    def diag_json(self) -> dict:
        d = self.diag
        if d is None:
            return {}
        rows = [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in d.rows]
        return {"port": d.port, "ok": d.ok, "message": d.message, "rows": rows}

    # --- команды ---

    def torque(self, on: bool) -> dict:
        s = self.state
        if not (self.driver.running and s and s.connected):
            raise Busy("робот не подключен")
        t0 = time.time()
        self.driver.enable_torque() if on else self.driver.disable_torque()
        self._wait_tick(t0)
        return self.state_json()

    def stop(self) -> dict:
        t0 = time.time()
        self.teleop.command(np.zeros(5))  # СТОП прерывает и teleop
        self.driver.hold()
        self._wait_tick(t0)
        return self.state_json()

    def speed(self, arm: float | None, gripper: float | None) -> dict:
        arm = float(np.clip(arm if arm is not None else self.driver.speed_arm, 1, 60))
        gripper = float(np.clip(gripper if gripper is not None else 2 * arm, 2, 120))
        t0 = time.time()
        self.driver.set_speed(arm, gripper)
        self._wait_tick(t0)
        return {"arm": arm, "gripper": gripper}

    def move(self, body: dict) -> dict:
        s = self._ready()
        if body.get("pose"):
            if body["pose"] != "rest":
                raise ValueError(f"неизвестная поза {body['pose']!r}; есть rest")
            goal = self.rest_pose()
        else:
            joints = body.get("joints") or {}
            goal = np.full(6, np.nan)
            for name, value in joints.items():
                name = ALIASES.get(name, name)
                if name not in JOINTS:
                    raise ValueError(f"неизвестный сустав {name!r}; есть {', '.join(JOINTS)}")
                i = JOINTS.index(name)
                goal[i] = (s.target[i] if body.get("relative") else 0.0) + float(value)
        return self._go(goal, body)

    def cartesian(self, body: dict) -> dict:
        s = self._ready()
        cur = self.robot.task(self.jmap.to_urdf(s.target)[:5])
        goal = cur.copy()
        absolute = any(k in body for k in ("x", "y", "z", "pitch", "roll"))
        if absolute:
            for i, k in enumerate(("x", "y", "z")):
                if body.get(k) is not None:
                    goal[i] = float(body[k]) / 1000.0
            for i, k in ((3, "pitch"), (4, "roll")):
                if body.get(k) is not None:
                    goal[i] = math.radians(float(body[k]))
        else:
            for i, k in enumerate(("dx", "dy", "dz")):
                goal[i] += float(body.get(k, 0.0)) / 1000.0
            goal[3] += math.radians(float(body.get("dpitch", 0.0)))
            goal[4] += math.radians(float(body.get("droll", 0.0)))
        if goal[2] < self.z_min:
            raise ValueError(f"z = {goal[2] * 1000:.0f} мм ниже допустимого {self.z_min * 1000:.0f} мм (стол)")
        target, msg = plan_cartesian(self.robot, self.jmap, s.target, s.limits, goal)
        if target is None:
            raise ValueError(msg)
        return self._go(target, body)

    def trajectory(self, body: dict) -> dict:
        s = self._ready()
        points = np.array([[np.nan if v is None else float(v) for v in p] for p in body.get("points") or []])
        if points.ndim != 2 or points.shape[1] != 6 or len(points) > 500 or np.isnan(points[:, :5]).any():
            raise ValueError("points: до 500 точек по 6 чисел (5 суставов, гриппер или null)")
        lo, hi = np.minimum(s.limits.lower, s.present) - 0.5, np.maximum(s.limits.upper, s.present) + 0.5
        scale = np.ones(len(points)) if body.get("scale") is None else np.array(body["scale"], dtype=float)
        if scale.shape != (len(points),) or not np.all((scale > 0) & (scale <= 1)):
            raise ValueError("scale: по числу от 0 до 1 на точку")
        for k, p in enumerate(points):
            bad = [JOINTS[i] for i in range(6) if p[i] < lo[i] or p[i] > hi[i]]
            if bad:
                raise ValueError(f"точка {k}: за лимитом {', '.join(bad)}")
        speed = min(float(body.get("speed") or np.inf), self.driver.speed_arm)
        if not speed >= 1:
            raise ValueError("speed: не меньше 1 °/с")
        path = roll_out(points, scale, s.command, speed, self.driver.path_smooth_s, dt=0.05)
        z = [self.robot.fk(self.jmap.to_urdf(np.r_[q, 0.0])[:5])[2, 3] for q in path[::4]] + [
            self.robot.fk(self.jmap.to_urdf(np.r_[points[-1, :5], 0.0])[:5])[2, 3]]
        if min(z) < min(self.z_min, z[0]):
            raise ValueError(f"путь опускается до z = {min(z) * 1000:.0f} мм, ниже {self.z_min * 1000:.0f} мм (стол)")
        lease = body.get("lease")
        pid = self.driver.follow(points, scale, speed, None if lease is None else float(np.clip(lease, 0.1, 10.0)))
        return {"id": pid, "duration": round(len(path) * 0.05, 2)}

    def alive(self, path_id) -> None:
        """Клиент траектории жив: без этого при заданном lease рука встает."""
        s = self.state
        if path_id is not None and s is not None and s.path.get("id") == int(path_id):
            self.driver.path_alive = time.monotonic()

    def sim(self, body: dict | None) -> dict:
        if self.scene is None:
            raise Busy("сцены нет: запустите robotd --sim --scene")
        return self.scene.snapshot() if body is None else self.scene.event(body)

    def _go(self, goal: np.ndarray, body: dict) -> dict:
        wait = bool(body.get("wait", True))
        timeout = float(body.get("timeout", 20.0))
        with self.motion:
            s = self._ready()
            requested = np.where(np.isnan(goal), s.target, goal)
            t0 = time.time()
            self.driver.set_target(goal)
            self._wait_tick(t0)
            s = self.state
            clipped = [JOINTS[i] for i in range(6) if abs(s.target[i] - requested[i]) > 0.05]
            out = {"accepted": True, "requested": _arr(requested), "target": _arr(s.target), "clipped": clipped}
            if clipped:
                self.log(f"Цель обрезана лимитами: {', '.join(clipped)}")
            if wait:
                out["reached"], out["reason"] = self._wait_reached(timeout, s.target.copy())
            out["state"] = self.state_json()
            return out

    def _wait_tick(self, t0: float, timeout: float = 1.0) -> None:
        """Дождаться тика драйвера после t0: команда из очереди применена."""
        end = time.time() + timeout
        while time.time() < end:
            s = self.state
            if s is not None and s.t > t0 + 0.04:
                return
            time.sleep(0.01)

    def _wait_reached(self, timeout: float, target: np.ndarray) -> tuple[bool, str]:
        end = time.monotonic() + timeout
        best, best_t = float("inf"), time.monotonic()
        while time.monotonic() < end:
            s = self.state
            if not (s and s.connected and s.torque_on):
                return False, "момент выключен или связь потеряна"
            if np.any(np.abs(s.target - target) > 0.05):
                return False, "цель изменил другой клиент (СТОП в окне?)"
            err = np.abs(s.present - s.target)
            settled = bool(np.all(np.abs(s.command - s.target) < 1e-3))
            if settled and np.all(err <= TOLERANCE):
                return True, ""
            e = float(np.max(err - TOLERANCE))
            if e < best - 0.1:
                best, best_t = e, time.monotonic()
            elif settled and time.monotonic() - best_t > STALL_S:
                j = JOINTS[int(np.argmax(err - TOLERANCE))]
                return False, f"остановился не дойдя: {j} отстает на {err[JOINTS.index(j)]:.1f} (упор, предмет, нагрузка)"
            time.sleep(0.03)
        return False, "таймаут"

    def camera_jpeg(self, index: int | None, width: int | None) -> tuple[bytes, dict]:
        if index is None:
            if not self.grabbers:
                raise Busy("камеры не открыты")
            index = min(self.grabbers)
        g = self.grabbers.get(index)
        if g is None:
            raise Busy(f"камера {index} не открыта; открыты {sorted(self.grabbers)}")
        t = g.t
        data = g.jpeg(width)
        if data is None:
            raise Busy(g.error or f"камера {index}: нет свежих кадров")
        poses = list(self.history)
        at, q = min(poses, key=lambda p: abs(p[0] - t)) if poses else (-1e9, None)
        if abs(at - t) > 1.0:  # связи с моторами нет: где рука, неизвестно
            q = np.full(6, np.nan)
        return data, {"X-Time": f"{t:.4f}", "X-Q": ",".join(f"{v:.2f}" for v in q)}


class Handler(BaseHTTPRequestHandler):
    server_version = "robotd/1"
    app: Robotd

    def log_message(self, fmt, *args):  # без строки на каждый запрос
        pass

    def _send(self, code: int, body, ctype="application/json; charset=utf-8", headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _handle(self, fn):
        try:
            fn()
        except Busy as e:
            self._send(409, {"error": str(e)})
        except (ValueError, KeyError, TypeError) as e:
            self._send(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        app = self.app

        def run():
            if url.path == "/state":
                app.alive(q.get("path"))
                self._send(200, app.state_json())
            elif url.path == "/diag":
                self._send(200, app.diag_json())
            elif url.path == "/log":
                self._send(200, {"log": list(app.logs)[-int(q.get("n", 50)):]})
            elif url.path == "/cameras":
                opened = {i: {"fps": round(g.fps, 1), "alive": time.monotonic() - g.at < STALE_S, "drops": g.drops, "error": g.error} for i, g in app.grabbers.items()}
                self._send(200, {"cameras": app.camera_list, "opened": opened})
            elif url.path.startswith("/camera"):
                tail = url.path[len("/camera"):].strip("/").removesuffix(".jpg")
                idx = int(tail) if tail else None
                data, headers = app.camera_jpeg(idx, int(q["w"]) if "w" in q else 640)
                self._send(200, data, "image/jpeg", headers)
            elif url.path == "/sim":
                self._send(200, app.sim(None))
            else:
                self._send(404, {"error": "нет такого пути"})

        self._handle(run)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        app = self.app
        path = urlparse(self.path).path
        routes = {
            "/torque": lambda: app.torque(bool(body.get("on"))),
            "/stop": app.stop,
            "/move": lambda: app.move(body),
            "/cartesian": lambda: app.cartesian(body),
            "/trajectory": lambda: app.trajectory(body),
            "/sim": lambda: app.sim(body),
            "/speed": lambda: app.speed(body.get("arm"), body.get("gripper")),
        }
        if path == "/shutdown":
            self._send(200, {"ok": True, "release": bool(body.get("release"))})
            threading.Thread(target=shutdown, args=(bool(body.get("release")),), daemon=True).start()
            return
        if path not in routes:
            self._send(404, {"error": "нет такого пути"})
            return
        self._handle(lambda: self._send(200, routes[path]()))


SERVER: ThreadingHTTPServer | None = None
APP: Robotd | None = None
UDP_HALT = threading.Event()


def serve_udp(app: Robotd, port: int) -> None:
    """Быстрый канал окна: пакет teleop или запрос состояния → сразу ответ состоянием."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((HOST, port))
    sock.settimeout(0.2)
    while not UDP_HALT.is_set():
        try:
            data, addr = sock.recvfrom(65535)
        except socket.timeout:
            continue
        t_rx = time.time()
        msg: dict = {}
        try:
            msg = json.loads(data)
            if msg.get("type") == "teleop":
                v = [float(x) for x in msg.get("v", [0.0] * 5)][:5]
                if len(v) != 5:
                    raise ValueError("v: нужно 5 чисел")
                app.teleop.command(v, msg.get("grip"), msg.get("t_key"))
            app.alive(msg.get("path"))
            reply = app.state_json()
        except Exception as e:  # noqa: BLE001 — ответить ошибкой, канал не ронять
            reply = {"error": f"{type(e).__name__}: {e}"}
        reply.update(seq=msg.get("seq"), t_rx=t_rx)
        sock.sendto(json.dumps(reply, ensure_ascii=False).encode("utf-8"), addr)
    sock.close()


def shutdown(release: bool = False) -> None:
    try:
        if APP:
            APP.log("Выход: " + ("отключаю момент" if release else "момент не трогаю"))
            APP.close(release)
    finally:
        UDP_HALT.set()
        if SERVER:
            SERVER.shutdown()


def main() -> int:
    global SERVER, APP
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="виртуальная рука вместо порта")
    ap.add_argument("--scene", nargs="?", const=0, type=int, metavar="SEED",
                    help="с --sim: стол с предметами для агента; SEED > 0 = случайная расстановка")
    ap.add_argument("--port", help="порт робота; по умолчанию автопоиск")
    ap.add_argument("--cameras", help="индексы или имена камер через запятую (USB,FaceTime); по умолчанию все внешние, '' = без камер")
    ap.add_argument("--http-port", type=int, default=PORT)
    ap.add_argument("--z-min", type=float, default=-30.0, help="мм: ниже по z декартовы цели не принимаются")
    ap.add_argument("--udp-port", type=int, default=UDP_PORT)
    ap.add_argument("--hz", type=float, help="частота цикла драйвера; по умолчанию 100 Гц робот, 60 Гц sim")
    args = ap.parse_args()

    port = None
    if not args.sim:
        ports = [args.port] if args.port else find_ports()
        if not ports:
            print("Робот не найден: нет /dev/tty.usbmodem*. Подключите USB и питание или запустите с --sim.")
            return 1
        port = ports[0]
    if args.cameras is None:
        cams = [c["index"] for c in list_cameras() if not c["builtin"]]
    else:
        try:
            cams = pick_cameras(args.cameras, list_cameras())
        except ValueError as e:
            print(e)
            return 1
    scene = None
    if args.scene is not None:
        if not args.sim:
            print("--scene работает только вместе с --sim")
            return 1
        from agent.sim import Scene

        scene = Scene(args.scene)

    try:
        SERVER = ThreadingHTTPServer((HOST, args.http_port), Handler)
    except OSError as e:
        print(f"Порт {HOST}:{args.http_port} занят: robotd уже запущен? ({e})")
        return 1
    SERVER.daemon_threads = True
    APP = Robotd(args.sim, port, cams, args.z_min, args.hz, scene)
    Handler.app = APP
    APP.log(f"robotd: {'sim' if args.sim else port}, http://{HOST}:{args.http_port}, udp {args.udp_port}, {APP.driver.hz:.0f} Гц")
    APP.start()
    threading.Thread(target=serve_udp, args=(APP, args.udp_port), name="udp", daemon=True).start()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: threading.Thread(target=shutdown, daemon=True).start())
    SERVER.serve_forever(poll_interval=0.2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
