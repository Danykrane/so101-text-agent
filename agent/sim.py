"""Стол с предметами без железа: кинематическая сцена внутри robotd --sim --scene и подделка зрения.

Сцена живет в цикле драйвера: губки упираются в предмет, предмет едет вместе с гриппером, падает, если
его отпустили или отняли. Динамики нет: падение мгновенное, скольжения и кувырков нет. Захват
засчитывается по геометрии: предмет между губками, ширина меньше зазора, кончики ниже центра.
Сжатие: предмет проминается пропорционально отставанию губок от цели (SOFT), нагрузка мотора растет
вместе с отставанием, больше CRUSH = раздавлен. Числа по захватам мандарина 2026-12-20.

GET  /sim   → {"t", "objects": {имя: {xyz, size, yaw, container, held, visible}}, "board", "hits",
              "crushed": [имена], "live": кто в зоне | null, "live_moved": ° сколько рука проехала при живом}
POST /sim   {"event": "take", "name", "to": [x, y] | null, "after": с}  отнять (рука или стол) и вернуть через after
            {"event": "move", "name", "to": [x, y]}                     сдвинуть или переставить
            {"event": "drop"}                                          выскользнул из губок
            {"event": "stick"}                                         прилипнет к губкам и при раскрытии не упадет
            {"event": "live", "name": "кот", "after": с}               живое в зоне, уйдет через after
            {"event": "add", "name": "mandarin2", "to": [x, y]}         второй такой же предмет
            {"event": "reset", "seed": n}                              новая расстановка, 0 = обычная
"""

from __future__ import annotations

import itertools
import math
import threading
import time
from dataclasses import replace

import numpy as np

from agent.contracts import Detection, Frame, ObjectQuery, SceneObject
from agent.contracts import Scene as SceneMap
from agent.planner import TABLE_Z, Item, Planner, _distance, _wrap
from driver import SimDriver

BOARD = np.array([[-0.040, 0.157], [-0.008, -0.174], [0.372, -0.133], [0.340, 0.199]])  # измерено зрением  # near_left, near_right, far_right, far_left
KINDS = {  # размер, круглая емкость; слова из английского запроса детектору
    "palette": ((0.060, 0.045, 0.018), False, ("compact", "box", "palette")),
    "mandarin": ((0.055, 0.055, 0.054), False, ("mandarin", "orange")),
    "bowl": ((0.124, 0.124, 0.049), True, ("bowl",)),
}
SOFT = {"palette": 0.2, "mandarin": 1.2}  # на сколько % проминается на каждый % отставания
LOAD = 60.0  # нагрузка мотора на 1 % отставания: на роботе 1.7 % = 108
CRUSH = {"mandarin": 160.0}  # при 104 мандарин цел, при 200 раздавлен; коробочка тверже
HARD = 450.0
NAMES = {"palette": ObjectQuery("коробочка", "compact box"), "mandarin": ObjectQuery("мандарин", "mandarin orange"),
         "bowl": ObjectQuery("миска", "bowl")}  # как их называет survey, когда в команде имени нет
DEFAULT = {"palette": (0.20, -0.08, 0.4), "mandarin": (0.24, 0.02, 0.0), "bowl": (0.14, 0.13, 0.0)}


def _kind(name: str) -> str:
    """mandarin2 → mandarin."""
    return name.rstrip("0123456789")


class Scene:
    def __init__(self, seed: int = 0):
        self.lock = threading.RLock()
        self.planner = Planner()
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.squash = float(self.rng.uniform(0.6, 1.0)) if seed else 0.75  # на роботе губки сходятся ближе ширины
        self.objects: dict[str, Item] = {}
        self.visible: dict[str, bool] = {}
        self.back: dict[str, tuple[float, np.ndarray]] = {}  # отнятое: когда и куда вернуть
        self.held: str | None = None
        self.sticky = False
        self.crushed: list[str] = []
        self.fall = 0.0  # м: с какой наибольшей высоты отпустили предмет на другой предмет
        self.live: str | None = None
        self.live_near = 1.0
        self.live_until = 0.0
        self.live_moved, self._live_from = 0.0, None  # рука при живом в зоне: сколько проехала после 0.8 с на реакцию
        self.grip_at = 0.0  # процент гриппера, на котором губки уперлись в предмет
        self.opened = 0.0
        self.hits = 0  # сколько раз рука задела предмет не по делу
        self.hit_names: list[str] = []
        self.t0 = time.time()
        self._hitting: set[str] = set()
        self._rel = np.eye(4)
        self._tick, self._closed_at = 0, -100
        places = self._random() if seed else DEFAULT
        for name, (x, y, yaw) in places.items():
            size, container, _ = KINDS[name]
            self.objects[name] = Item(name, np.array([x, y, TABLE_Z + size[2] / 2]), size, yaw, container)
            self.visible[name] = True

    def _random(self) -> dict:
        while True:
            out: dict = {}
            for name in ("bowl", "palette", "mandarin"):
                R = max(KINDS[name][0][:2]) / 2
                for _ in range(200):
                    r = self.rng.uniform(0.16 if name == "bowl" else 0.12, 0.26)
                    a = math.radians(self.rng.uniform(-60, 60))
                    x, y = self.planner.axis_x + r * math.cos(a), r * math.sin(a)
                    if all(math.hypot(x - o[0], y - o[1]) > R + max(KINDS[n][0][:2]) / 2 + 0.03 for n, o in out.items()):
                        out[name] = (x, y, self.rng.uniform(-1.5, 1.5))
                        break
            if len(out) == 3:
                return out

    def make_driver(self, limits, **kw) -> SceneDriver:
        return SceneDriver(self, limits, **kw)

    # --- физика на пальцах ---------------------------------------------------------------------

    def step(self, q: np.ndarray, prev_grip: float, closing: bool, goal: float) -> float | None:
        """Один тик; goal: цель губок. → процент, дальше которого губки закрыться не могут, или None."""
        with self.lock:
            self._tick += 1
            now = time.time()
            for name, (t, to) in list(self.back.items()):
                if now >= t:
                    del self.back[name]
                    self.visible[name] = True
                    self._put(name, to)
            self._watch_live(q, now)
            T = self.planner.ee(q)
            if q[5] > prev_grip + 1e-3:
                self.opened = q[5]  # с какого раскрытия начали закрывать
            if closing:
                self._closed_at = self._tick
            if self.held:
                o = self.objects[self.held]
                if q[5] > self.grip_at + 2.0 and not self.sticky:
                    self._release()
                else:
                    P = T @ self._rel
                    o.xyz, o.yaw = P[:3, 3], math.atan2(P[1, 0], P[0, 0])
                    return self._stop(goal)
            if closing:
                hit = self._between(T, prev_grip)
                if hit:
                    name, width = hit
                    self._push(T, name, width * self.squash, q[5])
                    stop = self.planner.grip_for(width * self.squash)
                    if q[5] <= stop + 0.5:
                        self._attach(name, T, width)
                        self.grip_at = stop
                        return self._stop(goal)
            if self._tick % 5 == 0 and self._tick - self._closed_at > 50 and q[5] > 8:  # закрывают с паузами
                self._check_hits(q)
            return None

    def _stop(self, goal: float) -> float:
        """Где встанут губки: касание минус то, на сколько предмет промялся."""
        k = SOFT.get(_kind(self.held), 0.5)
        at = min(self.grip_at, (self.grip_at + k * goal) / (1 + k))
        if (at - goal) * LOAD > CRUSH.get(_kind(self.held), HARD) and self.held not in self.crushed:
            self.crushed.append(self.held)
        return at

    def _watch_live(self, q, now) -> None:
        if self.live and now >= self.live_until:
            self.live, self._live_from = None, None
        elif self.live and self.live_near >= 0.8 and now > self.live_t + 0.8:
            self._live_from = q.copy() if self._live_from is None else self._live_from
            self.live_moved = max(self.live_moved, float(np.max(np.abs(q - self._live_from))))

    def _between(self, T, grip) -> tuple[str, float] | None:
        gap = self.planner.gap(grip)
        for name, o in self.objects.items():
            if o.container or not self.visible[name]:
                continue
            c = T[:3, :3].T @ (o.xyz - T[:3, 3])
            x_yaw = math.atan2(T[1, 0], T[0, 0])
            d = abs(_wrap(o.yaw - x_yaw))
            d = min(d, math.pi - d)
            L, W, H = o.size
            width = L * math.cos(d) + W * math.sin(d) if abs(L - W) > 0.002 else W
            across = L * math.sin(d) + W * math.cos(d)
            inside = -gap < c[0] < 0.0 and width * 0.95 < self.planner.gap(self.opened) + 0.002
            if inside and abs(c[1]) < across / 2 - 0.004 and -0.045 < c[2] < H / 2 - 0.002:
                return name, width
        return None

    def _push(self, T, name, width, grip) -> None:
        """Подвижная губка сдвигает предмет к неподвижной."""
        o = self.objects[name]
        x = float((o.xyz - T[:3, 3]) @ T[:3, 0])
        over = -self.planner.gap(grip) + width / 2 - x
        if over > 0:
            o.xyz = o.xyz + T[:3, 0] * [1, 1, 0] * over

    def _attach(self, name, T, width) -> None:
        o = self.objects[name]
        side = T[:3, 0] * [1, 1, 0]
        xy = T[:3, 3] - side / np.linalg.norm(side) * width / 2  # подвижная губка прижала к неподвижной
        along = np.array([-side[1], side[0]]) / np.linalg.norm(side)
        o.xyz = np.r_[xy[:2] + along * float((o.xyz[:2] - xy[:2]) @ along), o.xyz[2]]
        P = np.eye(4)
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        P[:2, :2], P[:3, 3] = [[c, -s], [s, c]], o.xyz
        self._rel = np.linalg.inv(T) @ P
        self.held = name

    def _release(self, slip: float = 0.0) -> None:
        name, self.held = self.held, None
        self._hitting.add(name)  # губки еще вокруг него: это не удар
        o = self.objects[name]
        low = o.xyz[2] - o.size[2] / 2
        under = self._put(name, o.xyz[:2] + self.rng.normal(0, slip, 2) if slip else o.xyz[:2])
        if not slip:
            self.fall = max(self.fall, float(low - under) if under > -1 else 0.0)

    def _put(self, name, xy) -> float:
        """Упасть в точке xy: на стол, в миску или на другой предмет. → верх предмета, на который упал, или −9."""
        o = self.objects[name]
        ground, lean, under = TABLE_Z, 0.0, -9.0
        for other, b in self.objects.items():
            if other == name or not self.visible[other]:
                continue
            d = math.hypot(xy[0] - b.xyz[0], xy[1] - b.xyz[1])
            if b.container and d < b.size[0] / 2 - 0.01:
                ground = max(ground, b.xyz[2] - b.size[2] / 2 + 0.005)
                room = b.size[0] / 2 - min(o.size[:2]) / 2 - 0.008
                if d > room:  # скатился со стенки внутрь
                    xy = b.xyz[:2] + (np.asarray(xy) - b.xyz[:2]) * room / d
            elif b.ball and not o.ball and any(self.inside(other, k) for k in self.objects) and 0.01 < d < (min(o.size[:2]) + b.size[0]) / 2:
                lean = max(lean, (b.top - b.size[2] / 4 - TABLE_Z) / 2)  # одним краем на шаре, другим на дне
                under = max(under, b.top)
            elif not b.container and d < (min(o.size[:2]) + min(b.size[:2])) / 4:
                ground = max(ground, b.top)
                under = max(under, b.top)
        moved = np.asarray(xy) - o.xyz[:2]
        if o.container:  # содержимое едет вместе с миской
            for other, b in self.objects.items():
                if other != name and self.inside(other, name):
                    b.xyz = b.xyz + np.r_[moved, 0]
        o.xyz = np.r_[xy, max(ground + o.size[2] / 2, TABLE_Z + lean if lean else -1)]
        return under

    def inside(self, name: str, bowl: str) -> bool:
        o, b = self.objects[name], self.objects[bowl]
        return b.container and self.held != name and math.hypot(*(o.xyz - b.xyz)[:2]) < b.size[0] / 2 and o.xyz[2] - o.size[2] / 2 < b.top - 0.01

    def _check_hits(self, q) -> None:
        body = self.planner.arm(np.asarray(q)[None])[0]
        if self.held:  # несомый предмет тоже может задеть: шар в середине, у коробки еще углы
            h = self.objects[self.held]
            c, s = math.cos(h.yaw), math.sin(h.yaw)
            L, W, H = np.array(h.size) / 2
            pts = [[*h.xyz, min(L, W, H)]]
            if not h.ball:
                pts += [[*(h.xyz + [c * a * L - s * b * W, s * a * L + c * b * W, e * H]), 0.001] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)]
            body = np.vstack([body, pts])
        for name, o in self.objects.items():
            if name == self.held or not self.visible[name]:
                self._hitting.discard(name)
                continue
            deep = float(np.min(_distance(body, o)))
            hit = deep < -0.008
            if hit and name not in self._hitting:
                self.hits += 1
                self.hit_names.append(f"{name} {time.time() - self.t0:.1f} с, зазор {deep * 1000:.0f} мм, губки {q[5]:.0f} %")
            (self._hitting.add if hit else self._hitting.discard)(name)

    # --- HTTP ----------------------------------------------------------------------------------

    def snapshot(self) -> dict:
        with self.lock:
            return {"t": time.time(), "hits": self.hits, "hit_names": self.hit_names, "held": self.held,
                    "crushed": self.crushed, "fall": round(self.fall, 4), "live": self.live, "live_near": self.live_near, "live_moved": round(self.live_moved, 2),
                    "board": np.c_[BOARD, np.full(4, TABLE_Z)].tolist(),
                    "objects": {n: {"xyz": o.xyz.tolist(), "size": o.size, "yaw": o.yaw, "container": o.container,
                                    "held": n == self.held, "visible": self.visible[n],
                                    "inside": next((b for b in self.objects if self.inside(n, b)), None)}
                                for n, o in self.objects.items()}}

    def event(self, body: dict) -> dict:
        with self.lock:
            kind, name = body.get("event"), body.get("name") or self.held
            if kind == "reset":
                self.reset(int(body.get("seed", 0)))
                return self.snapshot()
            if kind in ("take", "move") and name not in self.objects:
                raise ValueError(f"нет предмета {name!r}; есть {', '.join(self.objects)}")
            if kind == "drop":
                if not self.held:
                    raise ValueError("в губках ничего нет")
                self._release(slip=0.01)
            elif kind == "add":
                size, container, _ = KINDS[_kind(name)]
                self.objects[name] = Item(name, np.r_[body["to"], TABLE_Z + size[2] / 2], size, 0.0, container)
                self.visible[name] = True
            elif kind == "stick":
                self.sticky = True
            elif kind == "live":
                self.live, self.live_t, self._live_from = body.get("name") or "кот", time.time(), None
                self.live_near = float(body.get("near", 1.0))
                self.live_until = self.live_t + float(body.get("after", 2.0))
            elif kind == "take":
                if self.held == name:
                    self.held = None
                self.visible[name] = False
                to = body.get("to") or self.objects[name].xyz[:2]
                if body.get("after") is not None:
                    self.back[name] = (time.time() + float(body["after"]), np.asarray(to, float))
            elif kind == "move":
                if self.held == name:
                    self.held = None
                self._put(name, np.asarray(body["to"], float))
            else:
                raise ValueError("event: take, move, drop, add, stick, live или reset")
            return self.snapshot()


def _rect(d: Detection) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = (v / s for v, s in zip(d.box, d.frame_size * 2, strict=True))
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


class SceneDriver(SimDriver):
    """SimDriver, у которого губки упираются в предметы сцены."""

    hz = 100.0

    def __init__(self, scene: Scene, limits, **kw):
        super().__init__(limits, **kw)
        self.scene = scene

    def _read_present(self):
        before = self._pos[5]
        q = super()._read_present()
        stop = self.scene.step(q, before, closing=q[5] < before - 1e-3, goal=self._goal[5])
        if stop is not None and q[5] < stop:
            self._pos[5] = q[5] = stop
        return q

    def _read_telemetry(self):
        load, temp, volt, torque = super()._read_telemetry()
        load[5] = abs(self._goal[5] - self._pos[5]) * LOAD + self.scene.rng.uniform(0, 30) if self._torque else 0.0  # в воздухе 0–44
        return load, temp, volt, torque


class SimPerception:
    """Подделка зрения по протоколу Perception: правда из /sim плюс шум, задержка, пропуски и поле зрения."""

    def __init__(self, robot, locate_s: float = 0.25, track_s: float = 0.03, noise_m: float = 0.004,
                 miss: float = 0.03, seed: int | None = None):
        self.robot, self.planner = robot, Planner()  # robot: RemoteDriver
        self.locate_s, self.track_s, self.noise, self.miss = locate_s, track_s, noise_m, miss
        self.rng = np.random.default_rng(seed)
        self.camera = self.planner.camera
        self._map: dict[str, list] = {}  # память карты: имя → [SceneObject, когда видели, сколько раз подряд нет на месте]
        self._ids = itertools.count(1)

    def frames(self) -> list[Frame]:
        s, img = self.robot.state, np.zeros((540, 960, 3), np.uint8)
        return [Frame("wrist", img, s.t, s.present.copy()), Frame("scene", img, s.t, s.present.copy())]

    def locate(self, query: ObjectQuery, frames: list[Frame]) -> Detection | None:
        truth = self.robot.call("/sim")
        time.sleep(self.locate_s)
        found = [d for f in frames for n in self._names(truth, query) if (d := self._see(truth, query, f, n))]
        return min(found, key=lambda d: d.sigma, default=None)

    def track(self, last: Detection, frame: Frame) -> Detection | None:
        truth = self.robot.call("/sim")
        time.sleep(self.track_s)
        seen = [d for n in self._names(truth, last.query) if (d := self._see(truth, last.query, frame, n))]
        return min(seen, key=lambda d: 0 if last.xyz is None else np.hypot(*(d.xyz - last.xyz)[:2]), default=None)

    def survey(self, frames: list[Frame]) -> list[Detection]:
        truth, out = self.robot.call("/sim"), {}
        time.sleep(self.locate_s)
        for f in frames:
            for name in truth["objects"]:
                if name != truth["held"] and (name not in out) and (d := self._see(truth, NAMES[_kind(name)], f, name)):
                    out[name] = d
        return list(out.values())

    def scene(self, frames: list[Frame]) -> SceneMap:
        """Карта предметов, как Vision.scene: место от самой точной камеры, чего не видно, остается в памяти со своим возрастом."""
        truth, now = self.robot.call("/sim"), time.time()
        for name in truth["objects"]:
            seen = [d for f in frames if (d := self._see(truth, NAMES[_kind(name)], f, name))]
            old = self._map.get(name)
            if seen:
                d = min(seen, key=lambda d: d.sigma)
                if old and old[0].sigma < d.sigma and np.hypot(*(old[0].xyz - d.xyz)[:2]) < 0.10:
                    d.xyz, d.sigma = old[0].xyz, old[0].sigma  # камера сбоку грубее памяти
                o = SceneObject(old[0].id if old else next(self._ids), d.query, d.xyz, d.size, d.yaw, d.sigma, KINDS[_kind(name)][1], None, 0.0,
                                [d.camera for d in seen], {d.camera: _rect(d) for d in seen})
                self._map[name] = [o, now, 0]
            elif old:
                old[0].cameras, old[0].outlines = [], {}
                old[2] += any(f.camera == "wrist" and self.planner.sees(f.q_motor, old[0].xyz, 0.7) for f in frames)
        self._map = {n: v for n, v in self._map.items() if v[2] < 3}  # место видно, а предмета нет: убрали
        for o, t, _ in self._map.values():
            o.age = now - t
            o.inside = next((b.id for b, *_ in self._map.values() if b.container and b is not o and np.hypot(*(b.xyz - o.xyz)[:2]) < b.size[0] / 2), None)
        return SceneMap(now, [replace(o) for o, *_ in self._map.values()], np.array(truth["board"]), truth["live"], {},
                        {f.camera: {"index": None, "t": f.t, "ok": True, "note": ""} for f in frames})

    def live(self, frames: list[Frame]) -> tuple[str, float] | None:
        s = self.robot.call("/sim")
        return (s["live"], s["live_near"]) if s["live"] else None

    def intruder(self, frames: list[Frame]) -> str | None:
        return self.robot.call("/sim")["live"]

    def check(self, state: str, query: ObjectQuery, frames: list[Frame], ref=None, last=None) -> float | None:
        """Как Vision.check, но знает только «в губках»."""
        return None if state != "in_gripper" else 0.95 if self.robot.call("/sim")["held"] in self._names(self.robot.call("/sim"), query) else 0.05

    @staticmethod
    def _names(truth, query: ObjectQuery) -> list[str]:
        """Предметы сцены, подходящие под запрос."""
        words = query.prompt.lower().split()
        return [n for n in truth["objects"] if any(k in words for k in KINDS[_kind(n)][2])]

    def board(self, frames: list[Frame]) -> np.ndarray | None:
        return np.array(self.robot.call("/sim")["board"]) + self.rng.normal(0, self.noise / 2, (4, 3)) * [1, 1, 0]

    def _see(self, truth, query, frame, name: str) -> Detection | None:
        if self.rng.random() < self.miss:
            return None
        o = truth["objects"][name]
        if not o["visible"]:
            return None
        xyz, noise = np.array(o["xyz"]), self.noise
        if frame.camera == "wrist":
            uv = self.camera.point_to_pixel(frame.q_motor, xyz, 960, 540)
            if uv is None or not (20 < uv[0] < 940 and 20 < uv[1] < 520):
                return None
        else:  # камера сбоку: предмет находит почти всегда, координаты грубые
            uv, noise = (480, 300), 0.03
        xyz = xyz + np.r_[self.rng.normal(0, noise, 2), self.rng.normal(0, noise / 4)]
        return Detection(query, frame.camera, 0.9, (uv[0] - 40, uv[1] - 40, uv[0] + 40, uv[1] + 40), frame.t,
                         (960, 540), xyz, tuple(o["size"]), float(o["yaw"] + self.rng.normal(0, 0.05)), noise)
