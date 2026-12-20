"""Сценарный эксперт: IK и захват сверху по истинным координатам, повтор при неудаче, помехи.

run(scene, ...) генерирует действия и выполняет их; на каждом такте вызывает on_tick(scene, action).
Эксперт видит истинные координаты предмета плюс ошибку «зрения» noise (м, сигма): это верхняя граница
для планировщика, а не его замена.
"""
from __future__ import annotations

import math

import numpy as np
from kinematics import Robot

import sim
from sim import FPS, HERE, to_rad

ROBOT = Robot(HERE / "model" / "so101_new_calib.urdf")
LO, HI = ROBOT.lower[:5] + 0.02, ROBOT.upper[:5] - 0.02
SPEED = 70.0  # °/с, потолок по самому быстрому суставу
OPEN = {"box": 55.0, "mandarin": 75.0}
MAND_Z, MAND_M = 0.009, 0.006  # высота кончиков над доской и зазор у мандарина
LIFT = 0.075  # подход и подъем одной высоты: если подъем недостижим, этот поворот захвата не выбираем
PITCH = [math.radians(a) for a in (90, 85, 95, 80, 100, 75, 70, 65)]


def solve(xyz, phi, q0, flip_ok=True):
    """Точка кончика и мировой угол раскрытия губок phi → моторные углы (5) или None.

    Ось раскрытия при вертикальном подходе: в URDF roll 0 вдоль руки, поворот кисти ее вращает."""
    pan = -math.atan2(xyz[1], xyz[0] - 0.0388)
    best = None
    for turn in (0, math.pi) if flip_ok else (0,):
        roll = math.remainder(phi + turn + pan + 0.049, 2 * math.pi)  # знак и 2.8° проверены в test_sim.py
        if not LO[4] < roll < HI[4]:
            continue
        for p in PITCH:
            for s in (q0, np.array([pan, -0.5, 0.9, 1.1, roll])):
                q, ok = ROBOT.ik(np.array([*xyz, p, roll]), s, LO, HI, iters=40)
                if ok:
                    break
            if ok:
                c = abs(math.degrees(roll)) + 40 * turn / math.pi
                if best is None or c < best[0]:
                    best = (c, q)
                break
    return None if best is None else best[1]


def motor(q, grip):
    return np.append(np.degrees(q) + sim.ZERO[:5], grip)


class Lost(Exception):
    pass


class Expert:
    def __init__(self, sc, rng, noise=0.0, disturb=None, tries=3, max_s=30.0, speed=1.0, jitter=0.0, on_tick=None):
        self.sc, self.rng, self.noise, self.disturb, self.tries = sc, rng, noise, disturb, tries
        self.max_t, self.v, self.jitter, self.on_tick = int(max_s * FPS), SPEED * speed, jitter, on_tick
        self.n, self.phase, self.fired, self.hand = 0, "start", False, None
        self.obj = sc.target

    # --- исполнение -------------------------------------------------------------------

    def tick(self, a, noise=0.0):
        """a записывается как действие, исполняется a + noise: демонстрации учат возвращаться на путь."""
        if self.n >= self.max_t:
            raise TimeoutError
        a = np.asarray(a, float)
        if self.on_tick:
            self.on_tick(self.sc, a)
        self._disturb()
        self.sc.step(a + noise)
        self.n += 1

    def go(self, target, watch=False):
        """Плавно (косинус) к цели суставов; watch: бросить движение, если предмет выпал."""
        a = self.sc.cmd.copy()
        d = target - a
        T = max(np.max(np.abs(d[:5])) / self.v * 1.3, abs(d[5]) / 130, 2 / FPS)
        n = max(2, math.ceil(T * FPS))
        lost = 0
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * k / n)
            self.tick(a + d * s, np.append(self.rng.normal(size=5) * self.jitter, 0))
            lost = 0 if self.sc.held(self.obj) else lost + 1
            if watch and lost >= 4:
                raise Lost

    def line(self, p0, p1, phi, grip, watch=False):
        """Прямая в декартовых координатах: точки через 15 мм."""
        n = max(1, math.ceil(np.linalg.norm(p1 - p0) / 0.015))
        for k in range(1, n + 1):
            q = solve(p0 + (p1 - p0) * k / n, phi, to_rad(self.sc.cmd)[:5])
            if q is None:
                raise Lost
            self.go(motor(q, grip), watch)

    # --- помехи ------------------------------------------------------------------------

    def _disturb(self):
        """Один раз за эпизод: shift (сдвинули перед захватом), snatch (отняли из губок или со стола), drop (уронили)."""
        sc = self.sc
        if self.hand:
            return self._hand_tick()
        if self.fired or self.disturb is None:
            return
        go = {"shift": self.phase == "hover", "snatch": self.phase in ("hover", "carry"), "drop": self.phase == "carry" and sc.held(self.obj) and sc.pos(self.obj)[2] > sc.z0 + 0.065}[self.disturb]
        if not go or self.rng.random() > (0.3 if self.disturb == "drop" else 0.12):
            return
        self.fired = True
        if self.disturb == "drop":  # предмет выскользнул: толчок от губок
            a = sc.dofs[self.obj]
            p = sc.free[self.obj]
            sc.d.qpos[p + 2] -= 0.03
            sc.d.qpos[p : p + 2] += self.rng.uniform(-0.02, 0.02, 2)
            sc.d.qvel[a : a + 6] = 0
            return
        side = self.rng.uniform(-0.6, 0.6)
        away = np.array([math.cos(side), math.sin(side) * self.rng.choice([-1, 1]), 0.12]) * 0.6
        self.hand = dict(k=0, away=away, yaw=math.atan2(away[1], away[0]), mode=self.disturb, start=None, dst=None)

    def _hand_tick(self):
        """Рука человека: подвести за 0.5 с, взять, унести или переставить, убрать."""
        h, sc = self.hand, self.sc
        n = FPS // 2
        k = h["k"] = h["k"] + 1
        p = sc.pos(self.obj)
        if k <= n:
            sc.move_hand(p + h["away"] * (1 - k / n), h["yaw"])
            return
        if k == n + 1:
            sc.grab(self.obj)
            h["start"] = sc.d.mocap_pos[sc.hand_id].copy()
            if h["mode"] == "shift":
                for _ in range(200):
                    x = sc._place(self.rng.uniform(0.13, 0.22), math.radians(self.rng.uniform(-50, 50)))
                    x0, x1, y0, y1 = sc.board
                    if 0.03 < np.linalg.norm(x - p[:2]) < 0.10 and np.linalg.norm(x - sc.bowl_xy) > sc.bowl_r + 0.075 and x[0] < x1 - 0.03 and y0 + 0.03 < x[1] < y1 - 0.03:
                        break
                h["dst"] = np.append(x, sc.z0 + sc.half[self.obj][2] + 0.002)
            else:
                h["dst"] = p + h["away"] * 2.0
        j = k - n
        if j <= n:
            s = j / n
            lift = np.array([0, 0, 0.05 * math.sin(math.pi * s)])
            off = sc.grabbed[1]
            sc.move_hand(h["start"] + (h["dst"] - off - h["start"]) * s + lift, h["yaw"])
            return
        if h["mode"] == "shift":
            if j == n + 1:
                sc.grabbed = None
            if j <= 2 * n:
                sc.move_hand(h["dst"] + h["away"] * (j - n) / n, h["yaw"])
                return
        sc.move_hand([0, 0, -3], 0)
        if h["mode"] == "snatch":  # предмета больше нет
            sc.grabbed = (self.obj, np.zeros(3))
        self.hand = None

    # --- навыки ------------------------------------------------------------------------

    def look(self):
        """Координаты предмета «с камеры»; None, если его нет на доске."""
        p = self.sc.pos(self.obj)
        x0, x1, y0, y1 = self.sc.board
        if self.sc.grabbed or not (x0 < p[0] < x1 and y0 < p[1] < y1 and p[2] > self.sc.z0 - 0.01):
            return None
        return p + np.append(self.rng.normal(size=2) * self.noise, 0)

    def pick(self):
        sc, obj, half = self.sc, self.obj, self.sc.half[self.obj]
        self.phase = "hover"
        while True:
            p = self.look()
            if p is None:
                raise Lost
            if obj == "box":
                opts = [(sc.yaw(obj) + math.pi / 2, half[1]), (sc.yaw(obj) - math.pi / 2, half[1]), (sc.yaw(obj), half[0]), (sc.yaw(obj) + math.pi, half[0])]
            else:
                a = math.atan2(p[1], p[0] - 0.0388)
                opts = [(a + math.radians(k), half[0]) for k in (0, 30, -30, 60, -60, 90, -90)]
            z = sc.z0 + (0.006 if obj == "box" else MAND_Z)
            plans = []
            for phi, w in opts:
                n = np.array([math.cos(phi), math.sin(phi)])
                tip = np.append(p[:2] - n * (w + (0.009 if obj == "box" else MAND_M)), z)
                up = tip + [0, 0, LIFT]
                q1 = solve(up, phi, to_rad(sc.cmd)[:5], False)
                q0 = None if q1 is None else solve(tip, phi, q1, False)
                if q0 is not None:
                    plans.append((np.max(np.abs(motor(q1, 0)[:5] - sc.cmd[:5])) + 0.3 * abs(math.degrees(q1[4])), phi, tip, up, q1))
            if not plans:
                raise Lost
            _, phi, tip, up, q1 = min(plans, key=lambda v: v[0])
            self.go(motor(q1, OPEN[obj]))
            while self.hand:  # рука человека в кадре: ждать над столом
                self.tick(sc.cmd)
            now = self.look()
            if now is not None and np.linalg.norm(now - p) < 0.012 + 3 * self.noise:
                break
        self.phase = "grasp"
        self.line(up, tip, phi, OPEN[obj])
        self.go(np.append(sc.cmd[:5], 8.0))
        for _ in range(4):
            self.tick(sc.cmd)
        self.phase = "carry"
        self.line(tip, up, phi, 8.0, True)
        for _ in range(2):
            self.tick(sc.cmd)
        if not sc.held(obj):
            raise Lost

    def place(self):
        sc = self.sc
        self.phase = "carry"
        z = sc.z0 + sc.bowl_h + 0.022
        b = np.append(sc.bowl_xy, 0)
        # кончик неподвижной губки смещен от предмета: целимся предметом в центр миски
        T = ROBOT.fk(to_rad(sc.state())[:5])
        rel = T[:3, :3].T @ (sc.pos(self.obj) - T[:3, 3])
        phi0 = math.atan2(b[1], b[0] - 0.0388)
        best = None
        for k in range(0, 360, 30):
            phi = phi0 + math.radians(k)
            off = np.array([math.cos(phi), math.sin(phi), 0]) * abs(rel[2])
            for h in (0.045, 0.03):
                q1 = solve(b - off + [0, 0, z + h], phi, to_rad(sc.cmd)[:5], False)
                q0 = None if q1 is None else solve(b - off + [0, 0, z], phi, q1, False)
                if q0 is not None:
                    c = np.max(np.abs(motor(q1, 0)[:5] - sc.cmd[:5]))
                    if best is None or c < best[0]:
                        best = (c, q1, q0)
                    break
        if best is None:
            raise Lost
        _, q1, q0 = best
        g = sc.cmd[5]
        self.go(motor(q1, g), True)
        self.go(motor(q0, g), True)
        self.phase = "release"
        self.go(np.append(sc.cmd[:5], 55.0))
        for _ in range(5):
            self.tick(sc.cmd)
        self.go(motor(q1, 55.0))

    def run(self):
        """→ dict(success, attempts, reason)."""
        tries, why = 0, ""
        try:
            while tries < self.tries:
                tries += 1
                try:
                    self.pick()
                    self.place()
                except Lost:
                    why = self.phase
                for _ in range(FPS * 2):  # дать руке человека закончить
                    if not self.hand:
                        break
                    self.tick(self.sc.cmd)
                if self.sc.in_bowl(self.obj):
                    break
                if self.look() is None:
                    why = "gone"
                    break
                self.phase = "retry"
                up = self.sc.cmd.copy()
                up[:5] = [up[0], sim.REST[1], sim.REST[2], sim.REST[3], up[4]]
                up[5] = 50
                self.go(up)
            self.phase = "rest"
            self.go(sim.REST.copy())
            for _ in range(6):
                self.tick(self.sc.cmd)
        except TimeoutError:
            why = "timeout"
        return dict(success=self.sc.in_bowl(self.obj), attempts=tries, reason=why, ticks=self.n, disturb=self.disturb if self.fired else None)


if __name__ == "__main__":  # проверка без рендера: python expert.py 100 [noise_mm]
    import collections
    import sys
    import time

    N, NOISE = int(sys.argv[1]), float(sys.argv[2]) / 1000 if len(sys.argv) > 2 else 0.0

    def one(i):
        kind = [None, None, "shift", "snatch", "drop"][i % 5]
        sc = sim.Scene(10_000 + i)
        r = Expert(sc, np.random.default_rng(i), noise=NOISE, disturb=kind).run()
        return kind, sc.target, r

    import multiprocessing as mp

    t = time.time()
    with mp.get_context("fork").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 6) as p:
        out = p.map(one, range(N))
    by = collections.defaultdict(list)
    for k, o, r in out:
        by[(str(k), o)].append(r)
    for k in sorted(by):
        v = by[k]
        print(k, f"успех {sum(x['success'] for x in v)}/{len(v)}", "с первой попытки", sum(x["success"] and x["attempts"] == 1 for x in v),
              "тактов", round(np.mean([x["ticks"] for x in v])), collections.Counter(x["reason"] for x in v if not x["success"]))
    print(f"{time.time() - t:.0f} с")
