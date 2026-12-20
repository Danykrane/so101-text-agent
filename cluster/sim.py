"""Сцена MuJoCo: SO-101, белая доска, темный стол, коробочка, мандарин, стеклянная миска, две камеры.

Модель руки: TheRobotStudio/SO-ARM100, Simulation/SO101 (Apache-2.0, model/LICENSE-SO-ARM100).
Единицы снаружи как в robotd: 5 углов в градусах мотора и гриппер в процентах.
Каждый Scene(seed) это новая случайная сцена: предметы, миска, доска, свет, текстуры, камеры.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl" if os.uname().sysname == "Linux" else "cgl")
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# Мотор → URDF: URDF = sign · (мотор − zero), поправки по камере (копия config/joint_map_agent.json).
# Гриппер там не откалиброван; здесь по ходу rmin/rmax: закрыт = −10° URDF, 0..100 % = 134.3° (на 75 % губка под 90°).
_JM = json.loads((HERE / "model" / "joint_map_agent.json").read_text())
assert all(_JM[j]["sign"] == 1 for j in JOINTS)
ZERO = np.array([_JM[j]["zero_deg"] for j in JOINTS[:5]] + [0.0])
GRIP_DEG0, GRIP_DEG_PER_PCT = -10.0, 1.343
FPS = 20
W, H = 320, 180
CAMS = ("wrist", "scene")
REST = np.array([0.0, -50.0, 30.0, 80.0, 90.0, 5.0])  # стартовая поза над доской
# Камера гриппера: калибровка зрения по 82 видам (f = 1203 px из 1920, дисторсия не моделируется),
# z сдвинут с 3.5 на −2.5 мм по контуру губок на отдельном кадре: ошибка 24.7 → 7 px.
# Боковая: подогнана по контуру руки с поправками нулей, ошибка контура 1.1 px из 1920. Повороты в градусах, угол вертикальный.
WRIST_CAM = dict(pos=(0.0049, 0.0716, -0.0025), tilt=-29.5, yaw=3.4, roll=-1.3, fovy=48.4)
SCENE_CAM = dict(pos=(0.1455, 0.5014, 0.1088), yaw=9.5, pitch=8.6, roll=-0.4, fovy=48.7)


def to_rad(m):
    m = np.asarray(m, float)
    out = np.radians(m - ZERO)
    out[5] = math.radians(GRIP_DEG0 + GRIP_DEG_PER_PCT * m[5])
    return out


def to_motor(q):
    out = np.degrees(np.asarray(q, float)) + ZERO
    out[5] = (math.degrees(q[5]) - GRIP_DEG0) / GRIP_DEG_PER_PCT
    return out


def _look(right, down):
    """Матрица камеры MuJoCo (x вправо, y вверх, смотрит по −z) из осей кадра."""
    r, u = np.array(right, float), -np.array(down, float)
    return np.stack([r, u, np.cross(r, u)], 1)


def _rot(axis, deg):
    q, R = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), math.radians(deg))
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def cam_pose(kind, c):
    if kind == "wrist":  # система gripper: губки вдоль −z, раскрытие +x = вправо в кадре, камера со стороны +y
        R = _look((1, 0, 0), (0, -1, 0))
        R = R @ _rot((1, 0, 0), c["tilt"]) @ _rot((0, 1, 0), c.get("yaw", 0.0)) @ _rot((0, 0, 1), c["roll"])
    else:  # камера слева от робота (+Y) смотрит в −Y, +X влево
        R = _look((-1, 0, 0), (0, 0, -1))
        R = R @ _rot((0, 1, 0), c["yaw"]) @ _rot((1, 0, 0), c["pitch"]) @ _rot((0, 0, 1), c["roll"])
    return np.array(c["pos"], float), _quat(R)


# --- процедурные текстуры ----------------------------------------------------------------


def _noise(rng, n, octaves=(4, 16, 64)):
    out = np.zeros((n, n))
    for o in octaves:
        k = rng.random((o, o))
        i = np.linspace(0, o - 1, n)
        a = np.clip(i.astype(int), 0, o - 2)
        f = i - a
        g = k[a][:, a] * np.outer(1 - f, 1 - f) + k[a + 1][:, a] * np.outer(f, 1 - f)
        g += k[a][:, a + 1] * np.outer(1 - f, f) + k[a + 1][:, a + 1] * np.outer(f, f)
        out += g / math.sqrt(o)
    out -= out.min()
    return out / out.max()


def _tex(rng, n, base, var, stripes=0.0):
    t = np.asarray(base, float)[None, None] + (_noise(rng, n)[..., None] - 0.5) * var
    if stripes:
        x = np.arange(n) * rng.uniform(0.05, 0.5) + 4 * _noise(rng, n, (3, 6))
        t = t + stripes * np.sin(x)[..., None]
    return (np.clip(t, 0, 1) * 255).astype(np.uint8)


def _clutter(rng, n, dark):
    """Фон: прямоугольники и круги случайных цветов поверх шума, вместо кухни."""
    t = _tex(rng, n, rng.uniform(0.02, 0.25, 3) if dark else rng.uniform(0.2, 0.8, 3), rng.uniform(0.05, 0.4))
    yy, xx = np.mgrid[:n, :n]
    for _ in range(rng.integers(4, 22)):
        col = np.clip(rng.uniform(0, 1) + rng.uniform(-0.15, 0.15, 3), 0, 1) * 255
        cx, cy, a, b = rng.integers(0, n, 2).tolist() + rng.integers(3, n // 4, 2).tolist()
        m = ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 < 1 if rng.random() < 0.35 else (abs(xx - cx) < a) & (abs(yy - cy) < b)
        t[m] = col.astype(np.uint8)
    return t


def _box_print(rng, n, base):
    """Крышка коробочки: рисунок из пятен и штрихов, как надпись Cookie."""
    t = _tex(rng, n, base, 0.08)
    yy, xx = np.mgrid[:n, :n]
    for _ in range(rng.integers(3, 8)):
        cx, cy, r = *rng.integers(0, n, 2), rng.integers(5, n // 4)
        d = np.hypot(xx - cx, yy - cy)
        col = np.clip(np.asarray(base) * rng.uniform(0.4, 1.3) + rng.uniform(-0.1, 0.1, 3), 0, 1) * 255
        t[(d < r) if rng.random() < 0.5 else (abs(d - r) < 2)] = col
    for _ in range(rng.integers(5, 25)):
        x, y = rng.integers(0, n - 8, 2)
        t[y : y + rng.integers(1, 8), x : x + rng.integers(1, 8)] = rng.uniform(0, 80)
    return t


def bowl_mesh(r_top, r_bot, h, t=0.003, n=48):
    """Тело вращения: наружный профиль, ободок, внутренний профиль. → вершины, грани."""
    prof = [(0.0005, 0), (r_bot, 0), (r_bot + (r_top - r_bot) * 0.6, h * 0.35), (r_top, h - 0.006), (r_top + 0.004, h - 0.003),
            (r_top + 0.003, h), (r_top - t, h), (r_top - t, h - 0.006), (r_bot + (r_top - r_bot) * 0.6 - t, h * 0.35 + t),
            (r_bot - t, 0.005), (0.0005, 0.005)]
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.array([[r * np.cos(x), r * np.sin(x), z] for r, z in prof for x in a])
    f = []
    for i in range(len(prof) - 1):
        for k in range(n):
            p, q, r, s = i * n + k, i * n + (k + 1) % n, (i + 1) * n + k, (i + 1) * n + (k + 1) % n
            f += [(p, q, s), (p, s, r)]
    return v, np.array(f)


# --- сцена ------------------------------------------------------------------------------


class Scene:
    OBJ = ("box", "mandarin")

    def __init__(self, seed, target=None, distractor=None, randomize=True, real_print=False):
        """target: 'box' | 'mandarin' | None (случайно). distractor: None | 'table' | 'bowl' | 'off'."""
        self.rng = rng = np.random.default_rng(seed)
        self.seed, self.randomize = seed, randomize
        u = (lambda a, b, c=None: rng.uniform(a, b)) if randomize else (lambda a, b, c=None: (a + b) / 2 if c is None else c)
        self.target = target or rng.choice(self.OBJ)
        self.other = "mandarin" if self.target == "box" else "box"
        self.distractor = distractor or rng.choice(["off", "table", "bowl"], p=[0.4, 0.35, 0.25])
        s = self.spec = mujoco.MjSpec.from_file(str(HERE / "model" / "so101_new_calib.xml"))
        s.option.timestep = 0.0025
        s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        s.option.impratio = 10
        s.visual.global_.offwidth, s.visual.global_.offheight = 960, 540
        s.visual.map.znear, s.visual.map.zfar = 0.01, 8
        s.visual.quality.shadowsize = 2048
        s.stat.extent, s.stat.center = 1.0, [0.2, 0, 0]
        self._arm(s, u)
        self._stage(s, u)
        self._objects(s, u)
        self._cams(s, u)
        self.m = s.compile()
        self.d = mujoco.MjData(self.m)
        self._r = None
        self._post()

    def _arm(self, s, u):
        white = np.clip(np.array([u(0.62, 0.95, 0.85)] * 3) + [0, u(-0.02, 0.01, 0), u(-0.1, 0.0, -0.04)], 0, 1)
        for mat in s.materials:
            mat.rgba = [0.06, 0.06, 0.07, 1] if "sts3215" in mat.name else [*white, 1]
            mat.specular, mat.shininess = 0.25, 0.3
        for g in list(s.geoms):
            if g.classname.name == "collision":
                s.delete(g)
        fr = u(0.7, 1.2, 1.0)
        kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=1, conaffinity=1, group=3, friction=[fr, 0.02, 0.002], condim=4,
                  solref=[0.008, 1], rgba=[1, 0, 0, 0.4])

        def box(body, x, y, z):
            c = [sum(v) / 2000 for v in (x, y, z)]
            s.body(body).add_geom(pos=c, size=[(v[1] - v[0]) / 2000 for v in (x, y, z)], **kw)

        # неподвижная губка и корпус (система gripper), подвижная губка (своя система); профиль снят с STL
        for b in (((-16.5, -8), (-6, 6), (-104, -89)), ((-25, -10.5), (-8.5, 8.5), (-89, -61)),
                  ((-34, -12.5), (-11, 11), (-61, -41)), ((-35, 28), (-24, 24), (-41, -2))):
            box("gripper", *b)
        for b in (((-12, -5), (-82, -75), (14.5, 23.5)), ((-10.5, 1), (-75, -60), (12, 26)), ((-8.3, 5), (-60, -30), (9.5, 28.5)),
                  ((-9, 9), (-30, 8), (-4, 42))):
            box("moving_jaw_so101_v1", *b)
        for a in s.actuators:  # P-регулятор серво: сила губок ограничена, рука жесткая
            if a.name == "gripper":
                a.gainprm[0], a.biasprm[1], a.biasprm[2] = 20, -20, -0.5
                a.forcerange = [-1.6, 1.6]
        s.body("gripper").add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.019, 0.018, 0.002], pos=[0, 0.045, 0.010], contype=0, conaffinity=0,
                                   rgba=[*white, 1])  # кронштейн камеры

    def _stage(self, s, u):
        rng, wb = self.rng, s.worldbody
        self.z0 = z0 = u(-0.006, 0.002, -0.002)  # верх доски относительно базы: −2 мм по калибровке зрения
        self.board = (-0.11, u(0.24, 0.36, 0.27), -u(0.10, 0.24, 0.13), u(0.20, 0.32, 0.25))  # x0 x1 y0 y1
        tex = lambda name, img: self._tex(s, name, img)
        w = u(0.72, 0.98, 0.9)
        tex("board", _tex(rng, 128, [w, w * u(0.96, 1), w * u(0.9, 1.0)], u(0.02, 0.08)))
        dark = rng.random() < 0.75 or not self.randomize
        c = rng.uniform(0.01, 0.12, 3) if dark else rng.uniform(0.1, 0.7, 3)
        tex("table", _tex(rng, 256, c, u(0.02, 0.25), u(0, 0.06)))
        for i in range(4):
            tex(f"wall{i}", _clutter(rng, 256, dark=rng.random() < 0.7))
        x0, x1, y0, y1 = self.board
        G = mujoco.mjtGeom
        hit = dict(contype=1, conaffinity=1, friction=[0.6, 0.01, 0.001], condim=4)
        wb.add_geom(name="board", type=G.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.003], pos=[(x0 + x1) / 2, (y0 + y1) / 2, z0 - 0.003],
                    material="board", **hit)
        zt = z0 - u(0.006, 0.014, 0.007)
        wb.add_geom(name="table", type=G.mjGEOM_BOX, size=[0.9, 0.7, 0.01], pos=[0.2, 0, zt - 0.01], material="table", **hit)
        wb.add_geom(type=G.mjGEOM_BOX, size=[0.048, 0.054, 0.012], pos=[0.02, 0, -0.0125], rgba=[0.85, 0.85, 0.83, 1], contype=0, conaffinity=0)
        d = [u(0.45, 1.0), u(0.45, 1.0), 1.3, 0.8]
        for i, (p, sz) in enumerate((([0.2, -0.1 - d[0], 0.5], [1.6, 0.01, 1.2]), ([0.35 + d[1], 0, 0.5], [0.01, 1.6, 1.2]),
                                     ([0.2, d[2], 0.5], [1.6, 0.01, 1.2]), ([-d[3], 0, 0.5], [0.01, 1.6, 1.2]))):
            wb.add_geom(type=G.mjGEOM_BOX, size=sz, pos=p, material=f"wall{i}", contype=0, conaffinity=0)
        if self.randomize:  # посторонние вещи за доской: чайник, банки, второй апельсин
            for _ in range(rng.integers(0, 7)):
                side = rng.random() < 0.5
                p = [rng.uniform(-0.1, 0.6), rng.uniform(y0 - 0.28, y0 - 0.09), 0] if side else [rng.uniform(x1 + 0.08, x1 + 0.3), rng.uniform(-0.4, 0.35), 0]
                r, h = rng.uniform(0.015, 0.07), rng.uniform(0.01, 0.12)
                t = rng.choice([G.mjGEOM_CYLINDER, G.mjGEOM_BOX, G.mjGEOM_ELLIPSOID])
                col = rng.uniform(0, 1, 3) if rng.random() < 0.5 else np.full(3, rng.uniform(0, 1))
                wb.add_geom(type=t, size=[r, h, 0] if t == G.mjGEOM_CYLINDER else [r, rng.uniform(0.015, 0.07), h], pos=[p[0], p[1], zt + h],
                            euler=[0, 0, rng.uniform(0, 3)], rgba=[*col, 1], contype=0, conaffinity=0)
        for i in range(rng.integers(1, 4) if self.randomize else 2):
            p = np.array([rng.uniform(-0.5, 0.9), rng.uniform(-0.6, 0.9), rng.uniform(0.35, 1.3)]) if self.randomize else np.array([[0.7, 0.2, 0.5], [0, 0.5, 1.2]][i])
            b = u(0.08, 0.42, 0.30)
            col = np.clip(b * np.array([1, u(0.8, 1.05, 0.95), u(0.6, 1.15, 0.85)]), 0, 1)
            wb.add_light(pos=p, dir=np.array([0.2, 0, 0]) - p, diffuse=col, specular=col * u(0.2, 0.8), castshadow=i < 2,
                         type=mujoco.mjtLightType.mjLIGHT_SPOT, cutoff=80, exponent=u(1, 10), attenuation=[1, 0, 0])
        a = u(0.10, 0.32, 0.22)
        s.visual.headlight.ambient = [a] * 3
        s.visual.headlight.diffuse = [u(0.0, 0.18, 0.1)] * 3
        s.visual.headlight.specular = [0.0] * 3

    @classmethod
    def _tex(cls, s, name, img, **kw):
        t = s.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=img.shape[1], height=img.shape[0], nchannel=3)
        t.data = img.tobytes()
        cls._mat(s, name, **kw)

    @staticmethod
    def _mat(s, name, **kw):
        m = s.add_material(name=name, specular=kw.pop("specular", 0.15), shininess=0.4, **kw)
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
        return m

    def _place(self, r, ang):
        return np.array([0.0388 + r * math.cos(ang), r * math.sin(ang)])

    def _objects(self, s, u):
        rng, G = self.rng, mujoco.mjtGeom
        hs = self.half = {
            "box": np.array([u(0.021, 0.027, 0.025), u(0.019, 0.024, 0.0225), u(0.008, 0.012, 0.010)]),
            "mandarin": np.array([u(0.024, 0.030, 0.0275)] * 2 + [u(0.021, 0.027, 0.025)]),
        }
        self.bowl_r, self.bowl_h = u(0.062, 0.080, 0.070), u(0.050, 0.072, 0.062)
        x0, x1, y0, y1 = self.board
        for _ in range(5000):  # раскладка: миска сбоку, предметы в рабочей зоне, без пересечений
            bowl = self._place(rng.uniform(0.13, 0.20), rng.choice([-1, 1], p=[0.35, 0.65]) * math.radians(rng.uniform(35, 80)))
            obj = self._place(rng.uniform(0.125, 0.225), math.radians(rng.uniform(-50, 50)))
            oth = self._place(rng.uniform(0.10, 0.26), math.radians(rng.uniform(-60, 60)))
            on = lambda p, m: x0 + m < p[0] < x1 - m and y0 + m < p[1] < y1 - m
            if not (on(obj, 0.03) and on(bowl, 0.045)):
                continue
            if bowl[0] - self.bowl_r < 0.075 and abs(bowl[1]) - self.bowl_r < 0.062:
                continue
            if np.linalg.norm(obj - bowl) < self.bowl_r + 0.075:
                continue
            if self.distractor == "table" and (not on(oth, 0.03) or np.linalg.norm(oth - bowl) < self.bowl_r + 0.05 or np.linalg.norm(oth - obj) < 0.085):
                continue
            break
        else:
            raise RuntimeError("раскладка не найдена")
        self.bowl_xy = bowl
        v, f = bowl_mesh(self.bowl_r, self.bowl_r * u(0.6, 0.75, 0.68), self.bowl_h)
        s.add_mesh(name="bowl", uservert=v.ravel(), userface=f.ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        b = s.worldbody.add_body(name="bowl", pos=[*bowl, self.z0])
        al, tint = u(0.10, 0.28, 0.16), u(0.75, 1.0, 0.9)
        s.add_material(name="glass", rgba=[tint, 1, 1, al], specular=1.0, shininess=0.9, reflectance=0.0)
        s.add_material(name="rim", rgba=[tint, 1, 1, min(1, al * 2.5)], specular=1.0, shininess=0.9)
        b.add_geom(type=G.mjGEOM_MESH, meshname="bowl", material="glass", contype=0, conaffinity=0)
        hit = dict(contype=1, conaffinity=1, friction=[0.4, 0.01, 0.001], condim=4, group=3)
        rb = self.bowl_r * 0.8
        b.add_geom(type=G.mjGEOM_CYLINDER, size=[self.bowl_r * 0.75, 0.0025, 0], pos=[0, 0, 0.0025], **hit)
        for k in range(20):
            a = 2 * math.pi * k / 20
            lean = math.atan2(self.bowl_r - rb, self.bowl_h)
            b.add_geom(type=G.mjGEOM_BOX, size=[0.002, math.pi * self.bowl_r / 20 * 1.1, self.bowl_h / 2], pos=[(rb + self.bowl_r) / 2 * math.cos(a), (rb + self.bowl_r) / 2 * math.sin(a), self.bowl_h / 2],
                       quat=_quat(_rot((0, 0, 1), math.degrees(a)) @ _rot((0, 1, 0), math.degrees(lean))), **hit)
            p = lambda x: [self.bowl_r * math.cos(x), self.bowl_r * math.sin(x), self.bowl_h - 0.002]
            b.add_geom(type=G.mjGEOM_CAPSULE, size=[0.0028, 0, 0], fromto=p(a) + p(a + 2 * math.pi / 20), material="rim", contype=0, conaffinity=0)
        pink = np.clip(np.array([0.80, 0.52, 0.48]) + (rng.uniform(-0.12, 0.12, 3) if self.randomize else 0), 0, 1)
        self._tex(s, "print", _box_print(rng, 96, pink))
        orange = np.clip(np.array([0.90, 0.45, 0.08]) + (rng.uniform(-0.1, 0.1, 3) if self.randomize else 0), 0, 1)
        self._tex(s, "peel", _tex(rng, 96, orange, 0.18), specular=0.3)
        pos = {self.target: obj, self.other: {"off": (0.2, 3.0), "table": oth, "bowl": bowl + rng.uniform(-0.012, 0.012, 2)}[self.distractor]}
        for n in self.OBJ:
            z = self.z0 + hs[n][2] + (0.012 if n == self.other and self.distractor == "bowl" else 0.001)
            if n == self.other and self.distractor == "off":
                z = -2.0
            o = s.worldbody.add_body(name=n, pos=[*pos[n], z], euler=[0, 0, rng.uniform(-math.pi, math.pi)])
            o.add_freejoint(name=n)
            kw = dict(contype=1, conaffinity=1, friction=[1.0, 0.02, 0.0015], condim=6, solref=[0.008, 1])
            if n == "box":
                o.add_geom(name=n, type=G.mjGEOM_BOX, size=hs[n], mass=0.04, rgba=[*pink, 1], **kw)
                # крышка с рисунком: тонкая пластина, чтобы текстура легла по плоскости
                o.add_geom(type=G.mjGEOM_BOX, size=[*(hs[n][:2] * 0.99), 0.0004], pos=[0, 0, hs[n][2]], material="print", contype=0, conaffinity=0, mass=0)
            else:
                o.add_geom(name=n, type=G.mjGEOM_ELLIPSOID, size=hs[n], mass=0.07, material="peel", **kw)
                o.add_geom(type=G.mjGEOM_CYLINDER, size=[0.0035, 0.001, 0], pos=[0, 0, hs[n][2]], rgba=[0.1, 0.12, 0.04, 1], contype=0, conaffinity=0, mass=0)
        if self.distractor == "off":
            s.body(self.other).gravcomp = 1
        # рука человека для помех: предплечье и кисть, вне кадра, пока не нужна
        skin = np.array([0.85, 0.62, 0.50]) * u(0.5, 1.1, 1.0)
        hnd = s.worldbody.add_body(name="hand", mocap=True, pos=[0, 0, -3])
        hk = dict(contype=0, conaffinity=0, rgba=[*np.clip(skin, 0, 1), 1])
        hnd.add_geom(type=G.mjGEOM_ELLIPSOID, size=[0.045, 0.04, 0.018], pos=[0.05, 0, 0.035], **hk)
        for k in range(4):
            hnd.add_geom(type=G.mjGEOM_CAPSULE, size=[0.008, 0, 0], fromto=[0.02, -0.026 + 0.017 * k, 0.04, -0.028, -0.02 + 0.013 * k, 0.005], **hk)
        hnd.add_geom(type=G.mjGEOM_CAPSULE, size=[0.009, 0, 0], fromto=[0.06, 0.035, 0.03, 0.01, 0.03, 0.0], **hk)
        sleeve = [*rng.uniform(0, 1, 3), 1]
        hnd.add_geom(type=G.mjGEOM_CAPSULE, size=[0.027, 0, 0], fromto=[0.09, 0, 0.045, 0.45, 0, 0.16], contype=0, conaffinity=0, rgba=sleeve if rng.random() < 0.6 else hk["rgba"])

    def _cams(self, s, u):
        rng, k = self.rng, 1.0 if self.randomize else 0.0
        c = dict(WRIST_CAM)
        c["pos"] = np.array(c["pos"]) + k * rng.uniform(-0.007, 0.007, 3)
        for a, e in (("tilt", 3), ("roll", 2), ("fovy", 4)):
            c[a] += k * rng.uniform(-e, e)
        c["yaw"] = c.get("yaw", 0.0) + k * rng.uniform(-3, 3)
        p, q = cam_pose("wrist", c)
        s.body("gripper").add_camera(name="wrist", pos=p, quat=q, fovy=c["fovy"])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)  # плата камеры: сразу за объективом, чтобы не закрывала кадр
        s.body("gripper").add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.019, 0.019, 0.002], pos=p + R.reshape(3, 3)[:, 2] * 0.012, quat=q,
                                   contype=0, conaffinity=0, rgba=[0.05, 0.05, 0.06, 1])
        c = dict(SCENE_CAM)  # ноутбук двигают: разброс заметно больше
        c["pos"] = np.array(c["pos"]) + k * rng.uniform([-0.07, -0.10, -0.04], [0.07, 0.12, 0.10])
        for a, e in (("yaw", 5), ("pitch", 5), ("roll", 2), ("fovy", 3)):
            c[a] += k * rng.uniform(-e, e)
        p, q = cam_pose("scene", c)
        s.worldbody.add_camera(name="scene", pos=p, quat=q, fovy=c["fovy"])

    def _post(self):
        m, d = self.m, self.d
        self.qa = np.array([m.joint(n).qposadr[0] for n in JOINTS])
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        self.free = {n: m.joint(n).qposadr[0] for n in self.OBJ}
        self.dofs = {n: m.joint(n).dofadr[0] for n in self.OBJ}
        self.geom = {n: m.geom(n).id for n in self.OBJ}
        self.hand_id = m.body("hand").mocapid[0]
        self.jaw_geoms = [{g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id and m.geom_contype[g]} for b in ("gripper", "moving_jaw_so101_v1")]
        j = self.rng.uniform(-1, 1, 6) * ([12, 6, 6, 6, 10, 4] if self.randomize else 0)
        self.cmd = REST + j
        d.qpos[self.qa] = to_rad(self.cmd)
        d.ctrl[:] = to_rad(self.cmd)
        self.grabbed = None  # (предмет, позиция относительно ладони): тело ведет рука человека
        self.t = 0.0
        for _ in range(120):
            mujoco.mj_step(m, d)

    # --- управление -----------------------------------------------------------------------

    def step(self, action):
        """Один такт 1/FPS: цель в единицах мотора, внутри такта интерполяция как у драйвера 100 Гц."""
        a0, a1 = self.cmd.copy(), np.asarray(action, float).copy()
        a1[5] = np.clip(a1[5], 0, 100)
        n = round(1 / FPS / self.m.opt.timestep)
        for k in range(1, n + 1):
            self.d.ctrl[:] = np.clip(to_rad(a0 + (a1 - a0) * k / n), self.ctrl_lo, self.ctrl_hi)
            if self.grabbed:
                self._carry()
            mujoco.mj_step(self.m, self.d)
        self.cmd, self.t = a1, self.t + 1 / FPS

    def _carry(self):
        n, off = self.grabbed
        a = self.free[n]
        self.d.qpos[a : a + 3] = self.d.mocap_pos[self.hand_id] + off
        self.d.qvel[self.dofs[n] : self.dofs[n] + 6] = 0

    def move_hand(self, pos, yaw):
        self.d.mocap_pos[self.hand_id] = pos
        self.d.mocap_quat[self.hand_id] = _quat(_rot((0, 0, 1), math.degrees(yaw)))

    def grab(self, n):
        self.grabbed = (n, self.pos(n) - self.d.mocap_pos[self.hand_id])

    # --- истинное состояние ---------------------------------------------------------------

    def state(self):
        return to_motor(self.d.qpos[self.qa])

    def pos(self, n):
        return self.d.qpos[self.free[n] : self.free[n] + 3].copy()

    def yaw(self, n):
        R = self.d.body(n).xmat.reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def held(self, n):
        """Касается обеих губок."""
        g, hit = self.geom[n], [False, False]
        for c in self.d.contact[: self.d.ncon]:
            if g in (c.geom1, c.geom2):
                o = c.geom2 if c.geom1 == g else c.geom1
                for i in (0, 1):
                    hit[i] |= o in self.jaw_geoms[i]
        return all(hit) and self.grabbed is None

    def in_bowl(self, n):
        p = self.pos(n)
        return bool(np.linalg.norm(p[:2] - self.bowl_xy) < self.bowl_r * 0.92 and self.z0 < p[2] < self.z0 + self.bowl_h and not self.held(n) and self.grabbed is None)

    def label(self, n):
        """0 потерян (лежит не там, унесли), 1 в губках, 2 в миске."""
        return 2 if self.in_bowl(n) else 1 if self.held(n) else 0

    def render(self, cam, w=W, h=H):
        if self._r is None or (self._r.width, self._r.height) != (w, h):
            self.close()
            self._r = mujoco.Renderer(self.m, h, w)
        self._r.update_scene(self.d, cam)
        return self._r.render().copy()

    def close(self):
        if self._r is not None:
            self._r.close()
            self._r = None


if __name__ == "__main__":
    import time

    import cv2

    rows = []
    for seed in range(6):
        t = time.time()
        sc = Scene(seed)
        t1 = time.time()
        ims = [sc.render(c) for c in CAMS]
        print(seed, sc.target, sc.distractor, f"сборка {t1 - t:.2f} с, 2 кадра {time.time() - t1:.3f} с", sc.label(sc.target))
        sc.move_hand([*sc.pos(sc.target)[:2], sc.z0 + 0.03], 0.5) if seed == 5 else None
        rows.append(np.hstack(ims))
        sc.close()
    g = np.vstack([np.hstack(rows[i : i + 2]) for i in (0, 2, 4)])
    cv2.imwrite("/tmp/so101_scene.jpg" if not os.environ.get("OUT") else os.environ["OUT"], g[..., ::-1])
