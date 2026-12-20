"""Камеры агента: пиксель ↔ база, форма предмета по маске. Без нейросетей и без Qt.

Углы суставов берутся с нулями из config/cameras_agent.json (`joint_add_deg`, `gripper_scale`), а не из
joint_map.json: калибровка камеры и нули суставов решены вместе, порознь они не имеют смысла.
Система базы: +X вперед, +Y влево, +Z вверх, метры.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from kinematics import HERE, JOINTS, URDF_PATH, Robot, _axis_angle, _transform

CONFIG = HERE / "config" / "cameras_agent.json"


@dataclass
class Pose:
    """Камера в момент кадра: внутренние параметры для размера кадра + поза в базе."""

    f: float
    cx: float
    cy: float
    k1: float
    k2: float
    R: np.ndarray  # оси камеры (x вправо, y вниз, z вперед) столбцами в базе
    C: np.ndarray  # центр
    w: int
    h: int

    def project(self, P: np.ndarray) -> np.ndarray:
        """Точки базы (N×3) → пиксели (N×2), NaN за камерой."""
        c = (np.asarray(P, float).reshape(-1, 3) - self.C) @ self.R
        z = np.where(c[:, 2] > 1e-3, c[:, 2], np.nan)
        xy = c[:, :2] / z[:, None]
        r2 = np.minimum((xy**2).sum(1, keepdims=True), 2.0)
        return xy * (1 + self.k1 * r2 + self.k2 * r2 * r2) * self.f + [self.cx, self.cy]

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Пиксели (N×2) → направления в базе (N×3), единичные."""
        x = (np.asarray(uv, float).reshape(-1, 2) - [self.cx, self.cy]) / self.f
        y = x.copy()
        for _ in range(8):
            r2 = (y**2).sum(1, keepdims=True)
            y = x / (1 + self.k1 * r2 + self.k2 * r2 * r2)
        d = np.c_[y, np.ones(len(y))] @ self.R.T
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def to_plane(self, uv: np.ndarray, z: float) -> np.ndarray:
        """Пиксели → точки плоскости z (N×3), NaN если луч ее не пересекает."""
        d = self.rays(uv)
        t = np.where(np.abs(d[:, 2]) > 1e-6, (z - self.C[2]) / np.where(np.abs(d[:, 2]) > 1e-6, d[:, 2], 1), np.nan)
        return self.C + d * np.where(t > 0, t, np.nan)[:, None]


class Rig:
    """Камеры и рука. q_motor: 6 чисел, как в robotd. Камера в конфиге = раздел с полем size; без T она не привязана."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or json.loads(CONFIG.read_text(encoding="utf-8"))
        self.robot = Robot()
        self.add = np.array([self.cfg["joint_add_deg"][n] for n in JOINTS])
        self.mul = np.r_[np.ones(5), self.cfg["gripper_scale"]]
        self.board_z = float(self.cfg["board"]["z"])
        self.lost: set[str] = set()  # камеры, которые сдвинули: старая поза неверна

    def urdf(self, q_motor) -> np.ndarray:
        return np.radians(np.asarray(q_motor, float) * self.mul + self.add)

    def ee(self, q_motor) -> np.ndarray:
        return self.robot.fk(self.urdf(q_motor)[:5])

    def pose(self, camera: str, q_motor, w: int, h: int, stale: bool = False) -> Pose | None:
        """None: камера не привязана или ее сдвинули. stale=True: отдать и старую позу сдвинутой."""
        c = self.cfg.get(camera)
        if not c or "T" not in c or (camera in self.lost and not stale):
            return None
        T = np.array(c["T"], float)
        if camera == "wrist":
            if not np.isfinite(q_motor).all():
                return None  # робот без питания: где гриппер, неизвестно
            T = self.ee(q_motor) @ T
        s = w / c["size"][0]
        return Pose(c["f"] * s, c["cx"] * s, c["cy"] * s * (h / w) / (c["size"][1] / c["size"][0]), c["k1"], c["k2"],
                    T[:3, :3], T[:3, 3], w, h)

    def links(self, q_motor) -> dict[str, np.ndarray]:
        q, T, todo = self.urdf(q_motor), {"base_link": np.eye(4)}, list(self.robot.joints.values())
        while todo:
            for j in list(todo):
                if j.parent in T:
                    A = T[j.parent] @ j.origin
                    if j.revolute:
                        R = np.eye(4)
                        R[:3, :3] = _axis_angle(j.axis, q[JOINTS.index(j.name)])
                        A = A @ R
                    T[j.child] = A
                    todo.remove(j)
        return T

    def arm_points(self, q_motor, only: tuple[str, ...] | None = None) -> np.ndarray:
        T = self.links(q_motor)
        return np.vstack([P @ T[n][:3, :3].T + T[n][:3, 3] for n, P in link_points().items() if only is None or n in only])

    def arm_mask(self, camera: str, q_motor, w: int, h: int, only=None, pose: Pose | None = None, grow: int = 0) -> np.ndarray:
        """Где на кадре рука (True). Считается на кадре 480 px и растягивается."""
        s = 480 / w
        pose = pose or self.pose(camera, q_motor, w, h)
        if pose is None:
            return np.zeros((h, w), bool)
        uv = pose.project(self.arm_points(q_motor, only)) * s
        hs = int(round(h * s))
        uv = uv[np.isfinite(uv).all(1)]
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < 480) & (uv[:, 1] >= 0) & (uv[:, 1] < hs)].astype(int)
        m = np.zeros((hs, 480), np.uint8)
        m[uv[:, 1], uv[:, 0]] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        if grow:
            m = cv2.dilate(m, np.ones((2 * grow + 1,) * 2, np.uint8))
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def roles(devices: list[dict], cfg: dict | None = None) -> dict[str, dict]:
    """Устройства robotd (/cameras: index, name, uid) → {имя камеры агента: устройство}. Сначала по uid, потом по имени, если
    оно одно такое. Камеры нет в конфиге: остается под именем устройства, координат не дает, но живое ищет."""
    cfg = cfg or json.loads(CONFIG.read_text(encoding="utf-8"))
    known = {k: c for k, c in cfg.items() if isinstance(c, dict) and "size" in c}
    out, rest = {}, list(devices)
    for key in ("uid", "name"):
        for cam, c in known.items():
            same = [d for d in rest if c.get(key) and d.get(key) == c[key]]
            if cam not in out and len(same) == 1:
                out[cam] = same[0]
                rest.remove(same[0])
    for d in rest:
        name = d["name"]
        out[name if name not in out else f"{name} #{d['index']}"] = d
    return out


JAWS = ("gripper_link", "moving_jaw_so101_v1_link")


@lru_cache(1)
def link_points(step: float = 0.002) -> dict[str, np.ndarray]:
    """Точки поверхности звеньев из STL модели, прорежены до step метров."""
    import xml.etree.ElementTree as ET

    out, rng = {}, np.random.default_rng(0)
    for link in ET.parse(URDF_PATH).getroot().findall("link"):
        parts = []
        for v in link.findall("visual"):
            mesh = v.find("geometry/mesh")
            if mesh is None:
                continue
            raw = (URDF_PATH.parent / mesh.get("filename").replace("package://", "")).read_bytes()
            n = int.from_bytes(raw[80:84], "little")
            tri = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)["v"].astype(float)
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
            k = rng.choice(n, int(4 * area.sum() / step**2), p=area / area.sum())
            P = np.einsum("nk,nkj->nj", rng.dirichlet([1, 1, 1], len(k)), tri[k])
            o = v.find("origin")
            T = np.eye(4) if o is None else _transform(*[[float(x) for x in o.get(a, "0 0 0").split()] for a in ("xyz", "rpy")])
            parts.append(P @ T[:3, :3].T + T[:3, 3])
        if parts:
            P = np.vstack(parts)
            out[link.get("name")] = P[np.unique(np.round(P / step).astype(int), axis=0, return_index=True)[1]]
    return out


# --- форма предмета по маске --------------------------------------------------------------
#
# Предмет стоит на плоскости z = z0. Форма (коробка, шар, миска) проецируется в кадр, и в 32 направлениях
# сравнивается, докуда достают проекция и маска. Направления, где маску обрезал край кадра или губка,
# выбрасываются. Неизвестная высота держится априорным значением для вида предмета.


@dataclass(frozen=True)
class Shape:
    kind: str  # box | ball | bowl
    size: tuple[float, float, float]  # ожидаемые длина, ширина, высота, м
    spread: tuple[float, float]  # разброс ln(размера в плане) и ln(высоты)


DIRS = np.c_[np.cos(np.arange(32) * math.pi / 16), np.sin(np.arange(32) * math.pi / 16)]
_A = np.arange(24) * math.pi / 12
_RING = np.c_[np.cos(_A), np.sin(_A), 0 * _A]


def solid(shape: Shape, p: np.ndarray, z0: float, C: np.ndarray) -> np.ndarray:
    """Точки, выпуклая оболочка проекции которых = силуэт. p = x, y, yaw, ln L, ln W, ln H."""
    L, W, H = np.exp(p[3:6])
    if shape.kind == "ball":
        c, r = np.array([p[0], p[1], z0 + L / 2]), L / 2
        v = C - c
        d = max(np.linalg.norm(v), r * 1.05)
        v = v / d
        a = np.cross(v, [0.0, 0.0, 1.0] if abs(v[2]) < 0.9 else [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(v, a)
        return c + v * r * r / d + r * math.sqrt(1 - (r / d) ** 2) * (_RING[:, :1] * a + _RING[:, 1:2] * b)
    if shape.kind == "bowl":
        return np.array([p[0], p[1], z0]) + np.vstack([_RING * L / 2 + [0, 0, H], _RING * L * 0.36])
    c, s = math.cos(p[2]), math.sin(p[2])
    q = np.array([[i * L / 2, j * W / 2, k * H] for i in (-1, 1) for j in (-1, 1) for k in (0, 1)])
    return np.c_[q[:, 0] * c - q[:, 1] * s + p[0], q[:, 0] * s + q[:, 1] * c + p[1], q[:, 2] + z0]


def fit(shape: Shape, mask: np.ndarray, pose: Pose, z0: float, blocked: np.ndarray | None = None, px: float = 3.0):
    """Маска → (xyz центра, (L, W, H), yaw, sigma, невязка px) или None.

    px: ожидаемая ошибка контура в пикселях этого кадра (маска + калибровка), из нее считается sigma.
    """
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)[:, 0].astype(float)
    if len(c) < 12:
        return None
    reach = c @ DIRS.T
    tip = c[reach.argmax(0)]
    edge = (tip[:, 0] < 3) | (tip[:, 1] < 3) | (tip[:, 0] > pose.w - 4) | (tip[:, 1] > pose.h - 4)
    if blocked is not None:
        k = max(3, pose.w // 120)
        near = cv2.dilate(blocked.astype(np.uint8), np.ones((2 * k + 1,) * 2, np.uint8))
        edge |= near[tip[:, 1].astype(int), tip[:, 0].astype(int)] > 0
    use = ~edge
    if use.sum() < 8:
        return None
    reach = reach.max(0)
    prior = np.log(shape.size)
    start = pose.to_plane([c.min(0) / 2 + c.max(0) / 2], z0 + shape.size[2] / 2)[0]
    if not np.isfinite(start).all():
        return None
    best = None
    for yaw in (0.0, math.pi / 4) if shape.kind == "box" else (0.0,):
        p = np.r_[start[:2], yaw, prior]
        if shape.kind == "box":  # начальный угол: минимальный прямоугольник контура на плоскости верха
            top = pose.to_plane(c[::4], z0 + shape.size[2])
            if np.isfinite(top).all():
                (_, (a, b), ang) = cv2.minAreaRect((top[:, :2] * 1000).astype(np.float32))
                p[2] += math.radians(ang)

        def err(p):
            uv = pose.project(solid(shape, p, z0, pose.C))
            if not np.isfinite(uv).all():
                return None
            r = np.where(use, ((uv @ DIRS.T).max(0) - reach) / px, 0.0)
            r = np.sign(r) * np.minimum(np.abs(r), 25)
            reg = [(p[3] - prior[0]) / shape.spread[0], (p[4] - prior[1]) / shape.spread[0], (p[5] - prior[2]) / shape.spread[1]]
            if shape.kind != "box":
                reg += [(p[4] - p[3]) * 100, p[2] * 100, (p[5] - p[3] - (prior[2] - prior[0])) / 0.15]
            return np.r_[r, reg]

        e, lam = err(p), 1e-2
        if e is None:
            continue
        step = np.array([1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-3])
        for _ in range(40):
            J = np.zeros((len(e), 6))
            for k in range(6):
                d = np.zeros(6)
                d[k] = step[k]
                e2 = err(p + d)
                J[:, k] = 0 if e2 is None else (e2 - e) / step[k]
            A = J.T @ J
            dp = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), J.T @ e)
            dp = np.clip(dp, -0.5, 0.5)
            new = err(p + dp)
            if new is not None and new @ new < e @ e:
                done = e @ e - new @ new < 1e-3
                p, e, lam = p + dp, new, max(lam / 4, 1e-6)
                if done:
                    break
            else:
                lam *= 6
                if lam > 1e6:
                    break
        if best is None or e @ e < best[1] @ best[1]:
            best = p, e, J
    if best is None:
        return None
    p, e, J = best
    rms = float(np.sqrt(np.mean((e[:32][use] * px) ** 2)))
    # соседние направления опираются на те же точки, независимых примерно 8: отсюда множитель 4
    cov = np.linalg.pinv(J[:32].T @ J[:32] / 4 + J[32:].T @ J[32:] + 1e-9 * np.eye(6)) * max(1.0, (rms / px) ** 2)
    sigma = float(math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2])[-1], 0)))
    L, W, H = np.exp(p[3:6])
    yaw = p[2]
    if W > L:
        L, W, yaw = W, L, yaw + math.pi / 2
    if shape.kind == "ball":
        H = L
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    return np.array([p[0], p[1], z0 + H / 2]), (float(L), float(W), float(H)), float(yaw), sigma, rms
