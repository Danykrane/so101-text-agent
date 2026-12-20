"""Карта предметов: наблюдения всех камер → один список с устойчивыми номерами и памятью. Руку не двигает."""

from __future__ import annotations

import itertools
import math
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from agent.contracts import Detection, Frame, ObjectQuery, Scene, SceneObject

LOW = {"wrist": 0.30}  # порог уверенности сети для карты; у неподвижных камер 0.35
TAKES = ("orange", "box")  # за них брать и похожие имена: мандарин сбоку сеть зовет яблоком (решает цвет), палетку кубиком (решает высота)
GONE_N, GONE_S = 4, 1.5  # место видно, а предмета нет столько взглядов и секунд подряд → с карты убрать
MEMORY_S = 600.0
MOVED_S = 3.0  # с: предмет того же вида, пропавший на столько, мог просто переехать


@dataclass
class Item:
    id: int
    group: str
    query: ObjectQuery
    xyz: np.ndarray
    size: tuple[float, float, float]
    yaw: float
    sigma: float
    t: float  # когда видели последний раз
    cameras: list[str] = field(default_factory=list)
    outlines: dict[str, list] = field(default_factory=dict)
    inside: int | None = None
    missed: int = 0
    since: float = 0.0  # с какого времени не находится на видном месте


def contour(mask: np.ndarray, n: int = 40) -> list[tuple[float, float]]:
    """Внешний контур маски, доли ширины и высоты кадра, не больше n точек."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return []
    c, eps = max(cs, key=cv2.contourArea), mask.shape[1] / 960
    while len(p := cv2.approxPolyDP(c, eps, True)) > n:
        eps *= 1.4
    h, w = mask.shape
    return [(round(float(x) / w, 4), round(float(y) / h, 4)) for x, y in p[:, 0]]


class Map:
    def __init__(self, vision):
        self.v, self.items, self.ids, self.lock = vision, [], itertools.count(1), threading.Lock()

    def update(self, frames: list[Frame]) -> Scene:
        v = self.v
        now = max((f.t for f in frames), default=0.0)
        dark = v.blind(frames)
        cams = {}
        for f in frames:
            note = dark.get(f.camera) or ("" if v.sharp(f) else "не в фокусе")
            if f.camera == "wrist" and not np.isfinite(f.q_motor).all():
                note = "углы руки неизвестны: робот без питания"
            h, w = f.image.shape[:2]
            cams[f.camera] = {"index": None, "t": f.t, "ok": v.rig.pose(f.camera, f.q_motor, w, h) is not None, "note": note,
                              **({"blind": True} if f.camera in dark else {})}  # зону не показывает: пустоту не доказывает
        v.keeper.look(frames, {c for c, n in dark.items() if n != "доски не видно"})
        for c, d in cams.items():
            if c != "wrist":
                d["ok"] = d["ok"] and c not in v.rig.lost
                d["note"] = d["note"] or v.keeper.note.get(c, "" if d["ok"] else "камера не привязана: координат не дает, живое ищет")
        groups = self.sort(frames)
        live = v.alive(frames)
        with self.lock:
            self._remember(groups, frames, dark, now)
            self._contents()
            objects = [SceneObject(i.id, i.query, i.xyz.copy(), i.size, i.yaw, i.sigma, i.group in self._boxes(), i.inside, max(0.0, now - i.t),
                                   list(i.cameras), dict(i.outlines)) for i in self.items]
        outlines = {}
        for _, _, cam, mask, _ in live:
            outlines.setdefault(cam, contour(mask))
        board = v.board([f for f in frames if f.camera not in dark and np.isfinite(f.q_motor).all()])
        return Scene(now, objects, board, next((who for _, who, _, _, near in live if near), None), outlines, cams)

    # --- наблюдения ---

    def sort(self, frames: list[Frame]) -> list[list[tuple[str, Detection]]]:
        """Предметы кадров: [[(вид, находка), ...по камерам, точная первой], ...]."""
        return self._same([d for f in frames if self.v.sharp(f) for d in self._seen(f)])

    @staticmethod
    def _boxes():
        from agent.perception import CONTAINERS

        return CONTAINERS

    def _seen(self, f: Frame) -> list[tuple[str, Detection]]:
        """Предметы кадра, каждый один раз: у похожих имен одна маска, остается самое уверенное."""
        from agent.perception import NAMES
        from agent.perception.detector import ALSO

        low, got = LOW.get(f.camera, 0.35), []
        there = {c.group for c in self.v._scan(f)[0] if c.group in NAMES and (c.conf >= low or c.conf >= 0.15 and self.v.in_box(c.box, f))}
        for g in NAMES:
            if g not in there and not (g in TAKES and there & set(ALSO[g])):
                continue
            for d in self.v._rank(ObjectQuery(*NAMES[g]), f, alone=g not in TAKES):
                if d.score >= (0.25 if self.v.in_box(d.box, f) else 0.45) and (d.xyz is not None or self.v.rough(d, f)):
                    got.append((g, d))
        got.sort(key=lambda x: -x[1].score - 0.1 * (x[0] == "orange"))
        out = []
        for g, d in got:
            if all(_overlap(d.mask, o.mask) < 0.5 for _, o in out):
                out.append((g, d))
        return out

    def _same(self, seen: list[tuple[str, Detection]]) -> list[list[tuple[str, Detection]]]:
        """Один предмет в разных камерах: рядом с учетом ошибок обеих и оба емкости или оба нет. Точный первым."""
        out: list[list] = []
        for g, d in sorted(seen, key=lambda x: x[1].sigma):
            box, best = g in self._boxes(), None
            for o in out:
                g0, d0 = o[0]
                if (g0 in self._boxes()) != box or any(x.camera == d.camera for _, x in o):
                    continue
                r = np.hypot(*(d.xyz - d0.xyz)[:2]) / _gate(d0.sigma, d.sigma) + (0 if _like(g, g0) else 0.5)
                if r < 1 and (best is None or r < best[0]):
                    best = r, o
            best[1].append((g, d)) if best else out.append([(g, d)])
        return out

    # --- память ---

    def _remember(self, groups, frames, dark, now: float) -> None:
        pairs = []
        for k, o in enumerate(groups):
            g, d = o[0]
            for i in self.items:
                if (i.group in self._boxes()) != (g in self._boxes()):
                    continue
                r = np.hypot(*(d.xyz - i.xyz)[:2]) / _gate(i.sigma, d.sigma) + (0 if any(_like(i.group, n) for n, _ in o) else 0.6)
                pairs.append((r, k, i))
        used, met = {}, set()
        for r, k, i in sorted(pairs, key=lambda p: p[0]):
            g = groups[k][0][0]
            # далеко: тот же вид, старого места не подтвердили, значит предмет переехал
            if k in used or i.id in met or r >= 1 and not (_like(i.group, g) and r < 50):
                continue
            used[k] = i
            met.add(i.id)
        for k, o in enumerate(groups):
            g, d = max(o, key=lambda x: x[1].score)[0], o[0][1]  # имя от самой уверенной камеры, место от самой точной
            i = used.get(k)
            if i is None:
                i = Item(next(self.ids), g, d.query, d.xyz, d.size, d.yaw, d.sigma, now)
                self.items.append(i)
            gap = float(np.hypot(*(d.xyz - i.xyz)[:2]))
            if d.sigma > 1.5 * i.sigma and gap < 2 * math.hypot(i.sigma, d.sigma):
                pass  # грубая камера подтвердила точное место: оставить точное
            elif gap < 0.01 and d.sigma < 1.5 * i.sigma:
                i.xyz, i.size, i.yaw, i.sigma = 0.7 * i.xyz + 0.3 * d.xyz, d.size, d.yaw, d.sigma
            else:
                i.xyz, i.size, i.yaw, i.sigma = d.xyz, d.size, d.yaw, d.sigma
            i.t, i.missed = now, 0
            i.cameras = sorted({x.camera for _, x in o}, key=lambda c: c != "wrist")
            i.outlines = {x.camera: contour(x.mask) for _, x in o}
        for i in self.items:
            if i.t == now:
                continue
            i.cameras, i.outlines = [], {}
            if self._in_view(i, frames, dark):
                i.since = i.since if i.missed else now
                i.missed += 1
        self.items = [i for i in self.items if now - i.t < MEMORY_S and not (i.missed >= GONE_N and now - i.since >= GONE_S)]

    def _in_view(self, i: Item, frames, dark) -> bool:
        """Место предмета хорошо видно хотя бы одной камере: в кадре, не за рукой и не за другим предметом."""
        for f in frames:
            h, w = f.image.shape[:2]
            pose = self.v.rig.pose(f.camera, f.q_motor, w, h)
            if pose is None or f.camera in dark or not self.v.sharp(f):
                continue
            at = pose.project(i.xyz)[0]
            if not (np.isfinite(at).all() and 0.08 * w < at[0] < 0.92 * w and 0.08 * h < at[1] < 0.92 * h):
                continue
            found, _, jaws = self.v._scan(f)
            x, y = at.astype(int)
            if not jaws[y, x] and not any(c.mask[y, x] and c.conf > 0.1 for c in found):
                return True
        return False

    def _contents(self) -> None:
        for i in self.items:
            i.inside = None
            if i.group in self._boxes():
                continue
            for b in self.items:
                if b.group in self._boxes() and np.hypot(*(i.xyz - b.xyz)[:2]) < b.size[0] / 2 - 0.3 * min(i.size[:2]):
                    i.inside = b.id


def _gate(a: float, b: float) -> float:
    """На каком расстоянии два наблюдения еще один предмет, м."""
    return min(max(0.035, 2.0 * math.hypot(a, b)), 0.12)


def _like(a: str, b: str) -> bool:
    from agent.perception.detector import ALSO

    return a == b or b in ALSO.get(a, {}) or a in ALSO.get(b, {})


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Пересечение к меньшей маске; мандарин внутри миски не считается той же вещью."""
    n, m = int(a.sum()), int(b.sum())
    if not n or not m or max(n, m) > 2.5 * min(n, m):
        return 0.0
    return float((a & b).sum()) / min(n, m)
