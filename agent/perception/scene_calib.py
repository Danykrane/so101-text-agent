"""Привязка неподвижной камеры к базе робота: контур руки на кадре + предметы, которые видит камера гриппера. Руку не двигает.

    python -m agent.perception.scene_calib --live [камера] [--save]   по текущему кадру robotd (камера: имя из конфига, имя или uid устройства)
    python -m agent.perception.scene_calib ПАПКА [камера] [N] [--save]   по съемке capture.py: 3-8 поз, файлы NNN_camN.jpg (scene, 1)
Старт = прошлая привязка; если она не подошла или камера новая, поза ищется с нуля. Нужно: рука целиком в кадре и неподвижна,
палетка или мандарин видны и гриппером, и этой камерой. Одной руки мало: контур сходится до 3 px, а предметы уходят на 10 мм.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from agent.contracts import Frame, ObjectQuery
from agent.perception.geometry import CONFIG, Pose, Rig, solid

W, H = 480, 270  # рабочий размер; все ошибки наружу в пикселях кадра 1920
K = 1920 / W
ARM_OK, OBJ_OK = 5.5, 20.0  # px: годная привязка; у верной контур 2.5-5.1, у ложных от 5.9
MOVED = 7.5  # px: контур руки хуже = камеру сдвинули (верная поза ≤ 4.7, сдвиг на 20 мм: 10.7)
F_NEW = 1250.0  # px на 1920: обычная веб-камера, угол 75°


LOOSE = {"free_f": 0.05, "roll": 5}  # незнакомая камера: f угадано, стоит как угодно


@dataclass
class Fit:
    T: np.ndarray
    f: float
    arm: float  # средняя ошибка контура руки, px
    obj: list[float]  # ошибка рамки каждого предмета, px
    moved: float = 9.0  # м от прошлой позы

    @property
    def cost(self) -> float:
        return self.arm + 0.6 * float(np.mean(np.minimum(self.obj, 80))) if self.obj else self.arm

    @property
    def ok(self) -> bool:
        """Без предметов привязка не годится: по одной руке место врет на 60-130 мм. С одним предметом нужен точный контур
        или сдвиг не больше 12 см."""
        sure = len(self.obj) > 1 or self.arm < 4.2 or self.moved < 0.12
        return bool(self.obj) and self.arm < ARM_OK and max(self.obj) < OBJ_OK and sure


BOARD, NEAR = 10, 4.0  # вес края доски, px: ожидаемая ошибка рамки предмета


def _rot(v):
    return cv2.Rodrigues(np.asarray(v, float))[0]


def edges(image: np.ndarray) -> np.ndarray:
    """Расстояние до ближайшего края, px рабочего кадра. Контраст выровнен по месту: годится и полутемный кадр."""
    g = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (W * 2, H * 2), interpolation=cv2.INTER_AREA)
    e = cv2.Canny(cv2.GaussianBlur(cv2.createCLAHE(2, (8, 8)).apply(g), (0, 0), 1.5), 25, 60)
    return (cv2.resize(cv2.distanceTransform(255 - e, cv2.DIST_L2, 5), (W, H)) / 2).astype(np.float32)


def _pose(T, f) -> Pose:
    return Pose(f / K, W / 2, H / 2, 0.0, 0.0, T[:3, :3], T[:3, 3], W, H)


def outline(pose: Pose, P: np.ndarray) -> np.ndarray:
    """Точки P, которые дают внешний контур руки на кадре."""
    uv = pose.project(P)
    ok = np.flatnonzero(np.isfinite(uv).all(1) & (uv >= 0).all(1) & (uv[:, 0] < W) & (uv[:, 1] < H))
    px = uv[ok].astype(int)
    who = np.full((H, W), -1)
    who[px[:, 1], px[:, 0]] = ok
    m = cv2.morphologyEx((who >= 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = np.vstack([a[:, 0] for a in cs if len(a) > 30] or [np.zeros((0, 2), int)])
    c = c[(c[:, 0] > 2) & (c[:, 0] < W - 3) & (c[:, 1] > 2) & (c[:, 1] < H - 3)]
    i = who[c[:, 1], c[:, 0]]
    return P[i[i >= 0]]


def _dist(dt, uv, cap):
    far = ~(np.isfinite(uv).all(1) & (uv >= 0).all(1) & (uv[:, 0] <= W - 1) & (uv[:, 1] <= H - 1))
    q = np.where(far[:, None], 0, uv).astype(np.float32)
    d = cv2.remap(dt, q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR)[0]
    return np.where(far, cap, np.minimum(d, cap))


def arm_error(rig: Rig, T, f, views, cap: float = 12.0) -> float:
    """views: [(карта расстояний до краев, точки руки)]. Средняя ошибка контура, px."""
    pose, out = _pose(np.asarray(T, float), f), []
    for dt, P in views:
        c = outline(pose, P)
        out.append(_dist(dt, pose.project(c), cap).mean() if len(c) > 50 else cap)
    return float(np.mean(out)) * K


def board_edges(rig: Rig) -> np.ndarray:
    """Точки краев доски, кроме ближнего к роботу: он известен на ±15 мм."""
    c, t = rig.cfg["board"]["corners"], np.linspace(0.06, 0.97, 60)[:, None]
    a = {k: np.array([*v, rig.board_z]) for k, v in c.items()}
    return np.stack([a[i] + (a[j] - a[i]) * t for i, j in EDGES])


EDGES = (("near_left", "far_left"), ("far_left", "far_right"), ("near_right", "far_right"))


def view(rig: Rig, image, q_motor, dense: int = 25000):
    P = rig.arm_points(q_motor)
    return edges(image), P[:: max(1, len(P) // dense)]


def _boxes(pose, anchors):
    out = []
    for P, seen in anchors:
        uv = pose.project(P) * K
        out.append(np.r_[uv.min(0), uv.max(0)] - seen if np.isfinite(uv).all() else np.full(4, 400.0))
    return out


def refine(rig: Rig, T0, f0, views, anchors=(), caps=(40.0, 15.0, 6.0), steps: int = 6, free_f: float = 0.005, roll: float = 1.0) -> Fit:
    """Наименьшие квадраты от старта T0, f0. anchors: [(точки силуэта в базе N×3, рамка в px 1920)]. views=[]: только предметы."""
    T, lf, edge = np.array(T0, float), 0.0, board_edges(rig)

    def moved(x):
        A = T.copy()
        A[:3, :3] = T[:3, :3] @ _rot(x[3:6])
        A[:3, 3] = T[:3, 3] + x[:3]
        return A, f0 * np.exp(lf + x[6])

    for cap in caps:
        for _ in range(2):
            pts = []
            for dt, P in views:
                c = outline(_pose(*moved(np.zeros(7))), P)
                pts.append(c[:: max(1, len(c) // 250)])

            def err(x):
                A, f = moved(x)
                pose, r = _pose(A, f), [np.array([(lf + x[6]) / free_f, np.degrees(np.arcsin(np.clip(A[2, 0], -1, 1))) / roll])]  # крен, °: камеры стоят ровно
                for (dt, _), c in zip(views, pts):
                    if len(c) > 50:
                        d = _dist(dt, pose.project(c), cap)
                        r.append(d / np.sqrt(1 + (d / (cap / 3)) ** 2) * np.sqrt(60 / len(c)))  # соседние точки контура зависимы
                    if cap < 20 and BOARD:  # край доски двойной (верх и низ), поэтому только вблизи решения
                        for line in edge:
                            d = _dist(dt, pose.project(line), cap)
                            r.append(d / np.sqrt(1 + (d / (cap / 3)) ** 2) * np.sqrt(BOARD / len(line)))
                for e in _boxes(pose, anchors):
                    e = e / NEAR
                    r.append(e / np.sqrt(1 + (e / 12) ** 2) if views else np.clip(e, -50, 50))
                return np.concatenate(r)

            e, lam, d = err(np.zeros(7)), 1e-2, np.diag([1e-3] * 3 + [1e-3] * 3 + [1e-3])
            x = np.zeros(7)
            for _ in range(steps):
                J = np.stack([(err(x + s) - err(x - s)) / 2e-3 for s in d], 1)
                A = J.T @ J
                for _ in range(4):
                    dx = np.clip(-np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-6), J.T @ e), -0.15, 0.15)
                    new = err(x + dx)
                    if new @ new < e @ e:
                        break
                    lam *= 6
                else:
                    break
                gain = e @ e - new @ new
                x, e, lam = x + dx, new, max(lam / 5, 1e-6)
                if gain < 1e-3 * (e @ e):
                    break
            T, _f = moved(x)
            lf += x[6]
    f = float(f0 * np.exp(lf))
    return Fit(T, f, arm_error(rig, T, f, views) if views else 0.0, [float(np.abs(e).mean()) for e in _boxes(_pose(T, f), anchors)])


def look_at(C, P, uv, f) -> np.ndarray:
    """Камера в точке C без крена, точка P видна в пикселе uv (1920)."""
    C, P = np.asarray(C, float), np.asarray(P, float)
    T = np.eye(4)
    z = (P - C) / np.linalg.norm(P - C)
    for _ in range(4):
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        R = np.c_[x, np.cross(z, x), z]
        d = R @ [(uv[0] - 960) / f, (uv[1] - 540) / f, 1.0]  # куда сейчас смотрит пиксель uv
        a, b = d / np.linalg.norm(d), (P - C) / np.linalg.norm(P - C)
        yaw = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])
        pitch = np.arcsin(b[2]) - np.arcsin(a[2])
        h = np.arctan2(z[1], z[0]) + yaw
        v = np.clip(np.arcsin(z[2]) + pitch, -1.5, 1.5)
        z = np.array([np.cos(h) * np.cos(v), np.sin(h) * np.cos(v), np.sin(v)])
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T[:3, :3], T[:3, 3] = np.c_[x, np.cross(z, x), z], C
    return T


def solve(rig: Rig, views, anchors=(), T0=None, f0: float = F_NEW, anew: bool = True, known: bool = True) -> Fit | None:
    """Привязка: от прошлой позы T0, а если не сошлось, с нуля по предметам и руке.
    anchors: [(точки силуэта, [рамки-кандидаты])]: мандаринов на кадре бывает два, перебираются все сочетания.
    known: f0 измерено раньше на этой же камере, менять его почти нельзя."""
    ways = [[(P, b) for (P, _), b in zip(anchors, way)] for way in product(*[bs[:3] for _, bs in anchors])][:9]
    got, rng = [], np.random.default_rng(0)
    for start in ((T0, None) if anew else (T0,)):
        new = [(r, w) for w in ways if (r := _solve(rig, views, w, start, f0, start is None, known))]
        new.sort(key=lambda x: x[0].cost)
        for r, w in new[:2] if anchors and not any(r.ok for r, _ in new) else []:  # застряли рядом: толкнуть в разные стороны
            for _ in range(10):
                T = r.T.copy()
                T[:3, 3] += rng.normal(0, 0.02, 3)
                T[:3, :3] = T[:3, :3] @ _rot(rng.normal(0, 0.025, 3))
                new.append((refine(rig, T, r.f, views, w, **({} if known else LOOSE)), w))
                if new[-1][0].ok:
                    break
        got += [r for r, _ in new]
        if T0 is not None:
            for r in got:
                r.moved = float(np.linalg.norm(r.T[:3, 3] - np.asarray(T0)[:3, 3]))
        if any(r.ok for r in got):
            break
    return min(got, key=lambda r: (not r.ok, r.cost), default=None)


def _solve(rig: Rig, views, anchors, T0, f0: float, anew: bool, known: bool) -> Fit | None:
    got, loose = [], {} if known else LOOSE
    if T0 is not None:
        got.append(refine(rig, T0, f0, views, anchors))
        if anchors:  # сначала по предметам: переносит через большой сдвиг
            a = refine(rig, T0, f0, [], anchors)
            got.append(refine(rig, a.T, a.f, views, anchors))
    if not anchors or not anew:
        return min(got, key=lambda r: r.cost, default=None)
    P, box = max(anchors, key=lambda a: len(a[0]))
    seen, mid, rough = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]), P.mean(0), []
    for dist in (0.35, 0.5, 0.7, 1.0):
        for az in np.radians(np.arange(0, 360, 20)):
            for el in np.radians((8, 25, 50)):
                C = mid + dist * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
                T = look_at(C, mid, seen, f0)
                e = float(np.mean([np.abs(b).mean() for b in _boxes(_pose(T, f0), anchors)]))
                rough.append((min(arm_error(rig, T, f0, views, 40.0), 160.0) + e, T))
    rough.sort(key=lambda r: r[0])
    for _, T in rough[:24]:
        r = refine(rig, T, f0, views, anchors, steps=4, **loose)
        got.append(r)
    got.sort(key=lambda r: r.cost)
    got += [refine(rig, r.T, r.f, views, anchors, caps=(15.0, 6.0), **loose) for r in got[:3]]
    return min(got, key=lambda r: r.cost)


def anchors_from(vision, wrist: list[Frame], fixed: list[Frame]) -> list:
    """Предметы, место которых точно видит камера гриппера, и их рамки на неподвижной камере."""
    from agent.perception import NAMES, SHAPES
    from agent.perception.detector import ALSO

    out, k = [], 1920 / fixed[0].image.shape[1]
    for g in ("box", "orange", "cube", "apple", "lemon", "ball"):
        got = [d for f in wrist if (d := vision.locate(ObjectQuery(*NAMES[g]), [f])) and d.sigma and d.sigma < 0.012 and not vision.held(d, f)]
        # обрезанная краем или темная рамка не годится
        boxes = [np.array(c.box) * k for f in fixed for c in vision._scan(f)[0] if c.group in (g, *[a for a in ALSO.get(g, {}) if a == "cube"])
                 and c.conf > 0.4 and min(c.box[:2]) > 3 and c.box[2] * k < 1914 and c.box[3] * k < 1074]
        if got and boxes:
            groups = []  # один предмет на всех кадрах стоит на месте: медиана рамок
            for b in boxes:
                near = next((m for m in groups if np.abs(m[0] - b).max() < 25), None)
                near.append(b) if near else groups.append([b])
            groups.sort(key=len, reverse=True)
            p = np.r_[np.median([d.xyz for d in got], 0)[:2], got[0].yaw, np.log(np.median([d.size for d in got], 0))]
            C = np.array([0.15, 0.5, 0.15])  # откуда смотрят на шар, для его силуэта почти не важно
            out.append((solid(SHAPES[g], p, vision.rig.board_z, C), [np.median(m, 0) for m in groups]))
    return out


def bind(vision, pairs: list[tuple[Frame, Frame]], anew: bool = True) -> Fit | None:
    """Поза неподвижной камеры по парам (кадр гриппера, кадр этой камеры), рука на них неподвижна. Ничего не записывает."""
    rig, cam = vision.rig, pairs[0][1].camera
    c = rig.cfg.get(cam, {})
    if c.get("k1") or c.get("k2") or (c and (c["cx"], c["cy"]) != (c["size"][0] / 2, c["size"][1] / 2)):
        raise ValueError(f"{cam}: привязка рассчитана на камеру без дисторсии")
    views = [view(rig, b.image, b.q_motor) for _, b in pairs]
    f = c.get("f", F_NEW) * 1920 / c["size"][0] if c else F_NEW
    return solve(rig, views, anchors_from(vision, [a for a, _ in pairs], [b for _, b in pairs]), c.get("T"), f, anew, known="f" in c)


def entry(fit: Fit, views: int = 1) -> dict:
    """Поля конфига: px и cal дают честную sigma, по одной позе руки места грубее."""
    return {"size": [1920, 1080], "f": round(fit.f, 1), "cx": 960.0, "cy": 540.0, "k1": 0.0, "k2": 0.0, "T": np.round(fit.T, 6).tolist(),
            "px": 10.0, "cal": 0.015 if views > 2 else 0.02, "arm_px": round(fit.arm, 1), "date": time.strftime("%Y-%m-%d %H:%M")}


def save(cam: str, fields: dict) -> None:
    """Дописать в общий конфиг только эту камеру."""
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg[cam] = {**cfg.get(cam, {}), **fields}
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, CONFIG)


class Keeper:
    """Следит, что неподвижные камеры стоят на месте, и перепривязывает сдвинутую в фоне. Руку не двигает, конфиг не пишет."""

    EVERY, STILL, BAD = 1.0, 0.4, 3  # с между проверками; ° неподвижности; столько плохих проверок подряд = сдвинули

    def __init__(self, vision):
        self.v, self.lock = vision, threading.Lock()
        self.last: dict[str, tuple[float, np.ndarray]] = {}
        self.bad: dict[str, int] = {}
        self.note: dict[str, str] = {}
        self.job: threading.Thread | None = None
        self.after = 0.0  # раньше не пробовать снова

    def look(self, frames: list[Frame], dark=()) -> None:
        wrist = next((f for f in frames if f.camera == "wrist" and "wrist" not in dark), None)
        for f in frames:
            rig, cam = self.v.rig, f.camera
            if cam == "wrist" or cam in dark:
                continue
            c = rig.cfg.get(cam, {})
            t, q = self.last.get(cam, (-1e9, None))
            if f.t - t < self.EVERY:
                continue
            still = q is not None and np.abs(q - f.q_motor).max() < self.STILL  # рука стоит с прошлого кадра
            self.last[cam] = (f.t, np.array(f.q_motor, float))
            if not still:
                continue
            if "T" in c and cam not in rig.lost:
                e = arm_error(rig, c["T"], c["f"] * 1920 / c["size"][0], [view(rig, f.image, f.q_motor)])
                self.bad[cam] = self.bad.get(cam, 0) + 1 if e > max(MOVED, c.get("arm_px", 0) + 3) else 0
                if self.bad[cam] < self.BAD:
                    continue
                rig.lost.add(cam)
                self.note[cam] = "камеру сдвинули, привязываю заново"
            if wrist is None or abs(wrist.t - f.t) > 1.0:
                self.note[cam] = NEED if cam in rig.lost else UNBOUND
            elif (self.job is None or not self.job.is_alive()) and f.t >= self.after:
                self.job = threading.Thread(target=self._bind, args=(wrist, f), daemon=True)
                self.job.start()

    def _bind(self, wrist: Frame, f: Frame) -> None:
        cam, rig = f.camera, self.v.rig
        known = "T" in rig.cfg.get(cam, {})
        try:
            r = bind(self.v, [(wrist, f)])
        except (ValueError, np.linalg.LinAlgError, cv2.error) as e:
            r = None
            print(f"привязка {cam}: {e}", flush=True)
        if r is not None and r.ok:
            rig.cfg[cam] = {**rig.cfg.get(cam, {}), **entry(r)}
            rig.lost.discard(cam)
            self.bad[cam] = 0
            self.note[cam] = "привязана заново по одному кадру, места примерные"
            self.v.forget()
        else:
            self.note[cam] = NEED if known else UNBOUND
            self.after = f.t + 5.0


NEED = "камеру сдвинули, привязать не вышло: нужны рука в кадре и предмет, который видят обе камеры"
UNBOUND = "камера не привязана: координат не дает, живое ищет"


def live_pair(robotd: str, want: str | None):
    """Текущие кадры robotd: (гриппер, нужная камера, ее устройство). want: имя из конфига, имя или uid устройства; None = первая неподвижная."""
    import urllib.request
    from urllib.parse import urlparse

    from agent.perception.geometry import roles

    if urlparse(robotd).hostname not in ("127.0.0.1", "localhost"):
        sys.exit("robotd должен быть на этом компьютере")

    def get(path):
        return urllib.request.urlopen(robotd + path, timeout=5)

    try:
        got = json.load(get("/cameras"))
    except OSError:
        sys.exit("robotd не запущен: откройте robotd_2cam.command")
    cams = roles([c for c in got["cameras"] if str(c["index"]) in got["opened"]])
    if "wrist" not in cams:
        sys.exit("robotd не показывает камеру гриппера")
    name = next((n for n, d in cams.items() if n != "wrist" and (want is None or want in (n, d["name"], d["uid"]))), None)
    if name is None:
        sys.exit(f"Нет такой камеры. Открыты: {', '.join(f'{n} = {d['name']} ({d['uid']})' for n, d in cams.items())}")
    out = []
    for n in ("wrist", name):
        with get(f"/camera/{cams[n]['index']}.jpg?w=1920") as r:
            im = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
            out.append(Frame(n, im, float(r.headers["X-Time"]), np.array([float(x) for x in r.headers["X-Q"].split(",")])))
    if not np.isfinite(out[1].q_motor).all():
        sys.exit("robotd не знает углов руки: включите питание робота")
    return out[0], out[1], cams[name]


def main() -> None:
    from agent.perception import load

    args = [a for a in sys.argv[1:] if a not in ("--save", "--live")]
    live, device = "--live" in sys.argv, {}
    if len(args) > (1 if live else 3) or not live and not args:
        sys.exit(__doc__)
    if live:
        a, b, dev = live_pair("http://127.0.0.1:8765", args[0] if args else None)
        pairs, device = [(a, b)], {"uid": dev["uid"], "name": dev["name"]}
    else:
        d, cam, n, pairs = Path(args[0]), *(args[1:] + ["scene", "1"][len(args) - 1:]), []
        rows = [json.loads(line) for line in open(d / "poses.jsonl")]
        for r in rows[:: max(1, len(rows) // 8)][:8]:
            im = [cv2.imread(str(d / f"{r['i']:03d}_cam{k}.jpg")) for k in (0, n)]
            q = np.array(r["state_before"]["present"], float)
            pairs.append(tuple(Frame(c, cv2.resize(m, (960, 540), interpolation=cv2.INTER_AREA), r["t"], q) for c, m in zip(("wrist", cam), im)))
    v = load()
    blind = v.blind([f for p in pairs for f in p])
    if blind:
        sys.exit(f"{', '.join(blind)}: темно, включите свет")
    r = bind(v, pairs)
    if r is None:
        sys.exit("НЕ ГОДИТСЯ: нет ни одного предмета, который уверенно видят обе камеры (палетка, мандарин)")
    cam = pairs[0][1].camera
    print(f"{cam}: контур руки {r.arm:.1f} px из 1920, предметы {np.round(r.obj, 1).tolist()} px, камера {(r.T[:3, 3] * 1000).round().tolist()} мм, f {r.f:.0f}")
    if not r.ok:
        sys.exit(f"НЕ ГОДИТСЯ: нужны контур < {ARM_OK} px (с одним предметом < 4.2) и предметы < {OBJ_OK} px")
    if "--save" in sys.argv:
        save(cam, {**entry(r, len(pairs)), **device})
        print("записано в", CONFIG)


if __name__ == "__main__":
    main()
