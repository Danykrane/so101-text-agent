"""Зрение агента. load() → объект по протоколу agent.contracts.Perception, плюс check() для состояния предмета.

Кадр → детектор с масками (detector.py) → цвет (color.py) → форма на плоскости доски (geometry.py).
Порядок величин и что не проверено: docs/perception.md.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import replace

import cv2
import numpy as np

from agent.contracts import Detection, Frame, ObjectQuery, Scene
from agent.perception import color as colors
from agent.perception.detector import ALSO, LIVE, Detector, group
from agent.perception.geometry import JAWS, Rig, Shape, fit
from agent.perception.scene_map import Map

# ожидаемые размеры, м. Палетка, мандарин и миска измерены по записям, остальное типичное
SHAPES = {
    "box": Shape("box", (0.056, 0.052, 0.020), (0.35, 0.3)), "orange": Shape("ball", (0.058,) * 3, (0.25, 0.25)),
    "apple": Shape("ball", (0.075,) * 3, (0.2, 0.2)), "lemon": Shape("ball", (0.055,) * 3, (0.2, 0.2)),
    "ball": Shape("ball", (0.05,) * 3, (0.4, 0.4)), "cube": Shape("box", (0.03, 0.03, 0.03), (0.4, 0.4)),
    "bowl": Shape("bowl", (0.124, 0.124, 0.049), (0.15, 0.12)), "plate": Shape("bowl", (0.2, 0.2, 0.025), (0.3, 0.3)),
    "mug": Shape("bowl", (0.085, 0.085, 0.095), (0.2, 0.2)), "cup": Shape("bowl", (0.075, 0.075, 0.1), (0.2, 0.2)),
    "pen": Shape("box", (0.14, 0.011, 0.011), (0.4, 0.3)), "eraser": Shape("box", (0.045, 0.022, 0.012), (0.4, 0.3)),
    "lid": Shape("box", (0.06, 0.06, 0.012), (0.6, 0.5)), "candy": Shape("box", (0.045, 0.02, 0.015), (0.5, 0.4)),
    "spoon": Shape("box", (0.16, 0.035, 0.015), (0.4, 0.4)),
}
ANY = Shape("box", (0.05, 0.045, 0.03), (0.6, 0.6))
NATURAL = {"orange": ("orange",), "lemon": ("yellow",), "apple": ("red", "green", "yellow")}  # цвет, если его не назвали
ACCEPT, KEEP = 0.22, 0.14  # порог поиска и порог слежения рядом с прошлым местом
LIVE_MIN = 0.2  # порог живого: у кота сбоку ≥ 0.56, ложные ≤ 0.07
OFF_BOARD = 0.03  # м: предмет дальше от края доски считается чужим
BOWL_FLOOR = 0.006  # м: предмет в миске стоит выше доски на толщину дна
CONTAINERS = ("bowl", "plate", "mug", "cup")
NAMES = {"box": ("коробочка", "compact box"), "orange": ("мандарин", "mandarin orange"), "apple": ("яблоко", "apple"),
         "lemon": ("лимон", "lemon"), "cube": ("кубик", "cube"), "bowl": ("миска", "bowl"), "plate": ("тарелка", "plate"),
         "mug": ("кружка", "mug"), "cup": ("стакан", "glass cup"), "ball": ("мяч", "ball"), "pen": ("ручка", "pen"),
         "eraser": ("ластик", "eraser"), "lid": ("крышка", "lid"), "toy": ("игрушка", "toy"), "candy": ("конфета", "candy"),
         "spoon": ("ложка", "spoon")}
CAL = 0.006  # м: остаток калибровки гриппера, добавляется к sigma; у неподвижных камер поле cal в конфиге
JUMP = 0.06  # м: такой сдвиг между кадрами подтверждает второй кадр
DARK = 25  # 0..255: доска белая; если светлая четверть рабочей зоны темнее, кадр ничего не доказывает (при свете ≥ 64, без него 3)


class Vision:
    def __init__(self, rig: Rig | None = None, detector: Detector | None = None):
        self.rig, self.detector = rig or Rig(), detector or Detector()
        self.verifier = rules  # подменяется обученным: verifier(vision, state, query, frames, ref, last) → 0..1 | None
        self.use_color = True  # False только для серых записей
        self._seen: OrderedDict = OrderedDict()
        self._wrist_live: dict[float, bool] = {}  # время кадра гриппера → было ли на нем живое
        self._jump: dict = {}  # (запрос, камера) → (время, место) скачка, который еще не подтвердил второй кадр
        self._lock = threading.Lock()
        c = self.rig.cfg["board"]["corners"]
        self._board = np.array([[*c[k], self.rig.board_z] for k in ("near_left", "near_right", "far_right", "far_left")])
        from agent.perception.scene_calib import Keeper  # здесь, чтобы модуль запускался и сам: python -m …scene_calib

        self.keeper, self._map = Keeper(self), Map(self)

    # --- протокол ---

    def locate(self, query: ObjectQuery, frames: list[Frame]) -> Detection | None:
        found = [d for f in frames if self.sharp(f) for d in self._rank(query, f)[:1] if d.score >= ACCEPT]
        return max(found, key=lambda d: d.score * (1.0 if d.sigma is not None and d.sigma < 0.012 else 0.4), default=None)

    def survey(self, frames: list[Frame]) -> list[Detection]:
        """Все, что уверенно стоит на доске или в миске. Предмет в губках не входит. Сомнительное пропускается."""
        # место от самой точной камеры, имя от самой уверенной
        out = [replace(o[0][1], query=max(o, key=lambda x: x[1].score)[1].query) for o in self._map.sort(frames)]
        out = [d for d in out if not any(f.camera == d.camera and self.held(d, f) for f in frames)]
        return [d for d in out if d.camera == "wrist" or not self._missed(d, frames, out)]

    def track(self, last: Detection, frame: Frame) -> Detection | None:
        ds = self._rank(last.query, frame)
        if not ds:
            return None
        w = frame.image.shape[1]
        at = self._expected(last, frame)

        def near(d):
            return math.exp(-np.hypot((d.box[0] + d.box[2]) / 2 - at[0], (d.box[1] + d.box[3]) / 2 - at[1]) / (0.25 * w))

        best = max(ds, key=lambda d: d.score * (0.4 + 0.6 * near(d)))
        if best.score < (KEEP if near(best) > 0.7 else ACCEPT):
            return None
        key = (last.query.prompt, frame.camera)
        if last.xyz is None or best.xyz is None or last.camera != frame.camera or np.hypot(*(best.xyz - last.xyz)[:2]) < JUMP:
            self._jump.pop(key, None)
            return best
        t, xyz = self._jump.get(key, (-1e9, best.xyz))  # далеко от прошлого места: одному кадру не верить
        self._jump[key] = (frame.t, best.xyz)
        return best if 0 < frame.t - t < 1.0 and np.hypot(*(best.xyz - xyz)[:2]) < JUMP else None

    def board(self, frames: list[Frame]) -> np.ndarray | None:
        """Углы из калибровки, сдвинутые по краям доски, которые видит камера гриппера. Край не на месте = None."""
        from agent.perception.board import refine

        return refine(self.rig, self._board, [f for f in frames if f.camera == "wrist"])

    def _missed(self, d: Detection, frames: list[Frame], found: list[Detection]) -> bool:
        """Видно сбоку, но на четком кадре гриппера в этом месте ничего нет: ложный."""
        for f in frames:
            h, w = f.image.shape[:2]
            if f.camera == "wrist" and self.sharp(f):
                uv = self.rig.pose("wrist", f.q_motor, w, h).project(d.xyz)[0]
                if np.isfinite(uv).all() and 0.1 * w < uv[0] < 0.9 * w and 0.12 * h < uv[1] < 0.88 * h and not self._scan(f)[2][int(uv[1]), int(uv[0])]:
                    return not any(o.camera == "wrist" and np.hypot(*(o.xyz - d.xyz)[:2]) < 0.06 for o in found)
        return False

    def intruder(self, frames: list[Frame]) -> str | None:
        """Живое в рабочей зоне. Сбоку: задевает объем над доской. С гриппера: закрывает собой доску (люди за доской не в счет).
        Ни один кадр зону не показывает (темно, закрыт объектив) → RuntimeError: это не «свободно»."""
        live, blind = [a for a in self.alive(frames) if a[4]], self.blind(frames)
        if not live and frames and len(blind) == len({f.camera for f in frames}):
            raise RuntimeError("Не вижу рабочую зону: темно, включите свет")
        return live[0][1] if live else None

    def blind(self, frames: list[Frame]) -> dict[str, str]:
        """Камеры, чей кадр не доказывает, что зона пуста: {имя: пометка}."""
        out = {}
        for f in frames:
            if f.camera == "wrist" and not np.isfinite(f.q_motor).all():
                out[f.camera] = "углы руки неизвестны"
                continue
            zone = self._zone(f) & ~self._scan_jaws(f)
            if zone.mean() < 0.02:  # доски в кадре нет
                if f.camera == "wrist" and len(frames) > 1:
                    out[f.camera] = "доски не видно"
                continue
            v = cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY)[zone]
            if np.percentile(v, 75) < DARK:
                out[f.camera] = "темно, включите свет"
            elif v.std() < 3:
                out[f.camera] = "кадр пустой, проверьте объектив"
        return out

    def live(self, frames: list[Frame]) -> tuple[str, float] | None:
        """(кто, близость к руке 0..1) или None: 1 = касается, 0.5 = 20 см, 0 = 40 см и дальше. Самый близкий, не обязательно в зоне.
        Человек: неподвижная камера не отличает стоящего за рукой от стоящего у нее, поэтому дает не больше 0.7 (решение
        пользователя 20.12); остановить (≥ 0.8) может только камера гриппера. Кот: любая камера, до 1.
        Зону никто не видит → RuntimeError, как у intruder."""
        got = []
        for _, who, cam, mask, zone in self.alive(frames):
            near = self._close(next(f for f in frames if f.camera == cam), mask)
            if who != "кот":
                near = min(near, 0.7) if cam != "wrist" else max(near, 0.8) if zone else near  # zone: закрывает собой доску
            got.append((near, who))
        if not got:
            self.intruder(frames)  # темно = не «никого»
            return None
        near, who = max(got)
        return who, near

    def alive(self, frames: list[Frame]) -> list[tuple[float, str, str, np.ndarray, bool]]:
        """Живое на кадрах: (уверенность, кто, камера, маска, в зоне), самое уверенное первым.
        Камера гриппера смотрит на свои губки вплотную, ей верим со второго кадра подряд."""
        out = []
        for f in frames:
            h, w = f.image.shape[:2]
            found, wrist, got = self._scan(f)[0], f.camera == "wrist", []
            for c in found:
                if c.name not in LIVE or c.conf < LIVE_MIN:
                    continue
                m = c.mask
                if wrist:
                    own = self.rig.arm_mask("wrist", f.q_motor, w, h, JAWS, grow=8)
                    if (m & own).sum() > 0.5 * m.sum() or self.held(Detection(ObjectQuery("", ""), "wrist", c.conf, c.box, f.t, mask=m), f):
                        continue  # свои белые губки сеть зовет человеком, предмет в губках тоже
                    for o in found:
                        if o.group in NAMES and o.conf > 0.15:
                            m = m & ~o.mask
                if m.sum() > 0.01 * h * w:
                    got.append((c.conf, LIVE[c.name], f.camera, c.mask, bool((m & self._zone(f)).sum() > 0.01 * h * w)))
            if wrist:
                with self._lock:
                    before = max((t for t in self._wrist_live if t < f.t), default=None)
                    sure = before is not None and f.t - before < 1.0 and self._wrist_live[before]
                    self._wrist_live[f.t] = bool(got)
                    for t in sorted(self._wrist_live)[:-4]:
                        del self._wrist_live[t]
                got = got if sure else []
            out += got
        return sorted(out, key=lambda o: -o[0])

    def _close(self, f: Frame, mask: np.ndarray) -> float:
        """Близость живого к руке по кадру: просвет между маской и точками руки, пересчитанный в метры на глубине этих точек.
        Глубину живого одна камера не знает, поэтому это оценка снизу: кто перед камерой, кажется ближе к руке, чем есть."""
        h, w = mask.shape
        pose = self.rig.pose(f.camera, f.q_motor, w, h, stale=True)
        if pose is None or not np.isfinite(f.q_motor).all():
            return 1.0  # не знаем, где рука
        P = self.rig.arm_points(f.q_motor, JAWS if f.camera == "wrist" else None)[::10]
        uv, depth = pose.project(P), (P - pose.C) @ pose.R[:, 2]
        ok = np.isfinite(uv).all(1) & (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
        if not ok.any():
            return 1.0
        px = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        gap = float((px * depth[ok]).min()) / pose.f - (0.1 if f.camera in self.rig.lost else 0.0)  # сдвинутая камера врет
        return float(np.clip(1 - gap / 0.4, 0, 1))

    def scene(self, frames: list[Frame]) -> Scene:
        """Карта предметов по всем камерам с памятью. Руку не двигает; сеть на кадр, который уже смотрели, второй раз не гоняет."""
        return self._map.update(frames)

    def forget(self) -> None:
        """Камеру перепривязали: кадры посчитаны со старой позой."""
        with self._lock:
            self._seen.clear()

    def gap(self, percent: float) -> float:
        """Просвет между кончиками губок, м."""
        g = self.rig.cfg["grip_gap"]
        return float(np.interp(percent, g["percent"], g["mm"])) / 1000

    # --- состояние ---

    def check(self, state: str, query: ObjectQuery, frames: list[Frame], ref: ObjectQuery | None = None,
              last: Detection | None = None) -> float | None:
        """Вероятность 0..1 того, что предмет «in_gripper», «in» (в ref) или «gone» (исчез с места last). None = не видно."""
        return self.verifier(self, state, query, frames, ref, last)

    def held(self, d: Detection, frame: Frame) -> bool:
        """Предмет зажат: маска касается обеих губок и лежит между кончиками. Только камера гриппера."""
        if frame.camera != "wrist" or frame.q_motor[5] < 3 or d.mask is None:
            return False
        h, w = frame.image.shape[:2]
        k = np.ones((w // 60,) * 2, np.uint8)
        near = cv2.dilate(d.mask.astype(np.uint8), k) > 0
        if any((near & self.rig.arm_mask("wrist", frame.q_motor, w, h, (j,))).sum() < 40 for j in JAWS):
            return False
        x, y = self._tip(frame)
        return bool(0 <= x < w and 0 <= y < h and near[int(y), int(x)])

    def sharp(self, frame: Frame) -> bool:
        """Камера гриппера иногда теряет фокус: такой кадр не годится для поиска. Вблизи предмета (губки ниже 12 см) не проверяется."""
        if frame.camera != "wrist" or self.rig.ee(frame.q_motor)[2, 3] < 0.12:
            return True
        g = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(cv2.resize(g, (960, 540), interpolation=cv2.INTER_AREA)[:300], (0, 0), 1)
        edge = np.percentile(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)), 99.5) / max(float(np.ptp(g)), 1)
        return bool(edge > 0.41 or np.percentile(np.abs(cv2.Laplacian(g, cv2.CV_32F)), 99.5) > 9)

    # --- внутреннее ---

    def _tip(self, frame: Frame) -> np.ndarray:
        """Пиксель середины между кончиками губок."""
        h, w = frame.image.shape[:2]
        T = self.rig.ee(frame.q_motor)
        p = T[:3, 3] - T[:3, 0] * self.gap(frame.q_motor[5]) / 2
        return np.nan_to_num(self.rig.pose("wrist", frame.q_motor, w, h).project(p)[0], nan=-1.0)

    def _zone(self, frame: Frame) -> np.ndarray:
        """Пиксели, где живое опасно: гриппер видит доску (без губок), сбоку объем над доской с запасом, высота 30 см."""
        h, w = frame.image.shape[:2]
        pose = self.rig.pose(frame.camera, frame.q_motor, w, h, stale=True)
        m = np.zeros((h, w), np.uint8)
        if frame.camera != "wrist":
            if pose is None:
                return m == 0  # не привязана: живое где угодно в кадре
            c = self._board.mean(0)
            wide = c + (self._board - c) * 1.5  # рука робота достает за край доски
            uv = pose.project(np.vstack([wide, wide + [0, 0, 0.30]]))
            uv = uv[np.isfinite(uv).all(1)]
            cv2.fillConvexPoly(m, cv2.convexHull(np.clip(uv, -4 * w, 4 * w).astype(np.int32)), 1)
            if frame.camera in self.rig.lost:  # сдвинули: где доска, знаем примерно
                m = cv2.dilate(m, np.ones((w // 5,) * 2, np.uint8))
            return m > 0
        if pose is None:
            return m > 0
        v, u = np.mgrid[4:h:8, 4:w:8]
        P = pose.to_plane(np.c_[u.ravel(), v.ravel()], self.rig.board_z)
        c = self._board[:, :2]
        ok = _outside(c.mean(0) + (c - c.mean(0)) * 0.9, P[:, :2]) < 0  # NaN = луч мимо стола: сравнение ложно
        m = cv2.resize(ok.reshape(u.shape).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        return m & ~self.rig.arm_mask("wrist", frame.q_motor, w, h, JAWS, grow=8)

    def _scan_jaws(self, frame: Frame) -> np.ndarray:
        h, w = frame.image.shape[:2]
        return self.rig.arm_mask(frame.camera, frame.q_motor, w, h, JAWS if frame.camera == "wrist" else None)

    def _expected(self, last: Detection, frame: Frame) -> np.ndarray:
        """Где предмет был бы на этом кадре, если его не трогали."""
        h, w = frame.image.shape[:2]
        pose = self.rig.pose(frame.camera, frame.q_motor, w, h)
        if last.xyz is not None and pose is not None:
            uv = pose.project(last.xyz)[0]
            if np.isfinite(uv).all():
                return uv
        k = w / (last.frame_size or (w, h))[0]
        return np.array([(last.box[0] + last.box[2]) / 2, (last.box[1] + last.box[3]) / 2]) * k

    def _scan(self, frame: Frame):
        """Кандидаты кадра, цвета и маска губок. Один проход сети на кадр, сколько бы запросов ни было."""
        key = (id(frame.image), frame.camera, frame.t)
        with self._lock:
            if key in self._seen:
                return self._seen[key][1:]
        found, lab = self.detector(frame.image), colors.normalize(frame.image)
        if frame.camera == "wrist":  # обрезанный или зажатый мандарин сеть зовет котом; кожа и шерсть не такие насыщенные
            found = [replace(c, name="mandarin orange", group="orange") if c.name in LIVE and colors.match(lab, c.mask, "orange") > 0.9 else c
                     for c in found]
        out = (frame.image, found, lab, self._scan_jaws(frame))
        with self._lock:
            self._seen[key] = out
            while len(self._seen) > 8:
                self._seen.popitem(last=False)
        return out[1:]

    def _rank(self, query: ObjectQuery, frame: Frame, alone: bool = False) -> list[Detection]:
        """Все подходящие под запрос, лучший первым. alone: только своя группа, без похожих."""
        g = group(query.prompt)
        if g is None:
            self.detector.learn(query.prompt)
            g = query.prompt
        found, lab, jaws = self._scan(frame)
        weights = {g: 1.0, **({} if alone else ALSO.get(g, {}))}
        h, w = frame.image.shape[:2]
        pose = self.rig.pose(frame.camera, frame.q_motor, w, h)
        shape = SHAPES.get(g, ANY)
        names = (query.color,) if query.color else NATURAL.get(g, ())
        out = []
        for c in found:
            k = weights.get(c.group, 0.0)
            area = int(c.mask.sum())
            if not k or area < 60 or area > 0.35 * h * w or (c.mask & jaws).sum() > 0.6 * area:
                continue
            s = math.sqrt(c.conf * k)
            s *= (1.0, 0.85, 0.4)[min(2, (c.box[0] < 3) + (c.box[1] < 3) + (c.box[2] > w - 3) + (c.box[3] > h - 3))]  # обрезан
            if names and self.use_color:
                tone = max(colors.match(lab, c.mask, n) for n in names)
                if not query.color and frame.camera == "wrist" and frame.q_motor[5] > 3 and self.held(
                        Detection(query, "wrist", s, c.box, frame.t, mask=c.mask), frame):
                    tone = max(tone, 0.6)  # между губками темно, цвет не виден
                if tone < 0.5 and c.conf >= 0.3 and "pink" in names and colors.pale(lab, c.mask):
                    tone = 0.5  # бледная палетка в полутьме серая: уверенной сети цвет не указ
                if tone < 0.3:
                    continue
                s = s * (0.3 + 0.7 * tone) if c.conf > 0.1 else min(0.5, (s + 0.12) * tone)
            d = Detection(query, frame.camera, s, c.box, frame.t, frame_size=(w, h), mask=c.mask)
            if pose and not self._place(d, g, shape, pose, jaws, frame):
                continue
            if c.conf < 0.1 and frame.camera == "wrist" and d.xyz is not None and _outside(self._board[:, :2], d.xyz[:2]) > -0.02:
                continue  # полка за краем доски: слабому кандидату у самого края не верить
            out.append((c.conf, d))
        if any(p >= 0.3 and d.sigma is not None and d.score >= ACCEPT for p, d in out):
            out = [(p, d) for p, d in out if p >= 0.1]  # есть уверенный: слабые похожего цвета только мешают
        return sorted((d for _, d in out), key=lambda d: -d.score)

    def _place(self, d: Detection, g: str, shape: Shape, pose, jaws, frame: Frame) -> bool:
        """Дописать xyz, размер, угол, sigma. False = предмет не на доске."""
        w, z0 = frame.image.shape[1], self.rig.board_z
        mid = [((d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2)]
        if self.held(d, frame):
            tip, ray = self.rig.ee(frame.q_motor)[:3, 3], pose.rays(mid)[0]
            d.xyz = pose.C + ray * ((tip - pose.C) @ pose.R[:, 2]) / (ray @ pose.R[:, 2])
            d.size, d.sigma = shape.size, 0.015
            return True
        px = self.rig.cfg[frame.camera]["px"] * w / 1920
        inside = g not in CONTAINERS and self.in_box(d.box, frame)
        if inside:
            z0 += BOWL_FLOOR
        r = fit(shape, d.mask, pose, z0, jaws, px)
        if inside and (r is None or r[3] > 0.02 or r[4] > 6 * px) and self.rough(d, frame):
            return True
        if r is None or r[3] > 0.1:
            p = pose.to_plane(mid, z0 + shape.size[2] / 2)[0]
            return not np.isfinite(p).all() or _outside(self._board[:, :2], p[:2]) < OFF_BOARD
        xyz, size, yaw, sigma, rms = r
        if _outside(self._board[:, :2], xyz[:2]) > (OFF_BOARD if frame.camera == "wrist" else -0.015):
            return False
        if g == "cube" and size[2] < 0.6 * size[0]:
            d.score *= 0.3  # плоская коробочка, не кубик
        d.score *= 1 / (1 + (rms / (4 * px)) ** 2) ** 0.5
        if rms > 6 * px or not 0.5 < size[0] / shape.size[0] < 2:
            d.score *= 0.3  # контур не похож на предмет такого вида и размера
        else:
            d.xyz, d.size, d.yaw, d.sigma = xyz, size, yaw, math.hypot(sigma, self.rig.cfg[frame.camera].get("cal", CAL if frame.camera == "wrist" else 0.015))
        return True


    def in_box(self, box, frame: Frame) -> bool:
        """Рамка внутри рамки емкости. Сбоку предмет позади прозрачной миски отличается тем, что его низ выше ее дна."""
        return any(c.group in CONTAINERS + ("lid",) and c.conf > 0.1 and _within(box, c.box)
                   and (frame.camera == "wrist" or box[3] > 0.2 * c.box[1] + 0.8 * c.box[3]) for c in self._scan(frame)[0])

    def rough(self, d: Detection, frame: Frame) -> bool:
        """Примерное место, когда по контуру точно нельзя: луч через середину рамки, в миске не дальше ее стенок. False = и так нельзя."""
        h, w = frame.image.shape[:2]
        pose, g = self.rig.pose(frame.camera, frame.q_motor, w, h), group(d.query.prompt)
        if pose is None:
            return False
        size = SHAPES.get(g, ANY).size
        inside = g not in CONTAINERS and self.in_box(d.box, frame)
        z = self.rig.board_z + BOWL_FLOOR * inside + size[2] / 2
        mid = np.array([(d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2])
        p, *near = pose.to_plane([mid, mid + [0.01 * w, 0], mid + [0, 0.01 * w], mid - [0, 0.01 * w]], z)
        sigma = math.hypot(0.03, max(np.hypot(*(a - p)[:2]) for a in near))
        if d.box[0] < 3 or d.box[1] < 3 or d.box[2] > w - 3 or d.box[3] > h - 3:
            sigma = math.hypot(sigma, size[0] / 2)  # обрезан: середина рамки не середина предмета
        bowl = next((b for b in self._rank(ObjectQuery(*NAMES["bowl"]), frame) if b.sigma is not None), None) if inside else None
        if bowl is not None:
            room = max(self.rig.cfg["bowl"]["inner"] / 2 - min(size[:2]) / 2, 0.01)
            off = (p - bowl.xyz)[:2] if np.isfinite(p).all() else np.zeros(2)
            if np.hypot(*off) < room + 0.1:
                p = np.array([*(bowl.xyz[:2] + off * min(1.0, room / max(np.hypot(*off), 1e-6))), z])
                sigma = math.hypot(min(np.nan_to_num(sigma, nan=1.0), room), bowl.sigma)
        if not np.isfinite(p).all() or not sigma < 0.15 or _outside(self._board[:, :2], p[:2]) > OFF_BOARD:
            return False
        d.xyz, d.size, d.yaw, d.sigma = p, size, 0.0, float(sigma)
        return True


def _outside(poly: np.ndarray, p: np.ndarray):
    """Насколько точка (или N точек) вне выпуклого многоугольника, м; внутри отрицательно. Обход любой."""
    e = np.roll(poly, -1, 0) - poly
    n = np.c_[e[:, 1], -e[:, 0]] / np.linalg.norm(e, axis=1, keepdims=True)
    n *= -np.sign(((poly.mean(0) - poly) * n).sum(1, keepdims=True))
    d = ((p[..., None, :] - poly) * n).sum(-1).max(-1)
    return float(d) if d.ndim == 0 else d


def _within(a, b) -> bool:
    """Рамка a целиком (90 %) внутри рамки b и заметно меньше ее."""
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1)
    over = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return over > 0.9 * area and area < 0.6 * (b[2] - b[0]) * (b[3] - b[1])


def rules(v: Vision, state: str, query, frames, ref=None, last=None) -> float | None:
    """Правила вместо обученного верификатора. Несколько кадров: самый уверенный ответ."""
    votes = []
    for f in frames:
        h, w = f.image.shape[:2]
        pose = v.rig.pose(f.camera, f.q_motor, w, h)
        ds = [d for d in v._rank(query, f) if d.score >= KEEP]
        if state == "in_gripper":
            if f.camera == "wrist" and pose:
                held = any(v.held(d, f) for d in ds)
                votes.append(0.0 if f.q_motor[5] < 3 else 0.95 if held else 0.05 if ds else 0.3)
        elif state == "in" and ref is not None:
            bowls = [b for b in v._rank(ref, f) if b.score >= KEEP]
            if bowls and ds and v.sharp(f):
                b = bowls[0].box
                votes.append(0.95 if any(_within(d.box, b) and not v.held(d, f) and (f.camera == "wrist" or d.box[3] > 0.2 * b[1] + 0.8 * b[3]) for d in ds) else 0.05)
        elif state == "gone" and last is not None and last.camera == f.camera:
            at = v._expected(last, f)
            _, _, jaws = v._scan(f)
            if not (0 < at[0] < w and 0 < at[1] < h) or jaws[int(at[1]), int(at[0])]:
                continue  # место не видно
            size = max(last.box[2] - last.box[0], last.box[3] - last.box[1]) * w / (last.frame_size or (w, h))[0]
            here = any(np.hypot((d.box[0] + d.box[2]) / 2 - at[0], (d.box[1] + d.box[3]) / 2 - at[1]) < 0.6 * size for d in ds)
            votes.append(0.05 if here else 0.9)
    return max(votes, key=lambda p: abs(p - 0.5), default=None)


def load() -> Vision:
    """Загрузить модель и калибровку. ≈3 с, дальше каждый вызов ≤ 0.1 с на кадр."""
    return Vision()
