"""Планировщик: захват сверху → перенос → укладка. Перебор вариантов с IK, лимитами и проверкой столкновений.

Вход: предметы (Item) в системе базы, метры. Выход: точки суставов в моторных единицах (6, градусы и %)
для POST /trajectory. Путь проверяется тем же roll_out, которым его пройдет драйвер (углы скруглены).

Геометрия гриппера: точка EE = кончик сомкнутых губок. Неподвижная губка стоит у x_ee = 0, подвижная
отходит в сторону −x_ee. После захвата предмет прижат к неподвижной губке: его центр = EE − x_ee · w/2.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace

import numpy as np

import picking
from kinematics import HERE, JointMap, Robot, _axis_angle
from safety import Limits, roll_out

TABLE_Z = -0.002  # доска: оценка зрения по записям 2026-12-19 с поправками суставов, на роботе проверить
TIP_GAP = 0.009  # точка EE над столом: сама губка длиннее на 5 мм, остальное запас на провисание
TIP_BELOW_CENTER = 0.012  # кончики ниже центра предмета: на роботе при 8 мм мандарин висел криво, при 12 держался
HANG = 0.015  # предмет может висеть ниже, чем по расчету (на роботе до 15 мм): запас при переносе
FLOOR = 0.005  # дно емкости над столом
WALL = 0.005  # толщина стенки емкости
FOOT = 0.85  # радиус дна относительно края: миска почти прямая (снимки 2026-12-20)
JAW_CLEARANCE = 0.013  # зазор с каждой стороны предмета при подходе: запас на ошибку зрения
MAX_WIDTH = 0.075  # шире губками не взять
GRIP_LATE = 0.4  # с: настолько губки могут отстать от команды
BITE, BITE_GOOD = 0.005, 0.010  # м: губка достает ниже верха предмета хотя бы на столько; желательно 10: 20.12 при 5 заехала на крышку
DROP_OVER = 0.020  # м: низ предмета над тем, что уже лежит в емкости, если рядом не влезть; больше HANG
DROP_MAX = 0.030  # м: с большей высоты на лежащее не бросать
AWAY = 0.015  # м: на столько отойти от соседа в начале подъема
PUSH, PUSH_SOFT = 0.010, 0.006  # м: на столько губка двигает соседа внутри емкости: коробочку, фрукт
OPEN_BY = 16.0  # %: на столько губки раскрываются при сбросе (в core на 14 от касания, держат на 1.5 глубже)
OFF_CENTER = 0.012  # настолько можно взять мимо середины длинной стороны
HOVER = 0.05  # высота точки над захватом и отъезда после укладки
RIM_GAP = 0.012  # кончики губок над краем емкости при сбросе
CARRY_GAP = 0.010  # низ предмета над краем емкости при переносе
MARGIN = 0.006  # зазор между сферами руки и препятствием
PITCHES = (90, 85, 95, 80, 75, 100, 70, 65, 60, 55, 105, 50)  # ° наклон гриппера, по убыванию желательности
PLAN_BUDGET_S = 0.25  # столько ищем вариант лучше первого найденного
ROLL_ZERO = math.radians(177.2)  # куда смотрит x_ee при pan = roll = 0 (углы URDF), гриппер вниз
AGENT_MAP = HERE / "config" / "joint_map_agent.json"  # нули суставов, уточненные зрением
VISION = json.loads((HERE / "config" / "cameras_agent.json").read_text(encoding="utf-8"))
GRIP_DEG = (VISION["joint_add_deg"]["gripper"], VISION["gripper_scale"])  # угол подвижной губки: сдвиг и градусы на процент
SHAPE = HERE / "agent" / "gripper_spheres.json"  # губки по сетке деталей, см. build_shape()
CONTAINER_H = VISION["bowl"]["height"]  # высота миски, если зрение ее не дало (стекло видно плохо)


class PlanError(Exception):
    """Понятная пользователю причина, почему плана нет."""


@dataclass
class Item:
    name: str
    xyz: np.ndarray  # центр
    size: tuple[float, float, float]  # длина, ширина, высота
    yaw: float = 0.0
    container: bool = False  # круглая емкость: внутрь можно класть
    label: str = ""  # как назвал пользователь
    tight: bool = False  # рука работает внутри: губки считать по точкам сетки
    push: float = 0.0  # м: сосед в той же емкости лежит свободно, на столько губка может его подвинуть

    @property
    def top(self) -> float:
        return float(self.xyz[2] + self.size[2] / 2)

    @property
    def ball(self) -> bool:
        """Круглый: поворот не важен, углов нет. У куба те же размеры, отличает его только название."""
        L, W, H = self.size
        return abs(L - W) < 0.004 and H > 0.6 * W and not self.container and not any(w in self.name for w in ("cube", "box"))

    def holds(self, o: Item) -> bool:
        """Предмет o лежит в этой емкости."""
        return self.container and o is not self and math.hypot(*(o.xyz - self.xyz)[:2]) < max(self.size[:2]) / 2 and o.xyz[2] < self.top + 0.02


@dataclass
class Grasp:
    """Как предмет сидит в губках."""

    width: float  # ширина между губками
    center: np.ndarray  # центр предмета в системе EE
    corners: np.ndarray  # углы (у круглого 6 крайних точек) в системе EE
    size: tuple[float, float, float]
    yaw_offset: float  # yaw предмета минус yaw оси x_ee
    z_center: float  # высота центра предмета над кончиками губок в момент захвата
    shift: float = 0.0  # насколько центр предмета в стороне от губок вдоль них, м


@dataclass
class Plan:
    points: np.ndarray  # N×6
    scale: np.ndarray
    duration: float
    grasp: Grasp | None = None
    spot: np.ndarray | None = None  # куда ляжет предмет (xy)


class Planner:
    def __init__(self, robot: Robot | None = None, jmap: JointMap | None = None, limits: Limits | None = None,
                 speed: float = 20.0, smooth_s: float = 0.25):
        self.robot, self.jmap = robot or Robot(), jmap or JointMap.load(AGENT_MAP)
        self.speed, self.smooth_s, self.grip_speed = speed, smooth_s, 40.0  # °/с, с, %/с
        # до связи с robotd: его же пределы (углы моторов по старым нулям); агент потом ставит настоящие из /state
        self.set_limits(limits or Limits(*JointMap.load().motor_limits(self.robot)))
        self._load_model()
        self._views = None

    def set_limits(self, limits: Limits) -> None:
        a, b = self.jmap.to_urdf(limits.lower), self.jmap.to_urdf(limits.upper)
        pad = math.radians(0.5)  # не вплотную к лимиту: провисание и округление
        self.lo = np.maximum(np.minimum(a, b), self.robot.lower)[:5] + pad
        self.hi = np.minimum(np.maximum(a, b), self.robot.upper)[:5] - pad

    # --- модель руки ---------------------------------------------------------------------------

    def _load_model(self) -> None:
        r = self.robot
        f0 = r.frames(np.zeros(6))
        p = {n: f0[n][:3, 3] for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "ee")}
        self.axis_x = p["shoulder_pan"][0]
        flat = {n: np.array([v[0] - self.axis_x, v[2]]) for n, v in p.items()}
        self.shoulder = flat["shoulder_lift"]
        se, ew = flat["elbow_flex"] - self.shoulder, flat["wrist_flex"] - flat["elbow_flex"]
        self.l1, self.a1 = np.hypot(*se), math.atan2(se[1], se[0])
        self.l2, self.a2 = np.hypot(*ew), math.atan2(ew[1], ew[0])
        self.l3 = flat["ee"][0] - flat["wrist_flex"][0]
        shape = {k: np.array(v) for k, v in json.loads(SHAPE.read_text()).items()}
        self._grip, self._gap = np.array(VISION["grip_gap"]["percent"], float), np.array(VISION["grip_gap"]["mm"]) / 1000
        inv = np.linalg.inv(self._links(np.zeros((1, 6)))["upper_arm_link"][0])
        a, b = (inv @ np.append(f0[n][:3, 3], 1.0) for n in ("shoulder_lift", "elbow_flex"))
        upper = np.array([[*(a + (b - a) * t)[:3], 0.035] for t in (0.3, 0.55, 0.8, 1.0)])
        self.spheres = {"upper_arm_link": upper, **{n: shape[n] for n in ("lower_arm_link", "wrist_link", "gripper_link")}}
        self.base = np.vstack([shape["base_link"], [[self.axis_x, 0, 0.085, 0.045]]])
        cam = self.camera = wrist_camera(r, self.jmap)
        self._jaw, self._fixed = shape["jaw"], shape["fixed"]  # в системе подвижной губки и в EE
        self._fine = shape["jaw_fine"], shape["fixed_fine"]  # то же точками сетки, медленнее: для работы внутри емкости
        self._cam = np.r_[cam._off, 0.022][None]  # камера на гриппере

    def _links(self, Q: np.ndarray) -> dict[str, np.ndarray]:
        """Системы звеньев для M поз сразу (рад, M×6): имя звена → M×4×4, плюс ee и jaw."""
        M = len(Q)
        T = np.tile(np.eye(4), (M, 1, 1))
        out, i = {}, 0
        for j in self.robot.chain:
            T = T @ j.origin
            if j.revolute:
                T = T @ _rot(j.axis, Q[:, i])
                i += 1
            out[j.child] = T
        out["ee"] = T
        out["jaw"] = out["gripper_link"] @ self.robot.gripper.origin @ _rot(self.robot.gripper.axis, Q[:, 5])
        return out

    def urdf(self, q_motor) -> np.ndarray:
        """Моторные значения (…×6) → радианы URDF, у гриппера настоящий ход губки."""
        q = self.jmap.to_urdf(q_motor)
        q[..., 5] = np.radians(GRIP_DEG[0] + GRIP_DEG[1] * np.asarray(q_motor, float)[..., 5])
        return q

    def ee(self, q_motor) -> np.ndarray:
        return self.robot.fk(self.urdf(q_motor)[:5])

    def task(self, q_motor) -> np.ndarray:
        """x, y, z (м), pitch, roll (рад, URDF)."""
        return self.robot.task(self.urdf(q_motor)[:5])

    def gap(self, grip: float) -> float:
        """Просвет между губками у кончиков, м (измерен зрением)."""
        return float(np.interp(grip, self._grip, self._gap))

    def grip_for(self, gap: float) -> float:
        return float(np.interp(gap, self._gap, self._grip))

    # --- столкновения --------------------------------------------------------------------------

    def arm(self, Q_motor: np.ndarray, F: dict | None = None, fine: bool = False) -> np.ndarray:
        """Сферы руки в базе, M×K×4: звенья, подвижная губка, неподвижная, камера."""
        jaw, fixed = self._fine if fine else (self._jaw, self._fixed)
        F = F or self._links(self.urdf(Q_motor))
        parts = [_apply(F[n], s) for n, s in self.spheres.items()]
        return np.concatenate([*parts, _apply(F["jaw"], jaw), _apply(F["ee"], fixed), _apply(F["ee"], self._cam)], axis=1)

    def clearance(self, Q_motor: np.ndarray, items: list[Item], grasp: Grasp | None = None,
                  inside: str | None = None) -> np.ndarray:
        """Наименьший зазор (м) в каждой позе: стол, предметы, своя база. inside: имя емкости, в которую
        опускаем предмет: сам предмет не должен задеть только ее стенку."""
        F = self._links(self.urdf(Q_motor))
        arm = self.arm(Q_motor, F)
        tight = next((it for it in items if it.tight), None)
        if tight is not None:
            fine = self.arm(Q_motor, F, fine=True)
            pad = np.full(fine.shape[1], 0.004)
            pad[:sum(map(len, self.spheres.values()))] = pad[-1] = 0.0
        n_upper = len(self.spheres["upper_arm_link"])
        low = arm[..., 2] - arm[..., 3] - TABLE_Z + MARGIN
        fingers = np.arange(arm.shape[1]) >= sum(map(len, self.spheres.values()))
        fingers[-1] = False  # камера
        low[:, fingers] += 0.004  # губки подходят к столу по делу, высоту кончиков задает TIP_GAP
        out = np.min(low, axis=1)
        far = arm[:, n_upper + len(self.spheres["lower_arm_link"]):]  # кисть и гриппер против базы
        d = np.linalg.norm(far[:, :, None, :3] - self.base[None, None, :, :3], axis=-1)
        out = np.minimum(out, np.min(d - far[:, :, None, 3] - self.base[None, None, :, 3], axis=(1, 2)))
        held = None
        if grasp is not None:
            c = np.vstack([np.c_[grasp.corners, np.full(len(grasp.corners), 0.001)], [[*grasp.center, min(grasp.size) / 2]]])
            held = _apply(F["ee"], c)
            out = np.minimum(out, np.min(held[..., 2] - held[..., 3], axis=1) - TABLE_Z + 0.004 + MARGIN)
        for it in items:
            near = MARGIN if it.name == inside else 0.0  # над своей емкостью губки висят вплотную к краю
            d = _distance(fine, it, pad) if it is tight else _distance(fine if it.push and tight is not None else arm, it)
            out = np.minimum(out, np.min(d, axis=1) + near + it.push)
            if held is not None:
                out = np.minimum(out, np.min(_distance(held, it), axis=1) + it.push)
        return out

    def _free(self, start, points, scale, items, grasp=None, inside=None) -> tuple[bool, float]:
        """(путь свободен, время). Если рука уже стоит слишком близко, ей можно только отходить."""
        path = roll_out(points, scale, start, self.speed, self.smooth_s, dt=0.02)
        step = max(1, int(3.0 / (self.speed * 0.02)))  # проверка каждые 3° самого быстрого сустава
        sample = np.vstack([path[::step], path[-1:]])
        goals = points[:, 5][~np.isnan(points[:, 5])]  # NaN = не менять
        grip = np.full(len(sample), max([start[5], *goals]))  # самое широкое раскрытие на пути
        if len(goals) and np.ptp(goals) == 0:  # сужаются до цели в начале пути; GRIP_LATE = запас на отставание мотора
            t = np.r_[np.arange(len(path))[::step], len(path) - 1] * 0.02
            grip[t > (start[5] - goals[0]) / self.grip_speed + GRIP_LATE] = goals[0]
        c = self.clearance(np.c_[sample, grip], items, grasp, inside)
        allowed = np.minimum(MARGIN, np.maximum.accumulate(c) - 0.004)
        return bool(np.all(c >= allowed)), len(path) * 0.02

    # --- IK ------------------------------------------------------------------------------------

    def seed(self, x, y, z, pitch, roll) -> np.ndarray | None:
        """Решение без учета смещений кисти: плоская двухзвенная задача, локоть вверх. None = не достать."""
        pan = -math.atan2(y, x - self.axis_x)
        w = np.array([math.hypot(x - self.axis_x, y) - self.l3 * math.cos(pitch), z + self.l3 * math.sin(pitch)])
        d = w - self.shoulder
        r = float(np.hypot(*d))
        if not abs(self.l1 - self.l2) + 1e-3 < r < self.l1 + self.l2 + 0.012:
            return None
        cos = (self.l1**2 + r**2 - self.l2**2) / (2 * self.l1 * r)
        up = math.atan2(d[1], d[0]) + math.acos(min(1.0, cos))
        elbow = self.shoulder + self.l1 * np.array([math.cos(up), math.sin(up)])
        fore = math.atan2(w[1] - elbow[1], w[0] - elbow[0])
        lift = self.a1 - up
        bend = self.a2 - fore - lift
        return np.array([pan, lift, bend, pitch - lift - bend, roll])

    def ik(self, x, y, z, pitch, roll) -> np.ndarray | None:
        """Поза суставов (5, моторные) или None. Радианы, метры."""
        s = self.seed(x, y, z, pitch, roll)
        if s is None or np.any(s < self.lo - 0.15) or np.any(s > self.hi + 0.15):
            return None
        q, ok = self.robot.ik(np.array([x, y, z, pitch, roll]), s, self.lo, self.hi, iters=25)
        return self.jmap.to_motor(q) if ok else None

    def _rolls(self, x, y, phi) -> list[float]:
        """Повороты кисти, при которых ось x_ee смотрит под углом phi в плоскости стола."""
        pan = -math.atan2(y, x - self.axis_x)
        base = phi - ROLL_ZERO + pan
        return [r for r in (_wrap(base), _wrap(base) + 2 * math.pi, _wrap(base) - 2 * math.pi) if self.lo[4] < r < self.hi[4]]

    # --- взять ---------------------------------------------------------------------------------

    def pick(self, q_now, obj: Item, others: list[Item] = ()) -> Plan:
        """Подход к предмету из текущей позы: точка над ним с раскрытыми губками и сам захват."""
        others = [o for o in others if o.name != obj.name]
        L, W, H = obj.size
        sides = [(obj.yaw + math.pi / 2, W, L), (obj.yaw, L, W)]
        if obj.ball:  # брать можно с любой стороны
            sides += [(obj.yaw + math.radians(a), W, L) for a in (30, 60, 120, 150)]
        sides = [s for s in sides if s[1] <= MAX_WIDTH]
        bowl = next((o for o in others if o.holds(obj)), None)
        others = [replace(o, tight=o is bowl, push=(PUSH_SOFT if o.ball else PUSH) if bowl and o is not bowl and bowl.holds(o) else 0.0)
                  for o in others]
        if not sides:
            raise PlanError(f"предмет шире {MAX_WIDTH * 1000:.0f} мм, губками не взять")
        tip = max(TABLE_Z + TIP_GAP + (FLOOR if bowl else 0), float(obj.xyz[2]) - TIP_BELOW_CENTER)
        hover = max(tip + HOVER, bowl.top + 0.02 if bowl else 0)
        # в миске полный зазор губок не влезает между предметом и стенкой: пробуем и меньшие
        jaws = (JAW_CLEARANCE, 0.009, 0.006, 0.004) if bowl else (JAW_CLEARANCE,)
        # плоский предмет на дне: губки могут держать и чуть выше середины, тогда до дна и стенки дальше
        tips = (tip, float(obj.xyz[2]) + 0.002) if bowl and tip < obj.xyz[2] + 0.002 < tip + 0.006 else (tip,)
        reach = math.hypot(obj.xyz[0] - self.axis_x, obj.xyz[1])
        best, best_cost, seen_ik, fits, t0 = None, math.inf, False, False, time.perf_counter()
        ways = [(axis + turn, w, jaw, tip) for axis, w, _ in sides for turn in (0, math.pi) for jaw in jaws for tip in tips]
        for pitch in PITCHES:
            p = math.radians(pitch)
            for phi, w, jaw, tip in ways:
                if best is not None and time.perf_counter() - t0 > PLAN_BUDGET_S:
                    return best
                side = np.array([math.cos(phi), math.sin(phi)])  # куда смотрит x_ee
                xy = obj.xyz[:2] + side * (w / 2 + jaw)
                if bowl and not obj.ball:  # взять не за середину, а ближе к центру миски: там просторнее
                    along = np.array([-side[1], side[0]])
                    xy = xy + along * np.clip((bowl.xyz - obj.xyz)[:2] @ along, -OFF_CENTER, OFF_CENTER)
                for roll in self._rolls(*xy, phi):
                    low = self.ik(*xy, tip, p, roll)
                    if low is None:
                        continue
                    over = next((q for dp in (0, -5, -10, -15) if (q := self.ik(*xy, hover, p + math.radians(dp), roll)) is not None), None)
                    if over is None:
                        continue
                    seen_ik = True
                    T = self.ee(np.r_[low, 0.0])  # ось губок наклонена: подвижная дойдет до предмета выше неподвижной
                    over_top = T[2, 3] - w * T[2, 0] - obj.xyz[2] - (0.0 if obj.ball else max(H / 2 - BITE, 0.0))
                    if over_top > 0:
                        continue  # прошла бы над предметом
                    shallow = 0.0 if obj.ball or bowl else max(over_top + BITE_GOOD - BITE, 0.0)
                    open_ = min(100.0, self.grip_for(w + 2 * jaw))
                    pts = np.array([np.r_[over, open_], np.r_[low, open_]])
                    shut = np.linspace(open_, self.grip_for(w), 4)  # губка не должна начать за стенкой или за соседом
                    if any(self.clearance(np.r_[low, g][None], others)[0] < MARGIN for g in shut):
                        continue  # уже в точке захвата задевает
                    fits = True
                    plan = self._route(q_now, pts, others)
                    if plan is None:
                        continue
                    # наклон, широкий хват и тесный зазор хуже: 10° стоят 0.1 с, лишние 15 мм ширины 0.6 с, 4 мм зазора 0.4 с
                    cost = plan.duration + abs(pitch - 90) * 0.01 + (w - min(L, W)) * 40 + (JAW_CLEARANCE - jaw) * 100 + shallow * 500
                    if cost < best_cost:
                        plan.grasp = self._grasp(low, obj, w)
                        best, best_cost = plan, cost
            if best is not None and abs(pitch - 90) >= 10:
                return best
        if best is not None:
            return best
        if fits:
            raise PlanError("к предмету не подойти: путь руки задевает то, что стоит рядом")
        mates = [o.label or o.name for o in others if bowl and not o.container and bowl.holds(o)]
        if seen_ik and mates:
            raise PlanError(f"в емкости тесно: губкам мешает {', '.join(mates)}")
        if seen_ik and bowl:
            raise PlanError("предмет прижат к стенке емкости, губкам не хватает места")
        if seen_ik and others and 0.1 < reach < 0.25:
            raise PlanError("к предмету не подойти: мешают соседние предметы")
        raise PlanError("предмет слишком далеко" if reach > 0.25 else "предмет слишком близко к основанию" if reach < 0.1
                        else "предмет вне рабочей зоны")

    def too_deep(self, q_now, obj: Item, others: list[Item]) -> str:
        """Захвата из емкости нет: дело в ее высоте? → пояснение к отказу или "". Считать один раз: до секунды на высоту."""
        bowl = next((o for o in others if o.holds(obj)), None)
        if bowl is None or any(o is not bowl and bowl.holds(o) for o in others):
            return ""
        for H in (h for h in (0.055, 0.049, 0.043) if h < bowl.size[2] - 0.003):
            lower = replace(bowl, size=(*bowl.size[:2], H), xyz=bowl.xyz - [0, 0, (bowl.size[2] - H) / 2])
            try:
                self.pick(q_now, obj, [lower if o is bowl else o for o in others])
                return f"емкость высотой {bowl.size[2] * 1000:.0f} мм слишком глубокая, отсюда достал бы из высоты до {H * 1000:.0f} мм"
            except PlanError:
                pass
        return ""

    def _grasp(self, q_low, obj: Item, w: float) -> Grasp:
        T = self.ee(np.r_[q_low, 0.0])
        R = T[:3, :3]
        # губки сдвинут предмет к неподвижной: центр встанет на w/2 от нее, высота не изменится
        side = R[:, 0] * [1, 1, 0]
        side /= np.linalg.norm(side)
        along = np.array([-side[1], side[0], 0.0])
        shift = float((obj.xyz - T[:3, 3]) @ along)  # взяли не за середину
        c = np.r_[(T[:3, 3] - side * w / 2 + along * shift)[:2], obj.xyz[2]]
        L, W, H = obj.size
        a = np.array([math.cos(obj.yaw), math.sin(obj.yaw), 0.0])
        b = np.array([-a[1], a[0], 0.0])
        corners = [c + a * sx * L / 2 + b * sy * W / 2 + np.array([0, 0, sz * H / 2])
                   for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        if obj.ball:
            corners = [c + s * W / 2 * e for e in np.eye(3) for s in (-1, 1)]
        yaw_x = math.atan2(side[1], side[0])
        return Grasp(w, R.T @ (c - T[:3, 3]), (np.array(corners) - T[:3, 3]) @ R, obj.size, _wrap(obj.yaw - yaw_x),
                     float(obj.xyz[2] - T[2, 3]), shift)

    def _route(self, q_now, pts, items, grasp=None, inside=None, scale=None) -> Plan | None:
        """Из текущей позы в pts напрямую, а если мешает препятствие, то сначала вверх."""
        q_now = np.asarray(q_now, float)
        scale = np.ones(len(pts)) if scale is None else scale
        ok, t = self._free(q_now, pts, scale, items, grasp, inside)
        if ok:
            return Plan(pts, scale, t)
        via = self.raised(q_now)
        if via is None:
            return None
        pts = np.vstack([np.r_[via, pts[0, 5]], pts])
        scale = np.r_[1.0, scale]
        ok, t = self._free(q_now, pts, scale, items, grasp, inside)
        return Plan(pts, scale, t) if ok else None

    def raised(self, q_now, z: float = 0.10) -> np.ndarray | None:
        """Та же точка стола, но EE поднята до z."""
        T = self.ee(q_now)
        x, y = T[:2, 3]
        if math.hypot(x - self.axis_x, y) < 0.10:
            k = 0.12 / max(math.hypot(x - self.axis_x, y), 1e-3)
            x, y = self.axis_x + (x - self.axis_x) * k, y * k
        roll = self.task(q_now)[4]
        for pitch in (80, 70, 60, 50, 40):
            q = self.ik(x, y, max(z, T[2, 3]), math.radians(pitch), roll)
            if q is not None:
                return q
        return None

    # --- положить ------------------------------------------------------------------------------

    def place(self, q_now, grasp: Grasp, spots: list[tuple], others: list[Item], into: Item | None = None) -> Plan:
        """Поднять, перенести и опустить. spots: [(xy, высота опоры, yaw предмета или None), ...] по убыванию
        желательности. into: емкость, тогда предмет отпускается над ее краем. Последняя точка = сброс."""
        T = self.ee(q_now)
        inside = T[2, 3] + 0.01  # губки ниже края емкости и внутри нее: предмет достаем оттуда
        items = [replace(o, tight=o.container and inside < o.top and math.hypot(*(T[:2, 3] - o.xyz[:2])) < max(o.size[:2]) / 2)
                 for o in (*others, *([into] if into is not None else []))]
        around = next((i for i in items if i.tight), None)  # сосед внутри миски мог прижаться к губкам или к предмету
        items = [replace(o, push=PUSH_SOFT if o.ball else PUSH) if around and around.holds(o) and o is not around else o for o in items]
        body = np.vstack([self.arm(np.asarray(q_now, float)[None])[0],
                          _apply(T[None], np.c_[grasp.corners, np.full(len(grasp.corners), 0.001)])[0]])
        close = [i for i in items if i.tight or np.min(_distance(body, i)) < 0.025]
        here = (T[:3, :3] @ grasp.center + T[:3, 3])[:2]
        bowl = next((i for i in close if i.tight), None)
        if bowl:  # изнутри: к середине, дальше от стенок
            away = bowl.xyz[:2] - here
            away = away * min(1.0, AWAY / max(np.linalg.norm(away), 1e-9))
        else:
            away = sum((_unit(here - i.xyz[:2]) for i in close), np.zeros(2))
            away = _unit(away) * AWAY if np.linalg.norm(away) > 0.5 else np.zeros(2)  # зажат с двух сторон: прямо вверх
        tops = [i.top for i in items]
        low = float(np.min(grasp.corners @ T[2, :3]))  # низ предмета относительно EE
        hold = float(q_now[5])
        pitch_now, roll_now = self.task(q_now)[3:5]
        full = into is not None and any(into.holds(i) for i in others)
        if into is not None:
            spots = self._drops(grasp, into, [i for i in others if into.holds(i)])
        best, t0, reached = None, time.perf_counter(), False
        tries = [(0.0, away), (0.025, away), (0.05, away)]  # не прошли низко, пробуем выше
        if np.any(away):
            tries.insert(1, (0.0, np.zeros(2)))  # у основания отходить некуда: прямо вверх
        for lift, away in tries:
            carry = max([TABLE_Z + 0.07] + [t + CARRY_GAP + HANG - low for t in tops]) + lift
            out = T[:2, 3] - [self.axis_x, 0]  # у самого основания вверх не подняться: поднимать и отводить от него
            far = [out * max(1.0, r / np.hypot(*out)) + [self.axis_x, 0] for r in (0.0, 0.12, 0.15, 0.18)]
            up = next((q for xy in far if (q := self._up(xy, max(carry, T[2, 3]), pitch_now, roll_now)) is not None), None)
            if up is None:
                continue
            first = [up]
            if close:  # сосед или стенка рядом: сначала вверх и чуть от соседа, дуга суставов сносит предмет вбок до 10 мм
                steps = (T[2, 3] + 0.02, min(carry, max(i.top for i in close) + 0.02 - min(low, 0.0)))
                first = [q for z in steps if (q := self._up(T[:2, 3] + away, z, pitch_now, roll_now)) is not None] + [up]
            for xy, support, yaw in spots:
                z = support if into is not None else support + grasp.size[2] / 2 - grasp.z_center + 0.002
                pan = -math.atan2(xy[1], xy[0] - self.axis_x)
                if yaw is not None:
                    turns = [yaw - grasp.yaw_offset, yaw - grasp.yaw_offset + math.pi]
                else:  # поворот предмета не важен: кисть крутить как можно меньше
                    turns = [ROLL_ZERO + roll_now + math.radians(a) - pan for a in (0, 40, -40, 80, -80, 120, -120, 180)]
                for phi in turns:
                    if best is not None and time.perf_counter() - t0 > PLAN_BUDGET_S / 2:
                        return best
                    side = np.array([math.cos(phi), math.sin(phi)])
                    ee_xy = np.asarray(xy) + side * grasp.width / 2 - np.array([-side[1], side[0]]) * grasp.shift
                    for roll in self._rolls(*ee_xy, phi):
                        pitches = sorted((math.radians(p) for p in PITCHES), key=lambda p: abs(p - pitch_now))
                        down = next((q for p in pitches[:10] if (q := self._lower(ee_xy, z, p, roll, grasp, None if into is not None else support)) is not None), None)
                        if down is None:
                            continue
                        over = self._up(ee_xy, max(carry, z + 0.01), self.task(np.r_[down, 0.0])[3], roll)
                        if over is None:
                            continue
                        reached = True
                        pts = np.array([np.r_[q, hold] for q in (*first, over, down)])
                        if np.min(self.clearance(pts[-2:], items, grasp, into.name if into is not None else None)) < MARGIN:
                            continue  # уже в конце пути задевает: весь путь не считать
                        if full and self.clearance(np.r_[down, hold + OPEN_BY][None], items, None, into.name)[0] < MARGIN:
                            continue  # раскрываясь, губка заденет то, что уже лежит внутри
                        pts[:, 5] = np.nan
                        scale = np.ones(len(pts))
                        free, t = self._free(np.r_[q_now[:5], hold], np.c_[pts[:, :5], np.full(len(pts), hold)], scale,
                                             items, grasp, into.name if into is not None else None)
                        if free and (best is None or t < best.duration):
                            best = Plan(pts, scale, t, grasp, np.asarray(xy, float))
                if best is not None and (yaw is not None or full):
                    return best  # ближайшее к желаемому место
            if best is not None:
                return best
        if full:
            raise PlanError(f"в емкости тесно: {', '.join(i.label or i.name for i in others if into.holds(i))}")
        raise PlanError("над местом укладки не пронести: мешают предметы" if reached else "место укладки вне рабочей зоны")

    def _drops(self, grasp: Grasp, into: Item, contents: list[Item]) -> list[tuple]:
        """Точки сброса в емкость (xy, высота EE, None): пустая = над серединой. Иначе рядом с лежащим. Рядом не влезть:
        на низкое сверху ближе к середине (у стенки потом не взять), от высокого в сторону; с высоты не больше DROP_MAX."""
        z, low = into.top + RIM_GAP, grasp.z_center - grasp.size[2] / 2  # low: низ предмета относительно EE
        if not contents:
            return [(into.xyz[:2], z, None)]
        size = lambda s: max(s[:2]) / 2 if abs(s[0] - s[1]) < 0.002 else math.hypot(*s[:2]) / 2  # noqa: E731
        half = size(grasp.size)
        room = max(0.0, max(into.size[:2]) / 2 - WALL - half)
        ring = [into.xyz[:2] + r * np.array([math.cos(a), math.sin(a)]) for r in (room, room / 2) for a in np.radians(range(0, 360, 30))]
        gap = lambda xy, i: math.hypot(*(xy - i.xyz[:2])) - half - size(i.size)  # noqa: E731
        low_ones = lambda xy, i: gap(xy, i) <= 0 and i.size[2] < grasp.size[2]  # noqa: E731
        ring = sorted([into.xyz[:2], *ring], key=lambda xy: -min(
            -math.hypot(*(xy - into.xyz[:2])) if low_ones(xy, i) else gap(xy, i) for i in contents))
        high = max(z, max(i.top for i in contents) + DROP_OVER - low)

        def fits(xy, h, i) -> bool:
            over = h + low - i.top
            apart = math.hypot(*(xy - i.xyz[:2])) - (min(grasp.size[:2]) + min(i.size[:2])) / 2  # в самом удачном повороте
            return over <= DROP_MAX and (over > MARGIN or apart > MARGIN) or gap(xy, i) > 0
        return [(xy, h, None) for h in dict.fromkeys((z, high)) for xy in ring if all(fits(xy, h, i) for i in contents)][:30]

    def _lower(self, xy, z, pitch, roll, grasp: Grasp, support: float | None) -> np.ndarray | None:
        """Поза сброса. support: высота опоры, предмет встает на нее нижним углом, даже если гриппер наклонен."""
        q = self.ik(*xy, z, pitch, roll)
        if q is None or support is None:
            return q
        T = self.ee(np.r_[q, 0.0])
        return self.ik(*xy, support + 0.002 - float(np.min(grasp.corners @ T[2, :3])), pitch, roll)

    def _up(self, xy, z, pitch, roll) -> np.ndarray | None:
        """Поза над точкой на высоте z: наклон как просили, а у предела кисти меньше."""
        for dp in range(0, 50, 5):
            q = self.ik(*xy, z, pitch - math.radians(dp), roll)
            if q is not None:
                return q
        return None

    def retreat(self, q_now, open_: float) -> np.ndarray:
        """Отъезд вверх после укладки: одна точка."""
        T, t = self.ee(q_now), self.task(q_now)
        q = self._up(T[:2, 3], float(T[2, 3]) + HOVER, float(t[3]), float(t[4]))
        return np.r_[q if q is not None else q_now[:5], open_][None]

    # --- обзор ---------------------------------------------------------------------------------

    def look(self, points, q_now=None) -> np.ndarray | None:
        """Поза, из которой камера гриппера видит все точки (xyz) ближе к центру кадра. None = такой нет."""
        if self._views is None:
            self._views = self._make_views()
        Q, C, R = self._views
        pts = np.atleast_2d(np.asarray(points, float))
        mid = pts.mean(axis=0)
        best, best_cost = None, math.inf
        f = 0.5 / math.tan(math.radians(self.camera.hfov_deg) / 2)  # в долях ширины кадра
        for turn in (0, 10, -10, 20, -20, 35, -35):
            pan = -math.atan2(mid[1], mid[0] - self.axis_x) + math.radians(turn)
            if not self.lo[0] < pan < self.hi[0]:
                continue
            c, s = math.cos(pan), math.sin(pan)  # точки в системе, где pan = 0
            p = pts - [self.axis_x, 0, 0]
            p = np.c_[p[:, 0] * c - p[:, 1] * s + self.axis_x, p[:, 0] * s + p[:, 1] * c, p[:, 2]]
            v = np.einsum("vji,vkj->vki", R, p[None] - C[:, None])
            u = np.abs(v[..., :2] / np.maximum(v[..., 2:], 1e-3)) * f / [0.5, 0.5 * 9 / 16]  # 1 = край кадра 16:9
            off = np.where(np.any(v[..., 2] <= 0.02, axis=1), 9.0, np.max(u, axis=(1, 2)))
            q = Q.copy()
            q[:, 0] = self.jmap.to_motor([pan])[0]
            move = 0.0 if q_now is None else np.max(np.abs(q - np.asarray(q_now)[:5]), axis=1) / self.speed
            cost = np.where(off < 0.75, off + 0.5 * move, math.inf)
            k = int(np.argmin(cost))
            if cost[k] < best_cost:
                best, best_cost = q[k], cost[k]
        return best

    def sees(self, q_motor, xyz, edge: float = 0.9) -> bool:
        """Попадает ли точка в кадр камеры гриппера (edge: доля полукадра)."""
        uv = self.camera.point_to_pixel(q_motor, xyz, 960, 540)
        return uv is not None and abs(uv[0] - 480) < 480 * edge and abs(uv[1] - 270) < 270 * edge

    def survey(self) -> list[np.ndarray]:
        """Короткий обзорный проход: справа налево по рабочей зоне."""
        spots = [(self.axis_x + 0.19 * math.cos(a), 0.19 * math.sin(a), TABLE_Z) for a in np.radians((-45, 0, 45))]
        return [q for p in spots if (q := self.look([p])) is not None]

    def _make_views(self):
        """Позы камеры при pan = 0: суставы, центры и оси камеры."""
        Q = [q for z in (0.10, 0.13, 0.16) for r in (0.08, 0.11, 0.14, 0.17, 0.20) for p in (90, 80, 70, 60, 50)
             for roll in (0, -90) if (q := self.ik(self.axis_x + r, 0.0, z, math.radians(p), math.radians(roll))) is not None]
        pose = [self.camera.pose(np.r_[q, 0.0]) for q in Q]
        return np.array(Q), np.array([c for c, _ in pose]), np.array([r for _, r in pose])


def wrist_camera(robot, jmap) -> picking.WristCamera:
    """Камера гриппера по калибровке зрения (без дисторсии: для обзора хватает)."""
    c = VISION["wrist"]
    cam = picking.WristCamera(robot, jmap, math.degrees(2 * math.atan(c["size"][0] / 2 / c["f"])))
    T = np.array(c["T"], float)
    cam._R, cam._off = T[:3, :3], T[:3, 3]
    return cam


def build_shape() -> None:
    """Сетка губок → сферы, которые накрывают каждую ее точку (agent/gripper_spheres.json). Нужно только при смене деталей."""
    from agent.perception.geometry import link_points

    def cover(points, cell=0.008):
        _, k = np.unique(np.floor(points / cell).astype(int), axis=0, return_inverse=True)
        out = []
        for i in range(k.max() + 1):
            p = points[k.ravel() == i]
            c = (p.min(0) + p.max(0)) / 2
            out.append([*c, np.max(np.linalg.norm(p - c, axis=1)) + 0.0005])
        return np.round(out, 4).tolist()

    def dots(points):
        """Сами точки сетки, шаг 2 мм: шары крупнее раздувают губку на 3-4 мм, а в миске счет на миллиметры."""
        return np.round(np.c_[points, np.full(len(points), 0.0012)], 4).tolist()

    r, pts = Robot(), link_points()
    f = r.frames(np.zeros(6))
    jaw = pts["moving_jaw_so101_v1_link"]
    to_ee = np.linalg.inv(f["ee"]) @ f["wrist_roll"]  # при нулевом угле это и есть система gripper_link
    fixed = (pts["gripper_link"] @ to_ee[:3, :3].T) + to_ee[:3, 3]
    SHAPE.write_text(json.dumps({"jaw": cover(jaw), "fixed": cover(fixed[fixed[:, 2] > -0.068]),
                                 "jaw_fine": dots(jaw), "fixed_fine": dots(fixed[fixed[:, 2] > -0.068]),
                                 "gripper_link": cover(pts["gripper_link"][fixed[:, 2] <= -0.066], 0.016),
                                 **{n: cover(pts[n], 0.02) for n in ("lower_arm_link", "wrist_link", "base_link")}}))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _rot(axis, angles) -> np.ndarray:
    out = np.zeros((len(angles), 4, 4))
    out[:, 3, 3] = 1.0
    out[:, :3, :3] = [_axis_angle(axis, a) for a in angles]
    return out


def _apply(T: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Сферы K×4 (центр, радиус) в M систем: M×K×4."""
    c = np.einsum("mij,kj->mki", T[:, :3, :3], s[:, :3]) + T[:, None, :3, 3]
    return np.concatenate([c, np.broadcast_to(s[:, 3], c.shape[:2])[..., None]], axis=-1)


def _distance(s: np.ndarray, it: Item, floor_pad=0.0) -> np.ndarray:
    """Зазор от сфер (…×4) до предмета: коробка с поворотом или емкость (стенка кольцом и дно, внутри пусто).
    floor_pad: насколько ближе сфере можно к дну, как и к столу."""
    d = s[..., :3] - it.xyz
    if it.container:
        r, up = np.hypot(d[..., 0], d[..., 1]), d[..., 2] + it.size[2] / 2  # up: высота над низом
        R = max(it.size[:2]) / 2
        at = (FOOT + (1 - FOOT) * np.clip(up / it.size[2], 0, 1)) * R - WALL / 2  # середина стенки на этой высоте
        wall = _box(np.abs(r - at) - WALL / 2, np.abs(d[..., 2]) - it.size[2] / 2)
        floor = _box(r - R * FOOT, np.abs(up - FLOOR / 2) - FLOOR / 2)
        return np.minimum(wall, floor + floor_pad) - s[..., 3]
    if it.ball:
        return np.linalg.norm(d, axis=-1) - max(it.size) / 2 - s[..., 3]
    c, n = math.cos(it.yaw), math.sin(it.yaw)
    u = np.abs(d[..., 0] * c + d[..., 1] * n) - it.size[0] / 2
    v = np.abs(-d[..., 0] * n + d[..., 1] * c) - it.size[1] / 2
    return _box(_box(u, v), np.abs(d[..., 2]) - it.size[2] / 2) - s[..., 3]


def _box(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Расстояние со знаком до пересечения двух полос."""
    return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0)


if __name__ == "__main__":
    build_shape()
