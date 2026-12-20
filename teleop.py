"""Teleop: непрерывное движение EE со скоростью, которую задают клавиши (или другой источник).

Без Qt: работает в robotd (команды по UDP из окна) и в самом окне при прямом подключении или в sim.
Скорость в осях базы: [vx, vy, vz] мм/с, [vpitch, vroll] °/с. На каждом тике (100 Гц) виртуальная
цель EE сдвигается на v·dt, IK дает цель суставов, дальше драйвер ведет к ней через safety.py
(лимиты, шаг за тик, регулятор скорости, компенсация провисания).

- Скорость стала нулевой (клавиши отпущены) → сразу hold: цель = текущая позиция.
- Нет команд дольше WATCHDOG_S при ненулевой скорости → hold (окно зависло, пакеты потерялись).
- Виртуальная цель не убегает от фактической позы дальше MAX_GOAL_LEAD_*: рука не успевает → ждем.
- IK не решается (лимит, сингулярность, стол) → цель стоит на месте, рука тоже.

Замер задержки: от нажатия (t_key, time.time() окна) до приема команды, до первой цели суставов,
до первой записи Goal_Position в моторы и до первого сдвига Present_Position.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np

from kinematics import plan_cartesian

TELEOP_HZ = 100.0
WATCHDOG_S = 0.2
MAX_GOAL_LEAD_M = 0.03
MAX_GOAL_LEAD_RAD = math.radians(15)
TELEOP_JOINT_SPEED = 60.0  # °/с регулятора драйвера во время teleop: EE-скорость задает сам teleop
MOVE_EPS = 0.3  # °: столько должен сдвинуться сустав, чтобы считать, что рука поехала
PROBE_TIMEOUT_S = 2.0
IK_ITERS = 20  # шаг teleop 1–2 мм сходится за 5–10 итераций; неудача на 200 итерациях стоила бы 60 мс GIL
IK_BACKOFF_S = 0.05  # после отказа IK (край зоны, лимит) не пробовать каждый тик
START_LEAD_S = 0.05  # при нажатии цель сразу на v·50 мс впереди: первые шаги меньше мертвой зоны сервопривода
PITCH_GIVE = math.radians(3)  # на сколько за тик можно отпустить наклон, если с прежним наклоном IK не решается
MAX_V = np.array([200.0, 200.0, 200.0, 90.0, 90.0])  # мм/с и °/с: больше с любого клиента не принимаем


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Teleop:
    def __init__(self, driver, robot, jmap, hz: float = TELEOP_HZ, z_min_m: float = -0.03, on_log=None):
        self.driver, self.robot, self.jmap = driver, robot, jmap
        self.hz, self.z_min = hz, z_min_m
        self.on_log = on_log or (lambda m: None)
        self.latency: dict[str, float] = {}  # последний замер, мс от нажатия
        self._lock = threading.RLock()
        self._v = np.zeros(5)
        self._grip: float | None = None
        self._last_cmd = 0.0
        self._active = False
        self._goal: np.ndarray | None = None  # task-вектор виртуальной цели (м, рад)
        self._q: np.ndarray | None = None  # последняя отправленная цель суставов (моторные единицы)
        self._t_prev = 0.0
        self._saved_speed: tuple[float, float] | None = None
        self._probe: dict | None = None
        self._said = ""
        self._ik_retry = 0.0
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._run, name="teleop", daemon=True)

    # --- API ---

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._halt.set()
        if self._thread.is_alive():
            self._thread.join(1.0)
        with self._lock:
            if self._active:
                self._finish(hold=True)

    @property
    def active(self) -> bool:
        return self._active

    def command(self, v, grip: float | None = None, t_key: float | None = None) -> None:
        """v: [vx, vy, vz] мм/с, [vpitch, vroll] °/с. grip: цель гриппера, % (None = не менять).
        t_key: time.time() нажатия клавиши, чтобы замерить задержку."""
        now = time.time()
        with self._lock:
            starting = not np.any(self._v) and np.any(np.nan_to_num(np.asarray(v, dtype=float)))
            if starting or not np.array_equal(np.sign(self._v), np.sign(np.nan_to_num(np.asarray(v, dtype=float)[:5]))):
                self._ik_retry = 0.0  # новое направление: пробовать сразу
            self._v = np.clip(np.nan_to_num(np.asarray(v, dtype=float)[:5]), -MAX_V, MAX_V)
            self._last_cmd = now
            if grip is not None:
                self._grip = float(grip)
            if t_key is not None and self.driver.state is not None:
                self._probe = {"t_key": float(t_key), "t_rx": now, "q0": self.driver.state.present.copy()}
            if starting or grip is not None or not np.any(self._v):
                self._step(now)  # сразу, не ждать тика: меньше задержка, отпускание = стоп без паузы

    # --- цикл ---

    def _run(self) -> None:
        period = 1.0 / self.hz
        deadline = time.monotonic()
        while not self._halt.is_set():
            with self._lock:
                self._step(time.time())
                self._update_probe()
            deadline = max(deadline + period, time.monotonic())
            self._halt.wait(max(0.0, deadline - time.monotonic()))

    def _say(self, msg: str) -> None:
        if msg != self._said:
            self._said = msg
            self.on_log("Teleop: " + msg)

    def _finish(self, hold: bool) -> None:
        if hold:
            self.driver.hold(quiet=True)
        if self._saved_speed is not None:
            self.driver.set_speed(*self._saved_speed)
            self._saved_speed = None
        self._active, self._goal, self._q = False, None, None

    def _step(self, now: float) -> None:
        s = self.driver.state
        if s is None or not s.connected:
            return
        if self._grip is not None:
            if s.torque_on:
                t = np.full(6, np.nan)
                t[5] = self._grip
                self.driver.set_target(t)
                self._mark_cmd()
            else:
                self._say("момент выключен, гриппер не двигаю")
            self._grip = None
        moving = bool(np.any(self._v))
        if moving and now - self._last_cmd > WATCHDOG_S:
            self._v[:] = 0.0
            self._say(f"нет команд дольше {WATCHDOG_S * 1000:.0f} мс, стоп")
            if self._active:
                self._finish(hold=True)
            return
        if not moving:
            if self._active:
                self._finish(hold=True)
            return
        if not s.torque_on:
            self._say("момент выключен, рука не двигается")
            return
        if not self._active:
            self._active, self._said = True, ""
            self._q = s.target.copy()
            self._goal = self.robot.task(self.jmap.to_urdf(self._q)[:5])
            self._saved_speed = (self.driver.speed_arm, self.driver.speed_gripper)
            self.driver.set_speed(max(self.driver.speed_arm, TELEOP_JOINT_SPEED), self.driver.speed_gripper)
            self._t_prev = now
        dt = min(max(now - self._t_prev, 0.0), 0.05)
        self._t_prev = now
        if dt <= 0.0:
            dt = START_LEAD_S  # первый шаг сразу при нажатии, с упреждением
        step = np.r_[self._v[:3] / 1000.0, np.radians(self._v[3:])] * dt
        goal = self._goal + step
        if goal[2] < self.z_min and step[2] < 0:
            goal[2] = self._goal[2]
            self._say(f"ниже z = {self.z_min * 1000:.0f} мм не опускаюсь (стол)")
        ee = self.robot.task(self.jmap.to_urdf(s.present)[:5])
        lead = goal - ee
        lead[3:] = _wrap(lead[3:])
        if np.linalg.norm(lead[:3]) > MAX_GOAL_LEAD_M or np.max(np.abs(lead[3:])) > MAX_GOAL_LEAD_RAD:
            return  # рука отстает: ждем, цель не двигаем
        if now < self._ik_retry:
            return
        target, msg = plan_cartesian(self.robot, self.jmap, self._q, s.limits, goal, iters=IK_ITERS)
        if target is None and not self._v[3] and np.any(self._v[:3]):
            # Кисть уперлась (например, pitch 90° у лимита 95°): ехать дальше, чуть меняя наклон гриппера.
            for dp in (-PITCH_GIVE, PITCH_GIVE):
                alt = goal.copy()
                alt[3] += dp
                target, _ = plan_cartesian(self.robot, self.jmap, self._q, s.limits, alt, iters=IK_ITERS)
                if target is not None:
                    goal = alt
                    self._say("кисть у лимита: меняю наклон гриппера, чтобы ехать дальше")
                    break
        if target is None:
            self._ik_retry = now + IK_BACKOFF_S
            reason = "край рабочей зоны или лимит сустава" if "недостижима" in msg else msg.removeprefix("IK: ")
            self._say(reason + ", дальше не еду")
            return
        self._q[:5] = target[:5]
        self._goal = goal
        self.driver.set_target(target)
        self._mark_cmd()

    def _mark_cmd(self) -> None:
        p = self._probe
        if p is not None and "t_cmd" not in p:
            p["t_cmd"] = time.time()

    def _update_probe(self) -> None:
        p, s = self._probe, self.driver.state
        if p is None or s is None:
            return
        if "t_cmd" in p and "t_write" not in p and s.t_write >= p["t_cmd"]:
            p["t_write"] = s.t_write
        if "t_move" not in p and np.max(np.abs(s.present - p["q0"])) > MOVE_EPS:
            p["t_move"] = s.t
        done = "t_move" in p and "t_write" in p
        if done or time.time() - p["t_rx"] > PROBE_TIMEOUT_S:
            ms = {k[2:]: round((p[k] - p["t_key"]) * 1000, 1) for k in ("t_rx", "t_cmd", "t_write", "t_move") if k in p}
            self.latency = ms  # rx: дошла команда, cmd: цель суставов, write: запись в моторы, move: рука поехала
            self._probe = None
