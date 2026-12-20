"""Драйвер SO-101: SimDriver (виртуальная рука) и FeetechDriver (шина Feetech через LeRobot).

Без Qt: потом переедет в отдельный процесс robotd. Вся работа с шиной идет в одном
worker-потоке; UI шлет команды через очередь и получает RobotState колбэком.

Правила безопасности (см. memory no-startup-motion):
- подключение только читает: ping, калибровка из EEPROM, позиции, момент, телеметрия;
- до первой команды пользователя в моторы не пишется ничего;
- момент включается только командой: Goal_Position = Present_Position, затем Torque_Enable;
- закрытие по умолчанию не трогает момент (disconnect(disable_torque=False)).
"""

from __future__ import annotations

import glob
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from kinematics import JOINTS
from safety import MAX_BIAS, Limits, PathFollower, clip_target, compensated, integrate_bias, limit_lead, step_toward

MOTOR_IDS = {name: i + 1 for i, name in enumerate(JOINTS)}
MODEL = "sts3215"
MODEL_NUMBER = 777  # что отвечает STS3215 на чтение Model_Number
MAX_RES = 4095  # LeRobot DEGREES: (raw - mid) * 360 / 4095
GRIPPER = 5

DIAGNOSTIC_KEYS = [  # (ключ строки Diagnostics.rows, заголовок)
    ("id", "ID"), ("name", "Мотор"), ("model", "Модель"), ("firmware", "Прошивка"), ("voltage", "В"),
    ("temperature", "°C"), ("load", "Нагрузка"), ("torque", "Момент"), ("range_min", "min"),
    ("range_max", "max"), ("homing_offset", "offset"), ("present_raw", "raw"), ("present", "Позиция"),
]

PORT_PATTERNS = ("/dev/tty.usbmodem*", "/dev/tty.usbserial*", "/dev/tty.wchusbserial*")


def find_ports() -> list[str]:
    return sorted({p for pattern in PORT_PATTERNS for p in glob.glob(pattern)})


# --- raw (шаги энкодера) ↔ моторные единицы, как в LeRobot -------------------------------


def raw_to_motor(raw, rmin, rmax) -> np.ndarray:
    raw, rmin, rmax = (np.asarray(v, dtype=float) for v in (raw, rmin, rmax))
    out = (raw - (rmin + rmax) / 2) * 360.0 / MAX_RES
    out[GRIPPER] = (raw[GRIPPER] - rmin[GRIPPER]) / (rmax[GRIPPER] - rmin[GRIPPER]) * 100.0
    return out


def motor_to_raw(value, rmin, rmax) -> np.ndarray:
    value, rmin, rmax = (np.asarray(v, dtype=float) for v in (value, rmin, rmax))
    out = value * MAX_RES / 360.0 + (rmin + rmax) / 2
    out[GRIPPER] = value[GRIPPER] / 100.0 * (rmax[GRIPPER] - rmin[GRIPPER]) + rmin[GRIPPER]
    return np.rint(out).astype(int)


def calibration_limits(rmin, rmax) -> Limits:
    return Limits(raw_to_motor(rmin, rmin, rmax), raw_to_motor(rmax, rmin, rmax))


# --- состояние --------------------------------------------------------------------------


@dataclass
class Diagnostics:
    port: str
    ok: bool
    message: str
    rows: list[dict] = field(default_factory=list)  # по строке на мотор


@dataclass
class RobotState:
    t: float
    mode: str  # "sim" | "real"
    connected: bool
    torque: np.ndarray  # (6,) bool
    present: np.ndarray  # (6,) моторные единицы
    command: np.ndarray  # что сейчас отправлено (интерполированная цель)
    target: np.ndarray  # куда просил пользователь
    limits: Limits
    load: np.ndarray  # (6,) Present_Load, 0.1 % от максимума
    temperature: np.ndarray  # (6,) °C
    voltage: float  # В
    loop_hz: float
    error: str = ""
    bias: np.ndarray = field(default_factory=lambda: np.zeros(6))  # добавка против провисания, °
    t_write: float = 0.0  # time.time() последней записи Goal_Position (замер задержки)
    path: dict = field(default_factory=dict)  # траектория: id, active, index, n, reason (пусто = дошла)

    @property
    def torque_on(self) -> bool:
        return bool(np.all(self.torque))


def stay(present: np.ndarray, target: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """Цель удержания на месте. Губки, которые уже стоят и слегка сжимают предмет, сжимать продолжают: иначе он выпадет."""
    out = present.copy()
    if 0 < present[5] - target[5] < 5.0 and abs(speed[5]) < 3.0:
        out[5] = target[5]
    return out


class RobotDriver:
    """Общий цикл управления. Подклассы реализуют только ввод-вывод (_open, _read_present, ...)."""

    mode = "base"
    hz = 30.0  # подклассы и robotd задают свою; шина Feetech: одно групповое чтение около 1 мс
    telemetry_period = 0.1  # с: нагрузка, температура, напряжение, момент около 10 Гц
    max_fail_s = 1.0  # столько секунд подряд без связи → связь потеряна
    retry_s = 2.0  # с: потеряли связь, пробуем открыть заново так часто
    sag_ki = 2.0  # 1/с, внешний I-контур против провисания под весом (0 = выключен), см. safety.integrate_bias
    path_smooth_s = 0.25  # с: сглаживание траектории, ускорение ≤ скорость / path_smooth_s (разворот вдвое больше)
    path_lag = 8.0  # ° отставание сустава от команды больше этого = рука уперлась, траектория ждет
    path_block_s = 0.5  # с: столько подряд уперта → траектория прервана, удержание
    sag_settle_s = 0.3  # копить добавку, только если цель не менялась столько секунд (иначе отставание ≠ провисание)

    def __init__(
        self,
        urdf_limits: Limits,
        on_state: Callable[[RobotState], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        on_diag: Callable[[Diagnostics], None] | None = None,
    ):
        self.urdf_limits = urdf_limits
        self.on_state = on_state or (lambda s: None)
        self.on_log = on_log or (lambda m: None)
        self.on_diag = on_diag or (lambda d: None)
        self.speed_arm = 20.0  # град/с
        self.speed_gripper = 40.0  # %/с
        self.path_alive = 0.0  # time.monotonic() последнего признака жизни клиента траектории
        self._path_id = 0
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self.state: RobotState | None = None

    # --- API для UI (потокобезопасно) ---

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=f"{self.mode}-driver", daemon=True)
        self._thread.start()

    def close(self, release: bool = False, timeout: float = 3.0) -> None:
        """release=False: момент остается как есть (рука держит позицию); True: отключить момент."""
        if self._thread and self._thread.is_alive():
            self._q.put(("close", release))
            self._thread.join(timeout)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def jog(self, delta) -> None:
        self._q.put(("jog", np.asarray(delta, dtype=float)))

    def set_target(self, target) -> None:
        """Абсолютная цель (6), NaN в позиции сустава = не менять."""
        self._q.put(("target", np.asarray(target, dtype=float)))

    def follow(self, points, scale=None, speed: float | None = None, lease: float | None = None) -> int:
        """Пройти точки (N×6) без остановки в каждой; новая траектория подменяет текущую на лету.

        Гриппер: значение точки становится целью, когда рука поехала к ней (NaN = не менять). scale: доля
        скорости на подходе к точке. speed не поднимает потолок speed_arm, только снижает. lease: с; нет
        path_alive дольше = клиент пропал, удержание. → номер траектории, он же в state.path["id"]."""
        points = np.array(points, dtype=float).reshape(-1, 6)
        for i in range(1, len(points)):  # NaN = как у прошлой точки: короткий отрезок не проглотит команду гриппера
            if np.isnan(points[i, 5]):
                points[i, 5] = points[i - 1, 5]
        scale = np.ones(len(points)) if scale is None else np.clip(np.asarray(scale, dtype=float), 0.05, 1.0)
        self._path_id += 1
        self.path_alive = time.monotonic()
        self._q.put(("path", (self._path_id, points, scale, speed, lease)))
        return self._path_id

    def hold(self, quiet: bool = False) -> None:
        """Стоп: цель = текущая позиция. quiet = без строки в логе (teleop отпускает клавиши часто)."""
        self._q.put(("hold", quiet))

    def enable_torque(self) -> None:
        self._q.put(("torque", True))

    def disable_torque(self) -> None:
        self._q.put(("torque", False))

    def set_speed(self, arm_deg_s: float, gripper_pct_s: float) -> None:
        self._q.put(("speed", (float(arm_deg_s), float(gripper_pct_s))))

    # --- ввод-вывод, реализуют подклассы ---

    def _open(self) -> tuple[Diagnostics, Limits, np.ndarray, np.ndarray | None, np.ndarray]:
        """→ (диагностика, лимиты калибровки, present, goal из моторов или None, torque[6])."""
        raise NotImplementedError

    def _read_present(self) -> np.ndarray:
        raise NotImplementedError

    def _read_telemetry(self) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """→ (нагрузка[6], температура[6], напряжение, torque[6] bool)."""
        raise NotImplementedError

    def _write_command(self, command: np.ndarray) -> None:
        raise NotImplementedError

    def _torque_on(self) -> np.ndarray:
        """Записать Goal_Position = Present_Position, включить момент, вернуть present."""
        raise NotImplementedError

    def _torque_off(self) -> None:
        raise NotImplementedError

    def _close(self, release: bool) -> None:
        raise NotImplementedError

    # --- цикл ---

    def _run(self) -> None:
        """Пропало питание или кабель → открывать заново раз в retry_s, пока не закроют. Само ничего не пишет и не двигает:
        что было в моторах, то и осталось (после пропажи питания момент выключен). Первое подключение не повторяется."""
        while self._session():
            first = True
            while True:
                end = time.monotonic() + self.retry_s
                while (left := end - time.monotonic()) > 0:
                    try:
                        cmd, arg = self._q.get(timeout=left)
                    except queue.Empty:
                        break
                    if cmd == "close":
                        return
                    if cmd == "speed":
                        self.speed_arm, self.speed_gripper = arg
                    elif first or cmd == "torque":
                        self.on_log("Связи с моторами нет, команда не выполнена")
                        first = False
                try:
                    opened = self._open()
                    break
                except Exception:  # noqa: BLE001 — питания еще нет, пробуем дальше
                    try:
                        self._close(False)  # порт мог открыться, а моторы молчат: не копить открытые порты
                    except Exception:  # noqa: BLE001
                        pass
            self._opened = opened

    _opened: tuple | None = None  # что прочитал _open при восстановлении связи

    def _session(self) -> bool:
        """Работа от подключения до закрытия. → True, если связь потеряна."""
        nan6 = np.full(6, np.nan)
        try:
            again, self._opened = self._opened, None
            diag, cal_limits, present, goal, torque = again or self._open()
        except Exception as e:  # noqa: BLE001 — любую ошибку показать в UI
            self.on_log(f"Подключение не удалось: {str(e).strip()}")
            z = np.zeros(6)
            self._publish(False, np.zeros(6, bool), z, z, z, self.urdf_limits, nan6, nan6, float("nan"), 0, str(e).strip())
            return False
        self.on_diag(diag)
        limits = self.urdf_limits.intersect(cal_limits)
        torque = np.asarray(torque, bool)
        if torque.any() and not torque.all():
            self.on_log("Внимание: момент включен не на всех моторах. Нажмите «Включить момент» или «Отключить».")
        command = goal.copy() if (goal is not None and torque.all()) else present.copy()
        target, sent = command.copy(), command.copy()
        bias, speed, prev = np.zeros(6), np.zeros(6), present.copy()
        held = command - present
        if torque.all() and np.all(np.abs(held[:5]) <= MAX_BIAS):
            # Робот уже держит позу (перезапуск robotd): разница цели в моторах и позы = прежняя добавка
            # против провисания. Цель = поза, добавка = разница; отправляется то же, что уже в моторах.
            bias[:5] = held[:5]
            command[:5] = target[:5] = present[:5]
        t_target = 0.0  # time.monotonic() последней смены цели
        armed = False  # до первой команды пользователя ничего не пишем
        path: PathFollower | None = None
        path_grip, path_speed, path_lease, blocked = None, None, None, 0.0
        info: dict = {}

        def end_path(reason: str) -> None:
            nonlocal path, info
            if path is not None:
                path, info = None, {**info, "active": False, "reason": reason}

        load, temp, volt = nan6, nan6, float("nan")
        period = 1.0 / self.hz
        telemetry_every = max(1, round(self.hz * self.telemetry_period))
        max_failures = max(1, round(self.hz * self.max_fail_s))
        t_write = 0.0
        tick, failures, hz, release, error = 0, 0, self.hz, False, ""
        dt_avg = period
        last = deadline = time.monotonic()
        self.on_log(f"{self.mode}: подключено, {diag.message}")
        if again:
            self.on_log("Связь восстановлена, " + ("моторы держат позу" if torque.any() else "момент выключен, рука не двигается"))

        while True:
            stop = lost = False
            try:
                while True:
                    cmd, arg = self._q.get_nowait()
                    if cmd == "close":
                        stop, release = True, arg
                        break
                    if cmd == "speed":
                        self.speed_arm, self.speed_gripper = arg
                    elif cmd == "torque" and arg:
                        end_path("момент включили заново")
                        present = self._torque_on()
                        torque[:] = True
                        command, target, sent, armed = present.copy(), present.copy(), present.copy(), True
                        bias[:] = 0.0
                        self.on_log("Момент включен, рука держит текущую позу")
                    elif cmd == "torque":
                        end_path("момент выключен")
                        self._torque_off()
                        torque[:] = False
                        self.on_log("Момент отключен")
                    elif not torque.all():
                        self.on_log("Момент выключен: сначала «Включить момент»")
                        if cmd == "path":
                            info = {"id": arg[0], "active": False, "index": 0, "n": len(arg[1]), "reason": "момент выключен"}
                    elif cmd == "path":
                        pid, points, scale, path_speed, path_lease = arg
                        points[:, :5] = [clip_target(np.r_[p, 0.0], target, limits)[:5] for p in points[:, :5]]
                        history = path.history if path is not None else None
                        path = PathFollower(points, scale, command, max(1, round(self.path_smooth_s * self.hz)), history)
                        path_grip, blocked, armed = points[:, 5], 0.0, True
                        target[:5] = path.points[-1]
                        info = {"id": pid, "active": True, "index": 0, "n": len(points), "reason": ""}
                    elif cmd == "hold":
                        # Стоп: цель = текущая позиция сразу, без ограничения шага (цель возвращается к руке,
                        # а не уводит ее). Добавка против провисания остается: иначе рука просядет на 1–2°
                        # под весом и потом будет секунду дотягиваться обратно.
                        end_path("стоп")
                        command, target, armed = stay(present, target, speed), stay(present, target, speed), True
                        out = np.clip(command + bias, np.minimum(limits.lower, present), np.maximum(limits.upper, present))
                        self._write_command(out)
                        sent, t_write = out, time.time()
                        if not arg:
                            self.on_log("Стоп: удерживаю текущую позицию")
                    elif cmd == "jog":
                        end_path("другая команда")
                        target, armed, t_target = clip_target(target + arg, target, limits), True, time.monotonic()
                    elif cmd == "target":  # NaN = сустав не менять
                        if not np.all(np.isnan(arg[:5])):  # один гриппер траекторию не отменяет
                            end_path("другая команда")
                        new = clip_target(np.where(np.isnan(arg), target, arg), target, limits)
                        if np.any(np.abs(new - target) > 1e-6):
                            t_target = time.monotonic()
                        target, armed = new, True
            except queue.Empty:
                pass
            except Exception as e:  # noqa: BLE001
                self.on_log(f"Ошибка команды: {e}")
            if stop:
                break

            try:
                present = self._read_present()
                speed = 0.7 * speed + 0.3 * (present - prev) / period  # сглаживание: шаг энкодера ≈ 2.6 °/с за тик
                prev = present.copy()
                if tick % telemetry_every == 0:
                    load, temp, volt, actual = self._read_telemetry()
                    if np.any(actual != torque):  # перегрев/перегрузка или чужая программа
                        self.on_log(f"Момент по моторам изменился извне: {actual.astype(int).tolist()}")
                        torque = actual.copy()
                if path is not None:
                    blocked = blocked + period if np.max(np.abs(command - present)[:5]) > self.path_lag else 0.0
                    silent = path_lease and time.monotonic() - self.path_alive > path_lease
                    if silent or blocked > self.path_block_s:
                        end_path("клиент пропал" if silent else "упор")
                        self.on_log(f"Траектория прервана: {info['reason']}, держу позу")
                        command, target = stay(present, target, speed), stay(present, target, speed)
                if path is not None and torque.all():
                    i = min(path.index, len(path_grip) - 1)
                    if not np.isnan(path_grip[i]):
                        target[5] = clip_target(np.r_[target[:5], path_grip[i]], target, limits)[5]
                    arm = path.step(min(path_speed or np.inf, self.speed_arm) * period, frozen=blocked > 0)
                    command = np.r_[arm, step_toward(command, target, 0.0, self.speed_gripper * period)[5]]
                    command = limit_lead(command, present)
                    info = {**info, "index": path.index}
                    if path.done:
                        t_target = time.monotonic()
                        end_path("")
                elif armed and torque.all():
                    command = step_toward(command, target, self.speed_arm * period, self.speed_gripper * period)
                    command = limit_lead(command, present)
                if armed and torque.all():
                    if path is None and self.sag_ki > 0 and time.monotonic() - t_target > self.sag_settle_s:
                        bias = integrate_bias(bias, target, present, command, speed, period, self.sag_ki)
                    out = compensated(command, bias, present, sent, limits)
                    if np.any(np.abs(out - sent) > 1e-3):
                        self._write_command(out)
                        sent, t_write = out, time.time()
                failures, error = 0, ""
            except Exception as e:  # noqa: BLE001
                failures += 1
                error = f"Нет связи с моторами: {e}"
                if failures == 1:
                    self.on_log(error)
                if failures >= max_failures:
                    lost = True
                    self.on_log(f"Связь потеряна, пробую снова каждые {self.retry_s:.0f} с (момент не трогаю)")
                    break
            if not torque.all():
                end_path("момент выключен")
                command, target, sent = present.copy(), present.copy(), present.copy()
                bias[:] = 0.0

            now = time.monotonic()
            dt_avg = 0.95 * dt_avg + 0.05 * (now - last)  # среднее периода: тик-догонялка не дает выброс 1/dt
            hz, last = 1.0 / max(dt_avg, 1e-6), now
            self._publish(True, torque, present, command, target, limits, load, temp, volt, hz, error, bias, t_write, info)
            tick += 1
            deadline = max(deadline + period, time.monotonic())  # ровная частота без накопления опозданий
            time.sleep(max(0.0, deadline - time.monotonic()))

        try:
            self._close(release)
            if not lost:
                self.on_log("Отключено" + (", момент отключен" if release else ", момент не менялся"))
        except Exception as e:  # noqa: BLE001
            if not lost:
                self.on_log(f"Ошибка при отключении: {e}")
        end_path("связь потеряна")
        self._publish(False, np.zeros(6, bool) if lost else torque, present, command, target, limits, load, temp, volt, 0, error, path=info)
        return lost

    def _publish(self, connected, torque, present, command, target, limits, load, temp, volt, hz, error, bias=None, t_write=0.0, path=None):
        self.state = RobotState(
            t=time.time(),
            mode=self.mode,
            connected=connected,
            torque=np.array(torque, bool),
            present=np.array(present, float),
            command=np.array(command, float),
            target=np.array(target, float),
            limits=limits,
            load=np.array(load, float),
            temperature=np.array(temp, float),
            voltage=float(volt),
            loop_hz=float(hz),
            error=error,
            bias=np.zeros(6) if bias is None else np.array(bias, float),
            t_write=t_write,
            path=path or {},
        )
        self.on_state(self.state)


class SimDriver(RobotDriver):
    """Виртуальная рука: сервопривод как звено первого порядка, без гравитации."""

    mode = "sim"
    hz = 60.0
    REST = np.array([0.0, -90.0, 85.0, 60.0, 0.0, 5.0])

    def __init__(self, urdf_limits: Limits, sag=None, **kw):
        super().__init__(urdf_limits, **kw)
        self._sag = np.zeros(6) if sag is None else np.asarray(sag, float)  # провисание под весом для тестов
        self._pos = self.REST.copy()
        self._goal = self.REST.copy()
        self._torque = False

    def _open(self):
        rows = [
            dict(id=i, name=n, model="sim", firmware="-", voltage=12.0, temperature=30.0, load=0, torque=0,
                 range_min="-", range_max="-", homing_offset="-", present_raw="-", present=round(self._pos[i - 1], 1))
            for n, i in MOTOR_IDS.items()
        ]
        wide = Limits(np.array([-180.0] * 5 + [0.0]), np.array([180.0] * 5 + [100.0]))
        diag = Diagnostics("sim", True, "виртуальный робот, 6/6 моторов", rows)
        return diag, wide, self._pos.copy(), None, np.zeros(6, bool)

    def _read_present(self):
        if self._torque:
            self._pos += (self._goal - self._sag - self._pos) * 0.35
        return self._pos.copy()

    def _read_telemetry(self):
        load = np.rint((self._goal - self._pos) * 20) if self._torque else np.zeros(6)
        return load, np.full(6, 30.0), 12.0, np.full(6, self._torque)

    def _write_command(self, command):
        self._goal = np.array(command, float)

    def _torque_on(self):
        self._goal = self._pos.copy()
        self._torque = True
        return self._pos.copy()

    def _torque_off(self):
        self._torque = False

    def _close(self, release):
        if release:
            self._torque = False


class FeetechDriver(RobotDriver):
    """Реальная рука через lerobot SerialMotorsBus (rustypot). SO101Follower.connect() не вызывается."""

    mode = "real"
    hz = 100.0  # чтение позиций около 1 мс, запись без ответа еще меньше: тик укладывается с запасом

    def __init__(self, port: str, urdf_limits: Limits, bus_factory=None, **kw):
        super().__init__(urdf_limits, **kw)
        self.port = port
        self._bus_factory = bus_factory or make_bus
        self.bus = None
        self.names = list(JOINTS)

    def _sync(self, reg: str) -> np.ndarray:
        values = self.bus.sync_read(reg, self.names, normalize=False)
        return np.array([values[n] for n in self.names], dtype=float)

    def _open(self):
        self.bus = self._bus_factory(self.port)
        diag = probe(self.bus, self.port)
        if not diag.ok:
            self.on_diag(diag)
            self.bus.disconnect(disable_torque=False)
            raise RuntimeError(diag.message)
        rows = diag.rows
        self.rmin = np.array([r["range_min"] for r in rows], float)
        self.rmax = np.array([r["range_max"] for r in rows], float)
        present = raw_to_motor([r["present_raw"] for r in rows], self.rmin, self.rmax)
        goal = raw_to_motor([r["goal_raw"] for r in rows], self.rmin, self.rmax)
        torque = np.array([r["torque"] for r in rows], bool)
        return diag, calibration_limits(self.rmin, self.rmax), present, goal, torque

    def _read_present(self):
        return raw_to_motor(self._sync("Present_Position"), self.rmin, self.rmax)

    def _read_telemetry(self):
        load = self._sync("Present_Load")
        temp = self._sync("Present_Temperature")
        volt = float(np.mean(self._sync("Present_Voltage"))) / 10.0
        return load, temp, volt, self._sync("Torque_Enable").astype(bool)

    def _write_command(self, command):
        raw = motor_to_raw(command, self.rmin, self.rmax)
        self.bus.sync_write("Goal_Position", {n: int(v) for n, v in zip(self.names, raw)}, normalize=False)

    def _torque_on(self):
        raw = self._sync("Present_Position").astype(int)
        for n, v in zip(self.names, raw):  # с подтверждением от мотора, не sync_write
            self.bus.write("Goal_Position", n, int(v), normalize=False, num_retry=2)
        self.bus.enable_torque(num_retry=2)
        return raw_to_motor(raw, self.rmin, self.rmax)

    def _torque_off(self):
        self.bus.disable_torque(num_retry=2)

    def _close(self, release):
        if self.bus is None:
            return
        try:
            if release:
                self.bus.disable_torque(num_retry=2)
        finally:
            self.bus.disconnect(disable_torque=False)


# --- шина и диагностика: только чтение -------------------------------------------------------


def make_bus(port: str):
    """Открыть порт без handshake. Ничего не пишет в моторы."""
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

    motors = {
        n: Motor(i, MODEL, MotorNormMode.RANGE_0_100 if n == "gripper" else MotorNormMode.DEGREES)
        for n, i in MOTOR_IDS.items()
    }
    bus = SerialMotorsBus(port=port, motors=motors)
    bus.connect(handshake=False)
    return bus


def probe(bus, port: str) -> Diagnostics:
    """Ping ID 1–6 и чтение регистров. Только чтение; калибровка из EEPROM кладется в bus.calibration."""
    rows = []
    for name, mid in MOTOR_IDS.items():
        model = bus.ping(mid, num_retry=2)
        rows.append(dict(id=mid, name=name, model=model))
    missing = [r for r in rows if r["model"] is None]
    wrong = [r for r in rows if r["model"] is not None and r["model"] != MODEL_NUMBER]
    if missing or wrong:
        parts = []
        if missing:
            parts.append("не отвечают ID " + ", ".join(str(r["id"]) for r in missing))
        if wrong:
            parts.append("чужая модель: " + ", ".join(f"ID {r['id']}={r['model']}" for r in wrong))
        return Diagnostics(port, False, "; ".join(parts), rows)

    names = list(MOTOR_IDS)

    def sync(reg):
        return bus.sync_read(reg, names, normalize=False)

    cal = bus.read_calibration()
    bus.calibration = cal
    major, minor = sync("Firmware_Major_Version"), sync("Firmware_Minor_Version")
    present, goal, torque = sync("Present_Position"), sync("Goal_Position"), sync("Torque_Enable")
    volt, temp, load = sync("Present_Voltage"), sync("Present_Temperature"), sync("Present_Load")
    bad_cal = [n for n in names if cal[n].range_max <= cal[n].range_min]
    rmin = [cal[n].range_min for n in names]
    rmax = [cal[n].range_max for n in names]
    pos = raw_to_motor([present[n] for n in names], rmin, rmax) if not bad_cal else np.full(6, np.nan)
    for r, n, p in zip(rows, names, pos):
        r.update(
            firmware=f"{major[n]}.{minor[n]}",
            voltage=volt[n] / 10.0,
            temperature=temp[n],
            load=load[n],
            torque=int(torque[n]),
            range_min=cal[n].range_min,
            range_max=cal[n].range_max,
            homing_offset=cal[n].homing_offset,
            present_raw=present[n],
            goal_raw=goal[n],
            present=round(float(p), 1),
        )
    if bad_cal:
        return Diagnostics(port, False, f"калибровка пустая или неверная: {', '.join(bad_cal)}", rows)
    on = sum(r["torque"] for r in rows)
    return Diagnostics(port, True, f"6/6 моторов, момент включен на {on}/6, {np.mean([r['voltage'] for r in rows]):.1f} В", rows)
