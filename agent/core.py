"""Исполнитель: команда → поиск → план → подход → захват → перенос → укладка → проверка.

Контур замкнут двумя признаками: губки (предмет ушел → процент гриппера падает, каждые 10 мс) и зрение
(поток Watcher все время обновляет положение предмета и места). Помеха не возвращает руку в исходную
позу: новая траектория подменяет старую на ходу, из текущего положения и скорости.

  Moved  предмет или место сдвинули, новое положение известно → сразу новый план
  Lost   предмета нет (отняли, выскользнул, промах) → найти заново; таких повторов не больше MAX_TRIES
  Live   кот, рука или человек вплотную к руке → стоять, пока не отойдет, и продолжить с того же места
  Shoo   кот подошел, но еще не вплотную → один раз помахать на месте и работать дальше
  Живое далеко: только показать (status.live), рука работает.

Одна фраза = список заданий. Не вышло одно: остальные доделать, в конце честный итог (_run).
"""

from __future__ import annotations

import itertools
import json
import math
import threading
import time
from collections import deque
from dataclasses import replace

import numpy as np

from agent.command import CommandError, again, understand
from agent.contracts import Command, Destination, Detection, Event, Frame, ObjectQuery, Scene
from agent.planner import CONTAINER_H, HOVER, TABLE_Z, Grasp, Item, PlanError, Planner
from kinematics import HERE, JOINTS

MAX_TRIES = 4  # столько раз берем предмет, потом отказ
MAX_REPLANS = 12  # столько раз подправляем путь за одну команду
TASK_S = 90.0  # предел на одно задание
FIND_S = 12.0  # предел на поиск одного предмета вместе с обзором
HAND_S = 20.0  # столько ждем, пока человек заберет предмет
# Бережный захват. Числа с робота 2026-12-20: мандарин держался при нагрузке 104, при 200 раздавлен. Один успех из одного.
GRIP_STEP, GRIP_DT = 1.0, 0.12  # закрываем по 1 % за 0.12 с
TOUCH_LAG, TOUCH_LOAD = 1.5, 110.0  # касание: губки отстали от цели на столько % или такая нагрузка (в воздухе 0–44)
TOUCH_SURE = 1.0  # % отставания после паузы: точно уперлись
SQUEEZE = 1.5  # % цель удержания ниже касания: сила сжатия
# Твердое (палетка) с мягким хватом выпадало: 1.5 % = нагрузка около 100. 4.5 % ≈ 300 из 1000.
FIRM_DT, FIRM_LAG, FIRM_SURE, FIRM_SQUEEZE = 0.08, 3.0, 2.5, 4.5
FIRM_NEAR = 6.0  # %: до стольких над ожидаемым касанием закрываем сразу
THIN = 0.6  # губки сошлись уже этой доли ширины, а упора нет = проехали мимо (таблица просветов завышает примерно на 20 %)
SOFT_WORDS = ("orange", "mandarin", "tangerine", "fruit", "apple", "lemon", "banana", "tomato", "berry", "egg", "bread", "cake", "toy")
GRIP_FLOOR = 10.0  # % ниже не закрываем, если предмет не тоньше: до нуля нельзя никогда
IN_JAWS, GONE_JAWS_S = 0.4, 0.1  # % отставания от цели удержания: меньше дольше 0.1 с = предмета в губках нет
ZONE_S = 1.5  # с: проверка «в зоне никого» старше = не двигаться
CLEAR_S = 1.0  # с: столько зона должна быть пустой, чтобы продолжить
NEAR_STOP, NEAR_GO, NEAR_SHOO = 0.8, 0.65, 0.5  # близость живого к руке (1 = касается): стоять, снова ехать, отгонять
SHOO_S = 20.0  # с: чаще не машем
KEEP_S = 5.0  # с: после паузы короче этой места предметов помним, дольше = ищем заново
NO_WRIST_S = 3.0  # с: столько ждем камеру гриппера, потом отказ: без нее предмет не взять
MAP_S, MAP_BUSY_S = 0.5, 1.5  # с: как часто обновлять карту без задачи и во время нее: сборка карты (0.12 с) тормозит слежение
BLIND_S = 30.0  # с: столько ждем камеры, потом отказ
APART = 0.045  # м: свободно вокруг разложенного предмета, чтобы потом влезли губки
PRECISE = 0.012  # м: с такой ошибкой (sigma) зрения можно брать
MOVED = 0.015  # м: предмет сдвинули (дрожание зрения меньше)
REFINE = 0.004  # м: над предметом уточнить место по усредненным наблюдениям, один раз перед спуском
SAME = 0.03  # м: два названия на таком расстоянии = один предмет
SHIFTED = 0.06  # м: то же по камере сбоку, она грубая
JUMPS = 4  # столько раз подряд предмет, выбранный среди похожих, виден на новом месте = его сдвинули
STEADY_N = 6  # столько наблюдений усредняем, прежде чем лезть губками в миску
ROUGH_N = 6  # столько наблюдений камеры сбоку усредняем
GONE_S = 0.35  # с: предмет должен быть в кадре, а его нет столько времени = убрали
CONTAINERS = ("bowl", "plate", "mug", "cup", "box lid")
CORNERS = {"near_left": "ближний левый", "near_right": "ближний правый", "far_right": "дальний правый", "far_left": "дальний левый"}
AREAS = {"center": (0.5, 0.5), "near": (0.2, 0.5), "far": (0.75, 0.5), "left": (0.5, 0.2), "right": (0.5, 0.8)}  # доли доски: от робота, слева направо
AREA, AREA_REACH = 0.15, (0.12, 0.30)  # м: занято или не достать, так ближайшее место, но не дальше; докуда рука кладет и берет обратно


class Lost(Exception):
    """Предмета нет там, где он должен быть: искать заново."""


class Moved(Exception):
    """Предмет или место сдвинули, новое положение уже известно: перепланировать."""


class Live(Exception):
    """В рабочей зоне кто-то живой (текст = кто) или зону не видно (пусто)."""


class Shoo(Exception):
    """Кот подошел, но не вплотную: помахать."""


class Stuck(RuntimeError):
    """Предмет остался на губках после раскрытия: дальше без человека нельзя."""


class Stopped(Exception):
    """Отмена, СТОП или рукой управляет другой клиент."""


class Watcher(threading.Thread):
    """Следит за зоной и предметами задачи: кто живой рядом, последнее наблюдение, среднее точных, как давно не видно."""

    def __init__(self, agent: Agent):
        super().__init__(name="watcher", daemon=True)
        self.agent = agent
        self.mean: dict[str, np.ndarray] = {}
        self.count: dict[str, int] = {}
        self.lost_since: dict[str, float | None] = {}
        self.targets: tuple[str, ...] = ()  # prompt предметов, за которыми следим
        self.scan = False  # искать все подряд: не встало ли что на место укладки
        self.zone: tuple[str | None, float, float] = (None, 0.0, -1e9)  # кто живой, близость к руке 0..1, когда (monotonic) проверено
        self.jumps: dict[str, int] = {}  # сколько раз подряд выбранный предмет виден далеко от своего места
        self.frames: list[Frame] = []  # последние кадры, уже разобранные intruder: по ним же строится карта
        self._rough: dict[str, list[np.ndarray]] = {}  # что видела камера сбоку

    def note(self, d: Detection, fresh: bool = False) -> None:
        """Учесть наблюдение. fresh: найден заново, прошлое среднее забыть."""
        key = d.query.prompt
        self.lost_since[key] = None
        if fresh:
            self.mean.pop(key, None)
        if d.xyz is None or (d.sigma or 0) > PRECISE:
            if key not in self.mean:
                self.agent.found[key] = d
            elif d.xyz is not None:
                self._note_rough(key, d)
            return
        self.agent.found[key] = d
        n = self.count[key] if key in self.mean and np.hypot(*(d.xyz - self.mean[key])[:2]) < MOVED else 0
        if n == 0:
            self._rough[key] = []
        self.count[key] = n + 1
        self.mean[key] = d.xyz if n == 0 else self.mean[key] + (d.xyz - self.mean[key]) / min(n + 1, 8)

    def _note_rough(self, key: str, d: Detection) -> None:
        """Точной камере предмет не виден. Камера сбоку врет на сантиметры, но одинаково: сравниваем ее с ней самой."""
        r = self._rough.setdefault(key, [])
        r.append(d.xyz)
        if len(r) > 4 * ROUGH_N:
            del r[-ROUGH_N - 1]  # начало списка = где предмет был, последние ROUGH_N = где сейчас
        if len(r) >= 2 * ROUGH_N:
            shift = np.mean(r[-ROUGH_N:], axis=0) - np.mean(r[:-ROUGH_N], axis=0)
            if np.hypot(*shift[:2]) > SHIFTED:
                self.mean[key] = self.mean[key] + shift * [1, 1, 0]
                self.count[key], self._rough[key] = 0, []  # count 0 = место знаем примерно

    def run(self) -> None:
        a = self.agent
        while True:
            if not a.busy or a.robot.state is None:
                time.sleep(0.01)
                continue
            try:
                frames, t = a.frames(), time.monotonic()
                who = a.perception.intruder(frames)
                if who or any(time.time() - f.t < ZONE_S and f.camera not in a.mapper.blind for f in frames):
                    who, near = a.perception.live(frames) or (who, 1.0 if who else 0.0)
                    self.zone = (who, near, t)  # застывший или темный кадр не доказывает, что никого нет
                self.frames = frames
                for key in self.targets:
                    last = a.found.get(key)
                    if last is not None:
                        self._look(key, last, frames)
                if self.scan:
                    with a.eyes:
                        a._note_all(frames, lambda: self.scan)
            except Exception as e:  # noqa: BLE001 — зона не проверена, рука встанет сама по ZONE_S
                if not isinstance(e, RuntimeError):  # robotd или камера пропали: основной поток скажет об этом сам
                    print(f"слежение: {type(e).__name__}: {e}", flush=True)
                time.sleep(0.1)
            time.sleep(0.005)

    def _look(self, key: str, last: Detection, frames: list[Frame]) -> None:
        a = self.agent
        wrist = next((f for f in frames if f.camera == "wrist"), None)
        seen = last.xyz is not None and wrist is not None and a.planner.sees(wrist.q_motor, self.mean.get(key, last.xyz), 1.1)
        precise = False
        for f in frames:
            if f is wrist and not seen and last.xyz is not None and len(frames) > 1:
                continue  # точно вне кадра: время лучше отдать камере сбоку
            with a.eyes:
                if key not in self.targets:
                    return
                d = a.perception.track(last, f)
                if d is not None and (d.xyz is not None or last.xyz is None) and not self._twin(key, d):
                    self.note(d)
                    precise = precise or f is wrist
        if precise:
            return
        sharp = getattr(a.perception, "sharp", None)  # камера гриппера теряет фокус на секунды: это не «предмет пропал»
        hidden = last.xyz is None or wrist is None or (sharp is not None and not sharp(wrist)) or not a.planner.sees(wrist.q_motor, last.xyz, 0.7) or (
            a.planner.ee(wrist.q_motor)[2, 3] - last.xyz[2] < HOVER)  # вблизи предмет закрыт губками
        if hidden:
            self.lost_since[key] = None
        elif self.lost_since.get(key) is None:
            self.lost_since[key] = time.monotonic()


    def _twin(self, key: str, d: Detection) -> bool:
        """Слежение перескочило на другой такой же предмет: он известен и ближе к найденному месту, чем наш. Неизвестен, но наш
        выбран по месту: верим, что его сдвинули, только после JUMPS взглядов подряд, одиночный пропуск ничего не значит."""
        if d.xyz is None or key not in self.mean:
            return False
        far = lambda k: float(np.hypot(*(d.xyz - self.mean[k])[:2]))  # noqa: E731
        self.jumps[key] = self.jumps.get(key, 0) + 1 if far(key) > SHIFTED else 0
        if key in self.agent.at and 0 < self.jumps[key] < JUMPS:
            return True
        return any(k != key and _same(o, key) and k in self.mean and far(k) < min(far(key), SHIFTED) for k, o in list(self.agent.found.items()))


class Mapper(threading.Thread):
    """Карта предметов для окна (GET /scene), раз в MAP_S, рукой не двигает. Собирает ее зрение: Vision.scene(frames).
    Во время задачи берет кадры слежения: их сеть уже разобрала, второй раз она не нужна."""

    def __init__(self, agent: Agent):
        super().__init__(name="mapper", daemon=True)
        self.agent = agent
        self.map: Scene | None = None
        self.done = 0.0  # time.monotonic(), когда взяты кадры последней карты
        self.fast = False  # «осмотрись»: карта и есть цель задачи
        self.error = "Карты еще нет, подождите"
        self.blind: set[str] = set()  # камеры, которые сейчас ничего не видят (темно)

    def run(self) -> None:
        a, last = self.agent, None
        while True:
            t0 = time.monotonic()
            try:
                scene = getattr(a.perception, "scene", None)
                if scene is not None and a.robot.state is not None:
                    frames = a.watch.frames if a.busy else a.frames()
                    if frames and frames is not last:
                        new, last = scene(frames), frames
                        index, errors = getattr(a.frames, "index", {}), getattr(a.frames, "errors", {})
                        for name, c in new.cameras.items():
                            c["index"] = index.get(name, c.get("index"))
                        for name, why in errors.items():
                            new.cameras[name] = {"index": index.get(name), "t": new.t, "ok": False, "note": why}
                        self.blind = {name for name, c in new.cameras.items() if c.get("blind")}
                        self.map, self.done = new, t0
            except Exception as e:  # noqa: BLE001 — без карты рука работает, окно покажет прошлую
                if str(e) != self.error:
                    self.error = str(e)
                    print(f"карта: {type(e).__name__}: {e}", flush=True)
            while time.monotonic() - t0 < (MAP_BUSY_S if a.busy and not self.fast else MAP_S):
                time.sleep(0.05)


class Agent:
    def __init__(self, robot, perception=None, frames=None, squeeze: float = SQUEEZE):
        """perception=None: зрение еще грузится, задать поля позже. До этого ready=false."""
        self.robot, self.perception, self.frames, self.squeeze = robot, perception, frames, squeeze
        self.planner = Planner()
        self.events: deque[Event] = deque(maxlen=500)
        self.phase, self.text, self.error, self.task_id, self.seq = "idle", "", "", 0, 0
        self.found: dict[str, Detection] = {}
        self.hints: dict[str, Detection] = {}  # заметила только камера сбоку, место примерное
        self.at: dict[str, np.ndarray] = {}  # похожих несколько: какой из них наш, по месту (щелчок на карте)
        self._at: np.ndarray | None = None  # щелчок, пришедший с фразой
        self.last: ObjectQuery | None = None  # на него указывают «ее» и «его»
        self.held: ObjectQuery | None = None
        self.grasp: Grasp | None = None
        self.touch = self.hold = 0.0  # % гриппера в момент касания предмета и цель удержания
        self.slip = IN_JAWS  # % над целью удержания, ниже которых предмета в губках нет
        self._slack: float | None = None  # с какого времени губки ничего не сжимают
        self._blind: float | None = None  # с какого времени молчит камера гриппера
        self._said = ""  # прошлая понятая фраза: «еще раз»
        self._shown: str | None = None  # про кого живого уже сказали
        self._shooed = -1e9  # когда махали
        self.step: list[int] | None = None  # [номер задания с 1, всего]
        self.goal: np.ndarray | None = None  # точка укладки
        self.eyes = threading.Lock()  # зрение из двух потоков по очереди
        self._lock = threading.RLock()
        self._moving = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self.watch, self.mapper = Watcher(self), Mapper(self)
        self.watch.start()
        self.mapper.start()

    # --- API -----------------------------------------------------------------------------------

    def say(self, phase: str, text: str, **data) -> None:
        with self._lock:
            if not self._cancel.is_set() or phase in ("idle", "failed"):
                self.phase, self.seq = phase, self.seq + 1
                self.events.append(Event(self.seq, time.time(), phase, text, data))

    def command(self, text: str, at=None) -> int:
        """at: место предмета, по которому щелкнули, [x, y] м."""
        if at is not None:
            at = np.array([float(v) for v in at])
            if at.shape != (2,) or not np.isfinite(at).all():
                raise ValueError("at: нужны x и y в метрах")
        if self.perception is None:
            raise RuntimeError(self.error or "Зрение еще загружается, подождите")
        if self.busy:
            self.cancel()
        with self._lock:
            before = self._thread
            self.task_id, self.text, self.error, self.goal, self.step = self.task_id + 1, text, "", None, None
            self._cancel = threading.Event()
            self._thread = threading.Thread(target=self._task, args=(text, self._cancel, before, at), daemon=True)
            self._thread.start()
            return self.task_id

    @property
    def busy(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._cancel.is_set())

    def cancel(self) -> None:
        """Остановить руку. После этого старая задача команд движения уже не пошлет: замок общий с _send."""
        with self._moving:
            self._cancel.set()
            self.robot.call("/stop", {})

    def status(self, since: int = 0) -> dict:
        s, (who, near, _) = self.robot.state, self.watch.zone
        with self._lock:
            return {"live": {"who": who, "near": round(near, 2)} if who and self.busy else None, "phase": self.phase, "task_id": self.task_id, "text": self.text, "busy": self.busy,
                    "ready": bool(self.perception and s and s.connected), "error": self.error, "step": self.step,
                    "goal": None if self.goal is None else [round(float(v), 4) for v in self.goal],
                    "objects": [_json(d) for d in list(self.found.values())],
                    "events": [vars(e) for e in self.events if e.seq > since]}

    # --- задача --------------------------------------------------------------------------------

    def scene(self) -> dict:
        """Карта предметов для окна. Ошибка: карты нет и почему."""
        if self.perception is None or self.mapper.map is None:
            raise RuntimeError(self.error or "Зрение еще загружается, подождите" if self.perception is None else self.mapper.error)
        m = self.mapper.map
        return {**vars(m), "objects": [{**vars(o), "query": vars(o.query)} for o in m.objects]}

    def _task(self, text: str, cancel: threading.Event, before: threading.Thread | None, at: np.ndarray | None = None) -> None:
        if before is not None:
            before.join()  # она уже отменена и выйдет на ближайшей проверке
        self._at = at
        self._stop, self._end, self._t0 = cancel, time.monotonic() + TASK_S, time.monotonic()
        try:
            self.say("parse", f"Разбираю: {text}")
            if again(text) and self._said:
                text = self._said
                self.say("parse", f"Повторяю: {text}")
            cmds, how = understand(text, self.last)
            self._said = text
            self._check()
            if cmds[0].action == "stop":
                self._send("/stop", {})
                self.say("idle", "Остановился, держу позу")
                return
            self.say("parse", "Понял: " + "; затем ".join(map(describe, cmds)), by=how,
                     ms=round((time.monotonic() - self._t0) * 1000, 1))
            self._run(cmds)
        except Stopped as e:
            self.say("idle", str(e))
        except (CommandError, PlanError, RuntimeError) as e:
            self._halt()
            self.error = str(e)
            self.say("failed", str(e))
        except Exception as e:  # noqa: BLE001 — рука не должна ехать дальше без исполнителя
            self._halt()
            self.error = f"внутренняя ошибка {type(e).__name__}: {e}"
            self.say("failed", self.error)
        finally:
            self.watch.targets, self.watch.scan = (), False

    def _run(self, cmds: list[Command]) -> None:
        """Все задания фразы по очереди → done с итогом или ошибка. Радость только если удалось и проверено все."""
        groups = [list(g) for _, g in itertools.groupby(cmds, key=lambda c: (c.action, c.dest, c.source, c.every))]
        done: list[tuple[Command, bool]] = []  # что сделано и подтвердила ли камера
        failed: list[tuple[Command, str]] = []
        self.found.clear()
        self.watch.mean.clear()  # с прошлой фразы на столе могло измениться что угодно
        self.at = {cmds[0].obj.prompt: self._at} if self._at is not None and cmds[0].obj else {}
        self.watch.jumps.clear()
        for i, jobs in enumerate(groups):
            self._end = time.monotonic() + TASK_S
            try:
                if self.held and jobs[0].every and jobs[0].dest:  # то, что уже в губках, тоже входит во «все»
                    first = Command("place", self.held, jobs[0].dest)
                    self.step = [len(done) + len(failed) + 1, len(done) + len(failed) + 1 + len(groups) - i]
                    done.append((first, self._execute(first)))
                jobs = self._patient(lambda: self._sorted(self._inventory(jobs[0]) if jobs[0].every else jobs))  # noqa: B023
            except PlanError as e:
                if len(groups) == 1:
                    raise
                failed.append((jobs[0], str(e)))
                continue
            later = len(jobs) * (len(groups) - i - 1)
            again: list[tuple[Command, str]] = []
            for k, cmd in enumerate(jobs):
                self.step = [len(done) + len(failed) + len(again) + 1, len(done) + len(failed) + len(jobs) - k + len(again) + later]
                if len(jobs) + len(groups) > 2:
                    self.say("parse", describe(cmd)[:1].upper() + describe(cmd)[1:])
                try:
                    done.append((cmd, self._execute(cmd)))
                except PlanError as e:
                    if len(jobs) + len(groups) == 2:
                        raise
                    again.append((cmd, str(e)))
                    self.say("recover", f"Не вышло: {e}. Продолжаю с остальными")
                    self._put_aside()
            for cmd, why in again:  # соседей уже убрали: мешавшее могло уйти
                try:
                    if len(again) == len(jobs) or "меша" not in why and "прижат" not in why:
                        raise PlanError(why)
                    done.append((cmd, self._execute(cmd)))
                except PlanError as e:
                    failed.append((cmd, str(e)))
                    self._put_aside()
        seconds = round(time.monotonic() - self._t0, 2)
        text = summary(done, failed)
        if failed and not done:
            raise PlanError(text)
        self.error = text if failed else ""
        if not failed and all(ok for _, ok in done) and done[-1][0].dest and done[-1][0].dest.relation != "hand":
            self._celebrate(text, seconds)
        with self._lock:  # и после отмены радости: работа сделана
            self.phase, self.seq = "done", self.seq + 1
            self.events.append(Event(self.seq, time.time(), "done", text, {"seconds": seconds, "failed": len(failed)}))

    def _patient(self, work):
        """Выполнить work; живое вплотную пережидаем и начинаем ее снова."""
        while True:
            try:
                return work()
            except Live as e:
                self._wait_clear(str(e))

    def _put_aside(self) -> None:
        """Задание не вышло, а предмет в губках: вернуть его на доску, иначе следующее не взять."""
        if self.held:
            self._execute(Command("place", None, Destination("apart")))

    def _sorted(self, jobs: list[Command]) -> list[Command]:
        """Порядок: из емкости сначала верхнее, в емкость сначала плоское, чтобы круглое не оказалось внизу."""
        if len(jobs) < 2:
            return jobs
        c = jobs[0]
        into = c.dest and c.dest.relation == "in"
        if into and not c.every:
            try:
                self._find([j.obj for j in jobs])
            except PlanError:
                pass  # кого именно не видно, скажет его задание
        known = {j.obj.prompt: self._item(j.obj) for j in jobs if self._known(j.obj)}
        if into:
            key = lambda j: known[j.obj.prompt].size[2] if j.obj.prompt in known else 1.0  # noqa: E731
        elif c.source:
            key = lambda j: -known[j.obj.prompt].top if j.obj.prompt in known else 1.0  # noqa: E731
        else:
            return jobs
        return sorted(jobs, key=key)

    def _inventory(self, cmd: Command) -> list[Command]:
        """«Все» → задание на каждый предмет, который видно."""
        self.found.clear()
        self.watch.mean.clear()
        self.at = {}
        self.planner.set_limits(self._state().limits)
        self.planner.speed, self.planner.grip_speed = self.robot.speed_arm, self.robot.speed_gripper
        into = cmd.dest.ref if cmd.dest and cmd.dest.relation == "in" else None
        if cmd.source or into:
            self._find([q for q in (cmd.source, into) if q])
        if cmd.source:
            poses = [q for q in [self.planner.look([self._item(cmd.source).xyz], self._state().command)] if q is not None]
        else:
            self.say("look", "Осматриваю стол")
            poses = sorted(self.planner.survey(), key=lambda q: q[0])
            poses = poses[::-1] if abs(poses[-1][0] - self._state().command[0]) < abs(poses[0][0] - self._state().command[0]) else poses
        self.hints = {}
        self._sweep(poses)
        for q in self._hinted():
            self._sweep([q])
        items = {k: self._item(d.query) for k, d in list(self.found.items()) if self._known(d.query)}
        boxes = [i for i in items.values() if i.container]
        things = {k: i for k, i in items.items() if not i.container}
        if cmd.source:
            src = items[cmd.source.prompt]
            things = {k: i for k, i in things.items() if src.holds(i)}
        elif into:
            things = {k: i for k, i in things.items() if not items[into.prompt].holds(i)}
        elif cmd.dest and cmd.dest.relation == "apart":  # что уже стоит свободно, не трогаем
            things = {k: i for k, i in things.items() if any(b.holds(i) for b in boxes) or any(
                _overlap(i.xyz, math.hypot(*i.size[:2]) / 2 + APART * 0.7, o) for o in items.values() if o is not i)}
        if not things and into and any(items[into.prompt].holds(i) for i in items.values()):
            self.say("look", f"Все уже внутри: {into.text}")
            return []
        if not things:
            raise PlanError(f"Не вижу предметов: {cmd.source.text}" if cmd.source else "Не вижу предметов, которые нужно переложить")
        self.at = {k: i.xyz[:2] for k, i in things.items() if any(o != k and _same(self.found[o], k) for o in things)}
        self.say("look", "Вижу: " + ", ".join(i.label for i in things.values()))
        return [replace(cmd, obj=self.found[k].query, every=False) for k in things]

    def _sweep(self, poses: list[np.ndarray]) -> None:
        """Провести камеру гриппера через позы без остановок и запомнить все, что видно по дороге и в конце."""
        while poses:
            pts = np.array([np.r_[q, np.nan] for q in poses])
            plan = self.planner._route(self._state().command, pts, self._others(), self.grasp)
            try:
                path, still = self._start(plan.points if plan else pts, plan.scale if plan else None), 0
                while still < 2:  # в последней позе два взгляда: одиночный пропуск детектора
                    self._guard()
                    still += self._arrived(self._state(), path, pts[-1])
                    self._check()
                    with self.eyes:
                        self._note_all(self.frames())
                return
            except Live as e:
                self._wait_clear(str(e))

    def _hinted(self):
        """Куда еще посмотреть: камера сбоку предмет заметила, а камера гриппера нет."""
        for p, d in list(self.hints.items()):
            if not any(_same(k, p) for k in self.found.values()) and (q := self.planner.look([d.xyz], self._state().command)) is not None:
                yield q

    def _look_around(self) -> bool:
        """Объехать стол камерой гриппера, дать карте его увидеть и вернуться в поднятую позу. Предметы не трогает."""
        self.say("look", "Осматриваю стол")
        poses = self.planner.survey()
        if abs(poses[-1][0] - self._state().command[0]) < abs(poses[0][0] - self._state().command[0]):
            poses = poses[::-1]
        self.hints = {}
        for q in itertools.chain(poses, self._hinted()):
            self._sweep([q])
            t = time.monotonic()
            self._wait(lambda s, t=t: self.mapper.done > t, 2 * MAP_S)
        up = self.planner.raised(np.r_[poses[len(poses) // 2], 0.0], 0.15)
        if up is not None:
            self._sweep([up])
        names = [o.query.text for o in self.mapper.map.objects] if self.mapper.map else [d.query.text for d in self.found.values()]
        self.say("look", "На столе: " + (", ".join(names) or "ничего не вижу"))
        return True

    def _celebrate(self, text: str, seconds: float) -> None:
        """Пустые губки в поднятой позе два раза хлопают. Любая помеха просто прекращает радость."""
        self.say("celebrate", text, seconds=seconds)
        try:
            s = self._state()
            up = self.planner.raised(s.command, 0.15)
            plan = None if up is None else self.planner._route(s.command, np.r_[up, np.nan][None], self._others())
            if plan is None:
                return
            self._follow(plan.points, plan.scale)
            swing = min(40.0, 0.6 * self.robot.speed_gripper)  # около 2.4 с при любой скорости губок
            for v in (60.0, 60.0 - swing) * 2:
                self._grip(v)
                self._wait(lambda s, v=v: self._guard() or abs(s.present[5] - v) < 2, 1.5)
        except (Live, Lost, Moved, PlanError, Stopped, RuntimeError):
            self._halt()

    def _halt(self) -> None:
        """Отказ посреди пути: старая траектория не должна доехать до конца сама."""
        s = self.robot.state
        if s is not None and s.path.get("active"):
            try:
                self._send("/stop", {})
            except (Stopped, RuntimeError):
                pass  # уже отменили, или robotd пропал: тогда рука встанет сама по lease

    def _execute(self, cmd: Command) -> bool:
        """Одно задание до конца. → подтвердила ли камера результат."""
        self._end = time.monotonic() + TASK_S
        s = self._state()
        self.planner.set_limits(s.limits)
        self.planner.speed, self.planner.grip_speed = self.robot.speed_arm, self.robot.speed_gripper
        if self.held and (s.present[5] < self.hold + self.slip or s.present[5] > self.touch + 12):
            self._let_go()  # между командами предмет забрали или губки открыли вручную
        if cmd.action == "rest":
            return self._patient(self._rest)
        if cmd.action == "look":
            self.mapper.fast = True
            try:
                return self._look_around()
            finally:
                self.mapper.fast = False
        if cmd.action == "place":
            if not self.held:
                raise PlanError("В губках ничего нет, скажите, что взять")
            cmd = replace(cmd, obj=self.held)
        if self.held and set(self.held.prompt.split()) & set(cmd.obj.prompt.split()):
            cmd = replace(cmd, obj=self.held)  # «палетка» и «розовая палетка»: то, что уже в губках
        if self.held and self.held.prompt != cmd.obj.prompt:
            self.say("plan", f"В губках {self.held.text}, сначала поставлю на доску")
            self._put_aside()
        if cmd.dest and cmd.dest.ref and cmd.dest.ref.prompt == cmd.obj.prompt:
            raise PlanError("Предмет нельзя положить на него самого")
        self.last = cmd.obj
        for q in (cmd.obj, cmd.source, cmd.dest and cmd.dest.ref):  # свое найти заново; соседей помнить: они препятствия,
            for k in [k for k, d in list(self.found.items()) if q and (k == q.prompt or _same(d, q.prompt))]:  # даже вне кадра
                self._forget(k)
        tries = replans = 0
        while True:
            try:
                if not self.held:
                    self._pick(cmd.obj, cmd.dest, cmd.source)
                if cmd.dest is None:
                    self._lift()
                elif cmd.dest.relation == "hand":
                    self._hand_over()
                else:
                    return self._place(cmd.obj, cmd.dest)
                return True
            except Live as e:
                self._wait_clear(str(e))
            except Shoo as e:
                try:
                    self._shoo(str(e))
                except Live as e:
                    self._wait_clear(str(e))
            except Moved as e:
                replans += 1
                if replans > MAX_REPLANS:
                    self._send("/stop", {})
                    raise PlanError("Предмет все время двигают, остановился") from e
                if str(e):
                    self.say("recover", str(e))
            except Lost as e:
                tries += 1
                if self.held and cmd.obj.prompt in self.at:  # выпал: искать там, где сейчас губки
                    self.at[cmd.obj.prompt] = self.planner.ee(self._state().present)[:2, 3]
                self._let_go()
                self._forget(cmd.obj.prompt)
                if tries >= MAX_TRIES:
                    raise PlanError(f"{e}. Не получилось за {tries} попытки, остановился") from e
                self.say("recover", f"{e}, ищу снова", tries=tries)

    def _let_go(self) -> None:
        self.held = self.grasp = self._slack = None
        self.touch = self.hold = 0.0

    def _holding(self, s) -> bool:
        """Губки отстают от цели удержания, значит предмет их держит. Мгновенный провал еще не потеря."""
        if s.present[5] > self.hold + self.slip:
            self._slack = None
        elif self._slack is None:
            self._slack = s.t
        return self._slack is None or s.t - self._slack < GONE_JAWS_S

    # --- живое в зоне --------------------------------------------------------------------------

    def _guard(self, wait: float = 0.0) -> None:
        """Перед движением и во время него: рядом с рукой никого и это недавно проверено. Иначе Live."""
        end = time.monotonic() + wait
        while True:
            who, near, t = self.watch.zone
            fresh = time.monotonic() - t < ZONE_S
            if who and fresh and near >= NEAR_STOP:
                raise Live(who)
            if fresh:
                if who != self._shown:
                    self._shown = who
                    if who:
                        self.say(self.phase, f"В кадре {who}, не вплотную: работаю дальше", live=who, near=round(near, 2))
                return
            if time.monotonic() > end:
                raise Live("")
            self._check()
            time.sleep(0.01)

    def _wait_clear(self, who: str) -> None:
        """Стоять, пока рядом с рукой не будет пусто CLEAR_S подряд. Отмена работает. Предмет в губках остается зажат."""
        t0 = time.monotonic()
        self._send("/stop", {})
        why = "" if who or self.mapper.map is None else "; ".join(sorted({c["note"] for c in self.mapper.map.cameras.values() if c.get("blind") and c.get("note")}))
        self.say("recover", f"Вплотную к руке {who}, жду" if who else "Не вижу рабочую зону, жду" + (f": {why}" if why else ""))
        began = clear = blind = time.monotonic()
        while clear is None or time.monotonic() - clear < CLEAR_S:
            self._end += time.monotonic() - began  # ожидание не считается временем задания
            began = time.monotonic()
            self._check()
            now, near, t = self.watch.zone
            fresh = time.monotonic() - t < ZONE_S
            clear = None if now and near >= NEAR_GO or not fresh else clear or time.monotonic()
            blind = time.monotonic() if fresh else blind
            if time.monotonic() - blind > BLIND_S:
                raise RuntimeError("Камеры не показывают рабочую зону, остановился")
            time.sleep(0.02)
        self.say("recover", "Зона свободна, продолжаю")
        with self.eyes:
            self.watch.targets, self.watch.scan = (), False
            if time.monotonic() - t0 > KEEP_S:  # за это время на столе все могло измениться
                self.found.clear()
                self.watch.mean.clear()

    def _calm(self) -> None:
        """Как _guard, но живое вплотную пережидаем на месте: губки уже у предмета, уезжать и искать заново незачем."""
        self._patient(lambda: self._guard(wait=2.0))

    def _maybe_shoo(self, s) -> None:
        """Кот между «далеко» и «вплотную»: прервать движение ради взмаха. С предметом в губках не машем, людям тоже."""
        who, near, t = self.watch.zone
        if who == "кот" and near >= NEAR_SHOO and not self.held and time.monotonic() - t < ZONE_S and time.monotonic() - self._shooed > SHOO_S:
            raise Shoo(who)

    def _shoo(self, who: str) -> None:
        """Помахать на месте: подняться над предметами и два раза повернуть кисть. К коту не тянемся."""
        self._shooed = time.monotonic()
        s = self._state()
        up = self.planner.raised(s.command, 0.15)
        if up is None:
            return
        turn = 25.0 if up[4] < (s.limits.lower[4] + s.limits.upper[4]) / 2 else -25.0
        wave = [np.r_[up + [0, 0, 0, 0, d], np.nan] for d in (0, turn, 0, turn, 0)]
        plan = self.planner._route(s.command, np.array(wave), self._others())
        if plan is None:
            return
        self.say("recover", f"Рядом {who}, отгоняю", live=who)
        self._follow(plan.points, plan.scale)

    # --- взять ---------------------------------------------------------------------------------

    def _pick(self, query: ObjectQuery, dest: Destination | None, source: ObjectQuery | None = None) -> None:
        wanted = [query] + [q for q in (dest and dest.ref, source) if q]
        self._find(wanted)
        with self.eyes:  # что стоит вокруг: миска, в которой он лежит, и соседи
            self._note_all(self.frames())
        obj = self._item(query)
        box = next((o for o in self._others(query) if o.holds(obj)), None)
        if box:  # до стенки миллиметры: одного взгляда мало, усредняем
            self.watch.targets = (query.prompt, box.name)
            self._wait(lambda s: all(self.watch.count.get(k, 0) >= STEADY_N for k in (query.prompt, box.name)), 1.5)
            obj = self._item(query)
        self.say("plan", "Планирую захват")
        try:
            plan = self.planner.pick(self._state().command, obj, self._others(query))
        except PlanError:
            if not box:
                raise
            seen = {k: self.watch.count.get(k, 0) + STEADY_N for k in (query.prompt, box.name)}  # уточнить места и попробовать еще раз
            self._wait(lambda s: all(self.watch.count.get(k, 0) >= n for k, n in seen.items()), 1.5)
            obj = self._item(query)
            try:
                plan = self.planner.pick(self._state().command, obj, self._others(query))
            except PlanError as e:
                raise PlanError(self.planner.too_deep(self._state().command, obj, self._others(query)) or str(e)) from e
        self.say("approach", f"Еду к предмету: {query.text}", seconds=round(plan.duration, 2))
        self.watch.targets = (query.prompt,)
        low = obj.xyz[2] + HOVER * 0.6

        def look(s) -> None:
            if self.planner.ee(s.present)[2, 3] < low:
                return  # губки уже вокруг предмета: его не видно, промах покажет гриппер
            self._maybe_shoo(s)
            self._check_moved(query, obj.xyz)

        points, scale = plan.points, plan.scale
        if len(points) > 1:  # встать над предметом, один раз уточнить место и только потом вниз
            self._follow(points[:-1], scale[:-1], look, tol=3.0)
            points, scale = points[-1:], scale[-1:]
            seen = self.watch.count.get(query.prompt, 0) + 2
            self._wait(lambda s: look(s) or self.watch.count.get(query.prompt, 0) >= seen, 0.3)
            place = self.watch.mean.get(query.prompt)
            if place is not None and np.hypot(*(place - obj.xyz)[:2]) > REFINE:
                obj = self._item(query)
                plan = self.planner.pick(self._state().command, obj, self._others(query))
                points, scale = plan.points, plan.scale
        self._follow(points, scale, look)
        self.say("grasp", "Закрываю губки")
        self.watch.targets = ()
        try:
            self.touch = self._close(plan.grasp.width, soft(query, obj))
        except Lost:  # губки могли заехать на предмет: раскрыть и подняться, потом искать
            self._grip(float(plan.points[-1][5]))
            self._follow(plan.points[-2:-1] if len(plan.points) > 1 else self.planner.retreat(self._state().command, plan.points[-1][5]), tol=3.0)
            raise
        self.held, self.grasp = query, plan.grasp

    def _check_moved(self, query: ObjectQuery, planned: np.ndarray, name: str = "Предмет") -> None:
        key, w = query.prompt, self.watch
        gone = w.lost_since.get(key)
        if gone and time.monotonic() - gone > GONE_S:
            self._forget(key)
            raise (Lost if name == "Предмет" else Moved)(f"{name} убрали: {query.text}")
        if key in w.mean and w.count[key] == 0:  # заметила камера сбоку: посмотреть точной
            self._forget(key)
            raise Moved(f"{name} переставили: {query.text}")
        if key in w.mean:
            d = float(np.hypot(*(w.mean[key] - planned)[:2]))
            if d > MOVED and w.count[key] >= 4:  # меньше не правим на ходу: каждая правка пути видна как рывок
                raise Moved(f"{name} сдвинули на {d * 1000:.0f} мм: {query.text}")

    def _close(self, width: float, gentle: bool = True) -> float:
        """Закрыть губки до касания и держать чуть сильнее: мягкое бережно, твердое крепко. → % касания."""
        dt, lag, sure, squeeze = (GRIP_DT, TOUCH_LAG, TOUCH_SURE, self.squeeze) if gentle else (FIRM_DT, FIRM_LAG, FIRM_SURE, FIRM_SQUEEZE)
        want = self.planner.grip_for(width)
        goal = float(self._state().present[5])
        floor = max(2.0, min(GRIP_FLOOR, want - 6) if gentle else self.planner.grip_for(THIN * width) - FIRM_LAG - 1)
        if not gentle and goal > want + FIRM_NEAR:  # до предмета еще далеко
            goal = want + FIRM_NEAR
            self._calm()
            self._grip(goal)
            self._wait(lambda s: self._calm() or s.present[5] < goal + 1.0, 2.0)
        tick = time.monotonic()
        while goal > floor:
            goal = max(goal - GRIP_STEP, floor)
            self._calm()
            self._grip(goal)
            tick = max(tick + dt, time.monotonic() + 0.03)  # время запроса входит в шаг
            self._pause(tick - time.monotonic())
            s = self._state()
            if s.present[5] - goal < lag and (not gentle or abs(s.load[5]) < TOUCH_LOAD):
                continue
            self._pause(0.3)
            at = float(self._state().present[5])
            if at - goal > sure:
                self.hold, self._slack = at - squeeze, None
                self.slip = IN_JAWS if gentle else FIRM_SQUEEZE / 3
                self._calm()
                self._grip(self.hold)
                self._pause(0.3)
                return at
        raise Lost("Промах, губки закрылись пустыми")

    def _pause(self, seconds: float) -> None:
        self._wait(lambda s: self._calm(), seconds)

    def _lift(self) -> None:
        q = self.planner.raised(self._state().command, TABLE_Z + 0.07)
        if q is not None:
            self.say("lift", f"Взял и держу: {self.held.text}")
            self._follow(np.r_[q, np.nan][None], holding=True)

    # --- положить ------------------------------------------------------------------------------

    def _place(self, obj: ObjectQuery, dest: Destination) -> bool:
        if dest.ref and dest.ref.prompt not in self.found:
            self._find([dest.ref])
        into = self._item(dest.ref) if dest.relation == "in" else None
        if into is not None:
            into = replace(into, container=True)
        items = self._others(obj, *([dest.ref] if dest.relation in ("in", "on") and dest.ref else []))
        spots = [(into.xyz[:2], TABLE_Z, None)] if into else self._spots(dest, items)
        self.goal = np.r_[spots[0][0], into.top if into else spots[0][1]]
        self.say("plan", "Планирую перенос")
        plan = self.planner.place(self._state().command, self.grasp, spots, items, into)
        if obj.prompt in self.at:
            self.at[obj.prompt] = plan.spot  # проверять и искать дальше уже там
        self.say("lift", f"Несу: {obj.text}", seconds=round(plan.duration, 2))
        ref = self._item(dest.ref) if dest.ref else None
        self.watch.targets = tuple(k for k in self.watch.mean if k != obj.prompt and (into is None or k == into.name))
        self.watch.scan = into is None
        at = plan.spot

        def look(s) -> None:
            if ref is not None:
                self._check_moved(dest.ref, ref.xyz, "Место")
            if into is None and self._taken(at, obj, dest):
                raise Moved("Место занято, ищу, куда встать рядом")

        self._follow(plan.points, plan.scale, look, holding=True)
        self.say("place", "Отпускаю")
        self.watch.targets, self.watch.scan = (), False
        open_ = min(100.0, self.touch + 14)  # шире нельзя: губка заденет соседей
        touch, size = self.touch, self.grasp.size
        self._grip(open_)
        self._let_go()
        self._wait(lambda s: s.present[5] > touch + 10, 1.5)
        while True:
            try:
                return self._verify(obj, dest, np.asarray(at), into, size, self.planner.retreat(self._state().command, open_))
            except Live as e:  # предмет уже отпущен: переждать и проверить заново
                self._wait_clear(str(e))

    def _verify(self, obj, dest, at, into, size, up) -> bool:
        """Отъехать вверх и найти предмет на месте. Остался на губках → Stuck. Не видно → False: сказать, что не подтверждено."""
        self.say("verify", "Проверяю")
        path = self._start(up)
        limit = max(into.size[:2]) / 2 if into else 0.03 + max(size[:2]) / 4
        check = getattr(self.perception, "check", lambda *a, **k: None)  # у зрения есть, в контракте нет
        self._wait(lambda s: self._guard() or self._arrived(s, path, up[-1]), path["duration"] + 3.0)
        wrong = stuck = 0
        for _ in range(5):
            self._check()
            self._guard()
            frames = self.frames()
            with self.eyes:
                stuck += (check("in_gripper", obj, frames) or 0) > 0.9
            if stuck >= 2:
                raise Stuck(f"{obj.text.capitalize()}: осталось на губках, снимите рукой")
            d = self._locate(obj)
            if stuck:
                continue
            if d is not None and d.xyz is not None and (d.sigma or 0) <= PRECISE:
                if np.hypot(*(d.xyz[:2] - at[:2])) < limit + 2 * (d.sigma or 0):
                    return True
                wrong += 1
                if wrong >= 2:
                    raise Lost("Предмет лежит не там")
            elif into is not None:
                with self.eyes:
                    if (check("in", obj, frames, dest.ref) or 0) > 0.9:
                        return True
        self.say("verify", "Положил, но камера предмета не видит: проверьте сами", verified=False)
        return False

    def _spots(self, dest: Destination, items: list[Item]) -> list[tuple]:
        """Точки укладки на поверхности по убыванию желательности: (xy, высота опоры, yaw или None)."""
        L, W, H = self.grasp.size
        half = math.hypot(L, W) / 2
        if dest.relation in ("left_of", "right_of", "near", "on") and dest.ref:
            ref = self._item(dest.ref)
            if dest.relation == "on":
                return [(ref.xyz[:2], ref.top, None)]
            # слева и справа с точки зрения робота: лево = +Y
            sides = {"left_of": (90,), "right_of": (-90,), "near": (-90, 90, 180, 0)}[dest.relation]
            gap = math.hypot(*ref.size[:2]) / 2 * (0.71 if ref.container else 1) + half + 0.02
            cands = [(ref.xyz[:2] + (gap + e) * np.array([math.cos(math.radians(a + t)), math.sin(math.radians(a + t))]), TABLE_Z, None)
                     for e in (0, 0.03, 0.06, 0.09) for t in (0, 25, -25) for a in sides]
        else:
            with self.eyes:
                board = self.perception.board(self.frames())
            if board is None:
                raise PlanError("Не вижу краев доски")
            names = list(CORNERS)
            at = lambda p, v: ((1 - p) * ((1 - v) * board[0] + v * board[1]) + p * ((1 - v) * board[3] + v * board[2]))[:2]  # noqa: E731
            if dest.corner in AREAS:
                c = at(*AREAS[dest.corner])
                cands = [(xy, float(board[0, 2]), None) for p in np.linspace(0.1, 0.9, 17) for v in np.linspace(0.1, 0.9, 17)
                         if np.hypot(*((xy := at(p, v)) - c)) < AREA and AREA_REACH[0] < math.hypot(xy[0] - self.planner.axis_x, xy[1]) < AREA_REACH[1]]
                cands.sort(key=lambda s: np.hypot(*(s[0] - c)))
            elif dest.relation == "corner":
                k = names.index(dest.corner)
                c = board[k, :2]
                a, b = (v / np.linalg.norm(v) for v in (board[(k + 1) % 4, :2] - c, board[(k - 1) % 4, :2] - c))
                yaw = math.atan2(a[1], a[0])
                cands = []
                for e in (0, 0.015, 0.03):  # предмет сторонами вдоль краев, 10 мм от них; дальше это уже не угол
                    for y, la, lb in ((yaw, L, W), (yaw + math.pi / 2, W, L)):
                        cands.append((c + a * (la / 2 + 0.01 + e) + b * (lb / 2 + 0.01 + e), float(board[k, 2]), y))
                    cands.append((c + (a + b) * (half + 0.01 + e), float(board[k, 2]), None))
            else:  # просто на доску: ближайшее к руке свободное место
                here = self.planner.ee(self._state().present)[:2, 3]
                u = np.linspace(0.12, 0.88, 8)
                cands = [((1 - p) * ((1 - v) * board[0] + v * board[1])[:2] + p * ((1 - v) * board[3] + v * board[2])[:2],
                          float(board[0, 2]), None) for p in u for v in u]
                cands = sorted((c for c in cands if 0.14 < math.hypot(c[0][0] - self.planner.axis_x, c[0][1]) < 0.28),
                               key=lambda c: np.hypot(*(c[0] - here)))
                cands = cands if dest.relation == "apart" else cands[:20]
        free: list[tuple] = []
        for gap in (APART, APART * 0.67, APART * 0.45) if dest.relation == "apart" else (0.0,):  # тесно: хотя бы 20 мм
            free = free or [c for c in cands if not any(_overlap(c[0], half + gap, o) for o in items)]
        if not free:
            raise PlanError("Место занято: " + ", ".join(sorted({o.label for o in items if any(_overlap(c[0], half, o) for c in cands)})))
        return free[:20]

    def _taken(self, at, obj: ObjectQuery, dest: Destination) -> bool:
        half = math.hypot(*self.grasp.size[:2]) / 2
        half += APART / 4 if dest.relation == "apart" else -0.005
        return any(_overlap(at, half, i) for i in self._others(obj, dest.ref))

    # --- отдать в руку, сложиться --------------------------------------------------------------

    def _hand_over(self) -> None:
        q = next((q for p in (60, 50, 70, 40) if (q := self.planner.ik(0.27, 0.0, 0.14, math.radians(p), 0.0)) is not None), None)
        if q is None:
            raise PlanError("Не могу поднести предмет к руке")
        self.goal = np.array([0.27, 0.0, 0.14])
        self.say("lift", "Подношу, забирайте из губок")
        plan = self.planner._route(self._state().command, np.r_[q, np.nan][None], self._others(self.held), self.grasp)
        if plan is None:
            raise PlanError("Не могу поднести предмет: мешают другие предметы")
        try:
            self._follow(plan.points, plan.scale, holding=True)
        except Live:  # рука в зоне и есть та, что пришла за предметом: встать и отдавать
            self._send("/stop", {})
        self.say("place", "Держу, потяните предмет на себя")
        if not self._wait(lambda s: not self._holding(s), HAND_S):
            raise PlanError("Предмет не забрали, держу его в губках")
        self._let_go()

    def _rest(self) -> bool:
        if self.held:
            raise PlanError(f"В губках {self.held.text}: сначала скажите, куда положить")
        data = json.loads((HERE / "config" / "rest_pose.json").read_text(encoding="utf-8"))
        rest = np.array([float(data[n]) for n in JOINTS])
        s = self._state()
        rest[:5] = np.clip(rest[:5], s.limits.lower[:5], s.limits.upper[:5])
        fold = np.r_[rest[0], -60.0, 45.0, 85.0, rest[4:]]  # сначала сложить над базой, потом опустить
        plan = self.planner._route(s.command, fold[None], [])
        if plan is None:
            raise PlanError("Не могу сложиться отсюда без касания стола, поднимите руку вручную")
        self.say("approach", "Складываюсь")
        # последний отрезок без проверки: в позе покоя рука и должна почти лежать на основании
        self._follow(np.vstack([plan.points, rest]), np.r_[plan.scale, 1.0])
        return True

    # --- зрение --------------------------------------------------------------------------------

    def _locate(self, query: ObjectQuery) -> Detection | None:
        frames, at = self.frames(), self.at.get(query.prompt)
        with self.eyes:
            d = self.perception.locate(query, frames) if at is None else self._nearest(query, at, frames)
            if d is not None and d.xyz is not None and (d.sigma or 0) <= PRECISE:  # обзор мог записать его под другим именем
                for k in [k for k, o in list(self.found.items()) if k != query.prompt and _same(o, query.prompt) and o.xyz is not None
                          and np.hypot(*(o.xyz - d.xyz)[:2]) < SAME]:
                    del self.found[k]
                    self.watch.mean.pop(k, None)
        if d is not None:
            self.watch.note(d, fresh=True)
        return d

    def _nearest(self, query: ObjectQuery, at: np.ndarray, frames: list[Frame]) -> Detection | None:
        """Из похожих предметов ближайший к точке at. Пока самого места не видно, дальние не годятся."""
        far = lambda d: float(np.hypot(*(d.xyz[:2] - at)))  # noqa: E731
        near = [d for d in self.perception.survey(frames) if d.xyz is not None and _same(d, query.prompt) and _box(d.query.prompt) == _box(query.prompt)]
        d = min(near, key=lambda d: ((d.sigma or 0) > PRECISE, far(d)), default=None)
        if d is not None and far(d) < SHIFTED:
            self.watch.jumps[query.prompt] = 0
            return replace(d, query=query)
        self.watch.jumps[query.prompt] = self.watch.jumps.get(query.prompt, 0) + any(
            f.camera == "wrist" and self.planner.sees(f.q_motor, np.r_[at, TABLE_Z + 0.02]) for f in frames)
        return replace(d, query=query) if d is not None and self.watch.jumps[query.prompt] >= JUMPS else None

    def _known(self, q: ObjectQuery) -> bool:
        d = self.found.get(q.prompt)
        return d is not None and d.xyz is not None and d.size is not None and (d.sigma or 0) <= PRECISE

    def _find(self, queries: list[ObjectQuery]) -> None:
        """Найти точно все предметы. Не видно → смотреть туда, где камера сбоку их заметила, или обзор.
        Ищем на ходу: как только все найдено, движение подменит план захвата."""
        missing = [q for q in queries if not self._known(q)]
        if not missing:
            return
        self.say("look", "Ищу: " + ", ".join(q.text for q in missing))
        end, path, goal, aimed = time.monotonic() + FIND_S, None, None, []
        poses: list[np.ndarray] | None = None
        while True:
            self._check()
            if path is not None:
                self._guard()
            for q in missing:
                self._locate(q)
            if any(_box(q.prompt) and self._known(q) for q in missing):  # что уже лежит в миске, видно только сейчас
                with self.eyes:
                    self._note_all(self.frames())
            missing = [q for q in missing if not self._known(q)]
            if not missing:
                return
            s = self._state()
            if path is not None and not self._arrived(s, path, goal) and time.monotonic() < end:
                continue
            if poses == [] and any(q.prompt in self.at for q in missing) and time.monotonic() < end:
                for q in missing:
                    self.at.pop(q.prompt, None)  # на месте щелчка такого нет: подойдет любой похожий
                poses = None
            if time.monotonic() > end or poses == []:
                self._send("/stop", {})
                raise PlanError("Не вижу: " + ", ".join(q.text for q in missing))
            hints = [np.r_[self.at[q.prompt], TABLE_Z + 0.02] for q in missing if q.prompt in self.at]  # щелчок важнее
            hints += [d.xyz for q in missing if q.prompt not in self.at and (d := self.found.get(q.prompt)) and d.xyz is not None]
            new = [h for h in hints if all(np.hypot(*(h - a)[:2]) > 0.06 for a in aimed)]
            look = None
            if new:
                look = self.planner.look(hints, s.command)  # все сразу, если влезают в кадр
                if look is None:
                    look, new = self.planner.look(new[:1], s.command), new[:1]
                aimed += new
            if look is None:
                if poses is None:
                    self.say("look", "Осматриваю стол")
                    poses = sorted(self.planner.survey(), key=lambda q: abs(q[0] - s.command[0]))
                look = poses.pop(0)
            plan = self.planner._route(s.command, np.r_[look, np.nan][None], self._others(*missing), self.grasp)
            goal = np.r_[look, np.nan]
            path = self._start(plan.points if plan else goal[None], plan.scale if plan else None)

    def _forget(self, key: str) -> None:
        with self.eyes:  # слежение не вернет старое место: оно пишет под тем же замком
            self.watch.targets, self.watch.scan = (), False
            self.found.pop(key, None)
            self.watch.mean.pop(key, None)

    def _note_all(self, frames: list[Frame], wanted=lambda: True) -> None:
        """Запомнить все точно видимое. Предмет, уже известный под другим именем («палетка» и «коробочка»), второй раз не заводить.
        Два одинаковых предмета, видимых сразу, получают разные ключи. Вызывать под self.eyes."""
        new, taken = [], set()
        for d in self.perception.survey(frames):
            if not wanted():
                return
            if d.xyz is None or d.size is None or self.held and _same(d, self.held.prompt):
                continue
            if (d.sigma or 0) > PRECISE:
                self.hints[d.query.prompt] = d
                continue
            twin = next((o for k, o in list(self.found.items()) if k != d.query.prompt and _box(k) == _box(d.query.prompt) and o.xyz is not None and (
                (gap := np.hypot(*(d.xyz - self.watch.mean.get(k, o.xyz))[:2])) < SAME / 3 or gap < SAME and _same(d, k))
                and abs(d.xyz[2] - o.xyz[2]) < SAME), None)
            k = d.query.prompt
            if twin is None and (k in self.at and k not in self.found or k in self.found and (k in taken or np.hypot(*(d.xyz - self.watch.mean.get(k, d.xyz))[:2]) > SAME)):
                new.append(d)  # далеко от известного места: сдвинули или это второй такой же
                continue
            d = d if twin is None else replace(d, query=twin.query)
            taken.add(d.query.prompt)
            self.watch.note(d)
        for d in new:
            q, n = d.query, 2
            while q.prompt in taken or q.prompt in self.at:
                q, n = replace(q, prompt=f"{d.query.prompt} {d.query.prompt.split()[-1]}{n}"), n + 1
            taken.add(q.prompt)
            self.watch.note(replace(d, query=q))

    def _item(self, query: ObjectQuery) -> Item:
        d = self.found[query.prompt]
        container = _box(query.prompt)
        L, W, H = d.size
        xyz = np.array(self.watch.mean.get(query.prompt, d.xyz), float)
        if container and H < 0.02:  # прозрачную стенку зрение могло не увидеть
            H, xyz[2] = CONTAINER_H, TABLE_Z + CONTAINER_H / 2
        it = Item(query.prompt, xyz, (L, W, H), d.yaw, container)
        it.label = query.text
        return it

    def _others(self, *skip: ObjectQuery) -> list[Item]:
        names = {q.prompt for q in skip if q}
        return [self._item(d.query) for k, d in list(self.found.items()) if k not in names and self._known(d.query)]

    # --- движение ------------------------------------------------------------------------------

    def _state(self):
        s = self.robot.state
        if s is None or not s.connected or time.time() - s.t > 1.0:
            raise RuntimeError("robotd не отвечает")
        if not s.torque_on:
            raise RuntimeError("Момент выключен, включите его в окне")
        return s

    def _check(self) -> None:
        if self._stop.is_set():
            raise Stopped("Отменено, держу позу")
        if "wrist" not in getattr(self.frames, "errors", {}):
            self._blind = None
        elif self._blind is None:
            self._blind = time.monotonic()
        elif time.monotonic() - self._blind > NO_WRIST_S:
            self.robot.call("/stop", {})
            raise RuntimeError("Камера гриппера не отвечает, остановился. Проверьте ее USB-кабель")
        if time.monotonic() > self._end:
            self.robot.call("/stop", {})
            raise PlanError(f"Не успел за {TASK_S:.0f} с, остановился")

    def _wait(self, pred, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self._check()
            if pred(self._state()):
                return True
            time.sleep(0.01)
        return False

    def _send(self, path: str, body: dict) -> dict:
        with self._moving:
            self._check()
            return self.robot.call(path, body)

    def _grip(self, value: float) -> None:
        self._guard(wait=2.0)
        self._send("/move", {"joints": {"gripper": float(value)}, "wait": False})

    def _start(self, points, scale=None) -> dict:
        self._guard(wait=2.0)
        with self._moving:
            self._check()
            return {**self.robot.follow(points, scale), "t": time.monotonic()}

    def _arrived(self, s, path: dict, goal, tol: float = 1.0) -> bool:
        """Дошла ли рука до конца траектории с точностью tol, °. Прервана не нами → Stopped или Lost."""
        if s.path.get("id", 0) < path["id"]:
            return False  # состояние еще старое
        if s.path["id"] != path["id"] or s.path["reason"] in ("стоп", "другая команда", "момент выключен"):
            raise Stopped("Рукой управляют вручную, задачу прервал")
        if s.path["reason"]:
            raise Lost(f"Движение прервано ({s.path['reason']})")
        if s.path["active"]:
            return False
        path.setdefault("end", time.monotonic())
        err = float(np.max(np.abs(s.present[:5] - goal[:5])))
        return err < tol or time.monotonic() - path["end"] > 0.8 and err < 3.0  # провисание добирает I-контур

    def _follow(self, points, scale=None, look=None, holding: bool = False, tol: float = 1.0) -> None:
        path, goal = self._start(points, scale), np.asarray(points)[-1]

        def step(s) -> bool:
            if holding and not self._holding(s):
                raise Lost("Предмет пропал из губок")
            self._guard()
            if self._arrived(s, path, goal, tol):
                return True
            if look:
                look(s)
            return False

        if not self._wait(step, path["duration"] + 3.0):
            raise Lost("Рука не дошла до точки")


def _box(prompt: str) -> bool:
    """Емкость ли это по названию."""
    return any(c in prompt for c in CONTAINERS)


def soft(q: ObjectQuery, obj: Item) -> bool:
    """Мягкое сжимать бережно. Неизвестное круглое тоже: скорее всего, фрукт."""
    return obj.ball or any(w in q.prompt for w in SOFT_WORDS)


def _same(d: Detection, prompt: str) -> bool:
    """Похоже ли, что это один предмет под двумя названиями: есть общее слово, «pink compact box» и «compact box»."""
    return bool(set(d.query.prompt.split()) & set(prompt.split()))


def _overlap(xy, half: float, o: Item) -> bool:
    return math.hypot(*(np.asarray(xy)[:2] - o.xyz[:2])) < half + (max(o.size[:2]) if o.container else math.hypot(*o.size[:2])) / 2


def _json(d: Detection) -> dict:
    out = {k: v for k, v in vars(d).items() if k != "mask"}
    return {**out, "query": vars(d.query), "xyz": None if d.xyz is None else [round(float(v), 4) for v in d.xyz]}


def describe(cmd: Command) -> str:
    """Что понял, простыми словами: пользователь видит это до движения."""
    if cmd.action in ("rest", "look"):
        return "сложиться" if cmd.action == "rest" else "осмотреть стол"
    what = "все предметы" if cmd.every else cmd.obj.text if cmd.obj else "то, что в губках"
    if cmd.source:
        what += f" (откуда: {cmd.source.text})"
    if cmd.dest is None:
        return f"взять {what}"
    d = cmd.dest
    ref = d.ref.text if d.ref else "доску"
    where = {"in": f"внутрь: {ref}", "on": f"на {ref}", "left_of": f"слева от: {ref}", "right_of": f"справа от: {ref}",
             "near": f"рядом с: {ref}", "hand": "в руку", "corner": {"center": "центр доски", "near": "ближняя сторона доски", "far": "дальняя сторона доски", "left": "левая сторона доски",
                                                      "right": "правая сторона доски"}.get(d.corner) or f"{CORNERS.get(d.corner, '')} угол доски",
             "apart": "по отдельности на доску"}[d.relation]
    return f"{what} → {where}"


def summary(done: list[tuple[Command, bool]], failed: list[tuple[Command, str]]) -> str:
    """Честный итог: «сложил 2 из 3. Не вышло: мандарин (почему)»."""
    if done and done[0][0].action == "look":
        return "Осмотрел стол"
    if len(done) + len(failed) == 1 and done:
        return "Готово" if done[0][1] else "Положил, но камера предмета не видит: проверьте сами"
    name = lambda c: {"in": "сложил", "apart": "расставил", "hand": "отдал"}.get(c.dest.relation, "переложил") if c.dest else "взял"  # noqa: E731
    parts = []
    for verb in dict.fromkeys(name(c) for c, _ in (*done, *failed)):
        ok, n = sum(name(c) == verb for c, _ in done), sum(name(c) == verb for c, _ in (*done, *failed))
        parts.append(f"{verb} {ok} из {n}")
    text = ", ".join(parts).capitalize()
    if failed:
        text += ". Не вышло: " + "; ".join(f"{c.obj.text if c.obj else 'все предметы'} ({why[:1].lower() + why[1:]})" for c, why in failed)
    unsure = [c.obj.text for c, ok in done if not ok and c.obj]
    return text + (f". Камера не подтвердила: {', '.join(unsure)}" if unsure else "")


class Cameras:
    """Кадры всех открытых в robotd камер, сколько бы их ни было. Какая из них какая, решает зрение по config/cameras_agent.json.
    Камеру, которая не ответила, пропускаем: причина в errors."""

    def __init__(self, robot, roles=None):
        if roles is None:
            from agent.perception.geometry import roles  # тянет модели зрения, поэтому только для настоящих камер
        self.robot, self.roles = robot, roles
        self.index: dict[str, int] = {}  # имя камеры → номер в robotd
        self.errors: dict[str, str] = {}

    def __call__(self) -> list[Frame]:
        got = self.robot.call("/cameras")
        self.index = {n: d["index"] for n, d in self.roles([c for c in got["cameras"] if str(c["index"]) in got["opened"]]).items()}
        out, errors = [], {}
        for name in sorted(self.index, key=lambda n: n != "wrist"):  # wrist первым
            try:
                out.append(Frame(name, *self.robot.frame(self.index[name])))
            except RuntimeError as e:
                errors[name] = str(e)
        self.errors = errors
        if not out:
            raise RuntimeError(next(iter(errors.values()), "robotd не открыл ни одной камеры"))
        return out
