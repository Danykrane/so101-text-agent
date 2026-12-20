"""Команды текстом: клиент agentd (процесс и HTTP на Qt, без блокировок), панель команд и карта стола для окна app.py.

agentd (агент) сам двигает руку через robotd. Окно шлет ему текст, раз в 150 мс читает /status и
следит за остановкой: если agentd завис или упал посреди задачи, клиент просит окно остановить руку
(сигнал stop_robot, дальше robotd) и гасит свой процесс, чтобы тот не ожил и не поехал снова.
API: agent/contracts.py.
"""

from __future__ import annotations

import html
import json
import math
import sys
import time
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QProcess, QProcessEnvironment, QRectF, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF, QRadialGradient
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply, QNetworkRequest
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from agent.contracts import AGENT_PORT

SCRIPT = Path(__file__).with_name("agentd.py")
POLL_MS = 150
HTTP_TIMEOUT_MS = 1000
CANCEL_S = 1.0  # столько ждем подтверждения отмены, потом считаем agentd зависшим
LOST_S = 3.0  # нет ответа на /status: связь потеряна
START_S = 90.0  # первый запуск: импорт torch и загрузка моделей

PHASES = {
    "idle": "Жду команду", "parse": "Разбираю команду", "look": "Ищу предметы", "plan": "Планирую",
    "approach": "Подвожу руку", "grasp": "Беру", "lift": "Поднимаю", "place": "Кладу", "verify": "Проверяю",
    "recover": "Перестраиваюсь", "celebrate": "Готово, радуюсь", "done": "Готово", "failed": "Не получилось",
}
EXAMPLES = {  # подпись кнопки → команда
    "палетка в емкость": "возьми розовую палетку и положи в стеклянную емкость",
    "палетка в угол": "достань палетку и положи в крайний правый угол дощечки, на которой ты стоишь",
    "сложить и расставить": "сложи все в миску, потом достань и расставь",
    "палетка в центр": "положи палетку в центр",
    "на левую сторону": "положи палетку на левую сторону доски",
    "еще раз": "еще раз",
}
STOP_WORDS = {"стоп", "стой", "остановись", "хватит", "stop"}
LOOK, REST = "осмотрись", "сложись"
CLOSE = 0.8  # live.near от этого и выше: живое вплотную, агент ждет
RED, AMBER, GREEN, GREY = "#ff6b6f", "#f5a524", "#5ad17a", "#9aa0a8"
COLORS = ("#4cc3ff", "#ffb14a", "#c79bff", "#6fe0b0", "#ff9ed2", "#f2e35c", "#8fb0ff", "#c9a27a")  # предметы; красный занят живым в зоне
SEEN_S = 2.0  # предмет видели позже: считаем, что видно сейчас
CORNERS = {"Дальний левый": "дальний левый", "Дальний правый": "дальний правый", "Ближний левый": "ближний левый",
           "Ближний правый": "ближний правый"}


def is_stop(text: str) -> bool:
    """«стоп» в поле команды = кнопка СТОП: работает без agentd и без момента."""
    return text.strip(" .!").lower() in STOP_WORDS


# --- карта предметов: данные ---

def clean_scene(d: dict) -> dict:
    """Ответ /scene → то, что рисует окно. Кривой ответ = исключение здесь, а не посреди рисования."""
    t = float(d["t"])
    objects = []
    for o in d["objects"]:
        xyz, size = [float(v) for v in o["xyz"]], [float(v) for v in o["size"]]
        if len(xyz) != 3 or len(size) != 3 or not np.isfinite(xyz + size).all():
            continue
        score = o.get("score")
        objects.append({
            "id": o["id"], "text": str(o["query"]["text"]), "prompt": str(o["query"].get("prompt") or ""), "xyz": xyz,
            "size": size, "yaw": float(o.get("yaw") or 0.0), "sigma": float(o.get("sigma") or 0.0),
            "container": bool(o["container"]), "inside": o.get("inside"), "seen": t - float(o.get("age") or 0.0),
            "score": None if score is None else float(score), "cameras": [str(c) for c in o.get("cameras") or []],
            "outlines": _outlines(o.get("outlines"))})
    board = None if d.get("board") is None else np.array(d["board"], dtype=float).reshape(-1, 3)
    cams = {str(n): {"index": c.get("index"), "t": float(c.get("t") or t), "ok": bool(c.get("ok", True)), "note": str(c.get("note") or "")}
            for n, c in (d.get("cameras") or {}).items()}
    return {"t": t, "objects": objects, "board": board, "live": d.get("live") or None,
            "live_outlines": _outlines(d.get("live_outlines")), "cameras": cams}


def _outlines(d: dict | None) -> dict[str, np.ndarray]:
    """{камера: контур N×2 в долях кадра}; меньше трех точек не контур."""
    return {str(c): np.array(p, dtype=np.float32).reshape(-1, 2) for c, p in (d or {}).items() if p is not None and len(p) >= 3}


def live_text(live: dict | None, seen: str | None) -> tuple[str, str]:
    """(строка, цвет) про живое у робота. live из /status идет во время задачи, seen с карты всегда."""
    if live:
        return (f"Вплотную: {live['who']}, жду", "#ff5a60") if live["near"] >= CLOSE else (f"В кадре {live['who']}, работаю дальше", AMBER)
    return (f"В зоне: {seen}", "#ff5a60") if seen else ("", "")


def color_of(o: dict) -> QColor:
    return QColor(COLORS[int(o["id"]) % len(COLORS)])


def footprint(o: dict) -> np.ndarray:
    """Предмет сверху, N×2 в метрах базы: круг, если длина и ширина почти равны и это не коробка, иначе прямоугольник."""
    (x, y, _), (a, b, _), yaw = o["xyz"], o["size"], o["yaw"]
    a, b = max(a, 0.01), max(b, 0.01)
    if o["container"] or abs(a - b) < 0.15 * max(a, b) and not any(w in o["prompt"] for w in ("box", "cube")):
        k = np.linspace(0, 2 * math.pi, 28, endpoint=False)
        p = np.stack([np.cos(k) * a / 2, np.sin(k) * b / 2], axis=1)
    else:
        p = np.array([[a, b], [a, -b], [-a, -b], [-a, b]]) / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return p @ np.array([[c, s], [-s, c]]) + (x, y)


def hit(polygons: list[tuple[object, np.ndarray]], x: float, y: float, slack: float = 0.0):
    """Номер предмета под точкой или None. Из нескольких берем меньший: мандарин важнее миски, в которой лежит."""
    found = [(cv2.contourArea(p), i) for i, p in ((i, np.asarray(p, np.float32)) for i, p in polygons)
             if cv2.pointPolygonTest(p, (float(x), float(y)), True) >= -slack]
    return min(found, key=lambda f: f[0])[1] if found else None


def place_tag(tag: QRectF, taken: list[QRectF]) -> QRectF:
    """Подпись выше уже занятых мест, пока есть куда."""
    while any(tag.intersects(t) for t in taken) and tag.top() >= tag.height():
        tag.translate(0, -tag.height() - 1)
    taken.append(tag)
    return tag


def menu_phrases(o: dict, objects: list[dict]) -> list[tuple[str, object]]:
    """Меню предмета: [(пункт, фраза | None = недоступно | [(подпункт, фраза)])]. Фразы понимает agent/command.py."""
    name = o["text"]
    if o["container"]:
        full = any(p["inside"] == o["id"] for p in objects)
        return [("Сложить все сюда", f"сложи все в {name}"), ("Достать все отсюда", f"достань все из {name}" if full else None)]
    take = name + next((f" из {c['text']}" for c in objects if c["id"] == o["inside"]), "")
    bowls = dict.fromkeys(c["text"] for c in objects if c["container"] and c["id"] != o["inside"])
    return [("Взять", f"возьми {take}"),
            *[("Положить в миску" if b == "миска" else f"Положить в: {b}", f"возьми {take} и положи в {b}") for b in bowls],
            *([] if bowls else [("Положить в миску", None)]),
            ("Поставить свободно", f"расставь {take}"),
            ("В угол", [(k, f"возьми {take} и положи в {v} угол доски") for k, v in CORNERS.items()]),
            ("Отдать в руку", f"отдай {take} в руку")]


class AgentClient(QObject):
    """Состояние agentd глазами окна. conn: off | starting | loading | ready | lost."""

    changed = pyqtSignal()
    events = pyqtSignal(list)
    log = pyqtSignal(str)
    stop_robot = pyqtSignal()  # остановить руку в обход agentd
    scene_changed = pyqtSignal()

    def __init__(self, port: int = AGENT_PORT, args: list[str] | None = None, script: Path = SCRIPT, parent=None):
        super().__init__(parent)
        self.url, self.script = f"http://127.0.0.1:{port}", Path(script)
        self.args = ["--port", str(port), *(args or [])]
        self.conn, self.problem = "off", ""  # problem: почему нет связи
        self.phase, self.busy, self.error = "idle", False, ""
        self.task_id: int | None = None
        self.scene: dict | None = None  # карта предметов, clean_scene; None = нет связи или агент ее не отдает
        self.goal: list[float] | None = None
        self.step: tuple[int, int] | None = None  # (номер, всего): фраза может дать цепочку заданий
        self.live: dict | None = None  # {"who", "near"}: кто в кадре во время задачи и насколько близко, 0..1
        self.summary = ""  # чем закончилась фраза, текст последнего события done или failed
        self.cancelling = False
        self.t_start: float | None = None  # начало и конец задачи, monotonic
        self.t_end: float | None = None
        self.net = QNetworkAccessManager(self)
        self.net.setProxy(QNetworkProxy(QNetworkProxy.ProxyType.NoProxy))
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.readyReadStandardOutput.connect(self._read_output)
        self.proc.finished.connect(self._finished)
        self.output: deque[str] = deque(maxlen=20)
        self.timer = QTimer(self, interval=POLL_MS, timeout=self._tick)
        self._autostart = False
        self._gen = 0  # растет с каждой командой и отменой: ответы на более ранние запросы не годятся
        self._polling = self._sending = self._scene_polling = False
        self._abandoned = False  # чужой agentd не подтвердил отмену: отменить, как только оживет
        self._seq, self._event_t = 0, 0.0
        self._t_cancel = self._t_ok = self.t_proc = 0.0
        self._t_tick = time.monotonic()

    # --- процесс ---

    @property
    def own(self) -> bool:
        return self.proc.state() != QProcess.ProcessState.NotRunning

    def enable(self) -> None:
        """Начать опрос. Если на порту никто не отвечает, agentd запускается сам."""
        if self.timer.isActive():
            return
        self._autostart = True
        self._set_conn("starting")
        self.t_proc = self._t_tick = time.monotonic()
        self.timer.start()
        self._poll()

    def start_process(self) -> None:
        if self.own:
            return
        self._autostart = False
        self.t_proc = time.monotonic()
        self._reset_events()
        self.output.clear()
        if not self.script.exists():
            self._set_conn("lost", f"нет файла {self.script.name}")
            return
        self._set_conn("starting")
        self.log.emit(f"Запускаю {self.script.name} {' '.join(self.args)}")
        self.proc.setWorkingDirectory(str(Path(__file__).parent))
        self.proc.start(sys.executable, [str(self.script), *self.args])

    def restart(self) -> None:
        """Кнопка «Перезапустить»: свой процесс убить, запустить новый. Чужой не трогаем."""
        if self.active:
            self._give_up("перезапуск по кнопке")
        self._kill()
        self.timer.start()
        self.start_process()

    def _kill(self) -> None:
        if self.own:
            self._set_conn("lost", "остановлен")  # до kill: finished придет уже как ожидаемый
            self.proc.kill()
            self.proc.waitForFinished(1000)

    def _read_output(self) -> None:
        while self.proc.canReadLine():
            line = bytes(self.proc.readLine()).decode("utf-8", "replace").rstrip()
            if line:
                self.output.append(line)
                self.log.emit("agentd: " + line)

    def _finished(self, code: int, _status) -> None:
        if self.conn in ("lost", "off"):
            return  # сами погасили
        tail = bytes(self.proc.readAll()).decode("utf-8", "replace").strip().splitlines()
        last = (tail or list(self.output) or [""])[-1]
        why = f"завершился, код {code}" + (f": {last}" if last else "")
        self.log.emit(f"agentd {why}")
        self._give_up(why, ours=True) if self.active else self._set_conn("lost", why)

    def shutdown(self) -> None:
        """Окно закрывают или уводят с robotd: отменить задачу, погасить agentd, если запустили его мы. До 3 с."""
        self.timer.stop()
        if self.active:
            try:
                urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                    urllib.request.Request(self.url + "/cancel", data=b"{}", method="POST"), timeout=0.5).close()
            except OSError:
                pass
        self._set_conn("off")
        self.busy = self.cancelling = self._sending = False
        self.goal = None
        if self.own:
            self.proc.terminate()
            if not self.proc.waitForFinished(2000):
                self.proc.kill()
                self.proc.waitForFinished(500)

    # --- команды ---

    @property
    def active(self) -> bool:
        """Рукой управляет агент (или еще не подтвердил, что отпустил ее)."""
        return self._sending or self.busy or self.cancelling

    def command(self, text: str, at: list[float] | None = None) -> None:
        """at: место предмета на карте, м; из похожих предметов агент возьмет ближайший к нему."""
        self._gen += 1
        self._sending = True
        self.phase, self.error, self.goal = "parse", "", None
        self.step, self.summary = None, ""
        self.t_start, self.t_end = time.monotonic(), None
        self._post("/command", {"text": text, "at": at}, self._on_command)
        self.changed.emit()

    def cancel(self) -> None:
        """Отмена задачи. Руку останавливает окно через robotd, не дожидаясь этого ответа."""
        if self.conn == "off":
            return
        if self.active and not self.cancelling:
            self.cancelling, self._t_cancel = True, time.monotonic()
            self.error = ""
        self._gen += 1
        self._post("/cancel", {}, lambda r: None)
        self.changed.emit()

    def _on_command(self, r: QNetworkReply) -> None:
        self._sending = False
        data = self._json(r)
        if "task_id" not in data:
            if "error" not in data:  # завис или упал: команда могла остаться у него в очереди
                self._give_up("не принял команду")
            elif not self.cancelling:
                self._end("failed", data["error"])
            return
        self.task_id = data["task_id"]
        if self.cancelling or self._abandoned:  # отменили раньше, чем команда дошла: отмена могла ее обогнать
            self.cancel()
        else:
            self.busy = True

    def _confirmed(self) -> None:
        self.cancelling = False
        self._end("done" if self.phase == "celebrate" else "idle", "")  # прервали радость, а не работу
        self.stop_robot.emit()  # последняя цель агента могла прийти в robotd после первого СТОП

    def _give_up(self, why: str, ours: bool = False) -> None:
        """agentd завис, упал или пропал посреди задачи: руку остановить, свой процесс убить."""
        self.cancelling = self._sending = False
        self._gen += 1
        ours = ours or self.own
        self._kill()
        self._abandoned = not ours
        if not ours:
            why += ". Этот agentd запущен не окном: остановите его там, где запускали"
        self._set_conn("lost", why)
        self._end("failed", f"agentd: {why}. Рука остановлена")
        self.stop_robot.emit()

    def _end(self, phase: str, error: str) -> None:
        self.phase, self.error, self.busy, self.step = phase, error, False, None
        self._stop_clock()
        self.changed.emit()

    def _stop_clock(self) -> None:
        if self.t_start is not None and self.t_end is None:
            self.t_end = time.monotonic()

    # --- опрос ---

    def _tick(self) -> None:
        now = time.monotonic()
        if now - self._t_tick > 1.0:  # стояло само окно (список камер, сон Mac), agentd не виноват
            self._t_ok = self._t_cancel = now
        self._t_tick = now
        if self.cancelling and now - self._t_cancel > CANCEL_S:
            self._give_up("не подтвердил отмену")
        elif self.conn in ("ready", "loading") and now - self._t_ok > LOST_S:
            why = f"не отвечает {LOST_S:.0f} с"
            self._give_up(why) if self.active else self._set_conn("lost", why)
        elif self.conn == "starting" and now - self.t_proc > START_S:
            self._set_conn("lost", f"не ответил за {START_S:.0f} с после запуска")
        self._poll()
        self._poll_scene()
        self.changed.emit()  # секунды

    def _poll(self) -> None:
        if self._polling or self._sending:
            return
        self._polling = True
        gen = self._gen
        self._watch(self.net.get(self._request(f"/status?since={self._seq}")), lambda r: self._on_status(r, gen))

    def _poll_scene(self) -> None:
        if self.conn == "ready" and not self._scene_polling:
            self._scene_polling = True
            self._watch(self.net.get(self._request("/scene")), self._on_scene)

    def _on_scene(self, r: QNetworkReply) -> None:
        self._scene_polling = False
        if self.conn != "ready" or r.error() == QNetworkReply.NetworkError.OperationCanceledError:
            return  # таймаут: прежняя карта стареет сама
        try:
            self.scene = clean_scene(self._json(r))
        except (KeyError, TypeError, ValueError, AttributeError):
            self.scene = None
        self.scene_changed.emit()

    def _on_status(self, r: QNetworkReply, gen: int) -> None:
        self._polling = False
        if r.error() != QNetworkReply.NetworkError.NoError:
            if self._autostart and not self.own:
                self.start_process()
            return
        d = self._json(r)
        if "phase" not in d or "busy" not in d:
            if self.conn != "lost":
                self._set_conn("lost", f"на {self.url} отвечает не agentd")
            return
        self._autostart = False
        self._t_ok = time.monotonic()
        if self.conn in ("lost", "starting", "off"):
            self._reset_events()  # agentd мог перезапуститься, тогда seq идет заново; повторы отсечет время
        self._set_conn("ready" if d.get("ready", True) else "loading")
        if gen != self._gen or self._sending:
            return  # ответ на запрос, отправленный до команды или отмены
        events = [e for e in d.get("events") or [] if e.get("t", 0.0) > self._event_t]
        if d.get("events"):
            self._seq = max(int(e.get("seq", 0)) for e in d["events"])
        if events:
            self._event_t = max(e.get("t", 0.0) for e in events)
            self.summary = next((str(e.get("text", "")) for e in reversed(events) if e.get("phase") in ("done", "failed")),
                                self.summary)
            self.events.emit(events)
        self.goal = d.get("goal")
        live = d.get("live")
        near = live.get("near") if isinstance(live, dict) and live.get("who") else None
        self.live = {"who": str(live["who"]), "near": near} if isinstance(near, (int, float)) else None
        busy = bool(d["busy"])
        if self._abandoned:
            self._abandoned = False
            if busy:
                self.busy = True
                self.log.emit("agentd снова отвечает и все еще выполняет отмененную задачу: отменяю")
                self.stop_robot.emit()
                self.cancel()
                return
        if self.cancelling:
            if not busy:
                self._confirmed()
            return
        if busy:
            if not self.busy and d.get("task_id") != self.task_id or self.t_start is None:
                self.t_start, self.t_end = time.monotonic(), None  # задачу дал другой клиент
            self.task_id, self.busy, self.phase, self.error = d.get("task_id"), True, d["phase"], d.get("error") or ""
            step = d.get("step")
            self.step = (step[0], step[1]) if step else None
            if self.phase == "celebrate":  # предметы уже на местах, радость в замер не входит
                self._stop_clock()
        elif self.busy:
            self._end(d["phase"], d.get("error") or "")
        self.changed.emit()

    # --- HTTP ---

    def _request(self, path: str) -> QNetworkRequest:
        q = QNetworkRequest(QUrl(self.url + path))
        q.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
        q.setTransferTimeout(HTTP_TIMEOUT_MS)
        return q

    def _post(self, path: str, body: dict, done) -> None:
        self._watch(self.net.post(self._request(path), json.dumps(body).encode()), done)

    @staticmethod
    def _watch(reply: QNetworkReply, done) -> None:
        def finished():
            done(reply)
            reply.deleteLater()
        reply.finished.connect(finished)

    @staticmethod
    def _json(r: QNetworkReply) -> dict:
        try:
            d = json.loads(bytes(r.readAll()))
            return d if isinstance(d, dict) else {}
        except ValueError:
            return {}

    def _reset_events(self) -> None:
        self._seq = 0

    def _set_conn(self, conn: str, problem: str = "") -> None:
        if (conn, problem) != (self.conn, self.problem):
            self.conn, self.problem = conn, problem
            if conn != "ready":
                self.live = None
            if conn != "ready" and self.scene is not None:
                self.scene = None  # без агента карта врет: предметы двигают, а ее никто не обновляет
                self.scene_changed.emit()
            self.changed.emit()


class CommandEdit(QLineEdit):
    """Поле команды: стрелки вверх и вниз листают прошлые команды."""

    def __init__(self):
        super().__init__()
        self.history: list[str] = []
        self._pos = 0

    def remember(self, text: str) -> None:
        if text in self.history:
            self.history.remove(text)
        self.history.append(text)
        self._pos = len(self.history)

    def keyPressEvent(self, ev):
        step = {Qt.Key.Key_Up: -1, Qt.Key.Key_Down: 1}.get(ev.key())
        if step is None:
            super().keyPressEvent(ev)
            return
        self._pos = max(0, min(len(self.history), self._pos + step))
        self.setText(self.history[self._pos] if self._pos < len(self.history) else "")


class AgentPanel(QFrame):
    """Поле команды, «Выполнить» и «Стоп», фаза, секунды, причина отказа, лента событий."""

    submitted = pyqtSignal(str, object)  # фраза, место предмета [x, y] в метрах или None
    stop_clicked = pyqtSignal()

    def __init__(self, client: AgentClient):
        super().__init__()
        self.client = client
        self.note = ""  # отказ или отмена на стороне окна; живет до следующей команды
        self.note_color = RED
        self._at: tuple[str, list[float]] | None = None  # фраза из меню предмета и его место
        self._error = ""  # последняя показанная причина от клиента: новая важнее старой заметки
        self.setObjectName("agent")
        self.setStyleSheet("#agent{border:1px solid #3d7bfd; border-radius:6px;}")
        self.edit = CommandEdit()
        self.edit.setPlaceholderText("Например: сложи все в миску, потом достань и расставь")
        self.edit.setToolTip("Что сделать роботу, можно несколько заданий сразу:\n" + "\n".join(EXAMPLES.values()))
        self.edit.setStyleSheet("font-size:15px; padding:5px;")
        self.edit.setAccessibleName("Команда роботу")
        self.edit.returnPressed.connect(self.submit)
        self.run = QPushButton("Выполнить", clicked=self.submit)
        self.run.setStyleSheet("QPushButton{background:#3d7bfd;color:white;font-weight:bold;padding:5px 12px;}"
                               "QPushButton:disabled{background:#2b2e34;color:#6b6f76;}")
        self.stop = QPushButton("Стоп", clicked=lambda: self.stop_clicked.emit())
        self.stop.setToolTip("Отменить задачу и остановить руку, то же самое: Esc")
        self.stop.setStyleSheet("QPushButton{background:#b3261e;color:white;font-weight:bold;padding:5px 12px;}")
        self.look = QPushButton("Осмотреть стол", clicked=lambda: self.submitted.emit(LOOK, None))
        self.look.setToolTip("Рука проедет над столом и обновит карту предметов. Это движение: нужен момент")
        self.home = QPushButton("Вернуть в исходное положение", clicked=lambda: self.submitted.emit(REST, None))
        self.home.setToolTip("Рука сложится в позу покоя по безопасному пути, момент останется включен. Идущая задача отменится")
        self.home.setStyleSheet("QPushButton{background:#2f7d4f;color:white;font-weight:bold;font-size:14px;padding:6px 12px;}")
        self.live = QLabel()
        self.live.setWordWrap(True)
        self.phase = QLabel()
        self.phase.setStyleSheet("font-size:15px; font-weight:bold;")
        self.step = QLabel()
        self.step.setStyleSheet("font-size:15px;")
        self.seconds = QLabel()
        self.seconds.setStyleSheet("font-size:15px;")
        self.conn = QLabel()
        self.conn.setWordWrap(True)
        self.conn.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.restart = QPushButton("Перезапустить", clicked=client.restart)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        self.reason.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.feed = QPlainTextEdit(readOnly=True)
        self.feed.setMaximumBlockCount(500)
        self.feed.setPlaceholderText("Здесь будет ход выполнения")
        self.feed.setMinimumHeight(60)
        bar = self.feed.verticalScrollBar()
        bar.rangeChanged.connect(lambda _, bottom: bar.setValue(bottom))  # новое видно и после сжатия панели
        self.feed.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)

        def row(*items, stretch=None):
            h = QHBoxLayout()
            for w in items:
                h.addWidget(w, 1 if w is stretch else 0)
            if stretch is None:
                h.addStretch()
            return h

        examples = []
        for label, text in EXAMPLES.items():
            b = QPushButton(label, clicked=lambda _, t=text: self.use(t))
            b.setToolTip(text)
            b.setStyleSheet("QPushButton{border:1px solid #444a55; border-radius:8px; padding:2px 8px; color:#b9c7e6;}")
            examples.append(b)
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)
        v.addWidget(self.edit)
        v.addLayout(row(self.run, self.stop, self.look))
        v.addWidget(self.home)
        v.addLayout(row(*examples[:3]))
        v.addLayout(row(*examples[3:]))
        v.addLayout(row(self.phase, self.step, self.seconds))
        v.addWidget(self.live)
        v.addWidget(self.reason)
        v.addLayout(row(self.conn, self.restart, stretch=self.conn))
        v.addWidget(self.feed, 1)
        client.changed.connect(self.refresh)
        client.events.connect(self.add_events)
        self.refresh()

    def use(self, text: str) -> None:
        self.edit.setText(text)
        self.edit.setFocus()

    def submit(self) -> None:
        text = self.edit.text().strip()
        if text:
            self.submitted.emit(text, self._at[1] if self._at and self._at[0] == text else None)

    def send(self, text: str, at: list[float]) -> None:
        """Пункт меню предмета: фраза видна в поле и уходит так же, как набранная руками."""
        self.edit.setText(text)
        self._at = (text, at)
        self.submit()

    def accepted(self, text: str, at: list[float] | None = None) -> None:
        """Окно приняло команду: в историю и в ленту, поле очистить."""
        self._at = None
        self.note = ""
        self.edit.remember(text)
        self.edit.clear()
        self._line(datetime.now(), f"<b>{html.escape(text)}</b>" + (
            f" <span style='color:{GREY}'>(место {at[0] * 1000:.0f}, {at[1] * 1000:.0f} мм)</span>" if at else ""))
        self.refresh()

    def say(self, text: str, color: str = RED) -> None:
        """Отказ или отмена на стороне окна: видно и в строке причины, и в ленте."""
        self.note, self.note_color = text, color
        self._line(datetime.now(), f"<span style='color:{color}'>{html.escape(text)}</span>")
        self.refresh()

    def add_events(self, events: list[dict]) -> None:
        for e in events:
            color = {"failed": RED, "recover": AMBER, "done": GREEN}.get(e.get("phase"))
            text = html.escape(str(e.get("text", "")))
            self._line(datetime.fromtimestamp(e.get("t", time.time())),
                       f"<span style='color:{color}'>{text}</span>" if color else text)

    def _line(self, t: datetime, body: str) -> None:
        self.feed.appendHtml(f"<span style='color:{GREY}'>{t:%H:%M:%S}</span>&nbsp; {body}")

    def refresh(self) -> None:
        c = self.client
        phase = "Останавливаю" if c.cancelling else PHASES.get(c.phase, c.phase)
        color = AMBER if c.cancelling else {"done": GREEN, "celebrate": GREEN, "failed": RED}.get(c.phase, "#7fb6ff" if c.active else GREY)
        self.phase.setText(f"<span style='color:{color}'>{html.escape(phase)}</span>")
        self.step.setText("Задание {} из {}".format(*c.step) if c.step else "")
        self.step.setVisible(c.step is not None)
        text, color = live_text(c.live, None)  # без задачи об этом говорят карта и строка над камерами
        self.live.setText(text)
        self.live.setStyleSheet(f"background:{color}; color:#111; font-weight:bold; font-size:14px; padding:3px 8px;" if text else "")
        self.live.setVisible(bool(text))
        self.seconds.setText("" if c.t_start is None else f"{(c.t_end or time.monotonic()) - c.t_start:.1f} с")
        if c.error != self._error:
            self._error = c.error
            if c.error:
                self.note = ""
                if c.conn == "lost":  # сам агент об этом в ленту уже не напишет
                    self._line(datetime.now(), f"<span style='color:{RED}'>{html.escape(c.error)}</span>")
        if self.note:
            text, color = self.note, self.note_color
        elif c.error:
            text, color = c.error, AMBER if c.phase in ("done", "celebrate") else RED
        else:  # «сложил 2 из 3, мандарин не взял»; просто «Готово» уже сказано фазой
            text, color = (c.summary if c.phase == "done" and c.summary != PHASES["done"] else ""), "#e6e6e6"
        self.reason.setVisible(bool(text))
        self.reason.setText(f"<span style='color:{color}'>{html.escape(text)}</span>")
        self.reason.setMinimumHeight(self.reason.heightForWidth(self.reason.width()) if text else 0)  # сплиттер иначе режет
        waited = f" {time.monotonic() - c.t_proc:.0f} с"
        self.conn.setText({
            "off": "Команды текстом работают в режиме «robotd»: запустите robotd и выберите режим вверху слева",
            "starting": f"Агент запускается{waited}. Ручное управление работает",
            "loading": f"Агент загружает модели{waited}. Ручное управление работает",
            "ready": f"<span style='color:{GREY}'>Агент готов" + ("" if c.own else " (запущен не этим окном)") + "</span>",
            "lost": f"<span style='color:{RED}'>Агент не работает: {html.escape(c.problem)}.</span> Ручное управление работает",
        }[c.conn])
        self.restart.setVisible(c.conn == "lost")
        self.run.setEnabled(c.conn == "ready" and not c.cancelling)
        self.look.setEnabled(self.run.isEnabled())


class SceneMap(QWidget):
    """Стол сверху: доска, рука, предметы с примерным местом. Верх = вперед от робота (+X), лево = +Y.

    Только показывает. Щелчок по предмету = сигнал clicked(номер, точка экрана), мимо = clicked(None, …).
    """

    clicked = pyqtSignal(object, QPoint)
    VIEW = (-0.08, 0.42, -0.24, 0.24)  # x0, x1, y0, y1, м: столько видно всегда

    def __init__(self):
        super().__init__()
        self.setMinimumSize(200, 200)
        self.setAccessibleName("Карта стола")
        self.scene: dict | None = None
        self.goal: list[float] | None = None
        self.arm: np.ndarray | None = None  # точки руки N×2, последняя = неподвижная губка
        self.jaw: np.ndarray | None = None  # кончик подвижной губки
        self.heading = np.zeros(2)  # куда смотрит гриппер, проекция единичного вектора
        self.selected = None
        self.hint = ""
        self.live = ("", "")  # (строка, цвет), live_text

    def _fit(self) -> tuple[float, float, float]:
        """(пикселей в метре, x и y базы в центре карты)."""
        x0, x1, y0, y1 = self.VIEW
        far = [] if self.scene is None else [footprint(o) for o in self.scene["objects"]]
        if self.scene is not None and self.scene["board"] is not None:
            far.append(self.scene["board"][:, :2])
        if far:
            p = np.clip(np.vstack(far), -0.8, 0.8)
            (ax, ay), (bx, by) = p.min(0) - 0.02, p.max(0) + 0.02
            x0, x1, y0, y1 = min(x0, ax), max(x1, bx), min(y0, ay), max(y1, by)
        return min(self.width() / (y1 - y0), self.height() / (x1 - x0)), (x0 + x1) / 2, (y0 + y1) / 2

    def to_px(self, pts) -> np.ndarray:
        k, cx, cy = self._fit()
        p = np.asarray(pts, dtype=float).reshape(-1, 2)
        return np.stack([self.width() / 2 - (p[:, 1] - cy) * k, self.height() / 2 - (p[:, 0] - cx) * k], axis=1)

    def object_at(self, x: float, y: float):
        if self.scene is None:
            return None
        return hit([(o["id"], self.to_px(footprint(o))) for o in self.scene["objects"]], x, y, slack=5)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            p = ev.position()
            self.clicked.emit(self.object_at(p.x(), p.y()), ev.globalPosition().toPoint())

    def event(self, ev):
        if ev.type() == QEvent.Type.ToolTip:
            o = self.scene and next((o for o in self.scene["objects"] if o["id"] == self.object_at(ev.pos().x(), ev.pos().y())), None)
            if o:
                QToolTip.showText(ev.globalPos(), describe(o), self)
            else:
                QToolTip.hideText()
            return True
        return super().event(ev)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#14161a"))
        k = self._fit()[0]
        poly = lambda pts: QPolygonF([QPointF(*v) for v in self.to_px(pts)])  # noqa: E731
        small = p.font()
        small.setPixelSize(11)
        p.setFont(small)
        base = QPointF(*self.to_px([0, 0])[0])
        if self.scene is not None and self.scene["board"] is not None:
            p.setPen(QPen(QColor("#5c6370"), 1.5))
            p.setBrush(QColor("#23272e"))
            p.drawPolygon(poly(self.scene["board"][:, :2]))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(1, 6):  # дальность от базы, шаг 10 см
            p.setPen(QPen(QColor(255, 255, 255, 34), 1))
            p.drawEllipse(base, i * 0.1 * k, i * 0.1 * k)
            p.setPen(QColor("#7d8490"))
            p.drawText(QPointF(base.x() + 3, base.y() - i * 0.1 * k - 2), f"{i * 10} см")
        objects = [] if self.scene is None else sorted(self.scene["objects"], key=lambda o: not o["container"])
        now = time.time()
        for o in objects:
            self._draw_object(p, o, poly(footprint(o)), k, now)
        self._draw_arm(p)
        if self.goal:
            g = QPointF(*self.to_px(self.goal[:2])[0])
            p.setPen(QPen(QColor("#ffd940"), 2))
            p.drawLine(g + QPointF(-7, 0), g + QPointF(7, 0))
            p.drawLine(g + QPointF(0, -7), g + QPointF(0, 7))
        self._draw_names(p, objects, now)
        self._draw_notes(p)

    def _draw_object(self, p: QPainter, o: dict, shape: QPolygonF, k: float, now: float) -> None:
        color, c = color_of(o), shape.boundingRect().center()
        p.setOpacity(max(0.35, 1.0 - max(0.0, now - o["seen"] - SEEN_S) / 60))  # старое бледнее
        edge = max(o["size"][0], o["size"][1]) / 2 * k
        halo = edge + max(2 * o["sigma"] * k, 2.0)  # место примерное: размытый край шириной 2 sigma
        g = QRadialGradient(c, halo)
        g.setColorAt(0, QColor(color.red(), color.green(), color.blue(), 0 if o["container"] else 110))
        g.setColorAt(min(edge / halo, 0.99), QColor(color.red(), color.green(), color.blue(), 110))
        g.setColorAt(1, QColor(color.red(), color.green(), color.blue(), 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(g)
        p.drawEllipse(c, halo, halo)
        p.setBrush(Qt.BrushStyle.NoBrush if o["container"] else color)
        chosen = o["id"] == self.selected
        p.setPen(QPen(QColor("white") if chosen else color, 3 if chosen or o["container"] else 1))
        p.drawPolygon(shape)
        p.setOpacity(1.0)

    def _draw_arm(self, p: QPainter) -> None:
        if self.arm is None:
            return
        pts = [QPointF(*v) for v in self.to_px(self.arm)]
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(220, 224, 232, 120), 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPolyline(QPolygonF(pts))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ff8c33"))
        p.drawEllipse(pts[0], 5, 5)
        tip, jaw = pts[-1], QPointF(*self.to_px(self.jaw)[0])
        p.setPen(QPen(QColor("#f2bf4d"), 2))
        p.drawLine(tip, jaw)  # раствор губок: вдоль этой линии рука сжимает
        for q in (tip, jaw):
            p.drawEllipse(q, 3, 3)
        if np.hypot(*self.heading) > 0.2:  # смотрит не отвесно вниз: стрелка
            p.setPen(QPen(QColor("#f2bf4d"), 3))
            mid = (tip + jaw) / 2
            d = QPointF(-self.heading[1], -self.heading[0]) * 34
            end, n = mid + d, QPointF(-d.y(), d.x()) * 0.2
            p.drawLine(mid, end)
            p.drawPolyline(QPolygonF([end - d * 0.3 + n, end, end - d * 0.3 - n]))

    def _draw_names(self, p: QPainter, objects: list[dict], now: float) -> None:
        taken: list[QRectF] = []
        m = p.fontMetrics()
        for o in sorted(objects, key=lambda o: o["container"]):
            age = now - o["seen"]
            text = o["text"] + (f", {age:.0f} с назад" if age > SEEN_S else "")
            box = self.to_px(footprint(o))
            w, h = m.horizontalAdvance(text) + 6, m.height()
            tag = QRectF(min(max(box[:, 0].mean() - w / 2, 0), max(self.width() - w, 0)), max(box[:, 1].min() - h - 2, 0), w, h)
            tag = place_tag(tag, taken)
            p.fillRect(tag, QColor(20, 22, 26, 190))
            p.setPen(QColor("white") if o["id"] == self.selected else color_of(o).lighter(115))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_notes(self, p: QPainter) -> None:
        area = QRectF(self.rect()).adjusted(8, 8, -8, -8)
        live, color = self.live
        hint = self.hint or ("" if self.scene and self.scene["objects"] else "Предметов не видно. Полнее по кнопке «Осмотреть стол»")
        wrap = Qt.TextFlag.TextWordWrap
        if hint:
            flags = Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter | wrap
            p.fillRect(p.boundingRect(area, flags, hint).adjusted(-4, -3, 4, 3), QColor(20, 22, 26, 215))
            p.setPen(QColor("#c9ced6"))
            p.drawText(area, flags, hint)
        if live:
            f = p.font()
            f.setPixelSize(17)
            f.setBold(True)
            p.setFont(f)
            bar = QRectF(0, 0, self.width(), 30)
            if p.fontMetrics().horizontalAdvance(live) > self.width() - 8:
                f.setPixelSize(11)
                p.setFont(f)
            p.fillRect(bar, QColor(color))
            p.setPen(QColor("#111"))
            p.drawText(bar, Qt.AlignmentFlag.AlignCenter | wrap, live)


def describe(o: dict) -> str:
    """Подсказка и заголовок меню: место, размер и ошибка в мм."""
    (x, y, _), (a, b, h), age = o["xyz"], o["size"], time.time() - o["seen"]
    return (f"{o['text']}: {x * 1000:.0f}, {y * 1000:.0f} мм ± {o['sigma'] * 1000:.0f}\n"
            f"размер {a * 1000:.0f} × {b * 1000:.0f} × {h * 1000:.0f} мм\n"
            + (f"видно сейчас: {', '.join(o['cameras'])}" if age <= SEEN_S else f"видели {age:.0f} с назад"))
