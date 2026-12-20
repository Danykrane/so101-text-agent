"""Панель команд: окно + robotd --sim + подделка agentd (этот же файл, запущенный как программа).

Подделка двигает виртуальную руку через robotd, как настоящий агент, и умеет зависать и падать.
Порты случайные: 8765, 8766 и 8770 может занимать пользователь.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PHRASES = ["возьми розовую палетку и положи в стеклянную емкость",
           "достань палетку и положи в крайний правый угол дощечки, на которой ты стоишь"]
CHAIN = "сложи все в миску, потом достань и расставь"
PARTIAL = ("Сложил 2 из 3: розовая палетка и кубик на местах, мандарин не взял, он лежит вплотную к стенке миски, "
           "губкам не хватает зазора. Отодвиньте его от стенки и повторите команду")


def http(url, body=None, timeout=2.0):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def scene_json():
    """Карта с двумя камерами из трех: миска с мандарином, коробочка рядом, старый лимон."""
    def obj(i, name, prompt, xy, size, **kw):
        return {"id": i, "query": {"text": name, "prompt": prompt, "color": None}, "xyz": [*xy, size[2] / 2], "size": size,
                "yaw": 0.6, "sigma": 0.006, "container": False, "inside": None, "age": 0.0, "cameras": ["wrist"],
                "outlines": {}, **kw}
    now = time.time()
    return {"t": now, "board": [[-.04, .157, 0], [-.008, -.174, 0], [.372, -.133, 0], [.34, .199, 0]], "live": None,
            "live_outlines": {}, "objects": [
                obj(1, "миска", "bowl", [.25, -.06], [.12, .12, .06], container=True),
                obj(2, "мандарин", "mandarin orange", [.255, -.055], [.05, .052, .05], inside=1, score=0.73),
                obj(3, "коробочка", "compact box", [.2, .09], [.06, .045, .03],
                    outlines={"wrist": [[.25, .25], [.5, .25], [.5, .75], [.25, .75]]}),
                obj(4, "лимон", "lemon", [.1, .03], [.06, .045, .045], age=40.0, cameras=[])],
            "cameras": {"wrist": {"index": None, "t": now, "ok": True, "note": ""},
                        "scene": {"index": None, "t": now, "ok": False, "note": "камеру сдвинули"}}}


class FakeAgent:
    """agent/contracts.py без зрения и планирования; поведение выбирает текст команды."""

    def __init__(self, robotd: str):
        self.robotd, self.lock = robotd, threading.Lock()
        self.phase, self.busy, self.error, self.task, self.text = "idle", False, "", 0, ""
        self.events, self.goal, self.deaf, self.step = [], None, False, None
        self.live, self.holding = None, False
        self.scene, self.commands = scene_json, []  # scene: функция или None = «ядро старое, карты нет»

    def say(self, phase, text):
        self.phase = phase
        self.events.append({"seq": len(self.events) + 1, "t": time.time(), "phase": phase, "text": text, "data": {}})

    def command(self, text, at=None):
        with self.lock:
            self.commands.append((text, at))
            self.task += 1
            self.text, self.busy, self.error = text, True, ""
            threading.Thread(target=self.run, args=(self.task, text), daemon=True).start()
            return {"task_id": self.task}

    def cancel(self):
        self.task += 1
        http(self.robotd + "/stop", {})
        self.busy, self.phase = False, "idle"
        return {"ok": True}

    def run(self, task, text):
        self.say("parse", "Понял команду")
        if "единорог" in text:
            self.error = "Не вижу предмет «единорог»"
            self.say("failed", self.error)
            self.busy = False
            return
        if "сложись" in text and self.holding:
            self.error = "В губках мандарин, сначала скажите, куда его положить"
            self.say("failed", self.error)
            self.busy = False
            return
        if not http(self.robotd + "/state")["torque_on"]:
            self.error, self.phase, self.busy = "момент выключен", "failed", False
            return
        self.goal = [0.25, -0.1, 0.0]
        self.say("look", "Вижу: розовая палетка")
        self.deaf = "зависни" in text
        for i in range(600 if "долго" in text or self.deaf else 8):
            if task != self.task:
                return
            if "упади" in text and i == 3:
                print("RuntimeError: упал по просьбе теста", flush=True)
                os._exit(3)
            self.phase = "approach" if i < 4 else "place"
            http(self.robotd + "/move", {"joints": {"pan": 20 if i // 8 % 2 == 0 else -20}, "wait": False})
            time.sleep(0.1)
        if "расставь" in text:
            for i in range(1, 4):
                self.step = [i, 3]
                self.say("place", f"Кладу {i}")
                time.sleep(0.3)
                if task != self.task:
                    return
            self.step = None
            if "мандарин" in text:
                self.say("done", PARTIAL)
                self.busy = False
                return
            self.say("celebrate", "Радуюсь")
            for _ in range(20):
                time.sleep(0.1)
                if task != self.task:
                    return
        self.say("done", "Предмет на месте")
        self.busy = False

    def status(self, since):
        return {"phase": self.phase, "task_id": self.task, "text": self.text, "busy": self.busy, "ready": True,
                "error": self.error, "objects": [], "goal": self.goal, "step": self.step, "live": self.live,
                "events": [e for e in self.events if e["seq"] > since]}


def serve_fake(port: int, robotd: str) -> ThreadingHTTPServer:
    fake = FakeAgent(robotd)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, data):
            while fake.deaf:  # процесс жив, порт слушает, ответа нет, рукой продолжает двигать
                time.sleep(0.1)
            data = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/scene":
                self.reply(fake.scene() if fake.scene else {"error": "нет такого пути"})
            else:
                self.reply(fake.status(int(self.path.split("since=")[-1])))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            while fake.deaf:
                time.sleep(0.1)
            self.reply(fake.command(body["text"], body.get("at")) if self.path == "/command" else fake.cancel())

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.fake = fake
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("--robotd")
    ap.add_argument("--udp-port")
    a = ap.parse_args()
    serve_fake(a.port, a.robotd).serve_forever()
    sys.exit()

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt6.QtCore import QEvent, QPoint, Qt  # noqa: E402
from PyQt6.QtGui import QColor, QKeyEvent, QPixmap  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import agent_panel  # noqa: E402
import app as ui  # noqa: E402
from agent.command import parse  # noqa: E402


def free_port(kind=socket.SOCK_STREAM):
    with socket.socket(socket.AF_INET, kind) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(url):
    try:
        return bool(http(url, timeout=0.5))
    except OSError:
        return False


def wait(pred, timeout=10.0, what=""):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return
        QTest.qWait(15)
    raise AssertionError(f"не дождались: {what}")


@pytest.fixture(scope="module")
def robotd():
    port, udp = free_port(), free_port(socket.SOCK_DGRAM)
    p = subprocess.Popen([sys.executable, "robotd.py", "--sim", "--cameras", "", "--http-port", str(port),
                          "--udp-port", str(udp)], cwd=HERE, stdout=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    end = time.monotonic() + 30
    while not alive(url + "/state") and time.monotonic() < end:
        time.sleep(0.1)
    yield url, udp
    p.terminate()
    p.wait(10)


@pytest.fixture(scope="module")
def qapp():
    a = QApplication.instance() or QApplication([])
    ui.dark(a)
    return a


@pytest.fixture
def make(robotd, qapp, monkeypatch):
    """Окно в режиме robotd; asked собирает вопросы про момент, ответ «да»."""
    monkeypatch.setattr(ui, "list_cameras", lambda: [])
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[1]) or make_window.answer)
    http(robotd[0] + "/torque", {"on": False})
    wins = []

    def make_window(port=None, script=__file__, ready=True):
        w = ui.MainWindow(2, robotd[0], robotd[1], port or free_port(), script)
        qapp.installEventFilter(w)
        wins.append(w)
        w.resize(1440, 900)
        w.show()
        w.activateWindow()
        wait(lambda: w.state is not None and w.state.connected, what="robotd")
        if ready:
            wait(lambda: w.agent.conn == "ready", what="agentd готов")
        w.asked = asked
        return w

    make_window.answer = QMessageBox.StandardButton.Yes
    yield make_window
    for w in wins:
        qapp.removeEventFilter(w)
        w.close()


def torque(w):
    w.driver.enable_torque()
    wait(lambda: w.state.torque_on, what="момент")


def type_command(w, text):
    w.agent_panel.edit.setFocus()
    w.agent_panel.edit.setText(text)
    QTest.keyClick(w.agent_panel.edit, Qt.Key.Key_Return)


def start_long(w, text="долго вози палетку"):
    torque(w)
    type_command(w, text)
    wait(lambda: abs(w.state.present[0] - w.state.command[0]) > 0.05 or w.agent.goal, what="рука поехала")


def assert_still(w, robotd, seconds=0.6):
    """robotd спрашиваем напрямую: рука стоит и цель больше не меняется."""
    QTest.qWait(150)
    a = http(robotd[0] + "/state")
    QTest.qWait(int(seconds * 1000))
    b = http(robotd[0] + "/state")
    assert np.allclose(a["target"], b["target"]) and np.allclose(a["present"], b["present"], atol=0.3)


@pytest.mark.parametrize("phrase", PHRASES)
def test_phrase_runs_to_done(make, phrase):
    w = make()
    before = w.state.present.copy()
    QTest.qWait(300)
    assert np.allclose(before, w.state.present) and not w.state.torque_on  # при запуске ничего не двигается
    type_command(w, phrase)
    assert w.asked == ["Момент выключен"]  # тот же вопрос, что у ручных команд
    wait(lambda: w.agent.phase == "done", what="готово")
    assert not w.agent_owns and w.agent.error == ""
    feed = w.agent_panel.feed.toPlainText()
    assert phrase in feed and "Предмет на месте" in feed and feed.count("Понял команду") == 1
    assert "Готово" in w.agent_panel.phase.text() and w.agent.t_end - w.agent.t_start > 0.5
    assert len(w.view.labels) == 5  # предметы карты и цель
    QTest.keyClick(w.agent_panel.edit, Qt.Key.Key_Up)
    assert w.agent_panel.edit.text() == phrase


def test_chain_shows_step_and_clock_stops_at_celebration(make):
    w = make()
    torque(w)
    type_command(w, CHAIN)
    assert not w.agent_panel.step.isVisible()
    wait(lambda: w.agent.step == (2, 3), what="второе задание")
    assert w.agent_panel.step.text() == "Задание 2 из 3" and w.agent_panel.step.isVisible()
    wait(lambda: w.agent.phase == "celebrate", what="радость")
    assert "Готово, радуюсь" in w.agent_panel.phase.text() and w.agent.active and not w.agent_panel.step.isVisible()
    shown = w.agent_panel.seconds.text()
    wait(lambda: w.agent.phase == "done", what="готово")
    assert w.agent_panel.seconds.text() == shown  # 2 с радости в замер не вошли


def test_stop_during_celebration_keeps_the_result(make, robotd):
    w = make()
    torque(w)
    type_command(w, CHAIN)
    wait(lambda: w.agent.phase == "celebrate", what="радость")
    QTest.keyClick(w, Qt.Key.Key_Escape)
    wait(lambda: not w.agent_owns, 1.5, "радость прервана")
    assert w.agent.phase == "done" and "Задание выполнено" in w.agent_panel.reason.text()
    assert_still(w, robotd)


def test_long_summary_is_not_cut(make):
    w = make()
    torque(w)
    w.resize(w.minimumSizeHint().width(), 700)
    type_command(w, CHAIN + ", мандарин тоже")
    wait(lambda: w.agent.phase == "done", what="итог")
    reason = w.agent_panel.reason
    assert PARTIAL in reason.text() and PARTIAL in w.agent_panel.feed.toPlainText()
    QTest.qWait(100)
    assert reason.height() >= reason.heightForWidth(reason.width())
    assert w.agent_panel.rect().contains(reason.geometry())


def test_refusals_are_explained(make):
    w = make()
    make.answer = QMessageBox.StandardButton.Cancel
    type_command(w, PHRASES[0])
    assert "Момент выключен" in w.agent_panel.reason.text() and not w.agent_owns
    assert w.agent_panel.edit.text() == PHRASES[0]  # текст не теряется
    torque(w)
    type_command(w, "возьми единорога")
    wait(lambda: w.agent.phase == "failed", what="отказ")
    assert "Не вижу предмет" in w.agent_panel.reason.text()


def test_letters_type_in_field_and_escape_stops(make, robotd):
    w = make()
    start_long(w)
    QTest.keyClicks(w.agent_panel.edit, "wasd")
    assert w.agent_panel.edit.text() == "wasd" and not w.keys and w.agent.active
    QTest.keyClick(w.agent_panel.edit, Qt.Key.Key_Escape)
    assert w.agent.cancelling
    wait(lambda: not w.agent_owns, 1.5, "отмена подтверждена")
    assert "Отменено" in w.agent_panel.reason.text() and w.agent.conn == "ready"
    assert_still(w, robotd)
    type_command(w, "долго вози палетку")
    wait(lambda: w.agent.busy, what="вторая задача")
    type_command(w, "Стоп!")  # словом тоже можно
    wait(lambda: not w.agent_owns, 1.5, "отмена словом")


@pytest.mark.parametrize("action", ["key", "cyrillic", "click", "slider", "button"])
def test_manual_action_cancels_and_does_not_move(make, robotd, action):
    w = make()
    start_long(w)
    w.view.setFocus()
    if action == "key":
        QTest.keyPress(w.view, Qt.Key.Key_W)
    elif action == "cyrillic":
        ev = QKeyEvent(QEvent.Type.KeyPress, ord("Ц"), Qt.KeyboardModifier.NoModifier, "ц")
        QApplication.sendEvent(w.view, ev)
    elif action == "click":
        w.view.picked.emit(300.0, 300.0)
    elif action == "slider":
        s = w.rows[0]["slider"]
        s.setSliderDown(True)
        s.setValue(s.value() + 200)
        s.setSliderDown(False)
    else:
        w.jog_joint(0, +1)
    assert w.agent.cancelling and not w.keys
    wait(lambda: not w.agent_owns, 1.5, "отмена")
    assert_still(w, robotd)
    x0 = w.state.target[0]
    w.jog_joint(0, +1)  # теперь управление у человека
    wait(lambda: abs(w.state.target[0] - x0) > 1, what="ручной шаг")


def test_hung_agent_is_stopped_through_robotd(make, robotd):
    w = make()
    start_long(w, "зависни")
    pid = w.agent.proc.processId()
    t0 = time.monotonic()
    QTest.keyClick(w, Qt.Key.Key_Escape)
    assert time.monotonic() - t0 < 0.1  # окно не ждет агента
    wait(lambda: not w.agent_owns, 2.0, "агент погашен")
    with pytest.raises(OSError):
        os.kill(pid, 0)
    assert_still(w, robotd)
    assert w.agent.conn == "lost" and w.agent_panel.restart.isVisible()
    w.agent_panel.restart.click()
    wait(lambda: w.agent.conn == "ready", what="перезапуск")
    type_command(w, PHRASES[0])
    wait(lambda: w.agent.phase == "done", what="работает после перезапуска")


def test_silent_agent_without_escape(make, robotd):
    w = make()
    start_long(w, "зависни")
    wait(lambda: w.agent.conn == "lost", 6.0, "окно заметило само")
    assert_still(w, robotd)
    assert "не отвечает" in w.agent_panel.reason.text()


def test_crash_mid_task_stops_arm_and_manual_works(make, robotd):
    w = make()
    start_long(w, "упади")
    wait(lambda: w.agent.conn == "lost", what="падение")
    assert "код 3" in w.agent_panel.reason.text() and "не окном" not in w.agent_panel.reason.text()
    assert_still(w, robotd)
    x0 = w.state.target[0]
    w.jog_joint(0, +1)
    wait(lambda: abs(w.state.target[0] - x0) > 1, what="ручной шаг")


def test_missing_agentd_keeps_manual_control(make):
    w = make(script=HERE / "no_such_agentd.py", ready=False)
    wait(lambda: w.agent.conn == "lost", what="нет файла")
    type_command(w, PHRASES[0])
    assert "не работает" in w.agent_panel.reason.text() and not w.asked
    torque(w)
    x0 = w.state.target[0]
    w.jog_joint(0, +1)
    wait(lambda: abs(w.state.target[0] - x0) > 1, what="ручной шаг")


def test_close_kills_only_own_agent(make, robotd):
    w = make()
    start_long(w)
    pid = w.agent.proc.processId()
    w.close()
    with pytest.raises(OSError):
        os.kill(pid, 0)
    assert_still(w, robotd)
    port = free_port()
    server = serve_fake(port, robotd[0])  # чужой: запущен до окна
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        w = make(port)
        assert not w.agent.own
        start_long(w)
        w.close()
        assert alive(f"http://127.0.0.1:{port}/status?since=0") and not server.fake.busy  # жив, задача отменена
        assert_still(w, robotd)
    finally:
        server.shutdown()


def test_foreign_hung_agent_is_cancelled_again_when_it_wakes(make, robotd):
    port = free_port()
    server = serve_fake(port, robotd[0])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        w = make(port)
        start_long(w, "зависни")
        w.stop()
        wait(lambda: w.agent.conn == "lost", 2.0, "чужой не подтвердил")
        assert "не окном" in w.agent_panel.reason.text()
        server.fake.deaf = False
        wait(lambda: w.agent.conn == "ready" and not server.fake.busy and not w.agent_owns, what="отменен снова")
        assert_still(w, robotd)
    finally:
        server.fake.deaf = False
        server.shutdown()


@pytest.fixture
def scene_window(make, robotd):
    """Окно с чужой подделкой в этом же процессе: карту можно менять на ходу. → (окно, подделка)."""
    port = free_port()
    server = serve_fake(port, robotd[0])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    w = make(port)
    wait(lambda: w.agent.scene, what="карта")
    QTest.qWait(50)
    yield w, server.fake
    server.fake.deaf = False
    if w.menu:
        w.menu.close()
    w.close()
    server.shutdown()


def map_px(w, i):
    o = next(o for o in w.agent.scene["objects"] if o["id"] == i)
    return QPoint(*(int(v) for v in w.map.to_px(o["xyz"][:2])[0]))


def choose(w, *labels):
    menu = w.menu
    for label in labels:
        a = next(a for a in menu.actions() if a.text() == label)
        assert a.isEnabled()
        menu = a.menu()
    a.trigger()


def test_map_is_there_at_start_without_torque(scene_window, robotd):
    w, fake = scene_window
    assert not w.state.torque_on and not fake.commands and w.map.isVisible()
    assert [o["text"] for o in w.map.scene["objects"]] == ["миска", "мандарин", "коробочка", "лимон"]
    img = w.map.grab().toImage()
    k = img.width() / w.map.width()
    old, new = (img.pixelColor(map_px(w, i) * k) for i in (4, 3))
    assert old.value() < new.value()  # старое бледнее
    far, near = w.map.to_px([[0.3, 0.0], [0.1, 0.0]])
    left, right = w.map.to_px([[0.2, 0.1], [0.2, -0.1]])
    assert far[1] < near[1] and left[0] < right[0]  # верх = вперед от робота, лево = +Y
    assert_still(w, robotd)


def test_map_survives_bad_or_missing_scene(scene_window):
    w, fake = scene_window
    for bad in ({"t": "x"}, {"t": 1, "objects": [{"id": 1}]}, {"t": 1, "objects": [{**scene_json()["objects"][0], "xyz": None}]}):
        fake.scene = lambda bad=bad: bad
        wait(lambda: w.agent.scene is None, what="кривая карта отброшена")
        fake.scene = scene_json
        wait(lambda: w.agent.scene, what="карта вернулась")
    fake.scene = lambda: {**scene_json(), "objects": [{**scene_json()["objects"][0], "xyz": [float("nan")] * 3}]}
    wait(lambda: w.agent.scene and not w.agent.scene["objects"], what="предмет без места пропущен")
    fake.scene = None
    wait(lambda: "не отдает карту" in w.map.hint, what="объяснение")
    assert w.agent.conn == "ready"


def test_click_on_map_only_opens_menu_and_choice_sends_place(scene_window, robotd):
    w, fake = scene_window
    torque(w)
    QTest.mouseClick(w.map, Qt.MouseButton.LeftButton, pos=map_px(w, 2))
    assert w.selected == 2 and w.menu.isVisible()  # мандарин, а не миска, в которой он лежит
    QTest.keyClick(w.menu, Qt.Key.Key_Up)  # стрелки ходят по меню, руку не двигают
    assert not w.keys and not fake.commands
    assert_still(w, robotd)
    choose(w, "Взять")
    wait(lambda: fake.commands, what="команда")
    text, at = fake.commands[0]
    assert text == "возьми мандарин из миска" and np.allclose(at, [.255, -.055])
    assert text in w.agent_panel.feed.toPlainText() and "место 255, -55 мм" in w.agent_panel.feed.toPlainText()
    w.stop()
    wait(lambda: not w.agent_owns, 1.5, "отмена")


def test_every_menu_phrase_is_understood():
    objects = agent_panel.clean_scene(scene_json())["objects"]
    flat = [p for o in objects for _, what in agent_panel.menu_phrases(o, objects)
            for p in ([q for _, q in what] if isinstance(what, list) else [what]) if p]
    assert len(flat) == 2 + 7 + 8 + 8
    for phrase in flat:
        assert parse(phrase), phrase
    corner = dict(dict(agent_panel.menu_phrases(objects[2], objects))["В угол"])["Дальний правый"]
    assert parse(corner)[0].dest.corner == "far_right"


def test_refused_menu_command_keeps_place_for_enter(scene_window, make):
    w, fake = scene_window
    make.answer = QMessageBox.StandardButton.Cancel
    w._object_menu(3, QPoint(300, 300))
    choose(w, "В угол", "Ближний левый")
    assert w.asked and not fake.commands and "ближний левый" in w.agent_panel.edit.text()
    make.answer = QMessageBox.StandardButton.Yes
    QTest.keyClick(w.agent_panel.edit, Qt.Key.Key_Return)
    wait(lambda: fake.commands, what="команда")
    assert np.allclose(fake.commands[0][1], [.2, .09])


def test_click_in_3d_object_first_then_goal(scene_window):
    w, _ = scene_window
    w.view.set_view("Сверху")
    QTest.qWait(100)
    width, height, pv = w.view._projection()

    def px(x, y, z):
        q = pv @ np.array([x, y, z, 1.0])
        return (q[0] / q[3] + 1) / 2 * width, (1 - q[1] / q[3]) / 2 * height

    w.view.picked.emit(*px(.2, .09, .015))
    assert w.selected == 3 and w.menu and w.pending is None
    w.menu.close()
    w.view.picked.emit(*px(.3, .12, 0))  # пустое место: цель, как раньше
    assert w.selected is None and w.pending is not None and abs(w.pending[1] - .12) < .03


def test_escape_in_menu_stops_the_task(scene_window):
    w, _ = scene_window
    start_long(w)
    w._object_menu(3, QPoint(300, 300))
    QTest.keyClick(w.menu.windowHandle(), Qt.Key.Key_Escape)
    assert w.agent.cancelling
    wait(lambda: not w.agent_owns, 1.5, "отмена")


def test_contours_click_and_toggle(scene_window):
    w, fake = scene_window
    cam = w.wrist
    assert [c.role for c in w.cams] == ["wrist", "scene"]
    cam._frame_size, cam._shown = (1280, 720), (640, 360)
    cam.view.resize(640, 360)
    picked, menus = [], []
    cam.picked.connect(lambda *a: picked.append(a))
    cam.object_clicked.disconnect()
    cam.object_clicked.connect(lambda i, _: menus.append(i))

    def green_edge():
        pix = QPixmap(640, 360)
        pix.fill(QColor("black"))
        cam._draw_objects(pix)
        img = pix.toImage()
        return img.pixelColor(160, 200).value() > 100 and img.pixelColor(240, 200).value() == 0

    assert green_edge() and cam._caption(w.agent.scene["objects"][1]) == "мандарин 0.73, 255 -55 мм"
    cam._clicked(240, 180)
    cam._clicked(500, 180)
    assert menus == [3] and len(picked) == 1
    w.btn_contours.click()
    assert not green_edge()
    cam._clicked(240, 180)  # контура не видно: клик снова ставит цель
    assert menus == [3] and len(picked) == 2
    fake.scene = lambda: {**scene_json(), "live": "рука", "live_outlines": {"wrist": [[.25, .25], [.5, .25], [.5, .75], [.25, .75]]}}
    wait(lambda: w.live_label.isVisible(), what="живое в зоне")
    assert w.live_label.text() == "В зоне: рука" and green_edge()  # живое видно и без контуров


def test_any_number_of_cameras_and_notes_on_frame(scene_window):
    w, fake = scene_window
    assert "амеру сдвинули" in w.cams[1].note.text() and w.cams[1].note.isVisible() and not w.cams[0].note.isVisible()
    names = ["wrist", "scene", "left", "right", "top"]
    cams = {n: {"index": None, "t": time.time(), "ok": True, "note": "темно, включите свет" if n == "top" else ""} for n in names}
    fake.scene = lambda: {**scene_json(), "cameras": cams}
    wait(lambda: len(w.cams) == 5, what="пять камер")
    QTest.qWait(100)
    assert [c.role for c in w.cams] == names and w.cams[4].note.text() == "Темно, включите свет"
    boxes = [c.geometry() for c in w.cams]
    assert not any(a.intersects(b) for i, a in enumerate(boxes) for b in boxes[:i])
    assert all(w.cam_grid.rect().contains(b) for b in boxes)
    assert w.minimumSizeHint().width() <= 1060  # камеры не раздвигают окно


def test_cameras_of_robotd_without_agent_roles(make):
    w = make()
    wait(lambda: w.agent.scene, what="карта")
    w.agent.scene = None
    started = []
    ui_start = ui.CameraPanel.start
    ui.CameraPanel.start = lambda self: started.append(self.index)
    try:
        w.robotd_cams = [{"index": 1, "name": "FaceTime", "builtin": True}, {"index": 0, "name": "USB", "builtin": False},
                         {"index": 2, "name": "Logi", "builtin": False}]
        w._sync_cameras()
        assert [(c.role, c.index) for c in w.cams] == [("wrist", 0), ("Logi (2)", 2), ("scene", 1)] and started == [0, 2, 1]
        w.agent.scene = agent_panel.clean_scene(scene_json())  # агент назвал роли, но не номера камер
        w._sync_cameras()
        assert [(c.role, c.index) for c in w.cams][:2] == [("wrist", 0), ("scene", 1)]
    finally:
        ui.CameraPanel.start = ui_start


def test_look_button_follows_torque_rules(scene_window, make):
    w, fake = scene_window
    make.answer = QMessageBox.StandardButton.Cancel
    w.agent_panel.look.click()
    assert w.asked == ["Момент выключен"] and not fake.commands
    make.answer = QMessageBox.StandardButton.Yes
    w.agent_panel.look.click()
    wait(lambda: fake.commands, what="осмотр")
    assert fake.commands == [("осмотрись", None)]


def test_lost_motor_link_is_loud_and_recovers(make, monkeypatch):
    w = make()
    torque(w)
    to_state, lost = w.driver._to_state, [True]

    def broken(d):
        s = to_state(d)
        if lost[0]:
            s.connected, s.error = False, "Нет связи с моторами: There is no status packet!"
        return s

    monkeypatch.setattr(w.driver, "_to_state", broken)
    wait(lambda: "НЕТ СВЯЗИ С МОТОРАМИ" in w.view.banner.text(), what="крупная надпись")
    assert w.view.banner.isVisible() and w.view.rect().contains(w.view.banner.geometry())
    type_command(w, PHRASES[0])
    assert "питание" in w.agent_panel.reason.text()
    lost[0] = False
    wait(lambda: not w.view.banner.isVisible(), what="связь вернулась")
    x0 = w.state.target[0]
    w.jog_joint(0, +1)  # то же окно, без перезапуска
    wait(lambda: abs(w.state.target[0] - x0) > 1, what="ручной шаг")


def test_home_button_folds_cancels_task_and_shows_refusal(scene_window, make):
    w, fake = scene_window
    QTest.qWait(200)
    assert not fake.commands  # при запуске само ничего не складывается
    start_long(w)
    w.agent_panel.home.click()  # посреди задачи: новая команда отменяет старую
    wait(lambda: fake.commands[-1] == ("сложись", None), what="сложись ушло")
    wait(lambda: w.agent.phase == "done", what="сложилась")
    assert w.state.torque_on
    fake.holding = True
    w.agent_panel.home.click()
    wait(lambda: w.agent.phase == "failed", what="отказ")
    assert "В губках мандарин" in w.agent_panel.reason.text() and w.agent_panel.reason.isVisible()
    w.agent._set_conn("lost", "упал")
    w.agent_panel.home.click()
    assert "Агент не работает" in w.agent_panel.reason.text()


def test_live_line_says_continue_or_wait(scene_window):
    w, fake = scene_window
    label = w.agent_panel.live
    assert not label.isVisible()
    start_long(w)
    for near, text in ((0.4, "В кадре человек, работаю дальше"), (0.8, "Вплотную: человек, жду")):
        fake.live = {"who": "человек", "near": near}
        wait(lambda: label.text() == text and w.live_label.text() == text and w.map.live[0] == text, what=text)
        assert label.isVisible()
    for bad in (None, "кот", {"near": 1}):
        fake.live = bad
        wait(lambda: not label.isVisible(), what="ушел")
        fake.live = {"who": "кот", "near": 1}
        wait(label.isVisible, what="пришел")
