#!/usr/bin/env python3
"""SO-101: ручное управление и команды текстом. PyQt6 + pyqtgraph.opengl.

UI только отображает RobotState и шлет команды драйверу; кинематика и safety в своих модулях.
Команды текстом выполняет отдельный процесс agentd через robotd (agent_panel.py).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
import time
import urllib.request
from datetime import datetime

import cv2
import numpy as np
import pyqtgraph.opengl as gl
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRectF, QSettings, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QImage, QPainter, QPalette, QPen, QPixmap, QPolygonF, QVector3D
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from agent.contracts import AGENT_PORT
from agent_panel import (
    AMBER,
    SCRIPT,
    SEEN_S,
    AgentClient,
    AgentPanel,
    SceneMap,
    color_of,
    describe,
    footprint,
    hit,
    is_stop,
    live_text,
    menu_phrases,
    place_tag,
)
from cameras import Grabber, list_cameras
from driver import DIAGNOSTIC_KEYS, Diagnostics, FeetechDriver, RobotState, SimDriver, find_ports
from kinematics import HERE, JOINTS, JointMap, Robot, plan_cartesian
from picking import WristCamera, ee_path, ray_plane_z, unproject
from remote import UDP, URL, HttpGrabber, RemoteDriver, robotd_alive
from safety import Limits
from teleop import Teleop

LABELS = {
    "shoulder_pan": "1 Поворот базы",
    "shoulder_lift": "2 Плечо",
    "elbow_flex": "3 Локоть",
    "wrist_flex": "4 Кисть, наклон",
    "wrist_roll": "5 Кисть, вращение",
    "gripper": "6 Гриппер",
}
UNITS = ["°"] * 5 + ["%"]
# Teleop с клавиатуры: клавиша → (ось task-вектора [x, y, z, pitch, roll], знак)
TELEOP_KEYS = {
    Qt.Key.Key_W: (0, +1), Qt.Key.Key_S: (0, -1), Qt.Key.Key_A: (1, +1), Qt.Key.Key_D: (1, -1),
    Qt.Key.Key_Q: (2, +1), Qt.Key.Key_E: (2, -1), Qt.Key.Key_R: (2, +1), Qt.Key.Key_F: (2, -1),
    Qt.Key.Key_Up: (3, -1), Qt.Key.Key_Down: (3, +1), Qt.Key.Key_Left: (4, -1), Qt.Key.Key_Right: (4, +1),
    Qt.Key.Key_Z: (4, -1), Qt.Key.Key_X: (4, +1),
}
# Команды пишут по-русски, раскладка остается русской: те же клавиши должны двигать руку и в ней
TELEOP_KEYS.update({ord(ru): TELEOP_KEYS[ord(en)] for ru, en in zip("ЦЫФВЙУКАЯЧ", "WSADQERFZX")})
STALE_S = 1.0  # контур старше: штриховой; еще через 2 с пропадает, камера или предмет уже не там
LINK_LOST = "Нет связи с моторами"  # так начинается ошибка driver.py, когда шина молчит
CAMERA_TITLES = {"wrist": "Гриппер", "scene": "Сцена"}
KEYS_HELP = ("W/S: X (вперед/назад)  A/D: Y (влево/вправо)  Q/E или R/F: Z (вверх/вниз)  ↑/↓: pitch  "
             "←/→ или Z/X: вращение кисти  Shift: медленно  Пробел: гриппер  Esc: стоп  Enter: ехать к цели")
VIEWS = {  # пресеты камеры 3D-вида: center, distance, elevation, azimuth
    "Изометрия": ((0.12, 0.0, 0.12), 0.7, 22, -55),
    "Спереди": ((0.15, 0.0, 0.12), 0.75, 6, 0),
    "Сбоку": ((0.15, 0.0, 0.12), 0.75, 6, 90),
    "Сверху": ((0.15, 0.0, 0.0), 0.8, 90, 180),  # верх экрана = +X, как в кадре камеры гриппера
}


class Bridge(QObject):
    """Колбэки драйвера (его поток) → Qt-сигналы (главный поток)."""

    state = pyqtSignal(object)
    log = pyqtSignal(str)
    diag = pyqtSignal(object)


class ArmView(gl.GLViewWidget):
    """3D-скелет: шарниры точками, звенья линиями, оси EE, полупрозрачный «призрак» цели.

    Мышь: левая = орбита, правая или Shift+левая = сдвиг, колесо = зум. Клик левой без сдвига =
    точка цели (сигнал picked), двойной клик = ехать (activated).
    """

    picked = pyqtSignal(float, float)
    activated = pyqtSignal()

    def __init__(self, robot: Robot):
        super().__init__()
        self.robot = robot
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._press = None
        self._skip_release = False
        self.setBackgroundColor(QColor(24, 26, 30))
        self.setCameraPosition(pos=QVector3D(0.12, 0, 0.12), distance=0.7, elevation=22, azimuth=-55)
        grid = gl.GLGridItem(color=(255, 255, 255, 40))
        grid.setSize(0.8, 0.8)
        grid.setSpacing(0.05, 0.05)
        self.addItem(grid)
        base_axes = gl.GLAxisItem()
        base_axes.setSize(0.06, 0.06, 0.06)
        self.addItem(base_axes)
        opts = dict(antialias=True, glOptions="translucent")
        self.ghost_links = gl.GLLinePlotItem(width=3, color=(0.35, 0.7, 1.0, 0.35), mode="line_strip", **opts)
        self.ghost_jaw = gl.GLLinePlotItem(width=3, color=(0.35, 0.7, 1.0, 0.35), mode="lines", **opts)
        self.ghost_joints = gl.GLScatterPlotItem(size=9, color=(0.35, 0.7, 1.0, 0.35), pxMode=True)
        self.ghost_joints.setGLOptions("translucent")
        self.links = gl.GLLinePlotItem(width=5, color=(0.86, 0.87, 0.9, 1), mode="line_strip", **opts)
        self.jaw = gl.GLLinePlotItem(width=4, color=(0.95, 0.75, 0.3, 1), mode="lines", **opts)
        self.joints = gl.GLScatterPlotItem(size=13, color=(1.0, 0.55, 0.2, 1), pxMode=True)
        self.joints.setGLOptions("translucent")
        self.axes = gl.GLLinePlotItem(width=3, mode="lines", **opts)
        # Сначала рука, потом призрак: при совпадении призрак не проходит тест глубины и не закрывает руку.
        self.goal = gl.GLScatterPlotItem(size=18, color=(0.3, 1.0, 0.4, 0.9), pxMode=True)
        self.goal.setGLOptions("translucent")
        self.path = gl.GLLinePlotItem(width=2, color=(0.3, 1.0, 0.4, 0.8), mode="line_strip", **opts)
        for item in (self.links, self.jaw, self.joints, self.axes, self.ghost_links, self.ghost_jaw, self.ghost_joints,
                     self.goal, self.path):
            self.addItem(item)
        self.show_goal(None, None, True)
        self.objects = gl.GLLinePlotItem(width=2, mode="lines", **opts)  # ребра всех предметов и край доски
        self.place = gl.GLScatterPlotItem(size=20, color=(1.0, 0.85, 0.25, 0.95), pxMode=True)
        self.place.setGLOptions("translucent")
        for item in (self.objects, self.place):
            item.setVisible(False)
            self.addItem(item)
        self.solids: list[tuple[object, np.ndarray]] = []  # (номер предмета, его точки N×3): для щелчка
        self.labels: list[tuple[QLabel, tuple]] = []  # (подпись, точка в базе); GLTextItem портит состояние OpenGL
        self._scene_key = None
        self.banner = QLabel(self)  # «СИМУЛЯЦИЯ» или «момент выключен»: видно, почему робот стоит
        self.banner.move(12, 12)
        self._banner_key = None
        self.banner.hide()

    def set_banner(self, text: str, color: str, size: int = 15) -> None:
        if not text:
            self.banner.hide()
            return
        key = (text, size, self.width())
        if key != self._banner_key:
            self._banner_key = key
            self.banner.setText(text)
            self.banner.setStyleSheet(f"background:{color}; color:#111; font-weight:bold; font-size:{size}px; padding:6px 10px; border-radius:4px;")
            self.banner.setWordWrap(False)
            w = min(self.banner.sizeHint().width(), max(self.width() - 24, 100))
            self.banner.setWordWrap(True)
            self.banner.resize(w, self.banner.heightForWidth(w))
        self.banner.show()

    # --- цель и превью ---

    def show_goal(self, point, path, ok: bool) -> None:
        color = (0.3, 1.0, 0.4, 0.9) if ok else (1.0, 0.3, 0.3, 0.9)
        self.goal.setVisible(point is not None)
        self.path.setVisible(path is not None)
        if point is not None:
            self.goal.setData(pos=np.array([point]), color=color)
        if path is not None:
            self.path.setData(pos=np.asarray(path), color=color)

    def show_scene(self, scene: dict | None, place, selected) -> None:
        """Карта агента в 3D: предметы ребрами по размеру, край доски, точка укладки. Координаты базы, м."""
        objects, board = ([], None) if scene is None else (scene["objects"], scene["board"])
        now = time.time()
        key = ([(o["id"], o["text"], np.round(o["xyz"] + o["size"], 3).tolist(), round(o["yaw"], 2), now - o["seen"] > SEEN_S)
                for o in objects], None if board is None else np.round(board, 3).tolist(), place, selected)
        if key == self._scene_key:
            return
        self._scene_key = key
        for label, _ in self.labels:
            label.deleteLater()
        self.labels, self.solids, lines, colors = [], [], [], []

        def add(segments, rgba):
            lines.append(segments)
            colors.append(np.tile(rgba, (len(segments), 1)))

        if board is not None:
            add(np.stack([board, np.roll(board, -1, axis=0)], axis=1).reshape(-1, 3), (1, 1, 1, 0.45))
        for o in objects:
            flat, (_, _, z), h = footprint(o), o["xyz"], max(o["size"][2], 0.005)
            low, top = (np.column_stack([flat, np.full(len(flat), v)]) for v in (z - h / 2, z + h / 2))
            step = max(1, len(flat) // 4)  # у круга хватит четырех вертикалей
            edges = [np.stack([q, np.roll(q, -1, axis=0)], axis=1).reshape(-1, 3) for q in (low, top)]
            color = color_of(o)
            alpha = 0.35 if now - o["seen"] > SEEN_S else 1.0
            add(np.vstack([*edges, np.stack([low[::step], top[::step]], axis=1).reshape(-1, 3)]),
                (1, 1, 1, 1) if o["id"] == selected else (color.redF(), color.greenF(), color.blueF(), alpha))
            self.solids.append((o["id"], np.vstack([low, top])))
            self._label(o["text"], color.name(), (*o["xyz"][:2], z + h / 2))
        self.objects.setVisible(bool(lines))
        if lines:
            self.objects.setData(pos=np.vstack(lines), color=np.vstack(colors).astype(float))
        self.place.setVisible(bool(place))
        if place:
            self.place.setData(pos=np.array([place], dtype=float))
            self._label("цель", "#ffd940", tuple(place))
        self.place_labels()

    def _label(self, text: str, color: str, p: tuple) -> None:
        label = QLabel(text, self)
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        label.setStyleSheet(f"color:{color}; background:transparent;")
        self.labels.append((label, p))

    def object_at(self, x: float, y: float):
        """Номер предмета под точкой виджета или None."""
        w, h, pv = self._projection()
        shapes = []
        for i, pts in self.solids:
            q = np.column_stack([pts, np.ones(len(pts))]) @ pv.T
            if (q[:, 3] > 0).all():
                px = np.stack([(q[:, 0] / q[:, 3] + 1) / 2 * w, (1 - q[:, 1] / q[:, 3]) / 2 * h], axis=1)
                shapes.append((i, cv2.convexHull(px.astype(np.float32))))
        return hit(shapes, x, y, slack=4)

    def place_labels(self) -> None:
        """Подписи рядом со своими точками: вид вращают мышью, поэтому при каждом обновлении окна."""
        w, h, pv = self._projection()
        taken: list[QRectF] = []
        for label, p in self.labels:
            x, y, _, k = pv @ np.array([*p, 1.0])
            label.setVisible(bool(k > 0))
            if k > 0:
                size = label.sizeHint()
                tag = QRectF((x / k + 1) / 2 * w + 12, (1 - y / k) / 2 * h - size.height() / 2, size.width(), size.height())
                label.move(place_tag(tag, taken).topLeft().toPoint())

    def _projection(self) -> tuple[int, int, np.ndarray]:
        """(ширина, высота, projection @ view) в логических пикселях виджета."""
        w, h = max(self.width(), 1), max(self.height(), 1)
        P = self.projectionMatrix((0, 0, w, h), (0, 0, w, h))
        return w, h, np.array((P * self.viewMatrix()).data(), dtype=float).reshape(4, 4).T  # data() по столбцам

    def ray(self, x: float, y: float):
        """Луч из точки виджета (логические пиксели) в 3D: (начало, единичное направление)."""
        w, h, pv = self._projection()
        return unproject(pv, 2.0 * x / w - 1.0, 1.0 - 2.0 * y / h)

    # --- вид ---

    def set_view(self, name: str) -> None:
        center, dist, elev, azim = VIEWS[name]
        self.setCameraPosition(pos=QVector3D(*center), distance=dist, elevation=elev, azimuth=azim)

    def view_params(self) -> dict:
        o = self.opts
        c = o["center"]
        return {"center": [c.x(), c.y(), c.z()], "distance": o["distance"], "elevation": o["elevation"],
                "azimuth": o["azimuth"], "fov": o["fov"]}

    def restore_view(self, p: dict) -> None:
        self.setCameraPosition(pos=QVector3D(*p["center"]), distance=p["distance"], elevation=p["elevation"],
                               azimuth=p["azimuth"])
        self.opts["fov"] = p.get("fov", self.opts["fov"])
        self.update()

    # --- мышь ---

    def mousePressEvent(self, ev):
        self.setFocus()
        self._press = (ev.position(), time.monotonic())
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        pan = ev.buttons() == Qt.MouseButton.RightButton or (
            ev.buttons() == Qt.MouseButton.LeftButton and ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if pan:
            pos = ev.position()
            diff = pos - self.mousePos
            self.mousePos = pos
            self.pan(diff.x(), diff.y(), 0, relative="view-upright")
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._skip_release:
            self._skip_release = False
            return
        if self._press and ev.button() == Qt.MouseButton.LeftButton:
            pos, t0 = self._press
            moved = (ev.position() - pos).manhattanLength()
            if moved < 5 and time.monotonic() - t0 < 0.5 and not ev.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.picked.emit(ev.position().x(), ev.position().y())
        self._press = None

    def mouseDoubleClickEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._skip_release = True  # второй отпуск двойного клика не ставит цель заново
            self.activated.emit()

    def _pose(self, q):
        pts, jaw_tip = self.robot.skeleton(q)
        f = self.robot.frames(q)
        pivot = f["gripper"][:3, 3]
        return pts, np.array([pivot, jaw_tip]), f["ee"]

    def show_state(self, q: np.ndarray, ghost: np.ndarray | None) -> None:
        pts, jaw, ee = self._pose(q)
        self.links.setData(pos=pts)
        self.jaw.setData(pos=jaw)
        self.joints.setData(pos=pts[:-1])
        o, R = ee[:3, 3], ee[:3, :3]
        L = 0.04
        self.axes.setData(
            pos=np.array([o, o + R[:, 0] * L, o, o + R[:, 1] * L, o, o + R[:, 2] * L]),
            color=np.array([[1, 0.2, 0.2, 1]] * 2 + [[0.2, 1, 0.2, 1]] * 2 + [[0.3, 0.5, 1, 1]] * 2),
        )
        visible = ghost is not None
        for item in (self.ghost_links, self.ghost_jaw, self.ghost_joints):
            item.setVisible(visible)
        if visible:
            gp, gj, _ = self._pose(ghost)
            self.ghost_links.setData(pos=gp)
            self.ghost_jaw.setData(pos=gj)
            self.ghost_joints.setData(pos=gp[:-1])


class ClickLabel(QLabel):
    clicked = pyqtSignal(float, float)
    double_clicked = pyqtSignal()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(ev.position().x(), ev.position().y())

    def mouseDoubleClickEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()


class CameraPanel(QFrame):
    """Кадр камеры с контурами предметов. Клик по контуру = object_clicked, по остальному кадру = пиксель (u, v)
    кадра w×h (picked), двойной клик = ехать. role: "wrist" едет с гриппером, остальные неподвижны."""

    picked = pyqtSignal(float, float, int, int)
    object_clicked = pyqtSignal(object, QPoint)
    activated = pyqtSignal()

    def __init__(self, role: str, slot: int, log, parent=None):
        super().__init__(parent)
        self.slot, self.log, self.worker = slot, log, None
        self.index: int | None = None  # камера robotd; None = выбирают в списке
        self.factory_failed = ""  # последняя ошибка камеры: повтор в лог не пишем
        self.factory = Grabber  # окно подменяет на HttpGrabber, когда камеру держит robotd
        self.marker: tuple[float, float] | None = None  # точка цели в пикселях кадра
        self.scene: dict | None = None  # карта агента: контуры предметов и пометка камеры
        self.contours, self.selected = True, None
        self._frame_size = (0, 0)
        self._shown = (0, 0)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.title = QLabel()
        self.title.setMinimumWidth(1)
        self.combo = QComboBox()
        self.button = QPushButton("Старт")
        self.button.clicked.connect(self.toggle)
        self.button.setMaximumWidth(64)
        self.combo.setMinimumWidth(70)
        self.info = QLabel("—")
        self.info.setMinimumWidth(1)  # в узком окне обрезается надпись, а не камера
        self.view = ClickLabel("нет картинки")
        self.view.clicked.connect(self._clicked)
        self.view.double_clicked.connect(self.activated.emit)
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setMinimumSize(80, 45)
        self.view.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.view.setStyleSheet("background:#111; color:#777;")
        top = QHBoxLayout()
        for w in (self.title, self.combo, self.button, self.info):
            top.addWidget(w, 1 if w is self.info else 0)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(top)
        lay.addWidget(self.view, 1)
        self.note = QLabel(self.view)  # «темно, включите свет», «камеру сдвинули»: прямо на кадре, даже если кадра нет
        self.note.setWordWrap(True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.note.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.note.setStyleSheet(f"background:{AMBER}; color:#111; font-weight:bold; font-size:12px; padding:2px;")
        self.note.hide()
        self.set_role(role)
        self._seq = 0
        self.timer = QTimer(self, interval=33, timeout=self._poll)

    def set_role(self, role: str) -> None:
        self.role = role
        self.title.setText(f"<b>{html.escape(CAMERA_TITLES.get(role, role))}</b>")
        self.title.setToolTip(f"Камера {role}")

    def attach(self, index: int | None) -> None:
        """Камера robotd: список устройств не нужен, старт сразу. None = агент о камере знает, а кадров нет."""
        self.combo.hide()
        if index == self.index and self.worker:
            return
        self.stop()
        self.index, self.factory_failed = index, ""
        self.button.setVisible(index is not None)
        if index is not None:
            self.start()

    def show_scene(self, scene: dict | None, contours: bool, selected) -> None:
        self.scene, self.contours, self.selected = scene, contours, selected
        c = (scene or {}).get("cameras", {}).get(self.role)
        text = "" if c is None or c["ok"] and not c["note"] else c["note"] or "камера сдвинута, координатам по ней не верить"
        self.note.setText(text[:1].upper() + text[1:])
        self.note.setVisible(bool(text))
        self._place_note()

    def _place_note(self) -> None:
        w = self.view.width()
        self.note.setGeometry(0, 0, w, self.note.heightForWidth(w))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._place_note()

    def fill(self, cams: list[dict]) -> bool:
        """Список камер для прямого подключения. Встроенная FaceTime-камера видна, но выбрать ее нельзя."""
        self.combo.clear()
        mine = [c for c in cams if not c["builtin"]][self.slot:][:1]
        if not cams:
            for i in range(3):
                self.combo.addItem(f"индекс {i}", i)
        for c in cams:
            self.combo.addItem(f"{c['index']}: {c['name']}" + (" (встроенная, не открываем)" if c["builtin"] else ""), c["index"])
            if c["builtin"]:
                self.combo.model().item(self.combo.count() - 1).setEnabled(False)
        self.combo.setCurrentIndex(self.combo.findData(mine[0]["index"]) if mine else -1)
        return bool(mine)

    def toggle(self):
        self.stop() if self.worker else self.start()

    def start(self):
        index = self.combo.currentData() if self.index is None else self.index
        if index is None:
            self.log("Камера: выберите устройство")
            return
        self.worker = self.factory(int(index))
        self.worker.start()
        self._seq = 0
        self.timer.start()
        self.button.setText("Стоп")
        self.info.setText("…")

    def stop(self):
        if self.worker:
            self.worker.stop()
            self._poll()

    def _poll(self):
        """30 Гц: забрать последний кадр у потока камеры."""
        w = self.worker
        if w is None:
            return
        seq, frame = w.latest()
        if seq != self._seq and frame is not None:
            self._seq = seq
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, wd = rgb.shape[:2]
            self._frame_size = (wd, h)
            if self.marker is not None:
                c = (int(round(self.marker[0])), int(round(self.marker[1])))
                cv2.circle(rgb, c, max(6, wd // 60), (80, 255, 100), 2)
                cv2.drawMarker(rgb, c, (80, 255, 100), cv2.MARKER_CROSS, max(14, wd // 25), 1)
            img = QImage(rgb.data, wd, h, rgb.strides[0], QImage.Format.Format_RGB888)
            self._pix = QPixmap.fromImage(img)
            shown = self._pix.scaled(self.view.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation)
            self._shown = (shown.width(), shown.height())
            self._draw_objects(shown)
            self.view.setPixmap(shown)
            self.info.setText(f"{w.fps:.0f} FPS, {wd}×{h}")
        if not w.is_alive():
            if w.error:
                if w.error != self.factory_failed:
                    self.log(w.error)
                self.factory_failed = w.error
                self.info.setText(w.error)
                if self.index is not None:  # robotd перезапустили: кадры вернутся сами
                    QTimer.singleShot(2000, self._retry)
            self.worker = None
            self.timer.stop()
            self.button.setText("Старт")

    def _retry(self) -> None:
        if self.worker is None and self.index is not None:
            self.start()

    def _age(self) -> float:
        """Сколько секунд кадру, по которому посчитаны контуры."""
        c = self.scene["cameras"].get(self.role)
        return time.time() - (c["t"] if c else self.scene["t"])

    def _contours(self) -> list[tuple[dict, np.ndarray]]:
        if self.scene is None or not self.contours or self._age() > STALE_S + 2.0:
            return []
        return [(o, o["outlines"][self.role]) for o in self.scene["objects"] if self.role in o["outlines"]]

    def _draw_objects(self, pix: QPixmap) -> None:
        """Контуры агента: доли кадра → картинка уже в размере окна. Живое в зоне видно и без режима «Контуры»."""
        shapes = [(pts, color_of(o), self._caption(o), o["id"] == self.selected) for o, pts in self._contours()]
        if self.scene and self.role in self.scene["live_outlines"] and self._age() <= STALE_S + 2.0:
            shapes.append((self.scene["live_outlines"][self.role], QColor("#ff3b43"), self.scene["live"] or "живое", True))
        if not shapes:
            return
        stale = self._age() > STALE_S
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        taken: list[QRectF] = []
        font = p.font()
        font.setPixelSize(13 if pix.width() > 300 else 10)
        p.setFont(font)
        m = p.fontMetrics()
        for pts, color, text, bold in shapes:
            if m.horizontalAdvance(text) + 8 > pix.width():
                text = text.split(",")[0]  # место в мм есть на карте и в меню
            poly = QPolygonF([QPointF(x * pix.width(), y * pix.height()) for x, y in pts])
            p.setPen(QPen(color, 4 if bold else 2, Qt.PenStyle.DashLine if stale else Qt.PenStyle.SolidLine))
            p.drawPolygon(poly)
            box, tw, th = poly.boundingRect(), m.horizontalAdvance(text) + 8, m.height() + 2
            tag = place_tag(QRectF(min(max(box.left(), 0), max(pix.width() - tw, 0)),
                                   box.top() - th if box.top() >= th else min(box.bottom(), pix.height() - th), tw, th), taken)
            p.fillRect(tag, color)
            p.setPen(QColor("#111"))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)
        p.end()

    @staticmethod
    def _caption(o: dict) -> str:
        score = "" if o["score"] is None else f" {o['score']:.2f}"
        return f"{o['text']}{score}, {o['xyz'][0] * 1000:.0f} {o['xyz'][1] * 1000:.0f} мм"

    def _clicked(self, x: float, y: float) -> None:
        """Клик по QLabel → пиксель кадра (картинка вписана по центру с сохранением пропорций)."""
        (fw, fh), (sw, sh) = self._frame_size, self._shown
        if not (fw and sw):
            return
        ox, oy = (self.view.width() - sw) / 2, (self.view.height() - sh) / 2
        u, v = (x - ox) * fw / sw, (y - oy) * fh / sh
        if 0 <= u < fw and 0 <= v < fh:
            i = hit([(o["id"], pts * (fw, fh)) for o, pts in self._contours()], u, v)
            if i is None:
                self.picked.emit(u, v, fw, fh)
            else:
                self.object_clicked.emit(i, QCursor.pos())


class CameraGrid(QWidget):
    """Любое число камер плиткой: столбцов столько, чтобы картинки были крупнее."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(340, 130)
        self.grid = QGridLayout(self)
        self.grid.setSizeConstraint(QGridLayout.SizeConstraint.SetNoConstraint)  # много камер не раздвигают окно
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.panels: list[CameraPanel] = []
        self.columns = 0

    def set_panels(self, panels: list[CameraPanel]) -> None:
        for c in self.panels:
            self.grid.removeWidget(c)
        self.panels, self.columns = panels, 0
        self._arrange()

    def _arrange(self) -> None:
        n, w, h = max(len(self.panels), 1), self.width(), self.height()
        best = max(range(1, n + 1), key=lambda c: min(w / c, max(h / math.ceil(n / c) - 40, 1) * 16 / 9))
        if best == self.columns:
            return
        self.columns = best
        for i, c in enumerate(self.panels):
            self.grid.addWidget(c, i // best, i % best)
        for i in range(self.grid.columnCount()):
            self.grid.setColumnStretch(i, int(i < best))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._arrange()


class MainWindow(QMainWindow):
    def __init__(self, mode: int = 0, robotd_url: str = URL, udp_port: int = UDP[1], agent_port: int = AGENT_PORT,
                 agent_script=SCRIPT):
        super().__init__()
        self.setWindowTitle("SO-101: управление рукой")
        self.robotd_url, self.udp = robotd_url, (UDP[0], udp_port)
        self.agent = AgentClient(agent_port, ["--robotd", robotd_url, "--udp-port", str(udp_port)], agent_script, self)
        self.agent_cmd: tuple[str, list[float] | None, float] | None = None  # (команда, место предмета, срок): ждет, пока включится момент
        self.robot = Robot()
        self.jmap = JointMap.load()
        self.urdf_limits = Limits(*self.jmap.motor_limits(self.robot))
        self.driver = None
        self.teleop: Teleop | None = None  # в окне только для sim и прямого подключения; с robotd teleop живет там
        self.state: RobotState | None = None
        self.limits_shown = None
        self.camera_model = WristCamera.load(self.robot, self.jmap)
        self.settings = QSettings("SO101", "Control")
        self.keys: set[int] = set()
        self.v_sent = np.zeros(5)
        self.pending = None  # (точка цели EE, task-вектор цели) после клика
        self.bridge = Bridge()
        self.bridge.state.connect(self._on_state)
        self.bridge.log.connect(self.log)
        self.bridge.diag.connect(self._on_diag)

        self.view = ArmView(self.robot)
        self.view.picked.connect(self.pick_in_view)
        self.view.activated.connect(self.execute_goal)
        self.log_box = QPlainTextEdit(readOnly=True)
        self.log_box.setMaximumBlockCount(2000)
        self.map = SceneMap()
        self.map.clicked.connect(self._object_menu)
        self.agent_map = JointMap.load(HERE / "config" / "joint_map_agent.json")  # нули, с которыми агент считает места
        self.selected = None  # номер предмета: подсвечен на карте, в 3D и на кадрах
        self.menu: QMenu | None = None
        self.cams: list[CameraPanel] = []
        self.robotd_cams: list[dict] = []  # камеры, открытые в robotd
        self.cam_grid = CameraGrid()

        bottom = QSplitter(Qt.Orientation.Horizontal)
        bottom.addWidget(self._camera_panel())
        bottom.addWidget(self.log_box)
        bottom.setSizes([660, 420])
        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self._view_panel())
        left.addWidget(bottom)
        left.setSizes([560, 260])

        tabs = QTabWidget()
        tabs.addTab(self._control_panel(), "Управление")
        tabs.addTab(self._diag_panel(), "Диагностика")
        self.tabs = tabs
        self.agent_panel = AgentPanel(self.agent)
        self.agent_panel.submitted.connect(self.run_command)
        self.agent_panel.stop_clicked.connect(self.stop)
        self.agent.stop_robot.connect(self._hold)
        self.agent.log.connect(self.log)
        self.agent.scene_changed.connect(self._show_scene)
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.agent_panel)
        right.addWidget(tabs)
        right.setCollapsible(0, False)
        right.setSizes([330, 500])
        main = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(left)
        main.addWidget(right)
        main.setSizes([900, 470])

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self._toolbar())
        lay.addWidget(main, 1)
        self.setCentralWidget(central)
        self.status = QLabel()
        self.statusBar().addWidget(self.status, 1)
        for b in self.findChildren(QPushButton):  # пробел не должен «нажимать» кнопку в фокусе
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.timer = QTimer(self, interval=33, timeout=self._refresh)
        self.timer.start()
        self.teleop_timer = QTimer(self, interval=16, timeout=self._teleop_tick)  # 60 Гц, пока держат клавиши
        self.teleop_timer.start()
        self.refresh_ports()
        self.mode.setCurrentIndex(mode)
        self._update_buttons()
        saved = self.settings.value("view")
        if saved:
            try:
                self.view.restore_view(json.loads(saved))
            except (ValueError, KeyError, TypeError):
                pass
        self.connect_robot()  # подключение только читает, ничего не двигается
        if not self.robotd_mode:  # с robotd камеры уже открыл connect_robot
            self.refresh_cameras(autostart=True)
        self._show_scene()
        self.view.setFocus()

    # --- построение UI ---

    def _toolbar(self) -> QWidget:
        bar = QWidget()
        self.bar = QBoxLayout(QBoxLayout.Direction.LeftToRight, bar)  # в узком окне две строки, см. resizeEvent
        self.bar.setContentsMargins(0, 0, 0, 0)
        self.mode = QComboBox()
        self.mode.addItems(["Симуляция", "Робот (Feetech)", "robotd (общий с Claude)"])
        self.mode.currentIndexChanged.connect(self._update_buttons)
        self.port = QComboBox(editable=True)
        self.port.setMinimumWidth(230)
        self.port_refresh = QPushButton("⟳", clicked=self.refresh_ports)
        self.btn_connect = QPushButton("Подключить", clicked=self.connect_robot)
        self.btn_disconnect = QPushButton("Отключить", clicked=self.disconnect_robot)
        self.btn_torque_on = QPushButton("Включить момент", clicked=self.torque_on)
        self.btn_torque_off = QPushButton("Отключить момент", clicked=self.torque_off)
        self.btn_stop = QPushButton("СТОП (Esc)", clicked=lambda: self.stop())
        self.btn_stop.setStyleSheet("QPushButton{background:#b3261e;color:white;font-weight:bold;padding:4px 14px;}")
        self.speed = QDoubleSpinBox(minimum=2, maximum=60, value=20, singleStep=5, suffix=" °/с", decimals=0)
        self.speed.valueChanged.connect(self._send_speed)
        self.torque_label = QLabel()
        groups = ((QLabel("Режим:"), self.mode, QLabel("Порт:"), self.port, self.port_refresh, self.btn_connect,
                   self.btn_disconnect),
                  (self.btn_torque_on, self.btn_torque_off, self.torque_label, self._sep(), self.btn_stop, self._sep(),
                   QLabel("Скорость:"), self.speed))
        for group in groups:
            h = QHBoxLayout()
            for w in group:
                h.addWidget(w)
            h.addStretch()
            self.bar.addLayout(h)
        self.bar.addStretch()
        self.bar_width = bar.sizeHint().width()
        bar.setMinimumWidth(max(self.bar.itemAt(i).sizeHint().width() for i in range(2)))
        return bar

    def resizeEvent(self, ev):
        wide = self.centralWidget().width() > self.bar_width + 20
        self.bar.setDirection(QBoxLayout.Direction.LeftToRight if wide else QBoxLayout.Direction.TopToBottom)
        super().resizeEvent(ev)

    def _view_panel(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Вид:"))
        for name in VIEWS:
            bar.addWidget(QPushButton(name, clicked=lambda _, n=name: self.view.set_view(n)))
        bar.addWidget(QPushButton("Сохранить вид", clicked=self.save_view))
        bar.addStretch()
        self.latency_label = QLabel("задержка: —")
        self.latency_label.setToolTip("От нажатия клавиши: команда дошла до драйвера, записана в моторы, рука поехала")
        self.latency_label.setMinimumWidth(1)
        bar.addWidget(self.latency_label)
        v.addLayout(bar)
        both = QSplitter(Qt.Orientation.Horizontal)
        both.addWidget(self.map)
        both.addWidget(self.view)
        both.setSizes([360, 540])
        both.setChildrenCollapsible(False)
        v.addWidget(both, 1)
        help_ = QLabel(f"<small>{KEYS_HELP}. Клик по предмету = меню, рука стоит, пока не выбран пункт. "
                       f"Клик мимо предмета по 3D или кадру гриппера = цель, двойной клик или Enter = ехать. "
                       f"Мышь: левая = вращать, правая или Shift = сдвиг, колесо = зум.</small>")
        help_.setWordWrap(True)
        v.addWidget(help_)
        return w

    def _camera_panel(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        self.btn_contours = QPushButton("Контуры", checkable=True, checked=True)
        self.btn_contours.setToolTip("Что агент видит на кадрах: контур, имя, уверенность, место в мм")
        self.btn_contours.setStyleSheet("QPushButton{padding:3px 12px;} QPushButton:checked{background:#3d7bfd;color:white;}")
        self.btn_contours.toggled.connect(self._show_scene)
        self.live_label = QLabel()
        bar = QHBoxLayout()
        bar.addWidget(self.btn_contours)
        bar.addWidget(self.live_label)
        bar.addStretch()
        v.addLayout(bar)
        v.addWidget(self.cam_grid, 1)
        return w

    def save_view(self):
        self.settings.setValue("view", json.dumps(self.view.view_params()))
        self.log("Вид 3D сохранен, откроется при следующем запуске")

    @staticmethod
    def _sep():
        s = QFrame()
        s.setFrameShape(QFrame.Shape.VLine)
        return s

    def _control_panel(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        tele = QGroupBox("Клавиатура и цель кликом")
        g = QGridLayout(tele)
        self.tele_mm = QDoubleSpinBox(minimum=10, maximum=200, value=80, singleStep=10, suffix=" мм/с", decimals=0)
        self.tele_deg = QDoubleSpinBox(minimum=5, maximum=90, value=45, singleStep=5, suffix=" °/с", decimals=0)
        g.addWidget(QLabel("Скорость клавиш:"), 0, 0)
        g.addWidget(self.tele_mm, 0, 1)
        g.addWidget(self.tele_deg, 0, 2)
        self.goal_plane = QComboBox()
        self.goal_plane.addItems(["стол + высота", "плоскость EE (z как сейчас)"])
        self.goal_hover = QDoubleSpinBox(minimum=0, maximum=250, value=40, singleStep=5, suffix=" мм над столом", decimals=0)
        self.table_z = QDoubleSpinBox(minimum=-60, maximum=60, value=-15, singleStep=5, suffix=" мм", decimals=0)
        self.table_z.setToolTip("Высота стола в осях URDF: рука в позе покоя лежит около z = −16 мм")
        self.goal_down = QCheckBox("гриппер вниз (pitch 90°)")
        self.goal_down.setChecked(True)
        g.addWidget(QLabel("Цель на:"), 1, 0)
        g.addWidget(self.goal_plane, 1, 1, 1, 2)
        g.addWidget(QLabel("Стол z:"), 2, 0)
        g.addWidget(self.table_z, 2, 1)
        g.addWidget(self.goal_hover, 2, 2)
        g.addWidget(self.goal_down, 3, 0, 1, 2)
        g.addWidget(QPushButton("Ехать (Enter)", clicked=self.execute_goal), 4, 1)
        g.addWidget(QPushButton("Сбросить цель", clicked=self.clear_goal), 4, 2)
        self.goal_label = QLabel("<small>Цель: кликните по 3D-сцене или по кадру камеры гриппера</small>")
        self.goal_label.setWordWrap(True)
        g.addWidget(self.goal_label, 5, 0, 1, 3)
        cam_note = QLabel("<small>Клик по кадру: модель камеры приближенная (FOV и смещение не откалиброваны, "
                          "config/wrist_camera.json), ошибка до нескольких сантиметров.</small>")
        cam_note.setWordWrap(True)
        g.addWidget(cam_note, 6, 0, 1, 3)
        v.addWidget(tele)

        joints = QGroupBox("Суставы")
        g = QGridLayout(joints)
        steps = QHBoxLayout()
        steps.addWidget(QLabel("Шаг:"))
        self.step_group = QButtonGroup(self)
        for s in (1, 5, 10):
            rb = QRadioButton(f"{s}")
            rb.setChecked(s == 5)
            self.step_group.addButton(rb, s)
            steps.addWidget(rb)
        steps.addWidget(QLabel("° / %"))
        steps.addStretch()
        g.addLayout(steps, 0, 0, 1, 6)
        for c, t in enumerate(["", "Сейчас", "Цель", "", "", "Лимиты"]):
            g.addWidget(QLabel(f"<small>{t}</small>"), 1, c)
        self.rows = []
        for i, name in enumerate(JOINTS):
            r = 2 + 2 * i
            present, target, lim = QLabel("—"), QLabel("—"), QLabel("")
            present.setMinimumWidth(56)
            target.setStyleSheet("color:#7fb6ff")
            minus = QPushButton("−", clicked=lambda _, i=i: self.jog_joint(i, -1))
            plus = QPushButton("+", clicked=lambda _, i=i: self.jog_joint(i, +1))
            for b in (minus, plus):
                b.setFixedWidth(34)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.valueChanged.connect(lambda val, i=i: self._slider_moved(i, val))
            g.addWidget(QLabel(LABELS[name]), r, 0)
            g.addWidget(present, r, 1)
            g.addWidget(target, r, 2)
            g.addWidget(minus, r, 3)
            g.addWidget(plus, r, 4)
            g.addWidget(lim, r, 5)
            g.addWidget(slider, r + 1, 0, 1, 6)
            self.rows.append(dict(present=present, target=target, slider=slider, limits=lim))
        v.addWidget(joints)

        grip = QGroupBox("Гриппер")
        h = QHBoxLayout(grip)
        h.addWidget(QPushButton("Открыть", clicked=lambda: self.set_gripper(None, open_=True)))
        h.addWidget(QPushButton("Закрыть", clicked=lambda: self.set_gripper(None, open_=False)))
        h.addWidget(QPushButton("− шаг", clicked=lambda: self.jog_joint(5, -1)))
        h.addWidget(QPushButton("+ шаг", clicked=lambda: self.jog_joint(5, +1)))
        v.addWidget(grip)

        cart = QGroupBox("Декартово (IK по 5 суставам, оси базы)")
        g = QGridLayout(cart)
        self.cart_mm = QDoubleSpinBox(minimum=1, maximum=20, value=5, suffix=" мм", decimals=0)
        self.cart_deg = QDoubleSpinBox(minimum=1, maximum=15, value=5, suffix=" °", decimals=0)
        g.addWidget(QLabel("Шаг:"), 0, 0)
        g.addWidget(self.cart_mm, 0, 1)
        g.addWidget(self.cart_deg, 0, 2)
        for r, (axis, label) in enumerate([(0, "X"), (1, "Y"), (2, "Z"), (3, "Pitch")], start=1):
            g.addWidget(QLabel(label), r, 0)
            g.addWidget(QPushButton(f"{label} −", clicked=lambda _, a=axis: self.jog_cartesian(a, -1)), r, 1)
            g.addWidget(QPushButton(f"{label} +", clicked=lambda _, a=axis: self.jog_cartesian(a, +1)), r, 2)
        self.ee_label = QLabel("—")
        self.ee_label.setTextFormat(Qt.TextFormat.RichText)
        g.addWidget(self.ee_label, 5, 0, 1, 3)
        v.addWidget(cart)
        v.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(w)
        return scroll

    def _diag_panel(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.diag_msg = QLabel("Нет данных")
        self.diag_msg.setWordWrap(True)
        self.diag_table = QTableWidget(6, len(DIAGNOSTIC_KEYS))
        self.diag_table.setHorizontalHeaderLabels([c[1] for c in DIAGNOSTIC_KEYS])
        self.diag_table.verticalHeader().setVisible(False)
        self.diag_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        v.addWidget(self.diag_msg)
        v.addWidget(self.diag_table, 1)
        cams = QPushButton("Обновить список камер", clicked=lambda: self.refresh_cameras(False))
        v.addWidget(cams)
        return w

    # --- лог и статус ---

    def log(self, msg: str) -> None:
        self.log_box.appendPlainText(f"{datetime.now():%H:%M:%S}  {msg}")

    def refresh_ports(self):
        ports = find_ports()
        current = self.port.currentText()
        self.port.clear()
        self.port.addItems(ports)
        if current:
            self.port.setCurrentText(current)
        self.log("Порты: " + (", ".join(ports) if ports else "робот не найден (нет /dev/tty.usbmodem*)"))

    @property
    def robotd_mode(self) -> bool:
        return self.mode.currentIndex() == 2

    @property
    def wrist(self) -> CameraPanel | None:
        return next((c for c in self.cams if c.role == "wrist"), None)

    def refresh_cameras(self, autostart: bool):
        if self.robotd_mode:  # камеры держит robotd, он и знает, какие открыты
            try:
                with urllib.request.urlopen(self.robotd_url + "/cameras", timeout=1.0) as r:
                    d = json.loads(r.read())
                opened = {int(i) for i in d["opened"]}
                self.robotd_cams = [c for c in d["cameras"] if c["index"] in opened]
                missing = opened - {c["index"] for c in self.robotd_cams}
                self.robotd_cams += [{"index": i, "name": f"камера {i}", "builtin": False} for i in sorted(missing)]
            except (OSError, ValueError, KeyError, TypeError):
                self.log("robotd не отдал список камер")
            cams = self.robotd_cams
            self._sync_cameras(restart=True)
        else:
            cams = list_cameras()
            extra = [c["name"] for c in cams if not c["builtin"]][2:]
            self._set_cameras(["wrist", "scene", *extra], None)
            for panel in self.cams:
                panel.stop()
                if panel.fill(cams) and autostart:
                    panel.start()
        names = ", ".join(f"{c['index']}={c['name']}" for c in cams) or "не удалось получить список"
        self.log(f"Камеры: {names}")

    def _sync_cameras(self, restart: bool = False) -> None:
        """Камеры robotd: роли называет агент, пока его нет, встроенная = scene, первая внешняя = wrist."""
        known = self.agent.scene["cameras"] if self.agent.scene else {}
        guess = {"scene" if c["builtin"] else "wrist": c["index"] for c in reversed(self.robotd_cams)}
        want = [(role, guess.get(role) if c["index"] is None else c["index"]) for role, c in known.items()]
        roles, used = set(known), {i for _, i in want}
        for c in sorted(self.robotd_cams, key=lambda c: c["builtin"]):
            if c["index"] not in used:
                role = "scene" if c["builtin"] else "wrist"
                role = role if role not in roles else f"{c['name']} ({c['index']})"
                roles.add(role)
                want.append((role, c["index"]))
        want.sort(key=lambda w: w[0] != "wrist")
        want = want or [("wrist", None)]
        if restart or want != [(c.role, c.index) for c in self.cams]:
            self._set_cameras([r for r, _ in want], [i for _, i in want])

    def _set_cameras(self, roles: list[str], indices: list[int | None] | None) -> None:
        """Панели под роли; камера, которая уже показывается, не перезапускается. indices=None: выбор в списке."""
        old = {c.index: c for c in self.cams} if indices is not None else {}
        panels = []
        for slot, role in enumerate(roles):
            c = old.pop(indices[slot], None) if indices is not None else None
            if c is None:
                c = CameraPanel(role, slot, self.log)
                c.factory = self._camera_factory
                c.picked.connect(lambda u, v, w, h, c=c: c.role == "wrist" and self.pick_in_camera(u, v, w, h))
                c.object_clicked.connect(self._object_menu)
                c.activated.connect(lambda c=c: c.role == "wrist" and self.execute_goal())
                c.button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            c.set_role(role)
            panels.append(c)
        for c in self.cams:
            if c not in panels:
                c.stop()
                c.hide()
                c.deleteLater()
        self.cams = panels
        self.cam_grid.set_panels(panels)
        if indices is not None:
            for c, i in zip(panels, indices):
                c.attach(i)

    def _update_buttons(self):
        connected = bool(self.state and self.state.connected and self.driver and self.driver.running)
        busy = bool(self.driver and self.driver.running)
        real = self.mode.currentIndex() == 1
        self.mode.setEnabled(not busy)
        self.port.setEnabled(real and not busy)
        self.port_refresh.setEnabled(real and not busy)
        self.btn_connect.setEnabled(not busy)
        self.btn_disconnect.setEnabled(busy)
        torque = bool(connected and self.state.torque_on)
        self.btn_torque_on.setEnabled(connected and not torque)
        self.btn_torque_off.setEnabled(connected and bool(self.state.torque.any()))
        self.torque_label.setText(
            "<b style='color:#e5484d'>момент ВКЛ</b>" if torque else
            ("<b style='color:#f5a524'>момент частично</b>" if connected and self.state.torque.any() else "момент выкл")
        )

    # --- подключение ---

    def connect_robot(self):
        if self.driver and self.driver.running:
            return
        cb = dict(on_state=self.bridge.state.emit, on_log=self.bridge.log.emit, on_diag=self.bridge.diag.emit)
        if self.mode.currentIndex() == 0:
            self.driver = SimDriver(self.urdf_limits, **cb)
        elif self.mode.currentIndex() == 2:  # порт держит robotd, окно только клиент
            self.driver = self._remote(cb)
        else:
            port = self.port.currentText().strip()
            if not port:
                self.log("Порт не выбран: подключите робота и нажмите ⟳")
                return
            if robotd_alive(self.robotd_url):
                self.log("Порт робота держит robotd: подключаюсь через него (режим «robotd»)")
                self.mode.setCurrentIndex(2)
                self.driver = self._remote(cb)
            else:
                self.log(f"Подключение к {port}: только чтение (ping, калибровка из EEPROM, позиции)")
                self.driver = FeetechDriver(port, self.urdf_limits, **cb)
        self.limits_shown = None
        self.driver.start()
        if self.driver.mode != "remote":  # скорость robotd задает тот, кто им управляет
            self.agent.shutdown()  # иначе агент остался бы с рукой, которую окно больше не видит
            self._send_speed()
            self.teleop = Teleop(self.driver, self.robot, self.jmap, on_log=self.bridge.log.emit)
            self.teleop.start()
        self._update_buttons()

    def _remote(self, cb: dict) -> RemoteDriver:
        self.agent.enable()  # агент двигает руку только через robotd, в других режимах он не нужен
        self.refresh_cameras(autostart=True)
        return RemoteDriver(self.robotd_url, self.udp, **cb)

    def _ask_hold_or_release(self) -> bool | None:
        """True = отпустить, False = удерживать, None = отмена. Спрашиваем, только если есть что решать."""
        s = self.state
        if not (self.driver and self.driver.running and s and s.connected and s.torque.any()):
            return False
        if self.driver.mode != "real":  # sim не жалко, robotd при отключении окна продолжает держать робота
            return False
        box = QMessageBox(self)
        box.setWindowTitle("Момент включен")
        box.setText("Момент включен. Что сделать при отключении?")
        box.setInformativeText("«Удерживать»: моторы продолжат держать позу. «Отпустить»: рука упадет под своим весом, поддержите ее.")
        hold = box.addButton("Удерживать", QMessageBox.ButtonRole.AcceptRole)
        release = box.addButton("Отпустить (рука упадет)", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(hold)
        box.exec()
        if box.clickedButton() is hold:
            return False
        if box.clickedButton() is release:
            return True
        return None

    def disconnect_robot(self) -> bool:
        release = self._ask_hold_or_release()
        if release is None:
            return False
        if self.agent_owns:
            self.stop()
        self.keys.clear()
        if self.teleop:
            self.teleop.stop()
            self.teleop = None
        if self.driver:
            self.driver.close(release=release)
        self._update_buttons()
        return True

    # --- команды ---

    @property
    def agent_owns(self) -> bool:
        """Рукой управляет агент или вот-вот начнет."""
        return self.agent.active or self.agent_cmd is not None

    def _manual(self) -> bool:
        """Можно ли двигать рукой вручную. Во время задачи первое действие только отменяет ее: хозяин один."""
        if not self.agent_owns:
            return True
        if not self.agent.cancelling:
            self.stop("ручное управление, повторите действие")
        return False

    def _ready(self) -> bool:
        return self._manual() and self._powered()

    def _powered(self) -> bool:
        """Робот на связи и момент включен; если выключен, спросить."""
        s = self.state
        if not (self.driver and self.driver.running and s and s.connected):
            self.log(self._no_link())
            return False
        if not s.torque_on:
            ok = QMessageBox.question(
                self, "Момент выключен",
                "Моторы без момента, рука не двигается. Включить момент? Рука сначала замрет в текущей позе, "
                "потом выполнит команду.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if ok != QMessageBox.StandardButton.Yes:
                return False
            self.driver.enable_torque()  # очередь драйвера: сначала момент, потом команда
        return True

    def _no_link(self) -> str:
        """Почему рука не отвечает: питание и кабель пользователь проверит сам, robotd надо запустить."""
        s = self.state
        if s is not None and s.error.startswith(LINK_LOST):
            return f"{LINK_LOST}. Проверьте питание руки и кабель USB"
        return "Робот не подключен"

    def _send_speed(self):
        if self.driver:
            v = self.speed.value()
            self.driver.set_speed(v, v * 2)

    def torque_on(self):
        if self.driver:
            self.driver.enable_torque()

    def torque_off(self):
        if not self.driver:
            return
        self._manual()
        if self.driver.mode in ("real", "remote"):
            ok = QMessageBox.warning(
                self, "Отключить момент",
                "Рука упадет под своим весом. Поддержите ее рукой. Отключить момент?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if ok != QMessageBox.StandardButton.Yes:
                return
        self.driver.disable_torque()

    def stop(self, why: str = "СТОП"):
        """Рука останавливается через robotd сразу, agentd узнает об отмене параллельно и может не ответить."""
        self._hold()
        if self.agent_owns:
            self.agent_cmd = None
            done = self.agent.phase == "celebrate"  # работа сделана и проверена, прервали только радость
            self.agent_panel.say("Задание выполнено, радость прервана" if done else f"Отменено: {why}", AMBER)
        self.agent.cancel()

    def _hold(self):
        self.keys.clear()
        self.v_sent = np.zeros(5)
        if self.teleop:
            self.teleop.command(np.zeros(5))
        if self.driver and (self.driver.running or self.driver.mode == "remote"):  # robotd слышит СТОП и без UDP
            self.driver.hold()

    # --- команды текстом ---

    def run_command(self, text: str, at: list[float] | None = None) -> None:
        """Команда из панели. Отказ всегда с причиной, текст при отказе остается в поле."""
        if is_stop(text):
            self.stop()
            self.agent_panel.edit.clear()
            return
        say = self.agent_panel.say
        if self.agent.conn != "ready":
            say({"off": "Команды текстом работают через robotd: запустите его и выберите режим «robotd» вверху слева",
                 "starting": "Агент еще запускается, повторите через несколько секунд",
                 "loading": "Агент еще загружает модели, повторите через несколько секунд",
                 }.get(self.agent.conn, "Агент не работает, нажмите «Перезапустить»"))
        elif self.agent.cancelling:
            say("Прошлая задача еще останавливается, повторите через секунду")
        elif not (self.driver and self.driver.running and self.state and self.state.connected):
            say(self._no_link())
        elif not self._powered():
            say("Момент выключен, команда не отправлена")
        else:
            self.keys.clear()
            self._teleop_tick()
            self.agent_panel.accepted(text, at)
            self.agent_cmd = (text, at, time.monotonic() + 3.0)
            self._send_agent_cmd()

    def _send_agent_cmd(self) -> None:
        """Отправить команду, когда robotd подтвердит момент: иначе агент увидит его выключенным и откажется."""
        if self.agent_cmd is None:
            return
        text, at, deadline = self.agent_cmd
        if self.state and self.state.connected and self.state.torque_on:
            self.agent_cmd = None
            self.agent.command(text, at)
        elif time.monotonic() > deadline:
            self.agent_cmd = None
            self.agent_panel.say("Момент не включился, команда не отправлена")

    # --- карта предметов ---

    def _show_scene(self) -> None:
        """Карта, 3D и контуры на кадрах показывают одно и то же: последний ответ /scene."""
        scene = self.agent.scene
        if scene is None or all(o["id"] != self.selected for o in scene["objects"]):
            self.selected = None
        if self.robotd_mode and scene is not None:
            self._sync_cameras()
        for c in self.cams:
            c.show_scene(scene, self.btn_contours.isChecked(), self.selected)
        text, color = self.map.live = live_text(self.agent.live, scene["live"] if scene else None)
        self.live_label.setText(text)
        self.live_label.setStyleSheet(f"background:{color}; color:#111; font-weight:bold; font-size:15px; padding:2px 10px;")
        self.live_label.setVisible(bool(text))
        self.map.scene, self.map.selected = scene, self.selected

    def _refresh_map(self, present: np.ndarray) -> None:
        conn = self.agent.conn
        self.map.hint = "" if self.agent.scene else {
            "off": "Карта предметов работает в режиме «robotd»", "lost": "Агент не работает, карты нет",
            "ready": "Агент не отдает карту предметов"}.get(conn, "Карта появится, когда агент загрузит модели")
        q = self.agent_map.to_urdf(present)
        pts, jaw = self.robot.skeleton(q)
        self.map.arm, self.map.jaw, self.map.heading = pts[:, :2], jaw[:2], self.robot.frames(q)["ee"][:2, 2]
        self.map.goal = self.agent.goal
        self.map.update()
        self.view.show_scene(self.agent.scene, self.agent.goal, self.selected)

    def _select(self, i) -> None:
        self.selected = i
        self._show_scene()

    def _object_menu(self, i, where: QPoint) -> None:
        """Щелчок по предмету: подсветить и предложить, что с ним сделать. Рука стоит, пока не выбран пункт."""
        self._select(i)
        scene = self.agent.scene
        o = next((o for o in scene["objects"] if o["id"] == i), None) if scene else None
        if o is None:
            return
        self.keys.clear()  # отпускание клавиши уйдет в меню
        self._teleop_tick()
        self.clear_goal()  # иначе второй щелчок по предмету или Enter поехали бы к прошлой цели
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay)  # щелчок мимо меню только закрывает его
        title = menu.addAction(describe(o).split("\n")[0])
        title.setEnabled(False)
        menu.addSeparator()
        at = o["xyz"][:2]

        def add(to: QMenu, label: str, phrase: str | None) -> None:
            a = to.addAction(label)
            a.setEnabled(phrase is not None)
            a.triggered.connect(lambda: self.agent_panel.send(phrase, at))

        for label, what in menu_phrases(o, scene["objects"]):
            if isinstance(what, list):
                sub = menu.addMenu(label)
                for name, phrase in what:
                    add(sub, name, phrase)
            else:
                add(menu, label, what)
        self.menu = menu
        menu.destroyed.connect(lambda: self.menu is menu and setattr(self, "menu", None))
        menu.popup(where)

    # --- teleop с клавиатуры ---

    def _camera_factory(self, index: int):
        return HttpGrabber(index, self.robotd_url) if self.mode.currentIndex() == 2 else Grabber(index)

    def _send_teleop(self, v, grip=None, t_key=None) -> None:
        if self.driver and self.driver.mode == "remote":
            self.driver.teleop(v, grip, t_key)
        elif self.teleop:
            self.teleop.command(v, grip, t_key)

    def _key_velocity(self) -> np.ndarray:
        v = np.zeros(5)
        for k in self.keys:
            axis, sign = TELEOP_KEYS[k]
            v[axis] += sign * (self.tele_mm.value() if axis < 3 else self.tele_deg.value())
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            v *= 0.25  # точно
        return v

    def _teleop_tick(self, t_key: float | None = None) -> None:
        """60 Гц и сразу при нажатии/отпускании: текущая скорость из зажатых клавиш → teleop."""
        v = self._key_velocity()
        if np.any(v) or np.any(self.v_sent):
            self._send_teleop(v, None, t_key if np.any(v) else None)
        self.v_sent = v

    def toggle_gripper(self) -> None:
        if not self._ready():
            self.keys.clear()
            return
        lim, s = self.state.limits, self.state
        mid = (lim.lower[5] + lim.upper[5]) / 2
        grip = lim.lower[5] if s.target[5] > mid else lim.upper[5]
        self.log(f"Гриппер: {'закрыть' if grip < mid else 'открыть'}")
        self._send_teleop(self.v_sent, grip, time.time())

    def _text_focus(self) -> bool:
        w = QApplication.focusWidget()
        return isinstance(w, (QAbstractSpinBox, QLineEdit))

    def _key_event(self, ev) -> bool:
        """Клавиши управления. True = событие съедено (кнопки и 3D-вид его не получат)."""
        key, press = ev.key(), ev.type() == QEvent.Type.KeyPress
        if key == Qt.Key.Key_Escape:
            if press and not ev.isAutoRepeat():
                self.stop()
                if not self.agent_panel.edit.hasFocus():  # иначе недописанная команда превратится в движения
                    self.view.setFocus()
            return True
        if self._text_focus():
            return False  # в полях ввода клавиши для текста
        if key == Qt.Key.Key_Space:
            if press and not ev.isAutoRepeat():
                self.toggle_gripper()
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if press and not ev.isAutoRepeat():
                self.execute_goal()
            return True
        if key not in TELEOP_KEYS:
            return False
        if ev.isAutoRepeat():
            return True
        if press:
            if key not in self.keys:
                was_still = not self.keys
                st = self.state
                if was_still and not self._manual():
                    return True  # задача отменена; клавишу нажимают заново
                if was_still and not (self.driver and self.driver.running and st and st.connected and st.torque_on):
                    # Спросить про момент, но клавишу не засчитывать: ее отпускание уйдет в окно вопроса,
                    # и рука ехала бы без остановки. После ответа клавишу нажимают заново.
                    self.keys.clear()
                    self._ready()
                    return True
                self.keys.add(key)
                self._teleop_tick(time.time() if was_still else None)
        else:
            self.keys.discard(key)
            self._teleop_tick()
        return True

    # --- цель кликом ---

    def _goal_from_xy(self, x: float, y: float, source: str) -> None:
        s = self.state
        if s is None or not s.connected:
            self.log("Цель: робот не подключен")
            return
        cur = self.robot.task(self.jmap.to_urdf(s.target)[:5])
        if self.goal_plane.currentIndex() == 0:
            z = (self.table_z.value() + self.goal_hover.value()) / 1000.0
        else:
            z = cur[2]
        goal = np.array([x, y, z, math.radians(90) if self.goal_down.isChecked() else cur[3], cur[4]])
        self.pending = goal
        self._preview(source)

    def _preview(self, source: str = "") -> bool:
        """Проверить цель IK и путь, показать маркер и путь. True = можно ехать."""
        s, goal = self.state, self.pending
        if goal is None or s is None:
            return False
        t, msg = plan_cartesian(self.robot, self.jmap, s.target, s.limits, goal)
        ok, path = t is not None, None
        if ok:
            q1 = np.where(np.isnan(t), s.target, t)
            path = ee_path(self.robot, self.jmap, s.target, q1)
            floor = self.table_z.value() / 1000.0 - 0.005
            if path[:, 2].min() < floor:
                ok, msg = False, f"путь проходит ниже стола (z {path[:, 2].min() * 1000:.0f} мм)"
        self.view.show_goal(goal[:3], path, ok)
        if self.wrist and all(self.wrist._frame_size):
            self.wrist.marker = self.camera_model.point_to_pixel(
                s.present, [goal[0], goal[1], self.table_z.value() / 1000.0], *self.wrist._frame_size)
        where = f"X {goal[0] * 1000:.0f}, Y {goal[1] * 1000:.0f}, Z {goal[2] * 1000:.0f} мм" + (f" ({source})" if source else "")
        self.goal_label.setText(f"<small>Цель: {where}. " + ("Enter или двойной клик = ехать" if ok else
                                f"<span style='color:#e5484d'>нельзя: {msg}</span>") + "</small>")
        return ok

    def pick_in_view(self, x: float, y: float) -> None:
        i = self.view.object_at(x, y)
        if i is not None:
            self._object_menu(i, self.view.mapToGlobal(QPoint(int(x), int(y))))
            return
        self._select(None)
        self._manual()  # клик отменяет задачу агента, цель при этом ставится
        origin, d = self.view.ray(x, y)
        if self.goal_plane.currentIndex() == 0:
            z = (self.table_z.value() + self.goal_hover.value()) / 1000.0
        else:
            z = self.robot.task(self.jmap.to_urdf(self.state.target)[:5])[2] if self.state else 0.0
        p = ray_plane_z(origin, d, z)
        if p is None:
            self.log("Цель: луч не пересекает плоскость (смотрите на стол сверху)")
            return
        self._goal_from_xy(p[0], p[1], "3D")

    def pick_in_camera(self, u: float, v: float, w: int, h: int) -> None:
        self._select(None)
        self._manual()
        s = self.state
        if s is None or not s.connected:
            return
        p = self.camera_model.pixel_to_plane(s.present, u, v, w, h, self.table_z.value() / 1000.0)
        if p is None:
            self.log("Цель: этот пиксель не смотрит на стол")
            return
        self._goal_from_xy(p[0], p[1], "камера")

    def execute_goal(self) -> None:
        if self.pending is None:
            self.log("Цель не выбрана: кликните по сцене или кадру камеры")
            return
        if not self._preview():  # заново от текущей позы: рука могла сдвинуться после клика
            self.log("Цель недостижима, не еду")
            return
        if not self._ready():
            return
        s = self.state
        t, _ = plan_cartesian(self.robot, self.jmap, s.target, s.limits, self.pending)
        self.driver.set_target(t)
        g = self.pending
        self.log(f"Еду к цели X {g[0] * 1000:.0f} Y {g[1] * 1000:.0f} Z {g[2] * 1000:.0f} мм")
        self.clear_goal()

    def clear_goal(self) -> None:
        self.pending = None
        if self.wrist:
            self.wrist.marker = None
        self.view.show_goal(None, None, True)
        self.goal_label.setText("<small>Цель: кликните по 3D-сцене или по кадру камеры гриппера</small>")

    def jog_joint(self, i: int, sign: int):
        if self._ready():
            d = np.zeros(6)
            d[i] = sign * self.step_group.checkedId()
            self.driver.jog(d)

    def set_gripper(self, value, open_: bool):
        if self._ready():
            lim = self.state.limits
            t = np.full(6, np.nan)
            t[5] = lim.upper[5] if open_ else lim.lower[5]
            self.driver.set_target(t)

    def _slider_moved(self, i: int, val: int):
        if self.rows[i]["slider"].isSliderDown() and self.state and self.state.torque_on and self._manual():
            t = np.full(6, np.nan)
            t[i] = val / 10.0
            self.driver.set_target(t)

    def jog_cartesian(self, axis: int, sign: int):
        if not self._ready():
            return
        s = self.state
        goal = self.robot.task(self.jmap.to_urdf(s.target)[:5])
        if axis < 3:
            goal[axis] += sign * self.cart_mm.value() / 1000.0
        else:
            goal[3] += sign * math.radians(self.cart_deg.value())
        t, msg = plan_cartesian(self.robot, self.jmap, s.target, s.limits, goal)
        if t is None:
            self.log(msg + ", не выполняю")
            return
        self.driver.set_target(t)

    # --- состояние ---

    def _on_state(self, s: RobotState):
        if self.state is not None and s.connected and not self.state.connected:
            self.log("Связь с рукой восстановлена")
        if not s.connected and self.keys:  # зажатая клавиша не должна повести руку, когда связь вернется
            self.keys.clear()
            self._teleop_tick()
        self.state = s

    def _on_diag(self, d: Diagnostics):
        self.diag_msg.setText(f"<b>{d.port}</b>: {'OK' if d.ok else 'ОШИБКА'}, {d.message}")
        self.diag_table.clearContents()
        for r, row in enumerate(d.rows):
            for c, (key, _) in enumerate(DIAGNOSTIC_KEYS):
                val = row.get(key, "")
                self.diag_table.setItem(r, c, QTableWidgetItem("нет ответа" if key == "model" and val is None else str(val)))
        self.log(f"Диагностика {d.port}: {d.message}")
        if not d.ok:
            self.tabs.setCurrentIndex(1)

    def _refresh(self):
        s = self.state
        self._send_agent_cmd()
        self._update_buttons()
        if s is None:
            return
        if self.limits_shown is not s.limits:
            self.limits_shown = s.limits
            for i, row in enumerate(self.rows):
                sl = row["slider"]
                sl.blockSignals(True)
                sl.setRange(int(math.floor(s.limits.lower[i] * 10)), int(math.ceil(s.limits.upper[i] * 10)))
                sl.blockSignals(False)
                row["limits"].setText(f"<small>[{s.limits.lower[i]:.0f}, {s.limits.upper[i]:.0f}]</small>")
        for i, row in enumerate(self.rows):
            row["present"].setText(f"{s.present[i]:.1f}{UNITS[i]}")
            row["target"].setText(f"{s.target[i]:.1f}{UNITS[i]}")
            sl = row["slider"]
            if not sl.isSliderDown():
                sl.blockSignals(True)
                sl.setValue(int(round(s.target[i] * 10)))
                sl.blockSignals(False)
        q = self.jmap.to_urdf(s.present)
        qt = self.jmap.to_urdf(s.target)
        ghost = qt if np.max(np.abs(s.target - s.present)) > 0.5 else None
        self.view.show_state(q, ghost)
        self._refresh_map(s.present)
        self.view.place_labels()
        p, pt = self.robot.task(q[:5]), self.robot.task(qt[:5])
        self.ee_label.setText(
            "<small>EE сейчас: X {:.0f} Y {:.0f} Z {:.0f} мм, pitch {:.0f}°, roll {:.0f}°<br>"
            "<span style='color:#7fb6ff'>EE цель: X {:.0f} Y {:.0f} Z {:.0f} мм, pitch {:.0f}°</span></small>".format(
                *(p[:3] * 1000), math.degrees(p[3]), math.degrees(p[4]), *(pt[:3] * 1000), math.degrees(pt[3])
            )
        )
        if s.mode == "sim":
            self.view.set_banner("СИМУЛЯЦИЯ: настоящий робот не двигается. Режим выбирается вверху слева", "#f5a524")
        elif s.error.startswith(LINK_LOST):
            again = "Связь вернется сама, окно перезапускать не нужно" if s.mode == "remote" else "Потом нажмите «Подключить»"
            self.view.set_banner(f"НЕТ СВЯЗИ С МОТОРАМИ. Проверьте питание руки и кабель USB. {again}", "#ff6b6f", 22)
        elif not s.connected:
            self.view.set_banner("robotd не отвечает: запустите его, окно подключится само" if s.mode == "remote"
                                 else "Робот не подключен: см. лог", "#ff6b6f", 22)
        elif not s.torque_on:
            self.view.set_banner("Момент выключен: нажмите «Включить момент», иначе рука не двигается", "#f5a524")
        else:
            self.view.set_banner("", "")
        lat = self.driver.latency if self.driver and self.driver.mode == "remote" else (self.teleop.latency if self.teleop else {})
        if lat:
            parts = [f"{name} {lat[k]:.0f}" for k, name in (("rx", "прием"), ("write", "запись"), ("move", "движение")) if k in lat]
            rtt = f", UDP {self.driver.rtt_ms:.1f} мс" if self.driver and self.driver.mode == "remote" else ""
            self.latency_label.setText(f"задержка, мс: {', '.join(parts)}{rtt}")
        mode = {"sim": "СИМУЛЯЦИЯ", "real": "РОБОТ", "remote": "ROBOTD"}.get(s.mode, s.mode)
        port = getattr(self.driver, "port", "") if self.driver else ""
        conn = "подключен" if s.connected else "отключен"
        temp = np.nanmax(s.temperature) if np.isfinite(s.temperature).any() else float("nan")
        load = np.nanmax(np.abs(s.load)) if np.isfinite(s.load).any() else float("nan")
        self.status.setText(
            f"{mode} {port}  |  {conn}  |  {s.loop_hz:.0f} Гц  |  {'момент ВКЛ' if s.torque_on else 'момент выкл'}"
            f"  |  {s.voltage:.1f} В, макс {temp:.0f} °C, нагрузка {load:.0f}"
            + (f"  |  {s.error}" if s.error else "")
        )

    # --- клавиши и закрытие ---

    def eventFilter(self, obj, ev):
        t = ev.type()
        if QApplication.activeModalWidget() is not None:  # вопрос про момент: Enter и Esc отвечают на него
            if t == QEvent.Type.KeyPress and ev.key() == Qt.Key.Key_Escape and not ev.isAutoRepeat() and obj.isWindowType():
                self.stop()
            return super().eventFilter(obj, ev)
        if QApplication.activePopupWidget() is not None and t in (
                QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.ShortcutOverride):
            # Открыто меню предмета или список: стрелки и Enter для него, руку они не двигают. Esc = стоп и здесь.
            if t == QEvent.Type.KeyPress and ev.key() == Qt.Key.Key_Escape and not ev.isAutoRepeat() and obj.isWindowType():
                self.stop()
            if t == QEvent.Type.KeyRelease and ev.key() in self.keys:
                self.keys.discard(ev.key())
                self._teleop_tick()
            return super().eventFilter(obj, ev)
        if t in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            if self._key_event(ev):
                ev.accept()
                return True
        elif t == QEvent.Type.ShortcutOverride and (ev.key() in TELEOP_KEYS or ev.key() in (
                Qt.Key.Key_Space, Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter)) and not self._text_focus():
            ev.accept()  # не отдавать клавиши управления сочетаниям
            return True
        elif t == QEvent.Type.ApplicationDeactivate or (t == QEvent.Type.WindowDeactivate and obj is self):
            if self.keys:  # окно потеряло фокус: отпускание клавиш не придет, стоп сразу
                self.keys.clear()
                self._teleop_tick()
        return super().eventFilter(obj, ev)

    def closeEvent(self, ev):
        owned = self.agent_owns
        if not self.disconnect_robot():
            ev.ignore()
            return
        self.agent.shutdown()
        if owned:  # еще раз и с ожиданием: поток первого СТОП мог не успеть до выхода, а agentd уже погашен
            self.driver._post("/stop", {})
        for c in self.cams:
            c.stop()
        ev.accept()


def dark(app: QApplication):
    app.setStyle("Fusion")
    p = QPalette()
    for role, color in [
        (QPalette.ColorRole.Window, "#1f2125"), (QPalette.ColorRole.WindowText, "#e6e6e6"),
        (QPalette.ColorRole.Base, "#16181b"), (QPalette.ColorRole.AlternateBase, "#24272c"),
        (QPalette.ColorRole.Text, "#e6e6e6"), (QPalette.ColorRole.Button, "#2b2e34"),
        (QPalette.ColorRole.ButtonText, "#e6e6e6"), (QPalette.ColorRole.Highlight, "#3d7bfd"),
        (QPalette.ColorRole.HighlightedText, "#ffffff"), (QPalette.ColorRole.ToolTipBase, "#2b2e34"),
        (QPalette.ColorRole.ToolTipText, "#e6e6e6"),
    ]:
        p.setColor(role, QColor(color))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#6b6f76"))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#6b6f76"))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor("#6b6f76"))
    app.setPalette(p)


def run_demo(win: MainWindow, shot: str | None):
    """Только для sim: включить момент, подвигать суставы и IK, снять окно в файл."""
    steps = [
        (300, lambda: win.torque_on()),
        (600, lambda: win.driver.jog([20, 15, -10, 0, 0, 30])),
        (2600, lambda: win.jog_cartesian(2, +1)),
        (2700, lambda: win.driver.jog([0, 0, 0, 25, 0, 0])),
    ]
    for ms, fn in steps:
        QTimer.singleShot(ms, fn)
    if shot:
        def grab():
            win.grab().save(shot)
            print(f"screenshot: {shot}", flush=True)
            QApplication.instance().quit()
        QTimer.singleShot(3200, grab)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true", help="sim: подвигать руку для проверки")
    ap.add_argument("--screenshot", help="sim-демо, сохранить снимок окна и выйти")
    ap.add_argument("--robotd", action="store_true", help="сразу подключиться к robotd (общий робот с Claude)")
    ap.add_argument("--sim", action="store_true", help="симуляция, даже если робот подключен")
    ap.add_argument("--robotd-url", default=URL, help="адрес robotd (для проверок на другом порту)")
    ap.add_argument("--udp-port", type=int, default=UDP[1], help="UDP-порт robotd")
    ap.add_argument("--agent-port", type=int, default=AGENT_PORT, help="порт agentd")
    args = ap.parse_args()
    # Режим при запуске: robotd → через него, робот на USB → напрямую, иначе симуляция.
    # Подключение только читает, поэтому выбрать реальный режим автоматически безопасно.
    if args.sim or args.demo or args.screenshot:
        mode = 0
    elif args.robotd or robotd_alive(args.robotd_url):
        mode = 2
    else:
        mode = 1 if find_ports() else 0
    app = QApplication(sys.argv)
    app.setApplicationName("SO-101 Control")
    dark(app)
    win = MainWindow(mode, args.robotd_url, args.udp_port, args.agent_port)
    app.installEventFilter(win)
    win.resize(1440, 900)
    win.show()
    if args.demo or args.screenshot:
        run_demo(win, args.screenshot)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
