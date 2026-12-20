"""Общие типы между зрением, ядром и окном.

Единицы: метры в системе базы (+X вперед, +Y влево, +Z вверх), радианы в yaw, время time.time().
q_motor: 6 чисел, градусы суставов и проценты гриппера, как в robotd.

HTTP agentd, 127.0.0.1:8770, JSON:
  POST /command {"text": str, "at": [x, y] | null} → {"task_id": int}; новая команда отменяет текущую.
                                  at, м: место предмета, по которому щелкнули на карте; из похожих берем ближайший к нему
  GET  /scene                   → Scene в JSON: карта предметов. Обновляется и без задачи, руку не двигает
  POST /cancel                  → {"ok": true}; рука останавливается и держит позу
  GET  /status?since=<seq>      → {"phase", "task_id", "text", "busy", "ready", "error", "goal": [x, y, z] | null,
                                   "objects": [Detection без mask], "events": [Event с seq > since],
                                   "step": [номер с 1, всего] | null}
                                  goal = точка укладки, м; error = причина неудачи при phase=failed;
                                  step = какое задание цепочки идет (одна фраза может дать несколько Command)

Правила agentd (окно на них рассчитывает):
  - запуск: agentd.py --port 8770 --robotd http://127.0.0.1:8765 --udp-port 8766;
    SIGTERM = остановить руку и выйти
  - /status отвечает быстрее 1 с всегда, в том числе при загрузке моделей и планировании.
    Нет ответа 3 с во время задачи: окно шлет /stop в robotd и убивает свой agentd
  - после /cancel busy=false не позже 1 с
  - phase=celebrate: вся фраза выполнена и проверена, пустые губки радуются; это еще busy=true,
    отменяется как любое движение, неудача радости не превращает done в failed
  - /scene работает сразу после загрузки моделей, при выключенном моменте и в любой позе: показывает то, что видят
    камеры сейчас, и то, что видели раньше (age). Осмотреть стол рукой можно только командой «осмотрись»
  - во время задачи карту обновляет само слежение, второй раз сеть на тот же кадр не гонять
  - /command отвечает сразу, фраза разбирается после ответа; отказ: HTTP 4xx {"error": "текст по-русски"}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

AGENT_PORT = 8770

# Имя камеры. "wrist" едет вместе с гриппером, все остальные неподвижны и равноправны: "scene" = MacBook (временно),
# дальше их станет больше. Код не должен рассчитывать на ровно две: число и имена берутся из config/cameras_agent.json.
Camera = str
Relation = Literal["in", "on", "corner", "left_of", "right_of", "near", "hand", "apart"]  # apart = свободное место на доске с зазором до остальных
# Место на доске для relation "corner": углы, а также центр и середины сторон. Лево и право с точки зрения робота (+Y = лево)
Corner = Literal["near_left", "near_right", "far_left", "far_right", "center", "near", "far", "left", "right"]
Phase = Literal["idle", "parse", "look", "plan", "approach", "grasp", "lift", "place", "verify", "recover",
                "celebrate", "done", "failed"]


@dataclass(frozen=True)
class ObjectQuery:
    text: str  # как написал пользователь: «розовая палетка»
    prompt: str  # английский запрос детектору: "pink compact box"
    color: str | None = None  # "pink"


@dataclass(frozen=True)
class Destination:
    relation: Relation
    ref: ObjectQuery | None = None  # относительно чего; None = доска робота
    corner: Corner | None = None


@dataclass(frozen=True)
class Command:
    action: Literal["pick_place", "pick", "place", "rest", "stop", "look"]  # look = осмотреть стол рукой и обновить карту
    obj: ObjectQuery | None = None
    dest: Destination | None = None
    every: bool = False  # obj не задан: по очереди все предметы из Perception.survey (кроме емкостей)
    source: ObjectQuery | None = None  # откуда брать: «все из миски»; None = с доски


@dataclass
class Frame:
    camera: Camera
    image: np.ndarray  # BGR
    t: float
    q_motor: np.ndarray  # поза руки в момент кадра


@dataclass
class Detection:
    query: ObjectQuery
    camera: Camera
    score: float  # 0..1
    box: tuple[float, float, float, float]  # x0, y0, x1, y1, пиксели
    t: float
    frame_size: tuple[int, int] | None = None  # ширина, высота кадра, в пикселях которого дан box
    xyz: np.ndarray | None = None  # центр предмета в базе; None = координат нет
    size: tuple[float, float, float] | None = None  # длина, ширина, высота
    yaw: float = 0.0  # длинная сторона относительно +X
    sigma: float | None = None  # ожидаемая ошибка xyz в плоскости стола, м
    mask: np.ndarray | None = None  # bool, размер кадра


@dataclass
class SceneObject:
    """Предмет на карте: собран по всем камерам."""

    id: int  # один и тот же предмет держит номер, пока его видно или он в памяти
    query: ObjectQuery  # годится для команды: «возьми » + text
    xyz: np.ndarray
    size: tuple[float, float, float]
    yaw: float
    sigma: float  # м: на карте рисуется размытым кругом, карта примерная
    container: bool
    inside: int | None  # id емкости, в которой лежит
    age: float  # с от последнего наблюдения; 0 = видно сейчас
    cameras: list[Camera]  # кто видит сейчас
    outlines: dict[Camera, list[tuple[float, float]]]  # контур на кадре, доли ширины и высоты 0..1, до 40 точек


@dataclass
class Scene:
    t: float
    objects: list[SceneObject]
    board: np.ndarray | None  # 4×3, как Perception.board
    live: str | None  # intruder: кто в рабочей зоне
    live_outlines: dict[Camera, list[tuple[float, float]]]
    cameras: dict[Camera, dict]  # {"index": камера robotd, "t": время кадра, "ok": привязка верна, "note": "камеру сдвинули"}


@dataclass
class Event:
    seq: int
    t: float
    phase: Phase
    text: str  # строка для пользователя, по-русски
    data: dict = field(default_factory=dict)


class Perception(Protocol):
    """Реализации: agent.perception.load() для камер, подделка в sim у ядра."""

    def locate(self, query: ObjectQuery, frames: list[Frame]) -> Detection | None:
        """Найти предмет с нуля, лучший вариант по всем кадрам."""

    def survey(self, frames: list[Frame]) -> list[Detection]:
        """Все предметы и емкости без названия в команде, каждый физический предмет один раз.
        query каждого годится для locate и track."""

    def track(self, last: Detection, frame: Frame) -> Detection | None:
        """Быстро обновить найденное на новом кадре той же камеры; None = потерян."""

    def board(self, frames: list[Frame]) -> np.ndarray | None:
        """Углы доски робота, 4×3 в базе, порядок: near_left, near_right, far_right, far_left."""

    def live(self, frames: list[Frame]) -> tuple[str, float] | None:
        """Кто живой виден и насколько он близко к руке: («кот», 0..1). 1 = касается руки, 0.5 = 20 см, 0 = 40 см и дальше.
        Сбоку: просвет в пикселях между маской живого и силуэтом руки, пересчитанный в метры на глубине руки.
        Свои губки, предмет в губках и мандарин живыми не считать. Решение за ядром: < 0.5 только показать и работать дальше,
        0.5–0.8 кота отогнать взмахом (человека нет), ≥ 0.8 стоять."""

    def intruder(self, frames: list[Frame]) -> str | None:
        """Живое в рабочей зоне: «кот», «рука», «человек»; None = свободно. Пока не None, агент не двигает руку."""
