"""Выбор цели мышью: луч из точки 3D-вида, точка на плоскости, камера на гриппере, путь для превью.

Без Qt и железа: окно передает сюда матрицы вида (numpy) и пиксели.

Камера на гриппере описана приближенно и НЕ откалибрована: ориентация кадра проверена на роботе
(в позе READY верх кадра = +X базы, левый край = +Y, кадр не зеркальный, вращение кисти поворачивает
кадр), а поле зрения и смещение камеры от точки EE оценены на глаз. Значения в config/wrist_camera.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from kinematics import HERE

CAMERA_PATH = HERE / "config" / "wrist_camera.json"
READY = np.array([0.0, -20.0, 20.0, 90.0, 0.0, 7.0])  # поза, в которой проверена ориентация кадра
# Оси камеры (x вправо по кадру, y вниз, z вперед по оптической оси) в осях базы в позе READY.
CAM_AXES_AT_READY = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]).T


def unproject(pv: np.ndarray, ndc_x: float, ndc_y: float) -> tuple[np.ndarray, np.ndarray]:
    """pv = projection @ view (4×4, как в OpenGL). → (точка на ближней плоскости, единичный луч)."""
    inv = np.linalg.inv(pv)
    a = inv @ np.array([ndc_x, ndc_y, -1.0, 1.0])
    b = inv @ np.array([ndc_x, ndc_y, 1.0, 1.0])
    a, b = a[:3] / a[3], b[:3] / b[3]
    d = b - a
    return a, d / np.linalg.norm(d)


def ray_plane_z(origin: np.ndarray, direction: np.ndarray, z: float) -> np.ndarray | None:
    """Пересечение луча с плоскостью z = const; None, если луч параллелен ей или смотрит от нее."""
    if abs(direction[2]) < 1e-9:
        return None
    t = (z - origin[2]) / direction[2]
    return None if t <= 0 else origin + t * direction


def ee_path(robot, jmap, q_from: np.ndarray, q_to: np.ndarray, n: int = 24) -> np.ndarray:
    """Путь точки EE (n×3, м) при переезде q_from → q_to: драйвер ведет суставы синхронно и линейно."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    return np.array([robot.fk(jmap.to_urdf(q_from + (q_to - q_from) * a)[:5])[:3, 3] for a in np.linspace(0, 1, n)])


class WristCamera:
    """Пинхол-модель камеры на гриппере. Камера жестко связана с EE."""

    def __init__(self, robot, jmap, hfov_deg: float = 70.0, offset_ready_mm=(40.0, 0.0, 60.0), calibrated: bool = False):
        self.robot, self.jmap = robot, jmap
        self.hfov_deg, self.calibrated = float(hfov_deg), bool(calibrated)
        R_ready = robot.fk(jmap.to_urdf(READY)[:5])[:3, :3]
        self._R = R_ready.T @ CAM_AXES_AT_READY  # оси камеры в системе EE
        self._off = R_ready.T @ (np.asarray(offset_ready_mm, float) / 1000.0)  # центр камеры в системе EE

    @classmethod
    def load(cls, robot, jmap, path: Path = CAMERA_PATH) -> WristCamera:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return cls(robot, jmap, data.get("hfov_deg", 70.0), data.get("offset_ready_mm", (40.0, 0.0, 60.0)),
                   data.get("calibrated", False))

    def pose(self, q_motor) -> tuple[np.ndarray, np.ndarray]:
        """(центр камеры, оси камеры 3×3 в базе) для позы суставов в моторных единицах."""
        T = self.robot.fk(self.jmap.to_urdf(q_motor)[:5])
        return T[:3, 3] + T[:3, :3] @ self._off, T[:3, :3] @ self._R

    def _f(self, w: int) -> float:
        return (w / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    def pixel_to_plane(self, q_motor, u: float, v: float, w: int, h: int, z: float) -> np.ndarray | None:
        """Пиксель (u вправо, v вниз) кадра w×h → точка на плоскости z (м, оси базы)."""
        origin, R = self.pose(q_motor)
        f = self._f(w)
        d = R @ np.array([(u - w / 2.0) / f, (v - h / 2.0) / f, 1.0])
        return ray_plane_z(origin, d / np.linalg.norm(d), z)

    def point_to_pixel(self, q_motor, p, w: int, h: int) -> tuple[float, float] | None:
        """Точка базы → пиксель; None, если точка за камерой."""
        origin, R = self.pose(q_motor)
        c = R.T @ (np.asarray(p, float) - origin)
        if c[2] <= 1e-6:
            return None
        f = self._f(w)
        return w / 2.0 + f * c[0] / c[2], h / 2.0 + f * c[1] / c[2]
