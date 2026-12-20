"""Цвет предмета по маске. Детектор цвета путает, поэтому проверка отдельная.

Баланс белого и экспозиция берутся по самому кадру: медиана светлых ненасыщенных точек (доска, рука) считается белой.
Пороги: CIE Lab после нормировки, тон в градусах. Проверены только розовый, оранжевый и белый (кадры 2026-12-19),
остальные взяты по таблице цветов.
"""

from __future__ import annotations

import cv2
import numpy as np

# имя: (тон от, тон до, насыщенность от, до, светлота от, до)
RANGES = {
    "pink": (-45, 48, 5, 45, 40, 100), "red": (5, 48, 38, 140, 15, 75), "orange": (46, 78, 30, 140, 22, 90),
    "brown": (30, 80, 10, 40, 10, 45), "yellow": (74, 108, 30, 140, 50, 100), "green": (108, 190, 12, 140, 12, 95),
    "light blue": (195, 275, 8, 60, 55, 100), "blue": (225, 312, 14, 140, 8, 70), "purple": (295, 345, 12, 140, 10, 75),
    "white": (0, 360, 0, 9, 68, 101), "gray": (0, 360, 0, 9, 30, 74), "black": (0, 360, 0, 14, 0, 30),
}


def normalize(image: np.ndarray) -> np.ndarray:
    """BGR uint8 → Lab (float), где белая доска имеет L ≈ 85 и нулевую насыщенность."""
    k = 480 / image.shape[1]
    small = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    w = (L >= np.percentile(L, 60)) & (L < 94) & (C < 16)
    white = np.median(small[w], 0) if w.sum() > 300 else np.full(3, 0.7, np.float32)
    gain = 0.42 * np.ones(3) / np.maximum(_linear(white), 1e-3)  # 0.42 в линейном свете = L 71: блики не обрезаются
    im = cv2.GaussianBlur(image, (0, 0), max(1.0, image.shape[1] / 640))
    lin = _linear(np.arange(256)[:, None] / 255) * np.minimum(gain, 8)  # таблица 256×3 вместо степеней по пикселям
    lut = _gamma(np.clip(lin, 0, 1)).astype(np.float32)
    return cv2.cvtColor(cv2.merge([cv2.LUT(im[..., k], lut[:, k]) for k in range(3)]), cv2.COLOR_BGR2LAB)


def _linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _gamma(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)


def match(lab: np.ndarray, mask: np.ndarray, name: str) -> float:
    """Доля точек маски нужного цвета, растянутая до 0..1 (35% точек = 1). Неизвестный цвет = 1, проверки нет."""
    if name not in RANGES:
        return 1.0
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    p = lab[m if m.sum() > 40 else mask]
    if len(p) < 10:
        return 0.0
    h0, h1, c0, c1, l0, l1 = RANGES[name]
    c, h = np.hypot(p[:, 1], p[:, 2]), np.degrees(np.arctan2(p[:, 2], p[:, 1]))
    ok = ((h - h0) % 360 <= h1 - h0) & (c >= c0) & (c <= c1) & (p[:, 0] >= l0) & (p[:, 0] <= l1)
    return float(min(1.0, ok.mean() / 0.35))


def pale(lab: np.ndarray, mask: np.ndarray) -> bool:
    """Почти бесцветный, но не холодный: такой бывает розовая палетка в полутьме."""
    a, b = np.median(lab[mask][:, 1:], 0)
    return bool(np.hypot(a, b) < 10 and a > 1)
