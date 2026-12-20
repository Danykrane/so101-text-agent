"""YOLOE-26L-seg с постоянным словарем: один проход отвечает сразу на все запросы к кадру и дает маски.

Модель ставит рамке один лучший класс, поэтому в словаре группы: розовую палетку сверху она зовет book,
миску сверху round glass. Запрос ищет по всей группе. Посторонние классы забирают себе чайник, лампу и губки.
Веса: ~/.cache/so101_perception (yoloe-26l-seg.pt, mobileclip2_b.ts). Лицензия Ultralytics: AGPL-3.0.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # иначе ставит opencv-python поверх headless
os.environ.setdefault("YOLO_OFFLINE", "true")  # без телеметрии и загрузок
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

WEIGHTS = Path.home() / ".cache" / "so101_perception"
VOCAB = Path(__file__).with_name("vocab.npz")  # готовые векторы слов: кодировщик текста при запуске не нужен

GROUPS = {
    "box": ("book", "compact box", "small box", "box", "card"), "orange": ("mandarin orange", "orange fruit"),
    "apple": ("apple",), "lemon": ("lemon",), "cube": ("cube", "toy block"),
    "bowl": ("bowl", "round glass", "transparent bowl", "glass dish"), "plate": ("plate",), "mug": ("mug",),
    "cup": ("glass cup",), "ball": ("ball",), "pen": ("pen", "marker", "pencil"), "eraser": ("eraser",), "lid": ("lid",),
    "toy": ("toy",), "candy": ("candy",), "spoon": ("spoon",),
}
LIVE = {"cat": "кот", "animal": "кот", "human hand": "рука", "human arm": "рука", "person": "человек"}
OTHER = ("robot gripper", "robot arm", "electric kettle", "lamp", "laptop", "power socket", "paper sheet",
         "toilet paper roll", "cabinet", "cable", "chair")
# слово запроса (agent/command.py) → группа, проверяется по порядку
WORDS = (("compact box", "box"), ("small box", "box"), ("box", "box"), ("palette", "box"), ("mandarin", "orange"),
         ("orange fruit", "orange"), ("tangerine", "orange"), ("apple", "apple"), ("lemon", "lemon"), ("cube", "cube"),
         ("bowl", "bowl"), ("plate", "plate"), ("mug", "mug"), ("cup", "cup"), ("ball", "ball"), ("pencil", "pen"),
         ("pen", "pen"), ("marker", "pen"), ("eraser", "eraser"), ("lid", "lid"), ("toy", "toy"), ("candy", "candy"),
         ("spoon", "spoon"))
# за кого еще модель принимает предмет, с весом
ALSO = {"orange": {"apple": 0.7, "ball": 0.6, "lemon": 0.5, "toy": 0.4}, "bowl": {"lid": 0.9, "plate": 0.9, "mug": 0.5, "cup": 0.5},
        "box": {"cube": 0.8, "toy": 0.5, "mug": 0.3, "eraser": 0.5, "candy": 0.4}, "cube": {"box": 0.5, "toy": 0.6},
        "ball": {"orange": 0.5, "apple": 0.5, "toy": 0.5}, "plate": {"lid": 0.6, "bowl": 0.6}, "cup": {"mug": 0.7, "bowl": 0.4},
        "mug": {"cup": 0.7}, "lemon": {"ball": 0.4}, "apple": {"ball": 0.4}, "eraser": {"box": 0.4}, "candy": {"toy": 0.5}}


def group(prompt: str) -> str | None:
    p = prompt.lower()
    return next((g for w, g in WORDS if w in p), None)


@dataclass
class Candidate:
    box: tuple[float, float, float, float]
    conf: float
    name: str
    group: str  # группа словаря, сама фраза или ""
    mask: np.ndarray  # bool, размер кадра


class Detector:
    def __init__(self, size: int = 640, device: str | None = None):
        import torch
        from ultralytics import YOLOE

        self.torch, self.size, self.lock = torch, size, threading.Lock()
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        if not (WEIGHTS / "yoloe-26l-seg.pt").exists():
            raise FileNotFoundError(f"Нет весов {WEIGHTS}/yoloe-26l-seg.pt: python download.py yoloe")
        self.model = YOLOE(str(WEIGHTS / "yoloe-26l-seg.pt")).to(self.device)
        self.groups = {n: g for g, names in GROUPS.items() for n in names}
        self.groups.update({n: "живое" for n in LIVE})
        names = [*self.groups, *OTHER]
        known = dict(np.load(VOCAB)) if VOCAB.exists() else {}
        if any(n not in known for n in names):
            known.update({n: self._encode(n) for n in names if n not in known})
            np.savez_compressed(VOCAB, **known)
        self.vec = {n: known[n] for n in names}
        self._set()
        for _ in range(3):  # прогрев
            self(np.zeros((540, 960, 3), np.uint8))

    def _encode(self, text: str) -> np.ndarray:
        cwd = os.getcwd()
        try:
            os.chdir(WEIGHTS)  # ultralytics ищет кодировщик в текущей папке
            return self.model.model.get_text_pe([text], cache_clip_model=True)[0, 0].detach().cpu().numpy().astype(np.float16)
        finally:
            os.chdir(cwd)

    def _set(self) -> None:
        self.names = list(self.vec)
        pe = self.torch.tensor(np.stack(list(self.vec.values())), dtype=self.torch.float32, device=self.device)[None]
        self.model.set_classes(self.names, pe)
        self.model.predictor = None

    def learn(self, phrase: str) -> None:
        """Добавить в словарь фразу, для которой нет группы. Первый раз ≈5 с (грузится кодировщик), дальше ≈25 мс."""
        with self.lock:
            if phrase not in self.vec:
                self.vec[phrase], self.groups[phrase] = self._encode(phrase), phrase
                self._set()

    def __call__(self, image: np.ndarray, conf: float = 0.02) -> list[Candidate]:
        with self.lock:
            r = self.model.predict(image, imgsz=self.size, conf=conf, max_det=60, verbose=False, device=self.device)[0]
            if r.masks is None:
                return []
            b, s, c = (v.cpu().numpy() for v in (r.boxes.xyxy, r.boxes.conf, r.boxes.cls))
            m = (r.masks.data > 0.5).to(self.torch.uint8).cpu().numpy()
        h, w = image.shape[:2]
        mh, mw = m.shape[1:]
        k = min(mw / w, mh / h)
        px, py = (mw - w * k) / 2, (mh - h * k) / 2  # поля letterbox
        A = np.array([[1 / k, 0, -(px - 0.5 * (1 - k)) / k], [0, 1 / k, -(py - 0.5 * (1 - k)) / k]])
        out = []
        for i in range(len(s)):
            name = self.names[int(c[i])]
            if name in self.groups:
                mask = cv2.warpAffine(m[i] * 255, A, (w, h), flags=cv2.INTER_LINEAR) > 127
                out.append(Candidate(tuple(float(v) for v in b[i]), float(s[i]), name, self.groups[name], mask))
        return out
