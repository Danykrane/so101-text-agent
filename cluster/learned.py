"""Обученный верификатор для agent.perception: замена Vision.verifier.

    from learned import Learned              # cluster/ в sys.path
    vision.verifier = Learned()              # веса: results/verifier/resnet_color/resnet_color_s0.pt

Отвечает про розовую коробочку («box») и мандарин («orange»): «in_gripper» и «in» в миску. Остальное отдает правилам.
Обучен только в симуляторе, проверка на реальных кадрах мала: docs/cluster.md.
Спрашивать, когда губки стоят: про захват после подъема, про сброс сразу после раскрытия, пока миска в кадре гриппера.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verifier import H, W, load  # noqa: E402

OBJ = {"box": 0, "orange": 1}


class Learned:
    def __init__(self, path=HERE / "results/verifier/resnet_color/resnet_color_s0.pt", dev=None):
        self.dev = dev or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.net, _ = load(path, self.dev)

    @torch.no_grad()
    def probs(self, obj, frames):
        """obj 0 коробочка, 1 мандарин → [потерян, в губках, в миске] или None без кадра гриппера."""
        last = {c: max((f for f in frames if f.camera == c), key=lambda f: f.t, default=None) for c in ("wrist", "scene")}
        if last["wrist"] is None:
            return None
        blank = np.zeros((H, W, 3), np.uint8)  # боковой камеры может не быть, так и учили
        im = {c: torch.from_numpy(cv2.resize(f.image, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1].copy() if f else blank).permute(2, 0, 1)[None].to(self.dev).float() / 255 for c, f in last.items()}
        g = float(last["wrist"].q_motor[5]) / 100  # губки стоят: значение 0.25 с назад такое же
        return self.net(im, torch.tensor([[g, g]], device=self.dev, dtype=torch.float32), torch.tensor([obj], device=self.dev)).softmax(1)[0].tolist()

    def __call__(self, vision, state, query, frames, ref=None, last=None):
        from agent.perception import rules
        from agent.perception.detector import group
        obj = OBJ.get(group(query.prompt))
        if obj is not None and (state == "in_gripper" or state == "in" and ref is not None and group(ref.prompt) == "bowl"):
            p = self.probs(obj, frames)
            if p is not None:
                return p[1 if state == "in_gripper" else 2]
        return rules(vision, state, query, frames, ref, last)
