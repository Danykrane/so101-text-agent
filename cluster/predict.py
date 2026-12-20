"""Прогноз всех верификаторов на тестовых сценах: python predict.py <small.npz> <папка моделей> <out.npz>."""
import sys
from pathlib import Path

import numpy as np
import torch
from verifier import VARIANTS, Data, load, predict

dev = "cuda" if torch.cuda.is_available() else "cpu"
d = Data(sys.argv[1], dev)
z = np.load(sys.argv[1])
out = {}
for part in ("val", "test"):
    i = d.idx[part]
    out |= {f"{part}_{k}": z[k][i] for k in ("state", "state_prev", "labels", "ep", "t", "disturbed")}
    for n in VARIANTS:
        net, _ = load(Path(sys.argv[2]) / n / f"{n}_s0.pt", dev)
        P = predict(net, d, i, net.ch, dev)
        out[f"{part}_p_{n}"] = np.stack([P[0], P[1]], 1)  # кадр × предмет × класс
np.savez(sys.argv[3], **out)
print("PREDICT_OK")
