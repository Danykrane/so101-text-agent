"""Контактный лист набора: python view.py <root> <куда.jpg> [эпизоды через запятую] [кадров на эпизод]."""
import sys

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root, out = sys.argv[1:3]
ds = LeRobotDataset("local/view", root=root)
ep = np.array(ds.hf_dataset["episode_index"]).ravel()
eps = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else np.linspace(0, ep.max(), 8).astype(int)
n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
rows = []
for e in eps:
    idx = np.flatnonzero(ep == e)
    cols = []
    for i in np.linspace(idx[0], idx[-1], n).astype(int):
        f = ds[int(i)]
        im = np.vstack([(f[f"observation.images.{c}"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8) for c in ("wrist", "scene")])
        im = cv2.resize(im[..., ::-1], (240, 270)).copy()
        cv2.putText(im, f"e{e} {int(i - idx[0])} B{int(f['label.box'])} M{int(f['label.mandarin'])} g{f['observation.state'][5]:.0f}", (3, 12), 0, 0.4, (0, 255, 255), 1)
        cols.append(im)
    rows.append(np.hstack(cols))
cv2.imwrite(out, np.vstack(rows))
