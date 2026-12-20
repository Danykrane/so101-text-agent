"""Тот же ответ через Vision.check, что в results/real_photos_nets.json: python test_learned.py ../data/real/grasp"""
import json
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, "..")
from agent.contracts import Frame, ObjectQuery
from agent.perception import load
from learned import HERE, Learned

D, v = sys.argv[1], load()
v.verifier = Learned()
ref = {(r["кадр"], r["предмет"]): r for r in json.loads((HERE / "results/real_photos_nets.json").read_text())["resnet_color"]}
bowl = ObjectQuery("миска", "glass bowl")
T = []
for s, g in (("lift", 24.5), ("drop", 50), ("try1/lift", 4.3), ("try1/drop", 45)):
    fr = [Frame(c, cv2.imread(f"{D}/{s}_{c}.jpg"), 0.0, np.r_[np.zeros(5), g]) for k, c in enumerate(("wrist", "scene"))]
    for name, q in (("мандарин", ObjectQuery("мандарин", "mandarin orange")), ("коробочка", ObjectQuery("палетка", "pink compact box", "pink"))):
        t = time.perf_counter()
        a, b = v.check("in_gripper", q, fr), v.check("in", q, fr, ref=bowl)
        T.append((time.perf_counter() - t) * 500)
        r = ref[s if "/" in s else "/" + s, name]
        assert abs(a - r["в губках"]) < 0.01 and abs(b - r["в миске"]) < 0.01, (s, name, a, b, r)
assert v.verifier(v, "in_gripper", ObjectQuery("мандарин", "mandarin orange"), fr[:1]) is not None  # без боковой камеры
assert v.check("in_gripper", ObjectQuery("ложка", "spoon"), fr) is not None  # чужой предмет уходит правилам
print(f"ok, {np.median(T):.0f} мс на вопрос вместе с уменьшением кадров 1920×1080")
