"""Задержка карты на ночных кадрах: запускать, когда больше ничего не работает. python agent/perception/bench/map_latency.py"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
from agent.contracts import Frame
from agent.perception.bench.night import frame
from agent.perception import Vision
from agent.perception.geometry import Rig
from agent.perception.scene_calib import arm_error, bind, view
v = Vision(Rig(json.loads(Path(__file__).with_name("cameras_20261220.json").read_text())))
F = [[frame("calib", i, 0), frame("calib", i, 1)] for i in (0, 5, 8, 11, 24, 33, 34, 37)]
v.scene(F[0])
T = {"intruder с сетью, 2 кадра": [], "scene на тех же кадрах": [], "scene с сетью, 2 кадра": []}
for k in range(12):
    for fr in F:
        a, b = ([Frame(f.camera, f.image, f.t + k * 50 + d, f.q_motor) for f in fr] for d in (1, 20))
        t = [time.perf_counter()]
        for fn in (lambda: v.intruder(a), lambda: v.scene(a), lambda: v.scene(b)):
            fn(); t.append(time.perf_counter())
        for n, d in zip(T, np.diff(t)): T[n].append(d * 1000)
print("load avg", os.getloadavg())
for n, x in T.items(): print(f"{n}: p50 {np.percentile(x, 50):.0f} p95 {np.percentile(x, 95):.0f} мс, n={len(x)}")
w, s = F[3]; c = v.rig.cfg["scene"]; t = time.perf_counter(); arm_error(v.rig, c["T"], c["f"], [view(v.rig, s.image, s.q_motor)])
print(f"проверка сдвига {1000 * (time.perf_counter() - t):.0f} мс")
x = []
for fr in F:
    v.forget(); t = time.perf_counter(); r = bind(v, [tuple(fr)]); x.append(time.perf_counter() - t)
print(f"привязка от старой позы, с: медиана {np.median(x):.1f}, макс {max(x):.1f}")
