"""Проверки сцены и эксперта: python test_sim.py (или pytest)."""
import math

import numpy as np
import sim
from expert import ROBOT, Expert, solve


def test_kinematics_matches_mujoco():
    sc = sim.Scene(1, randomize=False, distractor="off")
    s = sc.m.site("gripperframe").id
    import mujoco
    for q in ([8, -48, 29, 58, 84, 1], [25, -14, 55, 44, 120, 50]):
        sc.d.qpos[sc.qa] = sim.to_rad(q)
        mujoco.mj_forward(sc.m, sc.d)
        assert np.linalg.norm(sc.d.site_xpos[s] - ROBOT.fk(sim.to_rad(q)[:5])[:3, 3]) < 1e-3
    assert np.allclose(sim.to_motor(sim.to_rad([1, 2, 3, 4, 5, 60])), [1, 2, 3, 4, 5, 60])


def test_jaw_opens_along_phi():
    for phi in (0.0, 0.8, -1.2):
        q = solve(np.array([0.2, 0.05, 0.03]), phi, np.zeros(5), False)
        assert q is not None
        a, b = (ROBOT.skeleton(np.append(q, math.radians(g)))[1] for g in (0, 40))
        d = b - a
        assert abs(math.remainder(math.atan2(d[1], d[0]) - phi, 2 * math.pi)) < 0.1, (phi, math.atan2(d[1], d[0]))


def test_pick_and_place():
    ok = 0
    for i in range(4):
        sc = sim.Scene(100 + i, randomize=False, target=("box", "mandarin")[i % 2], distractor="off")
        assert sc.label(sc.target) == 0
        seen = set()
        r = Expert(sc, np.random.default_rng(0), on_tick=lambda s, a: seen.add(s.label(s.target))).run()
        ok += r["success"] and {0, 1} <= seen
    assert ok >= 3, ok


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
