"""Кадры робота 2026-12-20 (data/real, python download.py real): загрузка (кадр, углы) для проверок."""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from agent.contracts import Frame
D = ROOT / "data" / "real"
SETS = {"calib": D / "calib", "grasp": D / "grasp", "try1": D / "grasp" / "try1"}


def poses(name):
    return {r["i"]: np.array(r["state_before"]["present"], float) for r in map(json.loads, open(SETS[name] / "poses.jsonl"))}


def frame(name, i, cam, q=None, w=960):
    """cam 0 = гриппер, 1 = MacBook; i: номер позы или имя этапа."""
    n = f"{i:03d}" if isinstance(i, int) else i
    im = cv2.imread(str(SETS[name] / f"{n}_{('wrist', 'scene')[cam]}.jpg"))
    q = poses(name)[i] if q is None else np.asarray(q, float)
    return Frame("wrist" if cam == 0 else "scene", cv2.resize(im, (w, w * 9 // 16), interpolation=cv2.INTER_AREA) if w != im.shape[1] else im, float(hash((name, n)) % 10**6), q)


def stage_q(name="grasp"):
    """Углы этапов из планов: hover, down, carry, drop, folded."""
    d = SETS[name]
    p, c = np.load(d / "plan.npy"), np.load(d / "place.npy")
    return {"hover": p[-2], "down": p[-1], "lift": p[-2], "carry": c[1], "drop": c[1]}
