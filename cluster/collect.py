"""Сбор демонстраций в LeRobotDataset, параллельно по процессам, затем слияние.

python collect.py demos 800 --workers 16 --out $WS/data/so101_demos
python collect.py verif 900 --workers 16 --out $WS/data/so101_verif

demos: только успешные эпизоды, включая отработанные помехи (для ACT). Один предмет или второй уже в миске.
verif: все подряд, с неудачами, промахами, отнятыми предметами и вторым предметом. Рядом кадры 160×120 в npz.
Зерна сцен: demos с 1 000 000, verif с 2 000 000, оценка политики с 10 000. Не пересекаются.
"""
import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

import sim
from expert import Expert

TASK = "put the object into the bowl"
VERIF_EVERY = 3  # каждый третий кадр в npz верификатора
IMG = {"dtype": "video", "shape": (sim.H, sim.W, 3), "names": ["height", "width", "channels"]}
VEC = {"dtype": "float32", "shape": (6,), "names": list(sim.JOINTS)}
INT = {"dtype": "int64", "shape": (1,), "names": None}
FEATURES = {
    "observation.images.wrist": IMG, "observation.images.scene": IMG, "observation.state": VEC, "action": VEC,
    "label.box": INT, "label.mandarin": INT, "label.disturbed": INT,  # 0 потерян, 1 в губках, 2 в миске
}


def episode(mode, seed):
    """→ (кадры, сведения)."""
    rng = np.random.default_rng(seed + 7)
    if mode == "demos":
        sc = sim.Scene(seed, distractor=rng.choice(["off", "bowl"], p=[0.7, 0.3]))
        kw = dict(noise=rng.choice([0, 0.003]), disturb=rng.choice([None, "shift", "drop"], p=[0.6, 0.2, 0.2]), jitter=rng.choice([0, 0.6]), speed=1.0)
    else:
        sc = sim.Scene(seed)
        kw = dict(noise=rng.choice([0, 0.008, 0.016], p=[0.5, 0.25, 0.25]), disturb=rng.choice([None, "shift", "drop", "snatch"], p=[0.4, 0.15, 0.2, 0.25]),
                  jitter=0.5, speed=rng.uniform(0.5, 1.2), tries=int(rng.integers(1, 4)))
    frames = []

    def on_tick(s, a):
        frames.append({
            "observation.images.wrist": s.render("wrist"), "observation.images.scene": s.render("scene"),
            "observation.state": s.state().astype(np.float32), "action": np.asarray(a, np.float32),
            "label.box": np.array([s.label("box")]), "label.mandarin": np.array([s.label("mandarin")]),
            "label.disturbed": np.array([int(ex.fired)]),
        })

    ex = Expert(sc, rng, on_tick=on_tick, **kw)
    info = ex.run()
    info |= dict(seed=int(seed), target=str(sc.target), distractor=str(sc.distractor), noise=float(kw["noise"]), phase=ex.phase)
    sc.close()
    return frames, info


def worker(job):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    mode, k, seeds, want, root = job
    ds = LeRobotDataset.create(f"local/{mode}_{k}", sim.FPS, FEATURES, root=root, robot_type="so101_sim", rgb_encoder=RGBEncoderConfig(preset=10),
                               streaming_encoding=True, encoder_threads=1, encoder_queue_maxsize=2000)
    infos, small, n = [], {a: [] for a in ("wrist", "scene", "state", "state_prev", "labels", "ep", "t", "disturbed")}, 0
    for seed in seeds:
        if n >= want:
            break
        try:
            frames, info = episode(mode, seed)
        except RuntimeError as e:  # раскладка не найдена
            print("пропуск", seed, e, flush=True)
            continue
        if mode == "demos" and (not info["success"] or len(frames) > 450):
            continue
        for f in frames:
            ds.add_frame({**f, "task": TASK})
        ds.save_episode()
        info["episode"], info["frames"] = n, len(frames)
        infos.append(info)
        n += 1
        if mode == "verif":
            for i in range(0, len(frames), VERIF_EVERY):
                f = frames[i]
                for c in sim.CAMS:
                    small[c].append(cv2.resize(f[f"observation.images.{c}"], (160, 120), interpolation=cv2.INTER_AREA))
                small["state"].append(f["observation.state"])
                small["state_prev"].append(frames[max(0, i - 5)]["observation.state"])
                small["labels"].append([f["label.box"][0], f["label.mandarin"][0]])
                small["ep"].append(info["seed"])
                small["t"].append(i)
                small["disturbed"].append(f["label.disturbed"][0])
    ds.finalize()
    if mode == "verif":
        np.savez(Path(root).parent / f"small_{k:02d}.npz", **{a: np.array(v) for a, v in small.items()})
    return infos


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["demos", "verif"])
    ap.add_argument("n", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from lerobot.datasets.aggregate import aggregate_datasets

    if a.out.exists():
        raise SystemExit(f"{a.out} уже есть: удалите сами, если не нужен")
    parts = a.out.with_name(a.out.name + "_parts")
    if parts.exists():
        raise SystemExit(f"{parts} уже есть (прошлый запуск оборвался?): удалите сами")
    parts.mkdir(parents=True)
    t, base, per = time.time(), {"demos": 1_000_000, "verif": 2_000_000}[a.mode], int(np.ceil(a.n / a.workers))
    jobs = [(a.mode, k, range(base + k * 10_000, base + k * 10_000 + per * 3), per, parts / f"p{k:02d}") for k in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as p:
        infos = p.map(worker, jobs, chunksize=1)
    print(f"сбор {time.time() - t:.0f} с", flush=True)
    aggregate_datasets([f"local/{a.mode}_{k}" for k in range(a.workers)], f"local/so101_{a.mode}", [j[4] for j in jobs], a.out)
    eps, off = [], 0
    for part in infos:
        for e in part:
            eps.append({**e, "episode": e["episode"] + off})
        off += len(part)
    (a.out / "episodes_info.json").write_text(json.dumps(eps, ensure_ascii=False, indent=0))
    if a.mode == "verif":
        z = [np.load(parts / f"small_{k:02d}.npz") for k in range(a.workers)]
        np.savez(a.out / "small.npz", **{f: np.concatenate([x[f] for x in z]) for f in z[0].files})
    shutil.rmtree(parts)
    ok = sum(e["success"] for e in eps)
    print(f"ГОТОВО {a.out}: эпизодов {len(eps)}, успешных {ok}, кадров {sum(e['frames'] for e in eps)}, {time.time() - t:.0f} с")
