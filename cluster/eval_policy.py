"""Успешность в sim: политика и сценарный эксперт на одних и тех же новых сценах (зерна с 10 000).

python eval_policy.py --ckpt <.../pretrained_model> -n 100 [--disturb shift] [--workers 6] [--video файл.mp4]
python eval_policy.py --expert 0.005 -n 100
Успех: предмет лежит в миске в конце эпизода. Лимит 30 с модельного времени, как у эксперта.
"""
import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

import sim
from expert import Expert

BASE = 10_000


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return round(max(0, c - h), 3), round(min(1, c + h), 3)


class Policy:
    def __init__(self, ckpt, dev, n_action_steps=None, task="put the object into the bowl"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        self.torch, self.dev, self.task = torch, dev, task
        cfg = PreTrainedConfig.from_pretrained(ckpt)
        cfg.device = dev
        if n_action_steps:
            cfg.n_action_steps = n_action_steps
        self.net = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg).to(dev).eval()
        self.pre, self.post = make_pre_post_processors(cfg, ckpt, preprocessor_overrides={"device_processor": {"device": dev}})

    def reset(self):
        self.net.reset(), self.pre.reset(), self.post.reset()

    def __call__(self, ims, state):
        t = self.torch
        o = {f"observation.images.{c}": t.from_numpy(v).permute(2, 0, 1)[None].float() / 255 for c, v in ims.items()}
        o["observation.state"] = t.from_numpy(state.astype(np.float32))[None]
        o["task"] = [self.task]
        with t.inference_mode():
            return self.post(self.net.select_action(self.pre(o))).squeeze(0).float().cpu().numpy()


def rollout(pol, seed, disturb, max_s=30.0, keep=False):
    """Эпизод политики. Помеху включает тот же код, что у эксперта: фаза берется по высоте и удержанию."""
    rng = np.random.default_rng(seed + 7)
    sc = sim.Scene(seed, distractor=rng.choice(["off", "bowl"], p=[0.7, 0.3]))
    ex = Expert(sc, rng, disturb=disturb)
    pol.reset()
    frames, grabbed, done, p0 = [], False, 0, sc.pos(sc.target)
    for k in range(int(max_s * sim.FPS)):
        ims = {c: sc.render(c) for c in sim.CAMS}
        if keep:
            frames.append(np.hstack([ims[c] for c in sim.CAMS]))
        a = pol(ims, sc.state())
        ex.phase = "carry" if sc.held(sc.target) else "hover"
        ex._disturb()
        sc.step(a)
        grabbed |= sc.held(sc.target) and sc.pos(sc.target)[2] > p0[2] + 0.02
        done = done + 1 if sc.in_bowl(sc.target) else 0
        if done >= sim.FPS:  # секунду лежит в миске
            break
    r = dict(seed=seed, target=str(sc.target), distractor=str(sc.distractor), success=done > 0, lifted=bool(grabbed), s=(k + 1) / sim.FPS, fired=ex.fired)
    sc.close()
    return r, frames


def work(job):
    a, seeds, k = job
    out = []
    if a.expert is not None:
        for s in seeds:
            rng = np.random.default_rng(s + 7)
            sc = sim.Scene(s, distractor=rng.choice(["off", "bowl"], p=[0.7, 0.3]))
            r = Expert(sc, rng, noise=a.expert, disturb=a.disturb).run()
            out.append(dict(seed=s, target=str(sc.target), success=bool(r["success"]), lifted=None, s=r["ticks"] / sim.FPS, fired=r["disturb"] is not None))
        return out
    import torch
    torch.set_num_threads(1)
    pol = Policy(a.ckpt, a.device, a.n_action_steps)
    vid = []
    for j, s in enumerate(seeds):
        r, f = rollout(pol, s, a.disturb, keep=bool(a.video) and k == 0 and j < 6)
        out.append(r), vid.extend(f)
    if vid:
        import cv2
        v = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), sim.FPS, vid[0].shape[1::-1])
        for f in vid:
            v.write(f[..., ::-1])
        v.release()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"), ap.add_argument("--expert", type=float)
    ap.add_argument("-n", type=int, default=100), ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--disturb", choices=["shift", "drop", "snatch"]), ap.add_argument("--video")
    ap.add_argument("--n_action_steps", type=int), ap.add_argument("--device", default="cuda"), ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    t = time.time()
    with mp.get_context("spawn").Pool(a.workers) as p:
        res = [r for part in p.map(work, [(a, list(range(BASE + k, BASE + a.n, a.workers)), k) for k in range(a.workers)]) for r in part]
    ok = [r["success"] for r in res]
    rep = dict(что="эксперт, ошибка зрения %.0f мм" % (a.expert * 1000) if a.expert is not None else str(a.ckpt), помеха=a.disturb, n=len(res), успех=sum(ok),
               доля=round(np.mean(ok), 3), ci95=wilson(sum(ok), len(ok)), подняли=None if a.expert is not None else sum(r["lifted"] for r in res),
               по_предметам={o: f"{sum(r['success'] for r in res if r['target'] == o)}/{sum(r['target'] == o for r in res)}" for o in sim.Scene.OBJ},
               медиана_с_успешных=float(np.median([r["s"] for r in res if r["success"]] or [np.nan])), сработала_помеха=sum(r["fired"] for r in res), шаг_действий=a.n_action_steps)
    print(json.dumps(rep, ensure_ascii=False), f"{time.time() - t:.0f} с", flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(rep, эпизоды=res), ensure_ascii=False, indent=0))
