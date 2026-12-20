"""Скорость вывода на этом компьютере. python bench_mps.py <pretrained_model политики>; верификатор: verifier.py (все варианты, веса случайные)."""
import sys
import time

import numpy as np
import torch
import verifier as V

dev = "mps" if torch.backends.mps.is_available() else "cpu"


def run(name, f, n=150, warm=20):
    T = []
    for _ in range(n + warm):
        t = time.perf_counter()
        f()
        T.append((time.perf_counter() - t) * 1000)
    print(f"{name}: {dev}, медиана {np.median(T[warm:]):.1f} мс, p95 {np.percentile(T[warm:], 95):.1f} мс", flush=True)


with torch.no_grad():
    for n, v in V.VARIANTS.items():
        net = V.Net(*v).to(dev).eval()
        x = {c: torch.rand(1, v[1], V.H, V.W) for c in ("wrist", "scene")}
        run(f"верификатор {n} {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M",
            lambda: net({c: i.to(dev) for c, i in x.items()}, torch.zeros(1, 2, device=dev), torch.zeros(1, dtype=torch.long, device=dev)).cpu())
if len(sys.argv) > 1:
    from eval_policy import Policy
    pol = Policy(sys.argv[1], dev)
    ims = {c: np.random.randint(0, 255, (180, 320, 3), np.uint8) for c in ("wrist", "scene")}

    def chunk():
        pol.net.reset()  # пустая очередь: каждый вызов считает новую порцию действий
        pol(ims, np.zeros(6))
    run(f"политика {pol.net.config.type} {sum(p.numel() for p in pol.net.parameters()) / 1e6:.0f}M, порция {pol.net.config.n_action_steps} действий", chunk)
