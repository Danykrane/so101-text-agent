"""Верификаторы в моменты решения: через 1 с после закрытия, когда губки стоят (взял?) и через 0.5 с после раскрытия (положил?).

python moments.py <pred.npz> <episodes_info.json>. Спрашиваем про предмет, который эксперт брал. Порог вероятности 0.5.
Правило «губки уперлись»: гриппер не закрылся дальше порога, порог выбран на val."""
import json
import sys

import numpy as np
from verifier import VARIANTS



def wilson(k, n, s=1.96):
    c, d = (k / n + s * s / 2 / n) / (1 + s * s / n), s / (1 + s * s / n) * (k / n * (1 - k / n) / n + s * s / 4 / n / n) ** 0.5
    return max(0, c - d), min(1, c + d)


z = np.load(sys.argv[1])
target = {e["seed"]: int(e["target"] == "mandarin") for e in json.load(open(sys.argv[2]))}


def moments(part):
    """→ (индексы кадров Pick, Place)."""
    ep, g, gp = z[f"{part}_ep"], z[f"{part}_state"][:, 5], z[f"{part}_state_prev"][:, 5]
    pick, place, before = [], [], []  # before: последний кадр с закрытыми губками перед раскрытием
    for e in np.unique(ep):
        i = np.flatnonzero(ep == e)
        assert (np.diff(z[f"{part}_t"][i]) == 3).all()
        opened, closed, shut = False, False, None
        for k, j in enumerate(i):
            if g[j] > 45:
                if closed and k + 3 < len(i):
                    place.append(i[k + 3])
                    before.append(shut)
                opened, closed = True, False
            elif closed and abs(g[j] - gp[j]) < 1.5:
                shut = j
            elif opened and not closed and abs(g[j] - gp[j]) < 1.5 and k + 7 < len(i):
                if (g[i[k : k + 8]] < 45).all() and abs(g[i[k + 7]] - gp[i[k + 7]]) < 1.5:  # губки стоят
                    pick.append(i[k + 7])
                opened, closed, shut = False, True, j
    return np.array(pick), np.array(place), np.array(before)


def rate(y, p):
    """Ложные подтверждения и отказы, 95 % интервал Уилсона (на сцену приходится 1.2 момента, считаем их независимыми)."""
    def s(k, n):
        a, b = wilson(k, n)
        return f"{k}/{n} = {k / n:.1%} [{a:.1%}, {b:.1%}]"
    return dict(ложно_да=s(int(p[~y].sum()), int((~y).sum())), ложно_нет=s(int((~p[y]).sum()), int(y.sum())))


M = {p: moments(p) for p in ("val", "test")}
T = {p: np.array([target[e] for e in z[f"{p}_ep"]]) for p in M}
g = lambda p, i: z[f"{p}_state"][i, 5]
yv = z["val_labels"][M["val"][0], T["val"][M["val"][0]]] == 1
th = min(np.arange(5, 30, 0.5), key=lambda t: ((g("val", M["val"][0]) > t) != yv).mean())
out = {"порог губок, %": float(th)}
for k, (name, c) in enumerate((("взял", 1), ("положил", 2))):
    i = M["test"][k]
    y, ep = z["test_labels"][i, T["test"][i]] == c, z["test_ep"][i]
    r = out[name] = {"моментов": len(i), "сцен": len(np.unique(ep))}
    r["правило губок"] = rate(y, g("test", M["test"][0 if c == 1 else 2]) > th)  # «положил»: держали до самого раскрытия
    for n in VARIANTS:
        r[n] = rate(y, z[f"test_p_{n}"][i, T["test"][i], c] > 0.5)
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open("results/verifier/moments.json", "w"), ensure_ascii=False, indent=1)

# из чего состоят отрицательные случаи: помеха, метка второго предмета, проценты губок
for k in (0, 1):
    i = M["test"][k]
    bad = i[z["test_labels"][i, T["test"][i]] != k + 1]
    print(("не взял", "не положил")[k], [(int(z["test_ep"][j]) % 1_000_000, "манд" if T["test"][j] else "кор", z["test_labels"][j].tolist(), round(float(g("test", j))), int(z["test_disturbed"][j])) for j in bad])
