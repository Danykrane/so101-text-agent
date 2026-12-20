"""Верификатор навыков: два кадра + гриппер + какой предмет → 0 потерян, 1 в губках, 2 в миске.

python verifier.py train --data $WS/data/so101_verif/small.npz --out $WS/runs/verifier [--real $WS/data/real]
python verifier.py real  --out <папка с моделями> --real <папка с task_box.npz и task_mandarin.npz>
python verifier.py bench --out <папка>          скорость на этом компьютере (MPS или CUDA)

Вход гриппера: процент сейчас и 0.25 с назад. Команда гриппера не берется: в реальных записях ее нет.
Серые модели нужны, потому что реальные записи серые 160×120 (цвет есть только в фото).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NAMES = ("потерян", "в губках", "в миске")
W, H = 160, 120
VARIANTS = {  # имя: (сеть, каналов, гриппер, камеры)
    "small_gray": ("small", 1, True, ("wrist", "scene")),
    "resnet_gray": ("resnet", 1, True, ("wrist", "scene")),
    "resnet_color": ("resnet", 3, True, ("wrist", "scene")),
    "resnet_gray_wrist": ("resnet", 1, True, ("wrist",)),
    "resnet_gray_nogrip": ("resnet", 1, False, ("wrist", "scene")),
}


class Net(nn.Module):
    def __init__(self, kind, ch, grip, cams, pretrained=False):
        super().__init__()
        self.grip, self.cams, self.ch, self.rgb_in = grip, cams, ch, kind == "resnet"
        if kind == "small":
            def enc():
                L, c = [], ch
                for o in (24, 48, 96, 128):
                    L += [nn.Conv2d(c, o, 5 if c == ch else 3, 2, 2 if c == ch else 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                          nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
                    c = o
                return nn.Sequential(*L, nn.AvgPool2d(2), nn.Flatten(), nn.Linear(128 * 4 * 5, 128), nn.ReLU())
            d = 128
        else:
            import torchvision

            def enc():
                m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
                m.fc = nn.Identity()
                return m
            d = 512
        self.enc = nn.ModuleList(enc() for _ in cams)
        self.head = nn.Sequential(nn.Linear(d * len(cams) + 4, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 3))

    def forward(self, ims, grip, obj):
        """ims: {камера: B×ch×H×W в 0..1}, grip: B×2 (проценты/100), obj: B (0 коробочка, 1 мандарин)."""
        z = []
        for c, e in zip(self.cams, self.enc):
            x = (ims[c] - 0.45) / 0.25
            z.append(e(x.expand(-1, 3, -1, -1) if self.rgb_in else x))
        g = grip if self.grip else torch.zeros_like(grip)
        return self.head(torch.cat(z + [g, F.one_hot(obj, 2).float()], 1))


def gray(x):  # B×3×H×W → B×1×H×W
    return (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)


def augment(x):
    """Сдвиг, поворот, масштаб, свет, размытие, шум, заплатка. x: B×C×H×W, 0..1."""
    B, C = x.shape[:2]
    r = lambda a, b, *s: torch.empty(B, *s, device=x.device).uniform_(a, b)
    an, sc = r(-0.07, 0.07), r(0.9, 1.1)
    th = torch.stack([torch.stack([sc * an.cos(), -an.sin() * sc, r(-0.08, 0.08)], 1), torch.stack([an.sin() * sc, sc * an.cos(), r(-0.08, 0.08)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    x = x.clamp(1e-3, 1) ** torch.exp(r(-0.7, 0.7, 1, 1, 1))
    x = (x - 0.5) * r(0.5, 1.3, 1, 1, 1) + 0.5 + r(-0.25, 0.2, 1, 1, 1)
    if C == 3:
        x = x * r(0.85, 1.15, 3, 1, 1)
    k = torch.rand(B, device=x.device) < 0.5
    for _ in range(int(torch.randint(1, 4, ()))):
        x = torch.where(k[:, None, None, None], F.avg_pool2d(x, 3, 1, 1), x)
    x = x + torch.randn_like(x) * r(0, 0.06, 1, 1, 1)
    yy, xx = torch.meshgrid(torch.arange(x.shape[2], device=x.device), torch.arange(x.shape[3], device=x.device), indexing="ij")
    cy, cx, s = r(0, x.shape[2], 1, 1), r(0, x.shape[3], 1, 1), r(0, 14, 1, 1)
    m = ((yy[None] - cy).abs() < s) & ((xx[None] - cx).abs() < s * 1.5)
    return torch.where(m[:, None], r(0, 1, 1, 1, 1), x).clamp(0, 1)


class Data:
    def __init__(self, path, dev):
        z = np.load(path)
        self.im = {c: torch.from_numpy(z[c]).permute(0, 3, 1, 2).to(dev) for c in ("wrist", "scene")}
        self.grip = torch.tensor(np.stack([z["state"][:, 5], z["state_prev"][:, 5]], 1) / 100, dtype=torch.float32, device=dev)
        self.y = torch.tensor(z["labels"], device=dev)
        self.ep, self.disturbed = z["ep"], z["disturbed"]
        eps = np.unique(self.ep)  # разбиение по сценам: все кадры сцены в одной части
        np.random.default_rng(0).shuffle(eps)
        n = len(eps)
        part = {"train": eps[: int(0.7 * n)], "val": eps[int(0.7 * n) : int(0.85 * n)], "test": eps[int(0.85 * n) :]}
        assert not set(part["train"]) & set(part["test"]) and not set(part["val"]) & set(part["test"])
        self.idx = {k: np.flatnonzero(np.isin(self.ep, v)) for k, v in part.items()}

    def batch(self, i, o, ch, aug):
        ims = {c: v[i].float() / 255 for c, v in self.im.items()}
        if ch == 1:
            ims = {c: gray(v) for c, v in ims.items()}
        g = self.grip[i]
        if aug:
            ims = {c: augment(v) for c, v in ims.items()}
            if np.random.random() < 0.15:  # боковой камеры может не быть
                ims["scene"] = torch.zeros_like(ims["scene"])
            g = g + torch.randn(len(g), 1, device=g.device) * 0.025 + torch.randn_like(g) * 0.004
        return ims, g, o, self.y[i, o]


def scores(y, p, ep=None, boot=1000):
    """balanced accuracy, macro F1, ложные подтверждения и отказы для Pick (класс 1) и Place (класс 2)."""
    y, p = np.asarray(y), np.asarray(p)

    def one(y, p):
        C = np.zeros((3, 3))
        np.add.at(C, (y, p), 1)
        has = C.sum(1) > 0
        rec = np.diag(C)[has] / C.sum(1)[has]
        f1 = 2 * np.diag(C) / np.maximum(C.sum(0) + C.sum(1), 1)
        o = {"bal_acc": rec.mean(), "macro_f1": f1[has].mean()}
        for k, n in ((1, "pick"), (2, "place")):
            neg, pos = C.sum() - C[k].sum(), C[k].sum()
            o[f"{n}_false_ok"] = (C[:, k].sum() - C[k, k]) / neg if neg else np.nan  # подтвердил, а на деле нет
            o[f"{n}_false_no"] = (pos - C[k, k]) / pos if pos else np.nan  # отказал, а на деле да
        return o, C

    o, C = one(y, p)
    out = {k: round(float(v), 4) for k, v in o.items()} | {"confusion": C.astype(int).tolist(), "n": len(y)}
    if ep is not None:  # 95 % интервал бутстрепом по сценам, а не по кадрам
        rng, u = np.random.default_rng(0), np.unique(ep)
        by = {e: np.flatnonzero(ep == e) for e in u}
        b = [one(y[i], p[i])[0] for i in (np.concatenate([by[e] for e in rng.choice(u, len(u))]) for _ in range(boot))]
        for k in o:
            out[k + "_ci"] = np.round(np.nanpercentile([x[k] for x in b], [2.5, 97.5]), 4).tolist()
        out["scenes"] = len(u)
    return out


@torch.no_grad()
def predict(net, data, idx, ch, dev):
    net.eval()
    P = {}
    for o in (0, 1):
        P[o] = torch.cat([net(*data.batch(i, torch.full((len(i),), o, device=dev), ch, False)[:3]).softmax(1) for i in torch.tensor(idx, device=dev).split(512)]).cpu().numpy()
    return P


# --- реальные записи -------------------------------------------------------------------------

# Разметка глазами по кадрам 2026-12-19 (записи не выложены): (с, по, коробочка, мандарин). Переходы и захват за угол 175–203 с исключены.
REAL = {
    "task_box": [(0, 174, 0, 0), (204, 212, 0, 0), (216, 329, 1, 0), (331, 343, 2, 0)],
    "task_mandarin": [(0, 39, 2, 0), (45, 106, 2, 1), (109, 119, 2, 2)],
}


def load_real(root, hz=4):
    out = []
    for n, seg in REAL.items():
        z = np.load(Path(root) / f"{n}.npz")
        t0, lo, hi = z["t_enc"][0], z["rmin"][5], z["rmax"][5]
        g = (z["raw"][:, 5] - lo) / (hi - lo)
        for a, b, box, man in seg:
            for t in np.arange(a, b, 1 / hz) + t0:
                at = lambda s: min(np.searchsorted(z["t_enc"], s), len(g) - 1)
                out.append((n, t - t0, g[at(t)], g[at(t - 0.25)], box, man, *(min(np.searchsorted(z[f"t_cam{c}"], t), len(z[f"t_cam{c}"]) - 1) for c in (0, 1))))
    frames = {n: [np.load(Path(root) / f"{n}.npz")[f"frames_cam{c}"] for c in (0, 1)] for n in REAL}
    ims = {c: torch.from_numpy(np.stack([frames[r[0]][k][r[6 + k]] for r in out]))[:, None].float() / 255 for k, c in enumerate(("wrist", "scene"))}
    return out, ims


@torch.no_grad()
def real_eval(net, root, dev, save=None):
    """Реальные записи, серые кадры. Сдвиг света не подгоняется: честный перенос без дообучения."""
    net.eval()
    rows, ims = load_real(root)
    g = torch.tensor([[r[2], r[3]] for r in rows], dtype=torch.float32)
    res, Y, P = {}, [], []
    for o, name in ((0, "коробочка"), (1, "мандарин")):
        p = torch.cat([net({c: v[i].to(dev) for c, v in ims.items()}, g[i].to(dev), torch.full((len(i),), o, device=dev)).softmax(1).cpu() for i in torch.arange(len(rows)).split(256)]).numpy()
        y = np.array([r[4 + o] for r in rows])
        for n in REAL:
            k = np.array([r[0] == n for r in rows])
            res[f"{n} / {name}"] = {NAMES[c]: f"{(p[k].argmax(1)[y[k] == c] == c).mean():.2f} (n={int((y[k] == c).sum())})" for c in range(3) if (y[k] == c).any()}
        Y.append(y), P.append(p)
        if save:
            np.savez(f"{save}_{o}.npz", t=[r[1] for r in rows], rec=[r[0] for r in rows], y=y, p=p)
    res["всего"] = scores(np.concatenate(Y), np.concatenate(P).argmax(1))
    return res


# --- обучение --------------------------------------------------------------------------------


def train(a):
    dev = "cuda" if torch.cuda.is_available() else "mps"
    d = Data(a.data, dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("кадров", {k: len(v) for k, v in d.idx.items()}, "классы (короб., манд.)", [np.bincount(d.y[:, o].cpu(), minlength=3).tolist() for o in (0, 1)], flush=True)
    rep = {}
    flat = lambda idx: (np.concatenate([d.y[idx, o].cpu().numpy() for o in (0, 1)]), np.concatenate([d.ep[idx]] * 2))
    # точка отсчета: дерево только по гриппер-датчику и предмету, без камер
    from sklearn.tree import DecisionTreeClassifier
    X = lambda idx: np.concatenate([np.c_[d.grip[idx].cpu().numpy(), np.full(len(idx), o)] for o in (0, 1)])
    tree = DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=0).fit(X(d.idx["train"]), flat(d.idx["train"])[0])
    y, ep = flat(d.idx["test"])
    rep["gripper_only"] = {"sim": scores(y, tree.predict(X(d.idx["test"])), ep)}
    if a.real:
        rows, _ = load_real(a.real)
        rep["gripper_only"]["real"] = {"всего": scores(np.concatenate([[r[4 + o] for r in rows] for o in (0, 1)]), tree.predict(np.concatenate([[[r[2], r[3], o] for r in rows] for o in (0, 1)])))}
    ti = torch.tensor(d.idx["train"], device=dev)
    cnt = torch.bincount(d.y[ti].flatten(), minlength=3).float()
    for name in a.variants.split(","):
        for seed in range(a.seeds):
            torch.manual_seed(seed), np.random.seed(seed)
            kind, ch, grip, cams = VARIANTS[name]
            net = Net(kind, ch, grip, cams, pretrained=True).to(dev)
            steps = a.epochs * len(ti) // a.batch
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3 if kind == "small" else 3e-4, weight_decay=1e-2)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in opt.param_groups], total_steps=steps + 1)
            best, t0 = (-1, None), time.time()
            for s in range(1, steps + 1):
                net.train()
                i = ti[torch.randint(len(ti), (a.batch,), device=dev)]
                o = torch.randint(0, 2, (a.batch,), device=dev)
                ims, g, o, y = d.batch(i, o, ch, True)
                with torch.autocast(dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16, enabled=dev == "cuda"):
                    out_ = net(ims, g, o)
                loss = F.cross_entropy(out_.float(), y, weight=(cnt.sum() / cnt / 3).clamp(max=4), label_smoothing=0.03)
                opt.zero_grad(), loss.backward(), opt.step(), sch.step()
                if s % max(1, steps // 8) == 0:
                    P = predict(net, d, d.idx["val"], ch, dev)
                    v = scores(flat(d.idx["val"])[0], np.concatenate([P[0], P[1]]).argmax(1))["bal_acc"]
                    print(f"{name} s{seed} шаг {s}/{steps} loss {loss.item():.3f} val {v:.4f} {time.time() - t0:.0f} с", flush=True)
                    if v > best[0]:
                        best = (v, {k: x.detach().clone() for k, x in net.state_dict().items()})
            net.load_state_dict(best[1])
            P = predict(net, d, d.idx["test"], ch, dev)
            y, ep = flat(d.idx["test"])
            r = {"val": best[0], "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 2), "sim": scores(y, np.concatenate([P[0], P[1]]).argmax(1), ep)}
            dis = np.concatenate([d.disturbed[d.idx["test"]]] * 2) > 0
            if dis.any():
                r["sim_after_disturbance"] = scores(y[dis], np.concatenate([P[0], P[1]]).argmax(1)[dis], ep[dis])
            torch.save({"variant": name, "state": best[1]}, out / f"{name}_s{seed}.pt")
            if a.real and ch == 1:
                r["real"] = real_eval(net, a.real, dev, save=str(out / f"real_{name}_s{seed}"))
            rep[f"{name}_s{seed}"] = r
            (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
            print(name, seed, json.dumps({k: v for k, v in r["sim"].items() if "ci" not in k}, ensure_ascii=False), "| real", json.dumps(r.get("real", {}).get("всего"), ensure_ascii=False), flush=True)
    print("VERIFIER_OK")


def load(path, dev):
    z = torch.load(path, map_location="cpu")
    net = Net(*VARIANTS[z["variant"]])
    net.load_state_dict(z["state"])
    return net.to(dev).eval(), z["variant"]


@torch.no_grad()
def bench(a):
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    for f in sorted(Path(a.out).glob("*_s0.pt")):
        net, n = load(f, dev)
        x = {c: torch.rand(1, net.ch, H, W) for c in ("wrist", "scene")}
        T = []
        for _ in range(220):
            t = time.perf_counter()
            net({c: v.to(dev) for c, v in x.items()}, torch.zeros(1, 2, device=dev), torch.zeros(1, dtype=torch.long, device=dev)).cpu()
            T.append((time.perf_counter() - t) * 1000)
        print(f"{n}: {dev}, медиана {np.median(T[20:]):.1f} мс, p95 {np.percentile(T[20:], 95):.1f} мс")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "real", "bench"])
    p.add_argument("--data"), p.add_argument("--out", required=True), p.add_argument("--real")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--epochs", type=int, default=12), p.add_argument("--batch", type=int, default=128)
    a = p.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "bench":
        bench(a)
    else:
        for f in sorted(Path(a.out).glob("*gray*.pt")):
            print(f.name, json.dumps(real_eval(load(f, "cpu")[0], a.real, "cpu"), ensure_ascii=False, indent=1))
