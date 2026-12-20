"""Захваты 2026-12-20 на настоящей руке: сети и правила зрения на одних кадрах.

python real_photos.py nets results/verifier ../data/real/grasp     в окружении с torchvision
python real_photos.py rules - ../data/real/grasp              в окружении с requirements-vision.txt
python real_photos.py table                           сводка из results/real_photos_*.json
Метки по README.md съемки и глазами: (коробочка, мандарин), 0 потерян, 1 в губках, 2 в миске.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
VIEWS = ["000", "002", "011", "029", "033", "034", "042"]
# этап: (метка мандарина, гриппер %, поза: None = poses.jsonl, иначе (файл, строка))
NEW = {"hover": (0, 53, ("plan", 0)), "down": (0, 53, ("plan", 1)), "close": (1, 24.5, ("plan", 1)), "lift": (1, 24.5, ("plan", 0)),
       "carry": (1, 24.5, ("place", 1)), "drop": (2, 50, ("place", 1))}
OLD = {"hover": (0, 50.2, ("plan", 0)), "down": (0, 50.2, ("plan", 1)), "close": (1, 6.6, ("plan", 1)), "lift": (1, 4.3, ("plan", 0)),
       "carry": (1, 4.3, ("place", 1)), "drop": (1, 45, ("place", 1))}  # drop: остался на неподвижной губке


def rows(root):
    for sub, st in (("", NEW), ("try1", OLD)):
        d = Path(root) / sub
        pose = {int(r["i"]): r["q_cmd"] for r in map(json.loads, open(d / "poses.jsonl"))}
        for v in VIEWS:
            yield f"{sub}/{v}", d / v, 0, np.array(pose[int(v)], float)
        for s, (y, g, (f, k)) in st.items():
            yield f"{sub}/{s}", d / s, y, np.r_[np.load(d / f"{f}.npy")[k][:5], g]


def main():
    mode = sys.argv[1]
    if mode == "table":
        nets, rules = (json.loads((HERE / f"results/real_photos_{k}.json").read_text()) for k in ("nets", "rules"))
        allr = nets | {"правила зрения": rules}
        for n, R in allr.items():
            o = {}
            for q, want in (("в губках", 1), ("в миске", 2)):
                v = [(r["y"] == want, r[q]) for r in R]
                o[q] = dict(верно_да=f"{sum(y and (p or 0) > .5 for y, p in v)}/{sum(y for y, _ in v)}",
                            ложно_да=f"{sum((not y) and (p or 0) > .5 for y, p in v)}/{sum(not y for y, _ in v)}", нет_ответа=sum(p is None for _, p in v))
            print(n, json.dumps(o, ensure_ascii=False))
            for r in R:
                bad = [(q, r[q]) for q, w in (("в губках", 1), ("в миске", 2)) if (r[q] is None or (r[q] > .5) != (r["y"] == w))]
                if bad:
                    print("    ", r["кадр"], r["предмет"], "метка", r["y"], bad)
        return
    data = list(rows(sys.argv[3]))
    read = lambda p, c: cv2.imread(f"{p}_{('wrist', 'scene')[c]}.jpg")
    if mode == "nets":
        import torch
        from verifier import VARIANTS, gray, load
        res = {}
        for n in VARIANTS:
            net, _ = load(Path(sys.argv[2]) / n / f"{n}_s0.pt", "cpu")
            res[n] = []
            for name, p, y, q in data:
                im = {c: torch.from_numpy(cv2.resize(read(p, k), (160, 120), interpolation=cv2.INTER_AREA)[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255 for k, c in enumerate(("wrist", "scene"))}
                if net.ch == 1:
                    im = {c: gray(x) for c, x in im.items()}
                for o, obj in enumerate(("коробочка", "мандарин")):
                    with torch.no_grad():
                        pr = net(im, torch.full((1, 2), q[5] / 100).float(), torch.tensor([o])).softmax(1)[0].tolist()
                    res[n].append({"кадр": name, "предмет": obj, "y": y if o else 0, "в губках": round(pr[1], 3), "в миске": round(pr[2], 3)})
    else:
        sys.path[0] = str(HERE.parent)
        from agent.contracts import Frame, ObjectQuery
        from agent.perception import load
        v = load()
        Q = {"коробочка": ObjectQuery("розовая коробочка", "pink compact box", "pink"), "мандарин": ObjectQuery("мандарин", "mandarin orange")}
        bowl = ObjectQuery("миска", "glass bowl")
        res = []
        for name, p, y, q in data:
            fr = [Frame("wrist", read(p, 0), 0.0, q), Frame("scene", read(p, 1), 0.0, q)]
            for obj, oq in Q.items():
                a, b = v.check("in_gripper", oq, fr), v.check("in", oq, fr, ref=bowl)
                res.append({"кадр": name, "предмет": obj, "y": y if obj == "мандарин" else 0, "в губках": a if a is None else float(a), "в миске": b if b is None else float(b)})
    (HERE / f"results/real_photos_{mode}.json").write_text(json.dumps(res, ensure_ascii=False, indent=0))


main()
