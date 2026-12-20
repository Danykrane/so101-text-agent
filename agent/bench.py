"""Стенд: настоящие robotd --sim --scene и agentd на свободных портах, команды по HTTP.
Успех проверяется по правде сцены, а не по словам агента.

.venv/bin/python -m agent.bench demo 40             каждый сценарий один раз, с журналом (вторым аргументом часть имени)
.venv/bin/python -m agent.bench run 40 50 out.json  случайные сцены: скорость °/с, сцен на сценарий, файл
.venv/bin/python -m agent.bench table out*.json     таблица
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import os
import socket
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request

import numpy as np

from agent.sim import BOARD, Scene
from kinematics import HERE

BOWL = "возьми розовую палетку и положи в стеклянную емкость"
CORNER = "достань палетку и положи в крайний правый угол дощечки, на которой ты стоишь"
ROUND = "сложи все в миску, потом достань и расставь"
START = {"shoulder_pan": -7.2, "shoulder_lift": -100, "elbow_flex": 83.4, "wrist_flex": 82.6, "wrist_roll": 98.6, "gripper": 0.8}


def free_port(kind=socket.SOCK_STREAM) -> int:
    with socket.socket(socket.AF_INET, kind) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(port: int, path: str, body: dict | None = None, timeout: float = 5.0) -> dict:
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", data), timeout=timeout) as r:
        return json.loads(r.read())


def until(fn, timeout: float, what: str, period: float = 0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            out = fn()
            if out:
                return out
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(period)
    raise TimeoutError(what)


class Rig:
    def __init__(self, speed: float = 60.0, log=subprocess.DEVNULL):
        self.r, self.a, udp = free_port(), free_port(), free_port(socket.SOCK_DGRAM)
        run = lambda *args: subprocess.Popen([sys.executable, *map(str, args)], cwd=HERE, stdout=log, stderr=log)  # noqa: E731
        self.robotd = run("robotd.py", "--sim", "--scene", "--cameras", "", "--http-port", self.r, "--udp-port", udp)
        self.agentd = run("agentd.py", "--port", self.a, "--robotd", f"http://127.0.0.1:{self.r}", "--udp-port", udp)
        try:
            until(lambda: http(self.r, "/state")["connected"], 20, "robotd не поднялся")
            http(self.r, "/torque", {"on": True})
            until(lambda: http(self.a, "/status")["ready"], 20, "agentd не поднялся")
        except BaseException:
            self.close()
            raise
        self.speed = speed

    def close(self) -> None:
        for p in (self.agentd, self.robotd):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(8)
                except subprocess.TimeoutExpired:
                    p.kill()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def scene(self) -> dict:
        return http(self.r, "/sim")

    def reset(self, seed: int = 0) -> None:
        http(self.r, "/speed", {"arm": 60})
        http(self.r, "/move", {"joints": START, "timeout": 10}, 15)
        http(self.r, "/sim", {"event": "reset", "seed": seed})
        http(self.r, "/speed", {"arm": self.speed})

    def run(self, text: str, phase: str | None = None, delay: float = 0.0, event: dict | None = None, timeout: float = 100.0, at=None) -> dict:
        """Выполнить команду; event уходит в сцену через delay секунд после первого входа в phase."""
        since = max([e["seq"] for e in http(self.a, "/status")["events"]], default=0)
        http(self.a, "/command", {"text": text, "at": at})
        seen, fired, path, react = None, None, 0, None

        def finished():
            nonlocal seen, fired, path, react
            s = http(self.a, f"/status?since={since}")
            if phase and seen is None:
                seen = next((e["t"] for e in s["events"] if e["phase"] == phase), None)
            if event and fired is None and seen is not None and time.time() >= seen + delay:
                body = event(self.scene()) if callable(event) else event
                if body:
                    path = http(self.r, "/state")["path"]["id"]
                    http(self.r, "/sim", body)
                    fired = time.time()
            if fired and react is None and http(self.r, "/state")["path"]["id"] > path:
                react = time.time() - fired
            return s if not s["busy"] else None

        s = until(finished, timeout, f"задача не закончилась за {timeout:.0f} с")
        ev = s["events"]
        end = next((e["t"] for e in ev if e["phase"] == "celebrate"), ev[-1]["t"])  # радость в замер не входит
        after = [e for e in ev if fired and e["t"] > fired]
        return {"phase": s["phase"], "error": s["error"], "time": end - ev[0]["t"], "events": ev, "fired": fired,
                "notice": next((e["t"] - fired for e in after if e["phase"] == "recover"), None),
                "react": react, "scene": self.scene()}




# --- сценарии: команда, помеха, проверка по сцене ------------------------------------------------

def obj(scene, name):
    return scene["objects"][name]


def in_bowl(name):
    return lambda r: obj(r["scene"], name)["inside"] == "bowl"


def in_corner(r) -> bool:
    """Предмет на доске, центр не дальше 75 мм от дальнего правого угла."""
    x, y, _ = obj(r["scene"], "palette")["xyz"]
    cx, cy, _ = r["scene"]["board"][2]
    return x < cx and y > cy - 0.01 and math.hypot(x - cx, y - cy) < 0.075 and not r["scene"]["held"]


def not_on_top(r) -> bool:
    """Угол занят мандарином: встать рядом или честно отказаться, но не класть на него."""
    z = obj(r["scene"], "palette")["xyz"][2]
    return in_corner(r) and z < 0.02 if r["phase"] == "done" else any(w in r["error"].lower() for w in ("занято", "мешают"))


def beside(name, ref, sign=None):
    def check(r) -> bool:
        a, b = np.array(obj(r["scene"], name)["xyz"]), np.array(obj(r["scene"], ref)["xyz"])
        d = math.hypot(*(a - b)[:2])
        return r["phase"] == "done" and d < 0.19 and not obj(r["scene"], name)["inside"] and r["scene"]["held"] is None and (sign is None or (a - b)[1] * sign > 0.5 * d)
    return check


def free_spot(scene, rng, name) -> list[float]:
    """Свободная достижимая точка стола для помехи."""
    while True:
        r, a = rng.uniform(0.14, 0.24), math.radians(rng.uniform(-55, 55))
        x, y = 0.039 + r * math.cos(a), r * math.sin(a)
        R = max(obj(scene, name)["size"][:2]) / 2
        if all(math.hypot(x - o["xyz"][0], y - o["xyz"][1]) > R + max(o["size"][:2]) / 2 + 0.03
               for n, o in scene["objects"].items() if n != name):
            return [x, y]


def to_free(kind, name, **kw):
    return lambda scene, rng: {"event": kind, "name": name, "to": free_spot(scene, rng, name), **kw}


def both(*checks):
    return lambda r: all(c(r) for c in checks)


def joy(r) -> bool:
    return any(e["phase"] == "celebrate" for e in r["events"])


def apart(r) -> bool:
    """Мелочь стоит на доске по отдельности: не в миске, не друг на друге, между предметами влезают губки."""
    o = r["scene"]["objects"]
    a, b = o["palette"], o["mandarin"]
    d = math.hypot(a["xyz"][0] - b["xyz"][0], a["xyz"][1] - b["xyz"][1])
    return not a["inside"] and not b["inside"] and d > 0.09 and max(a["xyz"][2], b["xyz"][2]) < 0.03 and not r["scene"]["held"]


def told(r, word: str) -> bool:
    return any(word in e["text"] for e in r["events"])


FIRST = "возьми мандарин и положи в миску"
ALL_IN = both(in_bowl("palette"), in_bowl("mandarin"), joy)
LIVE = lambda name, after, near=1.0: lambda scene, rng: {"event": "live", "name": name, "after": after, "near": near}  # noqa: E731
DROP = lambda scene, rng: {"event": "drop"} if scene["held"] else None  # noqa: E731
IN_CORNER = BOARD[2] + [-0.035, 0.035]  # предмет, который стоит в дальнем правом углу
TO_CORNER = lambda scene, rng: {"event": "move", "name": "mandarin", "to": IN_CORNER.tolist()}  # noqa: E731
SCENARIOS = {  # имя: (команда, фаза помехи, задержка в долях секунды движения при 40 °/с, помеха, проверка)
    "миска": (BOWL, None, 0, None, in_bowl("palette")),
    "угол": (CORNER, None, 0, None, in_corner),
    "мандарин": ("переложи мандарин в миску", None, 0, None, in_bowl("mandarin")),
    "сдвинули": (BOWL, "approach", 0.4, to_free("move", "palette"), in_bowl("palette")),
    "отняли": (BOWL, "lift", 1.0, to_free("take", "palette", after=0.5), in_bowl("palette")),
    "уронил": (BOWL, "lift", 1.0, DROP, in_bowl("palette")),
    "миску переставили": (BOWL, "lift", 0.5, to_free("move", "bowl"), in_bowl("palette")),
    "угол заняли": (CORNER, "lift", 0.5, TO_CORNER, not_on_top),
    "рядом": ("положи мандарин рядом с миской", None, 0, None, beside("mandarin", "bowl")),
    "справа": ("возьми палетку и поставь справа от миски", None, 0, None, beside("palette", "bowl", -1)),
    "на доску": ("возьми палетку и положи на доску", None, 0, None, lambda r: r["phase"] == "done" and not r["scene"]["held"]),
    "в руку": ("дай мне мандарин", "place", 1.0, lambda s, rng: {"event": "take", "name": "mandarin"}, lambda r: r["phase"] == "done"),
    "унесли": (BOWL, "lift", 1.0, lambda s, rng: {"event": "take", "name": "palette"}, lambda r: r["phase"] == "failed" and "Не вижу" in r["error"]),
    "нет на столе": ("возьми красный кубик", None, 0, None, lambda r: r["phase"] == "failed" and "Не вижу" in r["error"]),
    "кот": (BOWL, "lift", 0.3, LIVE("кот", 2.0), in_bowl("palette")),
    "кот далеко": (BOWL, "approach", 0.3, LIVE("кот", 60.0, 0.3), lambda r: in_bowl("palette")(r) and not told(r, "жду") and not told(r, "отгоняю")),
    "кот подошел": (BOWL, "approach", 0.3, LIVE("кот", 60.0, 0.6), lambda r: in_bowl("palette")(r) and not told(r, "жду") and told(r, "отгоняю")),
    "рука в зоне": (BOWL, "approach", 0.3, LIVE("рука", 1.5), in_bowl("palette")),
    "прилип": ("положи мандарин в миску", "lift", 0.3, {"event": "stick"}, lambda r: r["phase"] == "failed" and "осталось на губках" in r["error"] and not joy(r)),
    "сложи все": ("сложи все в миску", None, 0, None, ALL_IN),
    "два предмета": ("положи мандарин и палетку в миску", None, 0, None, ALL_IN),
    "вторая фраза": ([BOWL, "достань палетку из миски и положи на доску"], None, 0, None, lambda r: r["phase"] == "done" and not obj(r["scene"], "palette")["inside"] and not r["scene"]["held"]),
    "уже в миске": ([FIRST, "сложи палетку в миску", ROUND], None, 0, None, lambda r: apart(r) and joy(r) or told(r, "Все уже внутри") and not r["scene"]["held"]),
    "мандарин в губках": (["возьми мандарин", "сложи все в миску"], None, 0, None, ALL_IN),
    "центр": ("возьми палетку и положи в центр доски", None, 0, None, lambda r: r["phase"] == "done" and not r["scene"]["held"]),
    "из угла в угол": ([CORNER, "возьми палетку и положи в дальний левый угол", "возьми палетку и положи в центр"], None, 0, None, lambda r: r["phase"] == "done" and not r["scene"]["held"]),
    "в непустую миску": ([FIRST, "сложи все в миску"], None, 0, None, ALL_IN),
    "тесная миска": ([FIRST, ROUND], None, 0, None, lambda r: apart(r) and joy(r) or ("тесно" in r["error"] or "прижат" in r["error"]) and not joy(r) and not r["scene"]["held"]),
    "полный круг": (ROUND, None, 0, None, both(apart, joy)),
    "помеха в цепочке": (ROUND, "lift", 0.5, DROP, both(apart, joy)),
    "унесли в цепочке": ("сложи все в миску", "lift", 0.5, lambda s, rng: {"event": "take", "name": s["held"]} if s["held"] else None,
                         lambda r: r["phase"] == "done" and "1 из 2" in r["error"] and not joy(r)),
    "сложись": ("сложись", None, 0, None, lambda r: r["phase"] == "done"),
    "щелчок": ("положи мандарин в миску", None, 0, None, lambda r: in_bowl("mandarin2")(r) and not in_bowl("mandarin")(r) and joy(r)),
    "осмотрись": ("осмотрись", None, 0, None, lambda r: r["phase"] == "done" and not r["scene"]["hits"] and all(o["xyz"][2] < 0.04 for o in r["scene"]["objects"].values())),
}
MAIN = ("миска", "угол", "мандарин")
CHAIN = ("сложи все", "два предмета", "вторая фраза", "полный круг", "помеха в цепочке", "в непустую миску", "щелчок")
TROUBLE = ("сдвинули", "отняли", "уронил", "миску переставили", "угол заняли", "кот")


@functools.cache
def seeds(name: str, n: int) -> list[int]:
    """Первые n сцен, где задача выполнима: для «угла» в углу ничего не стоит."""
    def free(seed) -> bool:
        return all(math.hypot(*(o.xyz[:2] - IN_CORNER)) > max(o.size[:2]) / 2 + 0.065
                   for k, o in Scene(seed).objects.items() if k != "palette")
    return list(itertools.islice((s for s in itertools.count(1) if SCENARIOS[name][0] != CORNER or free(s)), n))


def trial(rig: Rig, name: str, seed: int) -> dict:
    text, phase, delay, event, check = SCENARIOS[name]
    rng = np.random.default_rng(seed + 1000)
    rig.reset(seed)
    texts = text if isinstance(text, list) else [text]
    for t in texts[:-1]:
        rig.run(t)
    at = None
    if name == "щелчок":  # на столе два мандарина, щелкнули по второму; место на карте примерное
        s = rig.scene()
        s["objects"]["mandarin2"] = s["objects"]["mandarin"]
        to = free_spot(s, rng, "mandarin2")
        http(rig.r, "/sim", {"event": "add", "name": "mandarin2", "to": to})
        at = [float(v) for v in to + rng.normal(0, 0.012, 2)]
    r = rig.run(texts[-1], phase, delay * 40 / rig.speed, (lambda s: event(s, rng)) if callable(event) else event, 260, at)
    return {**r, "name": name, "seed": seed, "speed": rig.speed, "ok": bool(check(r)) and not r["scene"]["crushed"] and r["scene"]["live_moved"] < 1.0
            and r["scene"]["fall"] < 0.035,  # 30 мм и ошибка камеры
            "fall": r["scene"]["fall"], "crushed": r["scene"]["crushed"], "live_moved": r["scene"]["live_moved"], "missed": event is not None and not r["fired"]}


def show(r: dict) -> None:
    t0 = r["events"][0]["t"]
    num = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    print(f"{r['name']} (сцена {r['seed']}): {'УСПЕХ' if r['ok'] else 'ПРОВАЛ'}, {r['phase']}, {r['time']:.1f} с {r['error']}"
          f" | заметил {num(r['notice'])}, поехал {num(r['react'])}, задел {r['scene']['hit_names']}, раздавил {r['crushed']}, упал на предмет с {r['fall'] * 1000:.0f} мм, при живом {r['live_moved']}°")
    for e in r["events"]:
        print(f"    {e['t'] - t0:6.2f}  {e['phase']:8} {e['text']}")
    if r["fired"]:
        print(f"    помеха на {r['fired'] - t0:.2f}")
    print("   ", {k: (v["inside"], np.round(v["xyz"], 3).tolist()) for k, v in r["scene"]["objects"].items()}, flush=True)


def many(jobs: list[tuple[str, int]], speed: float, out=None, rigs: int = 8) -> list[dict]:
    """Прогнать (сценарий, сцена) на нескольких стендах сразу. Стендов не больше, чем ядер: на перегруженной машине
    агент не успевает найти предмет за отведенное время."""
    rigs = min(rigs, os.cpu_count() or 2, len(jobs))
    queue, results = list(jobs)[::-1], []

    def work(_):
        with Rig(speed) as rig:
            while queue:
                name, seed = queue.pop()
                try:
                    results.append(trial(rig, name, seed))
                except TimeoutError as e:
                    results.append({"name": name, "seed": seed, "speed": speed, "ok": False, "phase": "failed", "error": str(e)})
                if out:
                    with open(out, "w", encoding="utf-8") as f:
                        json.dump(results, f, ensure_ascii=False)

    with ThreadPoolExecutor(rigs) as pool:
        list(pool.map(work, range(rigs)))
    return results


def table(paths: list[str]) -> None:
    rows = [r for p in paths for r in json.load(open(p, encoding="utf-8"))]
    print("| Сценарий | °/с | Успех | Время, медиана / p95, с | Заметил, медиана / p95, с | Поехал, медиана / p95, с | Задел | Отказы |")
    print("|---|---|---|---|---|---|---|---|")
    for speed in sorted({r["speed"] for r in rows}):
        for name in SCENARIOS:
            g = [r for r in rows if r["name"] == name and r["speed"] == speed and not r.get("missed")]
            if not g:
                continue
            ok = [r for r in g if r["ok"]]
            col = lambda k: [r[k] for r in g if r.get(k) is not None]  # noqa: B023, E731
            two = lambda v, f=2: f"{np.median(v):.{f}f} / {np.percentile(v, 95):.{f}f}" if v else "-"  # noqa: E731
            why = Counter((r["error"] or "сказал «готово», но не так")[:60] for r in g if not r["ok"])
            print(f"| {name} | {speed:.0f} | {len(ok)}/{len(g)} | {two([r['time'] for r in ok], 1)} | {two(col('notice'))} | {two(col('react'))} | "
                  f"{sum(r['scene']['hits'] > 0 for r in g if 'scene' in r)} | {'; '.join(f'{k}: {n}' for k, n in why.most_common())} |")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "demo":
        for res in sorted(many([(n, 0) for n in SCENARIOS if len(rest) < 2 or rest[1] in n], float(rest[0]) if rest else 40.0), key=lambda r: r["name"]):
            show(res)
    elif cmd == "run":
        speed, n, out = float(rest[0]), int(rest[1]), rest[2]
        names = rest[3].split(",") if len(rest) > 3 else [*MAIN, *TROUBLE, *CHAIN]
        many([(name, seed) for k in range(n) for name in names if (seed := seeds(name, n)[k])], speed, out)
        table([out])
    elif cmd == "table":
        table(rest)
