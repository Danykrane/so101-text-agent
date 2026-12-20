"""Зрение: геометрия, форма по маске, цвет, правила. Без нейросети; кадры робота берутся, если папка на месте."""

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.contracts import Detection, Frame, ObjectQuery
from agent.perception import NAMES, SHAPES, Vision
from agent.perception import color
from agent.perception.detector import WEIGHTS, Candidate, group
from agent.perception.geometry import CONFIG, Rig, fit, roles, solid
from agent.perception.scene_calib import Keeper

RIG = Rig()
Q = np.array([17.5, -30.8, 17.1, 91.9, 26.6, 1.0])  # вид сверху на доску
NIGHT = Path(__file__).resolve().parents[1] / "data" / "real" / "grasp"


def silhouette(shape, x, y, yaw=0.0, camera="wrist", q=Q):
    pose = RIG.pose(camera, q, 960, 540)
    P = solid(shape, np.r_[x, y, yaw, np.log(shape.size)], RIG.board_z, pose.C)
    m = np.zeros((540, 960), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(pose.project(P).round().astype(np.int32)), 1)
    return m > 0


class Fake:
    """Вместо сети: заранее заданные предметы."""

    def __init__(self, *items):
        self.items = items

    def __call__(self, image, conf=0.02):
        out = []
        for name, g, c, m in self.items:
            v, u = np.nonzero(m)
            out.append(Candidate((float(u.min()), float(v.min()), float(u.max()), float(v.max())), c, name, g, m))
        return out


def frame(camera="wrist", q=Q, t=1.0, paint=()):
    rng = np.random.default_rng(0)
    im = (185 + rng.normal(0, 4, (540, 960, 3))).clip(0, 255).astype(np.uint8)
    im[:, ::40] = 40  # резкие линии: кадр в фокусе
    for m, bgr in paint:
        im[m] = bgr
    return Frame(camera, im, t, q)


def test_pixels_and_base_agree_both_ways():
    for cam in ("wrist", "scene"):
        pose = RIG.pose(cam, Q, 1920, 1080)
        uv = np.array([[400.0, 780.0], [960, 800], [1500, 950]])
        P = pose.to_plane(uv, -0.1 if cam == "scene" else RIG.board_z)
        assert np.abs(pose.project(P) - uv).max() < 0.05


@pytest.mark.parametrize("g,x,y,yaw", [("box", 0.25, 0.03, 0.4), ("orange", 0.2, -0.05, 0.0), ("box", 0.22, 0.0, -1.2)])
def test_fit_recovers_place(g, x, y, yaw):
    m = silhouette(SHAPES[g], x, y, yaw)
    xyz, size, _, sigma, rms = fit(SHAPES[g], m, RIG.pose("wrist", Q, 960, 540), RIG.board_z, None, 3.0)
    assert np.hypot(xyz[0] - x, xyz[1] - y) < 0.002 and abs(size[0] - SHAPES[g].size[0]) < 0.004
    assert rms < 2 and sigma < 0.006


def test_color_separates_orange_pink_and_neutral():
    im = np.full((540, 960, 3), 170, np.uint8)
    spots = {"orange": (20, 110, 220), "pink": (150, 140, 190), "blue": (190, 90, 30), "green": (60, 150, 50)}
    masks = {}
    for i, (n, bgr) in enumerate(spots.items()):
        masks[n] = np.zeros((540, 960), bool)
        masks[n][200:300, 100 + 200 * i:200 + 200 * i] = True
        im[masks[n]] = bgr
    for dark in (1.0, 0.45):  # темный кадр не меняет цвет
        lab = color.normalize((im * dark).astype(np.uint8))
        for n, m in masks.items():
            assert [k for k in spots if color.match(lab, m, k) > 0.5] == [n]


def test_locate_fills_contract_and_checks_color():
    m = silhouette(SHAPES["box"], 0.25, 0.03)
    v = Vision(RIG, Fake(("card", "box", 0.6, m)))
    f = frame(paint=[(m, (150, 140, 190))])
    d = v.locate(ObjectQuery("розовая палетка", "pink compact box", "pink"), [f])
    assert d.frame_size == (960, 540) and np.hypot(*(d.xyz[:2] - [0.25, 0.03])) < 0.004 and d.sigma <= 0.012
    assert v.locate(ObjectQuery("синий кубик", "blue cube", "blue"), [f]) is None


def test_object_off_board_is_ignored():
    x, y, _ = RIG.pose("wrist", Q, 960, 540).to_plane([[860, 200]], 0.02)[0]
    m = silhouette(SHAPES["orange"], x, y)
    assert m.sum() > 500
    v = Vision(RIG, Fake(("mandarin orange", "orange", 0.9, m)))
    assert v.locate(ObjectQuery(*NAMES["orange"]), [frame(paint=[(m, (20, 110, 220))])]) is None


def test_track_returns_none_when_object_is_gone():
    m = silhouette(SHAPES["orange"], 0.2, -0.05)
    net = Fake(("mandarin orange", "orange", 0.8, m))
    v = Vision(RIG, net)
    q = ObjectQuery(*NAMES["orange"])
    d = v.locate(q, [frame(paint=[(m, (20, 110, 220))])])
    assert v.track(d, frame(t=2.0, paint=[(m, (20, 110, 220))])).frame_size == (960, 540)
    net.items = ()
    empty = frame(t=3.0)
    assert v.track(d, empty) is None
    assert v.check("gone", q, [empty], last=d) > 0.5


def test_survey_names_each_object_once():
    a, b = silhouette(SHAPES["box"], 0.26, 0.02), silhouette(SHAPES["orange"], 0.2, -0.06)
    v = Vision(RIG, Fake(("card", "box", 0.7, a), ("cube", "cube", 0.4, a), ("mandarin orange", "orange", 0.9, b)))
    got = v.survey([frame(paint=[(a, (150, 140, 190)), (b, (20, 110, 220))])])
    assert sorted(d.query.text for d in got) == ["коробочка", "мандарин"]
    assert all(group(d.query.prompt) for d in got)


def test_intruder_only_over_the_board():
    over, far = np.zeros((540, 960), bool), np.zeros((540, 960), bool)
    over[40:260, 250:500] = True
    far[0:120, 820:960] = True
    v = Vision(RIG, Fake(("cat", "живое", 0.6, over)))
    assert v.intruder([frame()]) is None and v.intruder([frame()]) is None  # камере гриппера верить со второго кадра
    assert v.intruder([frame(t=1.1)]) == "кот" and v.intruder([frame(t=1.1)]) == "кот"
    q = np.array([-5.4, -60.5, 38.5, 70.4, 87.0, 1.0])  # справа вверху кухня, а не доска
    v = Vision(RIG, Fake(("person", "живое", 0.9, far)))
    assert [v.intruder([frame(q=q, t=t)]) for t in (1.0, 1.1)] == [None, None]
    jaws = RIG.arm_mask("wrist", Q, 960, 540, ("gripper_link", "moving_jaw_so101_v1_link"))  # свои губки сеть звала человеком
    v = Vision(RIG, Fake(("person", "живое", 0.56, jaws)))
    assert [v.live([frame(t=t)]) for t in (1.0, 1.1)] == [None, None]


def test_live_tells_how_close():
    arm = RIG.arm_mask("scene", Q, 960, 540)
    x = int(np.nonzero(arm)[1].min())
    got = []
    for gap in (-5, 60, 150):  # левее руки на столько пикселей
        m = np.zeros((540, 960), bool)
        m[150:400, max(0, x - gap - 60):x - gap] = True
        got.append(Vision(RIG, Fake(("cat", "живое", 0.6, m))).live([frame("scene")]))
    assert [w for w, _ in got] == ["кот"] * 3 and got[0][1] > 0.95 and got[0][1] > got[1][1] > got[2][1]
    assert Vision(RIG, Fake()).live([frame("scene")]) is None
    for name, who in (("person", "человек"), ("human hand", "рука")):  # стоит за рукой робота: сбоку касается, но не останавливает
        assert Vision(RIG, Fake((name, "живое", 0.9, arm))).live([frame("scene")]) == (who, 0.7)
    hand = np.zeros((540, 960), bool)
    hand[40:260, 250:500] = True  # лежит на доске под гриппером
    v = Vision(RIG, Fake(("human hand", "живое", 0.6, hand)))
    assert v.live([frame()]) is None and v.live([frame(t=1.1)])[1] >= 0.8


def test_jump_needs_second_look():
    a, b = silhouette(SHAPES["box"], 0.25, 0.03), silhouette(SHAPES["box"], 0.16, -0.06)
    net = Fake(("card", "box", 0.8, a))
    v = Vision(RIG, net)
    d = v.locate(ObjectQuery(*NAMES["box"]), [frame()])
    net.items = (("card", "box", 0.8, b),)
    assert v.track(d, frame(t=2.0)) is None and v.track(d, frame(t=2.0)) is None
    assert np.hypot(*(v.track(d, frame(t=2.1)).xyz[:2] - [0.16, -0.06])) < 0.01


def test_flat_box_is_not_a_cube():
    v = Vision(RIG, Fake(("cube", "cube", 0.5, silhouette(SHAPES["box"], 0.25, 0.03, 0.3))))
    assert [d.query.text for d in v.survey([frame()])] == ["коробочка"]
    v = Vision(RIG, Fake(("cube", "cube", 0.8, silhouette(SHAPES["cube"], 0.2, 0.0, 0.3))))
    assert [d.query.text for d in v.survey([frame()])] == ["кубик"]


def test_jaw_gap_matches_the_mandarin():
    v = Vision(RIG, Fake())
    assert 0.044 < v.gap(26.7) < 0.054  # касание мандарина 48 мм на роботе 2026-12-20
    assert 0.078 < v.gap(46) < 0.092


def side(x, y, g="box", camera="scene"):
    """Силуэт предмета на боковой камере."""
    return silhouette(SHAPES[g], x, y, camera=camera)


class ByCamera:
    """Сеть, у которой на каждой камере свои предметы: кадры различаются яркостью первого пикселя."""

    def __init__(self, **items):
        self.nets = {k: Fake(*v) for k, v in items.items()}

    def __call__(self, image, conf=0.02):
        return self.nets[{0: "wrist", 1: "scene", 2: "top"}[int(image[0, 0, 0])]](image)


def shots(t, paint=(), cameras=("wrist", "scene"), q=Q):
    out = []
    for c in cameras:
        f = frame(c, q, t, paint)
        f.image[0, 0, 0] = ("wrist", "scene", "top").index(c)
        out.append(f)
    return out


def test_map_joins_cameras_and_keeps_ids():
    a, b = silhouette(SHAPES["box"], 0.25, 0.03), side(0.26, 0.035)
    net = ByCamera(wrist=[("card", "box", 0.7, a)], scene=[("card", "box", 0.8, b)])
    v = Vision(Rig(), net)
    v.keeper.look = lambda *_: None
    s = v.scene(shots(1.0))
    assert len(s.objects) == 1 and s.live is None
    o = s.objects[0]
    assert o.cameras == ["wrist", "scene"] and o.age == 0 and o.sigma < 0.012 and np.hypot(*(o.xyz[:2] - [0.25, 0.03])) < 0.005
    assert set(o.outlines) == {"wrist", "scene"} and all(len(p) <= 40 and np.array(p).min() >= 0 and np.array(p).max() <= 1 for p in o.outlines.values())
    net.nets["wrist"].items = (("card", "box", 0.7, silhouette(SHAPES["box"], 0.18, -0.05)),)  # передвинули
    net.nets["scene"].items = ()
    assert [(x.id, round(x.xyz[0], 2)) for x in v.scene(shots(2.0)).objects] == [(o.id, 0.18)]
    net.nets["wrist"].items = ()
    s = v.scene(shots(3.0))
    assert [x.age for x in s.objects] == [1.0] and not s.objects[0].outlines  # сразу не забывать
    for k in range(4, 10):
        s = v.scene(shots(float(k)))
    assert s.objects == []  # место видно, предмета нет


def test_twins_stay_two_objects():
    a, b = silhouette(SHAPES["orange"], 0.2, -0.06), silhouette(SHAPES["orange"], 0.24, 0.05)
    v = Vision(Rig(), Fake(("mandarin orange", "orange", 0.9, a), ("mandarin orange", "orange", 0.7, b)))
    f = frame(paint=[(a | b, (20, 110, 220))])
    got = v.survey([f])
    assert [d.query.prompt for d in got] == ["mandarin orange"] * 2 and len(v.scene([f]).objects) == 2
    for d in got:  # следить за каждым можно, locate же всегда отдает самого заметного
        twin = ObjectQuery("второй мандарин", "mandarin orange 2")
        new = v.track(Detection(twin, "wrist", d.score, d.box, 1.0, (960, 540), d.xyz, d.size), frame(t=2.0, paint=[(a | b, (20, 110, 220))]))
        assert np.hypot(*(new.xyz - d.xyz)[:2]) < 0.005 and new.query is twin
    assert np.hypot(*(v.locate(twin, [f]).xyz[:2] - [0.2, -0.06])) < 0.01


def test_object_in_bowl_gets_rough_place():
    bowl, fruit = side(0.14, 0.10, "bowl"), side(0.14, 0.10, "orange")
    fruit[:, : int(np.nonzero(fruit)[1].mean())] = False  # видна половина: по контуру точно нельзя
    net = ByCamera(wrist=[], scene=[("bowl", "bowl", 0.9, bowl), ("apple", "apple", 0.7, fruit)])
    v = Vision(Rig(), net)
    v.keeper.look = lambda *_: None
    got = {o.query.text: o for o in v.scene(shots(1.0, [(fruit, (20, 110, 220))], ("scene",))).objects}
    m, b = got["мандарин"], got["миска"]
    assert m.inside == b.id and b.container and m.sigma > 0.015 and np.hypot(*(m.xyz - [0.14, 0.10, m.xyz[2]])[:2]) < 2 * m.sigma


def test_dark_frame_proves_nothing():
    v = Vision(Rig(), Fake())
    f = frame()
    assert v.intruder([f]) is None
    night = Frame("wrist", (f.image * 0.02).astype(np.uint8), 2.0, Q)
    with pytest.raises(RuntimeError, match="темно"):
        v.intruder([night])
    side_ = frame("scene", t=2.0)
    assert v.intruder([night, side_]) is None  # вторая камера зону видит
    s = v.scene([night, side_])
    assert s.cameras["wrist"]["blind"] is True and "blind" not in s.cameras["scene"]
    assert "темно" in s.cameras["wrist"]["note"] and "темно" not in s.cameras["scene"]["note"]


def test_any_number_of_fixed_cameras():
    cfg = copy.deepcopy(RIG.cfg)
    cfg["top"] = {**cfg["scene"], "uid": "U9", "name": "Камера USB"}
    devices = [{"index": 0, "name": "Камера USB", "uid": "U9"}, {"index": 1, "name": "Камера USB", "uid": cfg["wrist"]["uid"]},
               {"index": 2, "name": cfg["scene"]["name"], "uid": "другой"}, {"index": 3, "name": "Новая", "uid": "N"}]
    assert {k: d["index"] for k, d in roles(devices, cfg).items()} == {"top": 0, "wrist": 1, "scene": 2, "Новая": 3}
    cat = np.zeros((540, 960), bool)
    cat[250:450, 300:600] = True
    b = side(0.25, 0.03)
    v = Vision(Rig(cfg), Fake(("card", "box", 0.9, b), ("cat", "живое", 0.7, cat)))
    s = v.scene([frame("top"), frame("Новая")])
    assert [o.cameras for o in s.objects] == [["top"]] and s.cameras["top"]["ok"] and not s.cameras["Новая"]["ok"]
    assert s.live == "кот" and set(s.live_outlines) == {"top", "Новая"}  # не привязана, но живое ищет


def test_moved_camera_is_noticed_and_gives_no_places():
    rig = Rig()
    im = np.full((540, 960, 3), 40, np.uint8)
    im[rig.arm_mask("scene", Q, 960, 540)] = 220  # рука там, где ее ждут
    b = side(0.25, 0.03)
    v = Vision(rig, Fake(("card", "box", 0.9, b)))
    k = Keeper(v)
    for t in range(6):
        k.look([Frame("scene", im, float(t) * 2, Q)])
    assert "scene" not in rig.lost
    shifted = np.roll(im, 60, axis=1)
    for t in range(6, 12):
        k.look([Frame("scene", shifted, float(t) * 2, Q)])
    assert "scene" in rig.lost and "сдвинули" in k.note["scene"]
    s = v.scene([Frame("scene", shifted, 99.0, Q)])
    assert not s.cameras["scene"]["ok"] and s.objects == []


def test_live_pair_reads_robotd():
    """Команда «новая камера» берет кадры и позу у robotd; здесь вместо него маленький сервер."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    from agent.perception.scene_calib import live_pair

    class Robotd(BaseHTTPRequestHandler):
        def do_GET(self):
            jpg = self.path.startswith("/camera/")
            body = cv2.imencode(".jpg", np.zeros((90, 160, 3), np.uint8))[1].tobytes() if jpg else json.dumps({
                "cameras": [{"index": 0, "name": "x", "uid": RIG.cfg["wrist"]["uid"]}, {"index": 1, "name": "Новая", "uid": "N"}],
                "opened": {"0": {}, "1": {}}}).encode()
            self.send_response(200)
            self.send_header("X-Time", "5.0")
            self.send_header("X-Q", "1,2,3,4,5,6")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Robotd) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        a, b, dev = live_pair(f"http://127.0.0.1:{server.server_port}", "Новая")
        server.shutdown()
    assert (a.camera, b.camera, dev["uid"]) == ("wrist", "Новая", "N") and list(b.q_motor) == [1, 2, 3, 4, 5, 6]


@pytest.mark.skipif(not (NIGHT.exists() and (WEIGHTS / "yoloe-26l-seg.pt").exists()), reason="нет кадров робота или весов")
def test_real_frames():
    pytest.importorskip("torch")
    from agent.perception.bench.night import frame as shot

    saved = CONFIG.read_bytes()
    v = Vision(Rig(json.loads((Path(color.__file__).parent / "bench" / "cameras_20261220.json").read_text())))  # где ноутбук стоял ночью
    for i in (0, 2, 34):  # тот же мандарин по лучам: 192.4, -94.9 мм
        d = v.locate(ObjectQuery(*NAMES["orange"]), [shot("grasp", i, 0)])
        assert np.hypot(*(d.xyz[:2] - [0.1924, -0.0949])) < 0.012, i
    assert v.intruder([shot("grasp", 34, 0), shot("grasp", 34, 1)]) is None
    if (NIGHT.parent / "calib").exists():
        assert v.intruder([shot("calib", 20, 1)]) == "кот"
    assert {"мандарин", "коробочка", "миска"} == {d.query.text for d in v.survey([shot("grasp", 33, 0), shot("grasp", 33, 1)])}
    assert CONFIG.read_bytes() == saved  # в фоне конфиг не пишется
