"""Ядро агента: траектории robotd, разбор команд, планировщик, sim-сцена, сценарии с помехами."""

import math
import re
import signal
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import driver as drv
import kinematics as kin
import safety as sf
from agent import bench, llm
from agent.command import CommandError, again, parse, understand
from agent.contracts import Command, Destination, Detection, Frame, ObjectQuery
from agent.contracts import Scene as SceneMap
from agent.core import ZONE_S, Agent, Cameras, Live, Shoo, soft
from agent.planner import MARGIN, TABLE_Z, Item, PlanError, Planner
from agent.sim import Scene
from safety import Limits
from test_core import FakeBus

ROBOT, JMAP = kin.Robot(), kin.JointMap.identity()
LIM = Limits(*JMAP.motor_limits(ROBOT))
READY = np.array([0.0, -20.0, 20.0, 90.0, 0.0, 7.0])


def wait_for(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


# --- траектории -------------------------------------------------------------------------------


def test_follower_passes_corners_without_stopping_and_limits_accel():
    pts = np.array([[30, 0, 0, 0, 0, 0], [30, 30, 0, 0, 0, 0], [60, 30, 0, 0, 0, 0.0]])
    v, smooth, dt = 40.0, 0.25, 0.01
    q = sf.roll_out(pts, np.ones(3), np.zeros(6), v, smooth, dt)
    speed = np.diff(np.vstack([np.zeros(5), q]), axis=0) / dt
    peak = np.max(np.abs(speed), axis=1)
    assert np.max(peak) <= v + 1e-6
    n = round(smooth / dt)
    assert np.min(peak[n:-n]) > 0.45 * v  # в углах не останавливается
    assert np.max(np.abs(np.diff(speed, axis=0))) / dt <= v / smooth + 1e-6  # ускорение
    assert np.allclose(q[-1], pts[-1, :5])
    assert len(q) * dt == pytest.approx(90 / v + smooth, abs=0.03)


@pytest.fixture
def sim():
    d = drv.SimDriver(LIM)
    d.hz = 100.0
    d.start()
    assert wait_for(lambda: d.state is not None and d.state.connected)
    d.enable_torque()
    d.set_speed(60, 120)
    assert wait_for(lambda: d.state.torque_on)
    d.set_target(READY)
    assert wait_for(lambda: np.max(np.abs(d.state.present - READY)) < 0.2, 5)
    yield d
    d.close()


def turn(pan, **kw):
    p = READY.copy()
    p[0] = pan
    for k, v in kw.items():
        p[kin.JOINTS.index(k)] = v
    return p


def test_path_replaced_on_the_fly_keeps_moving(sim):
    a = sim.follow([turn(60)])
    assert wait_for(lambda: sim.state.present[0] > 20)
    b = sim.follow([turn(90, elbow_flex=40)])  # та же сторона: пан не должен притормозить
    assert wait_for(lambda: sim.state.path.get("id") == b)
    trace = []
    while sim.state.path["active"]:
        trace.append((sim.state.t, sim.state.command[0]))
        time.sleep(0.01)
    t, pan = np.array(trace).T
    v = np.diff(pan) / np.maximum(np.diff(t), 1e-3)
    mid = (pan[1:] > 25) & (pan[1:] < 75)
    assert np.median(v[mid]) > 45 and np.percentile(v[mid], 10) > 20
    assert b == a + 1 and sim.state.path["reason"] == ""
    assert wait_for(lambda: np.max(np.abs(sim.state.present - turn(90, elbow_flex=40))) < 0.5)


def test_path_moves_gripper_on_the_way(sim):
    sim.follow([turn(20, gripper=60), turn(40, gripper=np.nan)])
    assert wait_for(lambda: sim.state.present[5] > 30 and sim.state.path["active"])
    assert wait_for(lambda: abs(sim.state.present[5] - 60) < 1)


def test_path_cancel_and_lost_client_hold(sim):
    sim.follow([turn(80)])
    assert wait_for(lambda: sim.state.present[0] > 10)
    sim.hold()
    assert wait_for(lambda: not sim.state.path["active"], 0.1) and sim.state.path["reason"] == "стоп"
    p = sim.state.present[0]
    time.sleep(0.2)
    assert abs(sim.state.present[0] - p) < 2.5
    sim.follow([turn(-80)], lease=0.2)  # клиент молчит
    assert wait_for(lambda: sim.state.path["reason"] == "клиент пропал", 0.5)
    p = sim.state.target[0]
    time.sleep(0.2)
    assert sim.state.target[0] == p and p > 0


def test_path_stops_when_blocked(sim):
    real = sim._read_present
    sim._read_present = lambda: np.minimum(real(), [15, 999, 999, 999, 999, 999])  # рука уперлась на 15°
    sim.follow([turn(80)])
    assert wait_for(lambda: sim.state.path.get("reason") == "упор", 3)
    assert abs(sim.state.target[0] - 15) < 1


@pytest.mark.parametrize("torque_after", [0, 1])
def test_driver_comes_back_after_power_loss_without_writing_or_moving(torque_after):
    class Bus(FakeBus):
        dead = False

        def sync_read(self, *a, **k):
            if self.dead:
                raise ConnectionError("нет ответа")
            return super().sync_read(*a, **k)

        def ping(self, *a, **k):
            return None if self.dead else super().ping(*a, **k)

    bus, opened, log = Bus(torque=1), [], []
    d = drv.FeetechDriver("/dev/fake", LIM, bus_factory=lambda p: opened.append(p) or bus, on_log=log.append)
    d.max_fail_s, d.retry_s = 0.1, 0.1
    d.start()
    assert wait_for(lambda: d.state is not None and d.state.connected)
    d.follow([turn(30)])
    assert wait_for(lambda: d.state.path.get("active"))
    bus.dead = True
    assert wait_for(lambda: not d.state.connected)
    assert d.running and not d.state.torque_on and d.state.path["reason"] == "связь потеряна"
    bus.writes.clear()
    d.jog([5.0, 0, 0, 0, 0, 0])  # нажали без связи: после восстановления не выполняется
    assert wait_for(lambda: len(opened) >= 3)  # пробует снова и снова
    bus.torque, bus.dead = torque_after, False  # питание вернули; 1 = отходил только кабель, моторы держат
    assert wait_for(lambda: d.state.connected)
    time.sleep(0.3)
    assert d.state.torque_on == bool(torque_after) and not d.state.path.get("active")
    assert all(w[0] == "disconnect" for w in bus.writes)
    assert sum("восстановлена" in m for m in log) == 1
    bus.dead = True
    assert wait_for(lambda: not d.state.connected)
    d.close(timeout=1.0)  # закрыть можно и без связи
    assert not d.running


def test_single_move_replaces_path(sim):
    sim.follow([turn(80)])
    assert wait_for(lambda: sim.state.present[0] > 5)
    grip = np.full(6, np.nan)
    grip[5] = 30
    sim.set_target(grip)  # гриппер отдельно: траектория продолжается
    time.sleep(0.1)
    assert sim.state.path["active"]
    sim.set_target(READY)
    assert wait_for(lambda: sim.state.path["reason"] == "другая команда", 0.2)


# --- разбор команд ----------------------------------------------------------------------------


def cmd(text, last=None):
    [c] = parse(text, last)
    return c.action, c.obj and c.obj.prompt, c.dest and (c.dest.relation, c.dest.ref and c.dest.ref.prompt, c.dest.corner)


def test_user_phrases():
    assert cmd("возьми розовую палетку и положи в стеклянную емкость") == ("pick_place", "pink compact box", ("in", "glass bowl", None))
    assert cmd("достань палетку и положи в крайний правый угол дощечки, на которой ты стоишь") == (
        "pick_place", "compact box", ("corner", None, "far_right"))


@pytest.mark.parametrize("text, want", [
    ("Возьми мандарин", ("pick", "mandarin orange", None)),
    ("переложи красный кубик на тарелку", ("pick_place", "red cube", ("on", "plate", None))),
    ("положи мандарин рядом с миской", ("pick_place", "mandarin orange", ("near", "bowl", None))),
    ("поставь палетку слева от миски", ("pick_place", "compact box", ("left_of", "bowl", None))),
    ("достань мандарин из миски и положи на доску", ("pick_place", "mandarin orange", ("on", None, None))),
    ("дай мне мандарин", ("pick_place", "mandarin orange", ("hand", None, None))),
    ("положи в ближний левый угол", ("place", None, ("corner", None, "near_left"))),
    ("возьми палетку и положи в центр дощечки,", ("pick_place", "compact box", ("corner", None, "center"))),
    ("возьми палетку и положи в центральную часть дощечки", ("pick_place", "compact box", ("corner", None, "center"))),
    ("возьми палетку и положи в зад дощечки,", ("pick_place", "compact box", ("corner", None, "near"))),
    ("возьми палетку и положи в право дощечки,", ("pick_place", "compact box", ("corner", None, "right"))),
    ("поставь палетку посередине", ("pick_place", "compact box", ("corner", None, "center"))),
    ("положи апульсин на палетку", ("pick_place", "orange fruit", ("on", "compact box", None))),
    ("в левый угол", ("place", None, ("corner", None, "far_left"))),
    ("сложись", ("rest", None, None)),
    ("сложи руку", ("rest", None, None)),
    ("сложи мандарин в миску", ("pick_place", "mandarin orange", ("in", "bowl", None))),
    ("стоп, не бери мандарин", ("stop", None, None)),
])
def test_grammar(text, want):
    assert cmd(text) == want


def chain(text):
    return [(c.every or c.obj.prompt, c.source and c.source.prompt, c.dest and c.dest.relation) for c in parse(text)]


@pytest.mark.parametrize("text, want", [
    ("сложи все в миску", [(True, None, "in")]),
    ("положи мандарин и палетку в миску", [("mandarin orange", None, "in"), ("compact box", None, "in")]),
    ("достань все из миски и расставь", [(True, "bowl", "apart")]),
    ("сложи все в миску, потом достань и расставь", [(True, None, "in"), (True, "bowl", "apart")]),
    ("Собери все предметы в миску, а потом достань их и разложи по доске", [(True, None, "in"), (True, "bowl", "apart")]),
    ("положи палетку в миску, а мандарин в дальний правый угол", [("compact box", None, "in"), ("mandarin orange", None, "corner")]),
    ("положи палетку в миску и достань ее", [("compact box", None, "in"), ("compact box", "bowl", None)]),
    ("расставь предметы", [(True, None, "apart")]),
])
def test_one_phrase_gives_several_jobs(text, want):
    assert chain(text) == want


def test_pronoun_means_last_object():
    last = ObjectQuery("палетку", "compact box")
    assert cmd("положи ее в миску", last)[:2] == ("pick_place", "compact box")
    with pytest.raises(CommandError):
        parse("возьми ее")


def test_again_repeats_only_without_an_object():
    assert again("поправил попробуй ещу раз") and again("повтори")
    assert not again("попробуй взять мандарин") and not again("возьми палетку") and not again("стоп")


def test_look_around_is_a_command():
    assert parse("осмотрись") == parse("осмотри стол, пожалуйста") == [Command("look")]
    with pytest.raises(CommandError, match="отдельной"):
        parse("осмотрись и возьми мандарин")


@pytest.mark.parametrize("text", ["", "положи палетку", "положи палетку в угол", "положи палетку в угол стола", "не трогай мандарин",
                                  "возьми палетку и мандарин", "переложи мандарин туда", "какая сегодня погода", "возьми плоскогубцы",
                                  "возьми все", "отдай все в руку", "возьми мандарин и положи палетку в миску", "переложи все мандарины в миску"])
def test_unclear_is_refused_not_guessed(text):
    with pytest.raises(CommandError):
        parse(text)


def answer(**kw):
    thing = {"text": "", "prompt": "", "color": ""}
    job = {"action": "pick_place", "object": {"text": "плоскогубцы", "prompt": "pliers", "color": ""}, "every": False, "relation": "in",
           "ref": {**thing, "text": "миску", "prompt": "bowl"}, "source": thing, "corner": "none"}
    return {"problem": kw.pop("problem", ""), "commands": [{**job, **kw}]}


def test_llm_only_for_unknown_words_and_checked():
    asked = []
    [c], how = understand("кинь плоскогубцы в миску", None, lambda t: asked.append(t) or answer())
    assert asked == ["кинь плоскогубцы в миску"] and how == "LLM"
    assert (c.obj.prompt, c.dest.relation, c.dest.ref.prompt) == ("pliers", "in", "bowl")
    for bad, says in ((answer(problem="Куда положить?"), "Куда положить"), (answer(relation="none"), "куда"),
                      (answer(relation="corner"), "угол"), ({}, "Не понял слово")):
        with pytest.raises(CommandError, match=says):
            understand("кинь плоскогубцы в миску", None, lambda t, bad=bad: bad)

    def down(_):
        raise llm.LLMUnavailable("нет сети")

    with pytest.raises(CommandError, match="Не понял слово"):
        understand("кинь плоскогубцы в миску", None, down)
    with pytest.raises(CommandError, match="Какой угол"):  # тут нужен ответ человека, а не модели
        understand("положи палетку в угол", None, lambda t: 1 / 0)


# --- планировщик ------------------------------------------------------------------------------


def test_planner_solves_random_scenes():
    p, solved = Planner(limits=LIM, speed=40), 0  # лимиты моторов, как их отдает robotd
    for seed in range(1, 13):
        o = Scene(seed).objects
        start = np.r_[p.look([o["palette"].xyz]), 50.0]
        others = [o["mandarin"], o["bowl"]]
        try:
            plan = p.pick(start, o["palette"], others)
            at = np.r_[plan.points[-1][:5], 26.0]
            put = p.place(at, plan.grasp, [(o["bowl"].xyz[:2], TABLE_Z, None)], [o["mandarin"]], o["bowl"])
        except PlanError:
            continue
        solved += 1
        assert p.ee(plan.points[-1])[2, 3] > TABLE_Z + 0.003  # губки не в столе
        c = p.ee(put.points[-1]) @ np.r_[plan.grasp.center, 1]
        assert np.hypot(*(c[:2] - o["bowl"].xyz[:2])) < 0.005 and c[2] > o["bowl"].top  # предмет над миской
        for q in (*plan.points, *put.points):
            assert np.all(q[:5] > LIM.lower[:5]) and np.all(q[:5] < LIM.upper[:5])
    assert solved >= 11


def test_planner_says_why_not():
    p = Planner()
    with pytest.raises(PlanError, match="шире"):
        p.pick(READY, Item("box", np.array([0.2, 0, 0.03]), (0.1, 0.1, 0.05)))
    with pytest.raises(PlanError, match="далеко"):
        p.pick(READY, Item("box", np.array([0.55, 0, 0.01]), (0.05, 0.04, 0.02)))


def test_planner_keeps_robot_limits():
    p, o = Planner(speed=40), Scene().objects
    tight = Limits(LIM.lower + [10, 5, 5, 5, 20, 0], LIM.upper - [10, 5, 5, 5, 20, 0])
    p.set_limits(tight)
    for q in p.pick(np.r_[p.look([o["palette"].xyz]), 50.0], o["palette"], [o["mandarin"], o["bowl"]]).points:
        assert np.all(q[:5] > tight.lower[:5]) and np.all(q[:5] < tight.upper[:5])


def in_bowl(p, kind, dx):
    s = Scene()
    b, o = s.objects["bowl"], s.objects[kind]
    b.xyz[:2] = 0.20, 0.06
    o.xyz = b.xyz + [dx, 0, 0]
    o.xyz[2] = TABLE_Z + 0.005 + o.size[2] / 2
    return np.r_[p.look([b.xyz]), 30.0], o, b


@pytest.mark.parametrize("kind", ["palette", "mandarin"])
def test_planner_takes_object_out_of_the_bowl(kind):
    p = Planner(speed=40)
    q, o, b = in_bowl(p, kind, 0.004)
    plan = p.pick(q, o, [b])
    low = plan.points[-1]
    assert p.ee(low)[2, 3] < b.top - 0.01  # губки внутри миски
    assert p.clearance(low[None], [replace(b, tight=True)])[0] >= MARGIN  # и не касаются стенки и дна
    out = p.place(np.r_[low[:5], 30.0], plan.grasp, [((0.24, -0.08), TABLE_Z, None)], [b])
    assert (p.ee(out.points[-1]) @ np.r_[plan.grasp.center, 1])[1] < -0.06


def test_drop_into_a_bowl_that_is_not_empty():
    """На низкое сверху у середины, от высокого в сторону, падать не выше 30 мм."""
    p = Planner(speed=40)
    for carried, lying, dx in (("mandarin", "palette", 0.0), ("palette", "mandarin", 0.0)):
        q, inside, bowl = in_bowl(p, lying, dx)
        thing = Scene().objects[carried]
        thing.xyz[:2] = 0.22, -0.08
        pick = p.pick(np.r_[p.look([thing.xyz]), 38.0], thing, [inside, bowl])
        q = np.r_[pick.points[-1][:5], p.grip_for(pick.grasp.width) - 1.5]
        drop = p.place(q, pick.grasp, [(bowl.xyz[:2], TABLE_Z, None)], [inside], bowl)
        T, off = p.ee(drop.points[-1]), np.hypot(*(drop.spot - bowl.xyz[:2]))
        low = float(np.min((T[:3, :3] @ pick.grasp.corners.T).T[:, 2] + T[2, 3]))
        assert low - inside.top < 0.032
        assert off < 0.005 if carried == "mandarin" else off > 0.01


def test_refusal_says_the_bowl_is_too_deep():
    p = Planner(speed=40)
    q, box, bowl = in_bowl(p, "palette", 0.0)
    for H in (0.055, 0.075):
        bowl.size, bowl.xyz[2] = (0.124, 0.124, H), TABLE_Z + H / 2
        if H == 0.055:
            p.pick(q, box, [bowl])  # из середины еще достает
    with pytest.raises(PlanError):
        p.pick(q, box, [bowl])
    assert re.search("высотой 75 мм слишком глубокая, отсюда достал бы из высоты до 55 мм", p.too_deep(q, box, [bowl]))


def test_refusal_names_what_is_in_the_way_in_the_bowl():
    p = Planner(speed=40)
    q, ball, bowl = in_bowl(p, "mandarin", 0.0)
    box = Scene().objects["palette"]
    box.xyz = bowl.xyz + [0.0, -0.02, 0.0]
    with pytest.raises(PlanError, match="тесно: губкам мешает palette$"):
        p.pick(q, ball, [bowl, box])


def test_wide_open_gripper_narrows_on_the_way_into_the_bowl():
    """После прошлого предмета губки стоят на 42 %, в миску с ними не войти: сужаются по дороге."""
    p = Planner(speed=40)
    q, o, b = in_bowl(p, "palette", 0.004)
    q[5] = 42.0
    plan = p.pick(q, o, [b])
    assert plan.points[-1][5] < 38 and plan.duration > (42 - plan.points[-1][5]) / p.grip_speed
    p.grip_speed = 1.0  # не успеют сузиться: честный отказ, а не касание стенки
    with pytest.raises(PlanError, match="путь руки"):
        p.pick(q, o, [b])


def test_bowl_wall_is_not_ignored():
    p = Planner(speed=40)
    q, o, b = in_bowl(p, "mandarin", 0.026)  # вплотную к стенке
    o.size = (0.07, 0.07, 0.054)
    with pytest.raises(PlanError, match="прижат к стенке|путь руки"):
        p.pick(q, o, [b])


# --- бережный захват и живое в зоне ------------------------------------------------------------


def test_sim_knows_crushed_from_held():
    s = Scene()
    s.held, s.grip_at = "mandarin", 27.0
    touch = s._stop(23.7)  # как на роботе: цель 23, встали на 24.5
    assert touch - 23.7 < 160 / 60 and not s.crushed
    assert s._stop(0.0) > 3 and s.crushed == ["mandarin"]  # «закрыть до нуля» давит


def test_stop_keeps_squeezing_but_not_closing():
    present, target, still = np.array([1.0, 2, 3, 4, 5, 24.5]), np.array([9.0, 9, 9, 9, 9, 23.0]), np.zeros(6)
    assert np.allclose(drv.stay(present, target, still), [1, 2, 3, 4, 5, 23.0])  # держит предмет
    assert np.allclose(drv.stay(present, target, np.r_[still[:5], -30.0]), present)  # закрывался: встать
    assert np.allclose(drv.stay(present, np.zeros(6), still), present)  # цель 0: не дожимать


def test_next_job_remembers_neighbours_but_not_its_own_objects():
    """Сосед вне кадра остается препятствием; свое, под любым из имен, ищется заново."""
    state = SimpleNamespace(connected=True, torque_on=True, t=time.time(), limits=LIM, present=np.full(6, 50.0), command=np.full(6, 50.0), path={})
    a = Agent(SimpleNamespace(state=state, speed_arm=40.0, speed_gripper=40.0))
    q = {p: ObjectQuery(p, p) for p in ("mandarin orange", "compact box", "pink compact box", "bowl")}
    for p in ("mandarin orange", "compact box", "bowl"):
        a.found[p] = Detection(q[p], "wrist", 0.9, (0, 0, 1, 1), time.time(), xyz=np.array([0.2, 0, 0]), size=(0.05, 0.05, 0.05), sigma=0.004)
    seen = []
    a._pick = lambda *_: seen.extend(a.found) or (_ for _ in ()).throw(PlanError("хватит"))
    with pytest.raises(PlanError, match="хватит"):
        a._execute(Command("pick_place", q["pink compact box"], Destination("in", q["bowl"])))
    assert seen == ["mandarin orange"]


@pytest.mark.parametrize("xy", [(0.18, -0.018), (0.178, 0.005), (0.186, 0.029)])
def test_object_next_to_the_bowl_is_lifted_away_from_it(xy):
    p, o = Planner(speed=40), Scene().objects
    box, bowl = o["palette"], o["bowl"]
    bowl.xyz[:2], box.xyz[:2], box.yaw = (0.28, 0.008), xy, -0.27
    plan = p.pick(np.r_[p.look([box.xyz]), 38.0], box, [bowl])
    q = np.r_[plan.points[-1][:5], p.grip_for(plan.grasp.width) - 1.5]
    assert p.place(q, plan.grasp, [(bowl.xyz[:2], TABLE_Z, None)], [], bowl).duration < 4


def test_far_neighbour_does_not_push_the_lift_into_the_table():
    """Палетка у самого основания, миска в 10 см: отходить не от кого, иначе рука просядет к столу."""
    p, o = Planner(speed=40), Scene().objects
    box, bowl, ball = o["palette"], o["bowl"], o["mandarin"]
    bowl.xyz[:2], ball.xyz[:2], box.xyz[:2], box.yaw = (0.187, 0.108), (0.267, -0.111), (0.157, -0.018), -0.06
    q = p.ik(0.128, -0.014, 0.007, math.pi / 2, math.radians(6))
    grasp = p._grasp(q, box, 0.06)
    assert p.place(np.r_[q, 19.0], grasp, [(bowl.xyz[:2], TABLE_Z, None)], [ball], bowl).duration < 5


def test_gripper_does_not_pass_over_a_flat_object():
    """Наклонная ось губок: подвижная губка должна дойти до палетки ниже ее верха."""
    p, o = Planner(speed=40), Scene().objects["palette"]
    for x, y, yaw in ((0.181, 0.168, 1.08), (0.235, 0.113, 0.52), (0.135, 0.157, 1.05)):
        o.xyz[:2], o.yaw = (x, y), yaw
        plan = p.pick(np.r_[p.look([o.xyz]), 38.0], o, [])
        T = p.ee(plan.points[-1])
        assert T[2, 3] - plan.grasp.width * T[2, 0] < o.top - 0.004


def test_no_motion_without_fresh_look_at_the_zone():
    a = Agent(type("R", (), {"state": None})())
    a._stop, a._end = a._cancel, time.monotonic() + 5
    with pytest.raises(Live):
        a._guard()
    a.watch.zone = ("кот", 0.9, time.monotonic())
    with pytest.raises(Live, match="кот"):
        a._guard()
    for zone in ((None, 0.0), ("кот", 0.3), ("человек", 0.7)):  # далеко: только показать
        a.watch.zone = (*zone, time.monotonic())
        a._guard()


def test_only_a_cat_not_too_close_is_shooed_and_only_with_empty_jaws():
    def waves(who, near, held=None):
        a = Agent(type("R", (), {"state": None})())
        a.watch.zone, a.held = (who, near, time.monotonic()), held
        try:
            a._maybe_shoo(None)
        except Shoo:
            return True
        return False

    assert waves("кот", 0.6) and not waves("кот", 0.3) and not waves("человек", 0.6)
    assert not waves("кот", 0.6, ObjectQuery("палетка", "compact box"))


def test_fruit_is_soft_and_palette_is_not():
    item = lambda name, size: Item(name, np.array([0.24, 0.0, 0.02]), size)  # noqa: E731
    q = lambda prompt: ObjectQuery(prompt, prompt)  # noqa: E731
    assert soft(q("mandarin orange"), item("mandarin orange", (0.055, 0.055, 0.054)))
    assert soft(q("round thing"), item("round thing", (0.05, 0.05, 0.05)))
    assert not soft(q("pink compact box"), item("pink compact box", (0.056, 0.052, 0.018)))


# --- карта предметов, щелчок, камеры -----------------------------------------------------------


def seen(prompt, x, y, sigma=0.004, camera="wrist"):
    return Detection(ObjectQuery(prompt, prompt), camera, 0.9, (0, 0, 1, 1), time.time(), xyz=np.array([x, y, 0.03]), size=(0.054,) * 3, sigma=sigma)


class Eyes:
    """Поддельное зрение: что положили в found, то и видно; помнит, какие кадры давали на карту и на проверку зоны."""

    def __init__(self, found=(), blind=()):
        self.found, self.blind, self.mapped, self.checked = list(found), blind, [], []

    def survey(self, frames):
        return list(self.found)

    def intruder(self, frames):
        self.checked.append(frames)

    def live(self, frames):
        return None

    def scene(self, frames):
        self.mapped.append(frames)
        return SceneMap(time.time(), [], None, None, {}, {f.camera: {"ok": True, "note": "", **({"blind": True} if f.camera in self.blind else {})} for f in frames})


def agent_with(eyes, cameras=("wrist", "scene")):
    state = SimpleNamespace(connected=True, torque_on=True, t=time.time(), limits=LIM, present=READY, command=READY, path={})
    frames = lambda: [Frame(c, np.zeros((2, 2, 3)), time.time(), READY) for c in cameras]  # noqa: E731
    return Agent(SimpleNamespace(state=state, speed_arm=40.0, speed_gripper=40.0, call=lambda *a: {}), eyes, frames)


def test_map_without_a_task_and_on_the_same_frames_during_it(monkeypatch):
    eyes = Eyes()
    a = agent_with(eyes)
    assert wait_for(lambda: len(eyes.mapped) >= 3) and not eyes.checked and a.scene()["cameras"]["wrist"]["ok"]
    time.sleep(0.2)
    monkeypatch.setattr(Agent, "busy", True)
    n = len(eyes.mapped)
    monkeypatch.setattr("agent.core.MAP_BUSY_S", 0.2)
    assert wait_for(lambda: len(eyes.mapped) >= n + 3)
    assert all(any(m is c for c in eyes.checked) for m in eyes.mapped[n + 1:])  # кадры слежения, свои не берет


@pytest.mark.parametrize("cameras, blind, ok", [(("wrist", "scene"), ("wrist",), True), (("wrist",), ("wrist",), False), (("wrist",), (), True)])
def test_dark_camera_does_not_prove_the_zone_is_empty(monkeypatch, cameras, blind, ok):
    a = agent_with(Eyes(blind=blind), cameras)
    assert wait_for(lambda: a.mapper.map is not None)
    monkeypatch.setattr(Agent, "busy", True)
    assert wait_for(lambda: time.monotonic() - a.watch.zone[-1] < ZONE_S, 0.3) == ok


def test_any_number_of_cameras():
    class Robot:
        def call(self, path):
            return {"cameras": [{"index": i, "name": n} for i, n in enumerate(("top", "wrist", "left", "закрыта"))], "opened": {"0": {}, "1": {}, "2": {}}}

        def frame(self, i):
            if i == 2:
                raise RuntimeError("камера 2: нет кадра")
            return np.zeros((2, 2, 3)), 1.0, np.zeros(6)

    eyes = Cameras(Robot(), lambda devices: {d["name"]: d for d in devices})
    assert [f.camera for f in eyes()] == ["wrist", "top"]  # гриппер первым, сколько бы ни было остальных
    assert eyes.index == {"top": 0, "wrist": 1, "left": 2} and "нет кадра" in eyes.errors["left"]


def test_two_same_objects_do_not_mix():
    a = agent_with(Eyes([seen("mandarin orange", 0.20, 0.05), seen("mandarin orange", 0.20, -0.05)]), ())
    a._note_all([])
    assert sorted(round(float(m[1]), 2) for m in a.watch.mean.values()) == [-0.05, 0.05]
    far = next(k for k, m in a.watch.mean.items() if m[1] < 0)
    assert a.watch._twin("mandarin orange", seen("x", 0.2, -0.05)) == (far != "mandarin orange")
    a._note_all([])
    assert len(a.found) == 2  # второй взгляд новых не заводит
    a.perception.found = [seen("mandarin orange", 0.20, -0.01)]
    a._note_all([])
    assert len(a.found) == 2


def test_click_chooses_the_nearest_of_similar():
    two = [seen("mandarin orange", 0.20, 0.05), seen("mandarin orange", 0.20, -0.05), seen("compact box", 0.2, -0.04)]
    a = agent_with(Eyes(two), ())
    q = ObjectQuery("мандарин", "mandarin orange")
    a.at = {q.prompt: np.array([0.21, -0.04])}
    d = a._locate(q)
    assert d.query == q and d.xyz[1] == -0.05
    a._note_all([])
    assert a.found[q.prompt].xyz[1] == -0.05 and len(a.found) == 3  # другой мандарин стал соседом
    a.perception.found = two[:1]
    a._note_all([])
    assert a.found[q.prompt].xyz[1] == -0.05  # наш не в кадре: чужой его место не занимает
    assert a._locate(q) is None  # место щелчка не видно, дальний мандарин не берем
    with pytest.raises(ValueError):
        a.command("возьми мандарин", [0.1])


# --- сценарии через настоящие robotd и agentd --------------------------------------------------


@pytest.fixture(scope="module")
def rig():
    with bench.Rig(60.0) as r:
        yield r


@pytest.fixture(scope="module")
def played():
    """Все сценарии на нескольких стендах сразу. Шум зрения и тайминги случайны, около 4 % прогонов срываются и без ошибок в коде
    (docs/bench/log.txt), поэтому сорвавшийся сценарий получает еще две попытки. Долю успеха меряет agent/bench.sh, не тест."""
    out = {}
    for _ in range(3):
        todo = [n for n in bench.SCENARIOS if n not in out or not out[n]["ok"] or out[n]["missed"]]
        out |= {r["name"]: r for r in bench.many([(n, 0) for n in todo], 60.0)} if todo else {}
    return out


@pytest.mark.parametrize("name", list(bench.SCENARIOS))
def test_scenario(played, name):
    r = played[name]
    assert r["ok"] and not r["missed"], (r["phase"], r["error"], r.get("crushed"), r.get("live_moved"), [e["text"] for e in r["events"]])


def test_chain_reports_steps_and_one_joy(played):
    r = played["полный круг"]
    assert [e["phase"] for e in r["events"]].count("celebrate") == 1 and r["events"][-1]["phase"] == "done"
    assert r["events"][-1]["text"] == "Сложил 2 из 2, расставил 2 из 2"


def test_cancel_stops_the_whole_chain_and_the_joy(rig):
    rig.reset()
    bench.http(rig.a, "/command", {"text": "сложи все в миску"})
    s = bench.until(lambda: (s := bench.http(rig.a, "/status"))["phase"] == "lift" and s, 40, "не взял")
    assert s["step"] == [1, 2]
    bench.http(rig.a, "/cancel", {})
    time.sleep(1.0)
    s = bench.http(rig.a, "/status")
    assert not s["busy"] and s["phase"] == "idle" and not moving(rig)
    assert bench.http(rig.r, "/sim")["held"]  # предмет после СТОП держит
    bench.http(rig.a, "/command", {"text": "положи на доску"})
    bench.until(lambda: bench.http(rig.a, "/status")["phase"] == "celebrate", 40, "не порадовался")
    time.sleep(0.5)
    bench.http(rig.a, "/cancel", {})
    s = bench.until(lambda: (s := bench.http(rig.a, "/status"))["phase"] == "done" and s, 2, "радость отменили, а работа сделана")
    assert not s["busy"] and not s["error"]


def test_status_follows_contract(rig):
    rig.reset()
    out = rig.run(bench.BOWL)
    s = bench.http(rig.a, "/status?since=0")
    assert set(s) == {"phase", "task_id", "text", "busy", "ready", "error", "goal", "objects", "events", "step", "live"}
    assert out["phase"] == "done" and np.hypot(s["goal"][0] - 0.14, s["goal"][1] - 0.13) < 0.02
    assert s["objects"] and all(d["frame_size"] == [960, 540] and len(d["box"]) == 4 and "mask" not in d for d in s["objects"])
    seqs = [e["seq"] for e in s["events"]]
    assert seqs == sorted(seqs) and bench.http(rig.a, f"/status?since={seqs[-1]}")["events"] == []


def test_map_works_without_torque_and_does_not_move(rig):
    rig.reset()
    bench.http(rig.r, "/torque", {"on": False})
    try:
        m = bench.until(lambda: len((m := bench.http(rig.a, "/scene"))["objects"]) == 3 and m, 5, "карта пустая")
        assert not moving(rig)
        bowl = next(o for o in m["objects"] if o["container"])
        assert np.hypot(bowl["xyz"][0] - 0.14, bowl["xyz"][1] - 0.13) < 0.1 and bowl["query"]["text"] == "миска" and bowl["cameras"]
        assert len(m["board"]) == 4 and m["live"] is None and set(m["cameras"]) == {"wrist", "scene"}
        time.sleep(1.0)
        n = bench.http(rig.a, "/scene")
        assert 0.7 < n["t"] - m["t"] < 1.8 and [o["id"] for o in n["objects"]] == [o["id"] for o in m["objects"]]
    finally:
        bench.http(rig.r, "/torque", {"on": True})


def test_look_fills_the_map_and_touches_nothing(rig):
    rig.reset(4)
    r = rig.run("осмотрись")
    assert r["phase"] == "done" and r["events"][-1]["text"] == "Осмотрел стол" and not r["scene"]["hits"]
    m = {o["query"]["prompt"]: o for o in bench.http(rig.a, "/scene")["objects"]}
    for name, prompt in (("bowl", "bowl"), ("mandarin", "mandarin orange"), ("palette", "compact box")):
        assert np.hypot(*(np.array(m[prompt]["xyz"]) - r["scene"]["objects"][name]["xyz"])[:2]) < 0.02
    assert bench.http(rig.r, "/state")["ee"]["z"] > 100


def moving(rig):
    q = [bench.http(rig.r, "/state")["present"] for _ in range(2) if not time.sleep(0.1)]
    return max(abs(a - b) for a, b in zip(*q, strict=True)) > 0.5


def test_cancel_stops_at_once_and_new_command_replaces(rig):
    rig.reset()
    bench.http(rig.a, "/command", {"text": bench.BOWL})
    assert wait_for(lambda: moving(rig), 5)
    t = time.monotonic()
    assert bench.http(rig.a, "/cancel", {}) == {"ok": True}
    assert not bench.http(rig.a, "/status")["busy"] and time.monotonic() - t < 1.0
    time.sleep(0.3)
    assert not moving(rig)
    first = bench.http(rig.a, "/command", {"text": "возьми мандарин"})["task_id"]
    second = bench.http(rig.a, "/command", {"text": "сложись"})["task_id"]
    assert second == first + 1
    s = bench.until(lambda: (s := bench.http(rig.a, "/status")) and not s["busy"] and s, 15, "не сложился")
    assert s["task_id"] == second and s["phase"] == "done"


@pytest.mark.parametrize("sig", ["SIGTERM", "SIGKILL"])
def test_arm_stops_when_agentd_dies(sig):
    with bench.Rig(40.0) as r:
        r.reset()
        bench.http(r.a, "/command", {"text": bench.BOWL})
        assert wait_for(lambda: moving(r), 5)
        r.agentd.send_signal(getattr(signal, sig))
        r.agentd.wait(3)
        time.sleep(0.7)
        s = bench.http(r.r, "/state")
        assert not moving(r) and not s["path"]["active"] and s["torque_on"]


def test_status_while_eyes_are_loading():
    a = Agent(SimpleNamespace(state=None))
    assert a.status()["ready"] is False
    with pytest.raises(RuntimeError, match="загружается"):
        a.command("сложись")
    with pytest.raises(RuntimeError, match="загружается"):
        a.scene()
