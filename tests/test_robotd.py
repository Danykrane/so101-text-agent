"""robotd в sim-режиме (без HTTP), декартов планировщик, остановка потока камеры."""

import threading

import numpy as np
import pytest

import cameras
import kinematics as kin
import robotd
from safety import Limits

ROBOT, JMAP = kin.Robot(), kin.JointMap.identity()
LIMITS = Limits(*JMAP.motor_limits(ROBOT))
READY = np.array([0.0, -20.0, 20.0, 90.0, 0.0, 7.0])


def test_plan_cartesian_reaches_goal_and_rejects_far():
    goal = ROBOT.task(JMAP.to_urdf(READY)[:5])
    goal[0] += 0.03
    goal[2] -= 0.04
    t, msg = kin.plan_cartesian(ROBOT, JMAP, READY, LIMITS, goal)
    assert t is not None, msg
    assert np.isnan(t[5])  # гриппер не трогаем
    q = READY.copy()
    q[:5] = t[:5]
    assert np.allclose(ROBOT.task(JMAP.to_urdf(q)[:5])[:3], goal[:3], atol=1e-4)
    far = goal.copy()
    far[0] = 0.8
    assert kin.plan_cartesian(ROBOT, JMAP, READY, LIMITS, far)[0] is None


@pytest.fixture
def app():
    a = robotd.Robotd(sim=True, port=None, cams=[], z_min_mm=-30.0)
    a.driver.set_speed(60, 120)
    a.start()
    yield a
    a.close()


def test_robotd_needs_torque_then_moves(app):
    with pytest.raises(robotd.Busy):
        app.move({"joints": {"elbow": 10}})
    app.torque(True)
    res = app.move({"joints": {"pan": 10, "lift": -30, "elbow": 40, "wrist": 80}, "timeout": 10})
    assert res["reached"], res["reason"]
    assert abs(res["state"]["present"][0] - 10) < robotd.TOLERANCE[0]
    res = app.move({"joints": {"wrist_flex": -5}, "relative": True, "timeout": 10})
    assert res["reached"] and abs(res["target"][3] - 75) < 0.01
    with pytest.raises(ValueError):
        app.move({"joints": {"foo": 1}})


def test_robotd_clips_and_cartesian(app):
    app.torque(True)
    res = app.move({"joints": {"lift": 150}, "wait": False})
    assert res["clipped"] == ["shoulder_lift"] and res["target"][1] <= LIMITS.upper[1] + 1e-6
    app.move({"joints": dict(zip(kin.JOINTS, READY)), "timeout": 15})
    z0 = app.state_json()["ee_target"]["z"]
    res = app.cartesian({"dz": -20, "timeout": 10})  # вверх из READY нельзя: кисть упрется в лимит 95°
    assert res["reached"], res["reason"]
    assert abs(res["state"]["ee_target"]["z"] - (z0 - 20)) < 0.5
    with pytest.raises(ValueError):  # ниже стола
        app.cartesian({"z": -80})


def test_robotd_wait_notices_foreign_stop(app):
    app.torque(True)
    app.driver.set_speed(5, 10)
    result = {}
    t = threading.Thread(target=lambda: result.update(app.move({"joints": {"pan": 60}, "timeout": 10})))
    t.start()
    while app.state.command[0] < 2:
        pass
    app.stop()  # как «СТОП» в окне
    t.join(5)
    assert result["reached"] is False and "другой клиент" in result["reason"]


def test_grabber_stop_after_thread_finished():
    class Quick(cameras.Grabber):
        def run(self):
            pass

    g = Quick(99)
    g.start()
    g.join(1)
    g.stop()  # раньше падало: поле _stop затирало Thread._stop
    assert not g.is_alive()


def test_udp_channel_teleop_and_watchdog():
    import json
    import socket

    a = robotd.Robotd(sim=True, port=None, cams=[], z_min_mm=-30.0)
    a.start()
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    robotd.UDP_HALT.clear()
    t = threading.Thread(target=robotd.serve_udp, args=(a, port), daemon=True)
    t.start()
    c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    c.settimeout(1.0)
    c.connect(("127.0.0.1", port))

    def ask(msg):
        c.send(json.dumps(msg).encode())
        return json.loads(c.recv(65535))

    try:
        import time as _t
        _t.sleep(0.3)  # первая попытка UDP до старта сервера могла уйти в никуда
        r = ask({"type": "state", "seq": 1})
        assert r["seq"] == 1 and r["connected"] and "latency" in r
        a.torque(True)
        a.move({"joints": dict(zip(kin.JOINTS, READY)), "timeout": 15})
        y0 = ask({"type": "state", "seq": 2})["ee"]["y"]
        for k in range(20):  # 20 пакетов по 30 мс: A, +Y 60 мм/с
            r = ask({"type": "teleop", "seq": 10 + k, "v": [0, 60, 0, 0, 0], "t_key": _t.time() if k == 0 else None})
            assert r["seq"] == 10 + k
            _t.sleep(0.03)
        _t.sleep(0.4)  # пакетов нет → watchdog
        r = ask({"type": "state", "seq": 99})
        assert r["teleop"] is False
        assert r["ee"]["y"] > y0 + 15, (y0, r["ee"]["y"])
        assert set(r["latency"]) >= {"rx", "cmd", "write", "move"}
        assert ask({"type": "teleop", "seq": 100, "v": [1, 2]})["error"].startswith("ValueError")
    finally:
        robotd.UDP_HALT.set()
        t.join(1)
        c.close()
        a.close()
