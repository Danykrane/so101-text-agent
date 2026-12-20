"""Teleop (скорость EE → IK → драйвер), watchdog, задержка; проекция клика и модель камеры."""

import math
import time

import numpy as np
import pytest

import driver as drv
import kinematics as kin
import picking
import teleop as tp
from safety import Limits

ROBOT, JMAP = kin.Robot(), kin.JointMap.identity()
LIM = Limits(*JMAP.motor_limits(ROBOT))
READY = picking.READY


def ee(q):
    return ROBOT.task(JMAP.to_urdf(q)[:5])


def wait_for(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def rig():
    logs = []
    d = drv.SimDriver(LIM, on_log=logs.append)
    d.start()
    assert wait_for(lambda: d.state is not None and d.state.connected)
    d.enable_torque()
    d.set_speed(60, 120)
    assert wait_for(lambda: d.state.torque_on)
    d.set_target(READY)
    assert wait_for(lambda: np.max(np.abs(d.state.present - READY)) < 0.2, 5)
    t = tp.Teleop(d, ROBOT, JMAP, on_log=logs.append)
    t.start()
    yield d, t, logs
    t.stop()
    d.close()


def hold_key(t, v, seconds, period=0.03, t_key=None):
    end = time.monotonic() + seconds
    t.command(v, t_key=t_key)
    while time.monotonic() < end:
        time.sleep(period)
        t.command(v)


def test_teleop_moves_ee_along_axis_and_stops_on_release(rig):
    d, t, _ = rig
    p0 = ee(d.state.present)
    hold_key(t, [50, 0, 0, 0, 0], 1.0)  # W: +X 50 мм/с
    t.command(np.zeros(5))  # отпустили
    assert wait_for(lambda: np.allclose(d.state.target, d.state.present, atol=1e-6), 0.3)  # сразу hold
    time.sleep(0.3)
    p1 = ee(d.state.present)
    dx = (p1 - p0)[:3] * 1000
    assert 35 < dx[0] < 60, dx  # около 50 мм, минус разгон
    assert abs(dx[1]) < 3 and abs(dx[2]) < 3
    assert abs(math.degrees(p1[3] - p0[3])) < 1.5  # pitch держится
    still = d.state.present.copy()
    time.sleep(0.3)
    assert np.max(np.abs(d.state.present - still)) < 0.05  # стоит
    assert not t.active


def test_teleop_watchdog_holds_without_commands(rig):
    d, t, logs = rig
    t.command([0, 0, 40, 0, 0])  # одна команда и тишина: окно «зависло»
    time.sleep(tp.WATCHDOG_S + 0.15)
    assert not t.active
    assert np.allclose(d.state.target, d.state.present, atol=0.5)
    assert any("нет команд" in m for m in logs)
    z = ee(d.state.present)[2]
    time.sleep(0.3)
    assert abs(ee(d.state.present)[2] - z) < 0.001


def test_teleop_respects_table_floor(rig):
    d, t, _ = rig
    t.z_min = ee(d.state.present)[2] - 0.01  # пол на 10 мм ниже
    hold_key(t, [0, 0, -80, 0, 0], 0.8)
    t.command(np.zeros(5))
    time.sleep(0.2)
    assert ee(d.state.present)[2] >= t.z_min - 0.002


def test_teleop_frees_pitch_at_wrist_limit(rig):
    d, t, logs = rig
    p0 = ee(d.state.present)
    hold_key(t, [0, 0, 60, 0, 0], 1.0)  # Q из READY: при pitch 90° вверх мешает лимит кисти 95°
    t.command(np.zeros(5))
    time.sleep(0.3)
    p1 = ee(d.state.present)
    assert (p1[2] - p0[2]) * 1000 > 20, (p1 - p0)  # все равно поднялась
    assert math.degrees(p0[3] - p1[3]) > 2  # за счет наклона
    assert any("кисть у лимита" in m for m in logs)


def test_teleop_needs_torque_and_moves_gripper(rig):
    d, t, logs = rig
    t.command(np.zeros(5), grip=80)
    assert wait_for(lambda: abs(d.state.present[5] - 80) < 1, 3)
    d.disable_torque()
    assert wait_for(lambda: not d.state.torque.any())
    p = d.state.present.copy()
    hold_key(t, [60, 0, 0, 0, 0], 0.3)
    assert np.allclose(d.state.present, p, atol=1e-6)
    assert any("момент выключен" in m for m in logs)


def test_teleop_measures_latency(rig):
    d, t, _ = rig
    t_key = time.time()
    hold_key(t, [0, 60, 0, 0, 0], 0.5, t_key=t_key)
    t.command(np.zeros(5))
    assert wait_for(lambda: "move" in t.latency, 2)
    lat = t.latency
    assert 0 <= lat["rx"] <= lat["cmd"] <= lat["write"] <= lat["move"] < 150, lat


# --- клик в 3D-виде и в кадре камеры ---------------------------------------------------------


def perspective(fov_deg, aspect, near, far):
    f = 1 / math.tan(math.radians(fov_deg) / 2)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


def look_at(eye, center, up=(0, 0, 1)):
    eye, center, up = (np.asarray(v, float) for v in (eye, center, up))
    f = center - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def test_unproject_ray_passes_through_point():
    pv = perspective(60, 1.5, 0.01, 10) @ look_at((0.6, -0.4, 0.5), (0.1, 0, 0))
    X = np.array([0.25, 0.08, 0.0])
    c = pv @ np.r_[X, 1]
    ndc = c[:2] / c[3]
    o, d = picking.unproject(pv, *ndc)
    assert np.linalg.norm(np.cross(X - o, d)) < 1e-9  # точка на луче
    p = picking.ray_plane_z(o, d, 0.0)
    assert np.allclose(p, X, atol=1e-9)
    assert picking.ray_plane_z(o, -d, 0.0) is None  # плоскость позади


def test_wrist_camera_orientation_and_roundtrip():
    cam = picking.WristCamera(ROBOT, JMAP)
    w, h = 640, 480
    center = cam.pixel_to_plane(READY, w / 2, h / 2, w, h, 0.0)
    origin, _ = cam.pose(READY)
    assert np.allclose(center[:2], origin[:2], atol=1e-6)  # в READY камера смотрит вертикально вниз
    up = cam.pixel_to_plane(READY, w / 2, 50, w, h, 0.0)
    left = cam.pixel_to_plane(READY, 50, h / 2, w, h, 0.0)
    assert up[0] > center[0] + 0.01 and abs(up[1] - center[1]) < 1e-6  # верх кадра = +X
    assert left[1] > center[1] + 0.01 and abs(left[0] - center[0]) < 1e-6  # левый край = +Y
    for u, v in ((100, 80), (500, 400), (320, 30)):
        p = cam.pixel_to_plane(READY, u, v, w, h, 0.0)
        assert np.allclose(cam.point_to_pixel(READY, p, w, h), (u, v), atol=1e-6)
    turned = READY.copy()
    turned[0] = 30.0  # поворот базы: точка под камерой поворачивается вместе с рукой
    c2 = cam.pixel_to_plane(turned, w / 2, h / 2, w, h, 0.0)
    o = ROBOT.frames(JMAP.to_urdf(READY))["shoulder_pan"][:3, 3]  # ось pan: −Z через (38.8, 0) мм
    angle = math.degrees(math.atan2(c2[1] - o[1], c2[0] - o[0]) - math.atan2(center[1] - o[1], center[0] - o[0]))
    assert angle == pytest.approx(-30.0, abs=0.1)


def test_ee_path_ends_match_fk():
    q1 = READY.copy()
    q1[0] = 25.0
    path = picking.ee_path(ROBOT, JMAP, READY, q1, n=10)
    assert np.allclose(path[0], ee(READY)[:3]) and np.allclose(path[-1], ee(q1)[:3])
