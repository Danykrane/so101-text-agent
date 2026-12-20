"""Края доски на кадрах гриппера: сдвиг относительно калибровки."""

from __future__ import annotations

import cv2
import numpy as np

from agent.perception.geometry import Rig

SIDES = (1, 2, 3)  # near_right→far_right, far_right→far_left, far_left→near_left; ближний край гриппер не видит


def edge_offsets(rig: Rig, corners: np.ndarray, frame, reach: float = 0.03) -> dict[int, np.ndarray]:
    """Для каждого видимого края: измеренные сдвиги наружу, м (по точке на каждый сантиметр края)."""
    h, w = frame.image.shape[:2]
    pose = rig.pose("wrist", frame.q_motor, w, h)
    img = cv2.GaussianBlur(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY), (0, 0), w / 480).astype(np.float32)
    arm = rig.arm_mask("wrist", frame.q_motor, w, h, ("gripper_link", "moving_jaw_so101_v1_link"), grow=6)
    center, out, steps = corners.mean(0), {}, np.arange(-reach, reach + 1e-6, 0.001)
    for k in SIDES:
        a, b = corners[k], corners[(k + 1) % 4]
        along = (b - a) / np.linalg.norm(b - a)
        n = np.array([along[1], -along[0], 0.0])
        n *= np.sign((a - center) @ n)
        got = []
        for s in np.arange(0.02, np.linalg.norm(b - a) - 0.02, 0.01):
            uv = pose.project(a + along * s + n * steps[:, None])
            if not np.isfinite(uv).all() or (uv < 4).any() or (uv[:, 0] > w - 5).any() or (uv[:, 1] > h - 5).any():
                continue
            if arm[uv[:, 1].astype(int), uv[:, 0].astype(int)].any() or np.linalg.norm(uv[-1] - uv[0]) < 12:
                continue
            p = cv2.remap(img, uv[None, :, 0].astype(np.float32), uv[None, :, 1].astype(np.float32), cv2.INTER_LINEAR)[0]
            d = p[:-4] - p[4:]  # доска светлее стола
            i = int(d.argmax())
            if d[i] > 30 and 0 < i < len(d) - 1:
                got.append(steps[i + 2])
        if len(got) >= 5:
            out[k] = np.array(got)
    return out


def refine(rig: Rig, corners: np.ndarray, frames) -> np.ndarray | None:
    seen: dict[int, list] = {}
    for f in frames:
        for k, v in edge_offsets(rig, corners, f).items():
            seen.setdefault(k, []).extend(v)
    shift = np.zeros(4)
    for k, v in seen.items():
        m = float(np.median(v))
        if np.median(np.abs(np.asarray(v) - m)) < 0.004:  # точки согласны между собой
            shift[k] = m
    if np.abs(shift).max() > 0.025:
        return None  # доску сдвинули, калибровка устарела
    center, lines = corners[:, :2].mean(0), []
    for k in range(4):
        a, b = corners[k, :2], corners[(k + 1) % 4, :2]
        n = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
        n *= np.sign((a - center) @ n)
        lines.append((n, n @ a + shift[k]))
    out = corners.copy()
    for k in range(4):  # угол k = пересечение краев k-1 и k
        (n1, c1), (n2, c2) = lines[k - 1], lines[k]
        out[k, :2] = np.linalg.solve(np.array([n1, n2]), [c1, c2])
    return out
