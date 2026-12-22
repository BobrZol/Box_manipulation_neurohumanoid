"""Независимый генератор RGB-D по полигонам с известными размерами."""

import cv2
import numpy as np

from .geometry import camera_rays
from .records import Frame


def paint(frame: Frame, rays: np.ndarray, vertices: np.ndarray,
          color: tuple[int, int, int]) -> None:
    """
    Вход: frame (Frame) — сцена, rays (ndarray) — лучи, vertices (ndarray) —
    углы грани в мм, color (tuple[int, int, int]) — цвет BGR.
    Выход: None. Обновляет глубину, маску и цвет на месте.
    Описание функции: рисует плоскую грань с проверкой видимости по глубине.
    """
    projected = vertices @ frame.k.T
    pixels = np.rint(projected[:, :2] / projected[:, 2:]).astype(np.int32)
    region = np.zeros(frame.depth_mm.shape, np.uint8)
    cv2.fillConvexPoly(region, pixels, 1)
    y, x = np.nonzero(region)
    normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
    denom = rays[y, x] @ normal
    depth = np.divide(vertices[0] @ normal, denom,
                      out=np.zeros_like(denom), where=np.abs(denom) > 1e-6)
    visible = (depth > 0) & (depth < frame.depth_mm[y, x] + 0.1)
    index = y[visible], x[visible]
    frame.depth_mm[index] = depth[visible]
    frame.bgr[index] = color
    frame.mask[index] = True


def demo_frame(opened: bool, index: int = 0, width: float = 200.) -> Frame:
    """
    Вход: opened (bool) — наличие клапанов, index (int) — номер кадра,
    width (float) — ширина для проверки квадратного основания, мм.
    Выход: Frame — синтетический кадр с эталонной маской и шумом глубины.
    Описание функции: строит коробку 320×W×160 мм под углом 26° на столе.
    """
    k = np.array([[575., 0., 320.], [0., 575., 240.], [0., 0., 1.]])
    rays = camera_rays((480, 640), k)
    z = np.array([0., -0.60, -0.80])
    base = np.array([0., 48., 1064.])
    table = (base @ z) / (rays @ z)
    frame = Frame(np.full((480, 640, 3), 68, np.uint8), table, k,
                  index / 30, np.zeros((480, 640), bool))

    angle = np.deg2rad(26)
    x = np.array([np.cos(angle), -0.8 * np.sin(angle), 0.6 * np.sin(angle)])
    y = np.cross(z, x)
    half_x, half_y = x * 160, y * width / 2
    lower = base + np.array([-half_x - half_y, half_x - half_y,
                             half_x + half_y, -half_x + half_y])
    upper = lower + 160 * z
    paint(frame, rays, lower, (60, 102, 150))
    for i, outward in enumerate((-y, x, y, -x)):
        j = (i + 1) % 4
        side = np.array([lower[i], lower[j], upper[j], upper[i]])
        paint(frame, rays, side, (65 + 9 * i, 112 + 10 * i, 163 + 12 * i))
        if opened:
            fold = 52 * outward + 45 * z
            flap = np.array([upper[i], upper[j], upper[j] + fold, upper[i] + fold])
            paint(frame, rays, flap, (112, 165, 207))
    if not opened:
        paint(frame, rays, upper, (122, 174, 220))

    rng = np.random.default_rng(index)
    frame.depth_mm += rng.normal(0., 0.55, table.shape)
    return frame
