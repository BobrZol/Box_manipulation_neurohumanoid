"""Проекция на исходное изображение и вид облака из виртуальной камеры."""

import cv2
import numpy as np

from .geometry import Box
from .records import Frame


def wireframe(image: np.ndarray, pixels: np.ndarray) -> None:
    """
    Вход: image (ndarray) — изображение, pixels (ndarray) — проекция углов,
    центра и концов осей.
    Выход: None. Рисует на переданном изображении.
    Описание функции: показывает каркас и оси X, Y, Z красным, зелёным и синим.
    """
    points = np.rint(pixels).astype(np.int32)
    for start in (0, 4):
        cv2.polylines(image, [points[start:start + 4]], True, (0, 220, 255), 2, cv2.LINE_AA)
    for i in range(4):
        cv2.line(image, points[i], points[i + 4], (0, 220, 255), 1, cv2.LINE_AA)
    colors = [(30, 40, 255), (50, 255, 55), (255, 120, 40)]
    for i, color in enumerate(colors):
        tip = points[9 + i]
        cv2.arrowedLine(image, points[8], tip, color, 2, cv2.LINE_AA)
        cv2.putText(image, "XYZ"[i], tip, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def preview(frame: Frame, xyz: np.ndarray, mask: np.ndarray | None,
            box: Box | None, result: dict, azimuth: float) -> np.ndarray:
    """
    Вход: frame (Frame) — кадр, xyz (ndarray) — точки, mask (ndarray | None) —
    маска, box (Box | None) — корпус, result (dict) — отчёт, azimuth (float) — угол в градусах.
    Выход: ndarray — цветной кадр и ортографический вид облака рядом.
    Описание функции: визуализирует измерение или причину отказа.
    """
    image = frame.bgr.copy()
    if mask is not None:
        image[mask] = 0.7 * image[mask] + np.array([60, 42, 0])
    if box is None:
        cv2.putText(image, result["reason"], (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (20, 30, 255), 2)
        return np.hstack((image, np.zeros_like(image)))

    marks = np.vstack((box.corners(), box.center, box.center + box.axes.T * 70))
    projected = marks @ frame.k.T
    wireframe(image, projected[:, :2] / projected[:, 2:])
    length, width, height = box.size
    title = f"{result['hypothesis']}  {length:.0f} x {width:.0f} x {height:.0f} mm"
    cv2.putText(image, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 240, 255), 2)

    h, w = mask.shape
    angle = np.deg2rad(azimuth)
    right = np.array([np.cos(angle), np.sin(angle), 0.])
    down = np.array([0.55 * np.sin(angle), -0.55 * np.cos(angle), -np.sqrt(1 - 0.55**2)])
    view = np.column_stack((right, down, np.cross(right, down)))
    scale = min(w, h) / (2.2 * max(box.size))
    offset = np.array([w / 2, h / 2])

    local = box.local(xyz[::2, ::2])
    near = (np.linalg.norm(local, axis=2) < 1.2 * max(box.size)) & (xyz[::2, ::2, 2] > 0)
    points = local[near] @ view
    pixels = np.rint(points[:, :2] * scale + offset).astype(int)
    u, v = pixels.T
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    colors = frame.bgr[::2, ::2][near].copy()
    protruding = np.any(np.abs(local[near]) > box.size / 2 + 12, axis=1)
    colors[protruding & mask[::2, ::2][near]] = (210, 60, 245)
    order = np.flatnonzero(inside)
    order = order[np.argsort(-points[inside, 2])]
    cloud = np.zeros_like(image)
    cloud[v[order], u[order]] = colors[order]
    wireframe(cloud, (box.local(marks) @ view[:, :2]) * scale + offset)
    return np.hstack((image, cloud))
