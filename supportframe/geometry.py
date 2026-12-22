"""Все расстояния заданы в мм в оптической системе координат камеры."""

from dataclasses import dataclass

import cv2
import numpy as np


class Rejected(ValueError):
    """Недостаточно данных для надёжного измерения текущего кадра."""


@dataclass
class Box:
    center: np.ndarray
    axes: np.ndarray  # Столбцы X, Y, Z в координатах камеры.
    size: np.ndarray  # Длина, ширина, высота.
    opened: bool

    def local(self, points: np.ndarray) -> np.ndarray:
        """
        Вход: points (ndarray) — точки камеры с последней размерностью 3.
        Выход: ndarray — координаты относительно центра коробки, мм.
        Описание функции: переводит точки в систему корпуса.
        """
        return (points - self.center) @ self.axes

    def corners(self) -> np.ndarray:
        """
        Вход: self (Box) — оценка корпуса.
        Выход: ndarray (8, 3) — нижний и верхний контуры в мм.
        Описание функции: строит вершины для проекции и визуализации.
        """
        base = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        signs = np.column_stack((np.tile(base, (2, 1)), np.repeat([-1, 1], 4)))
        return self.center + (signs * self.size / 2) @ self.axes.T


def camera_rays(shape: tuple[int, int], k: np.ndarray) -> np.ndarray:
    """
    Вход: shape (tuple[int, int]) — высота и ширина, k (ndarray) — матрица камеры.
    Выход: ndarray (H, W, 3) — лучи с единичной компонентой Z.
    Описание функции: готовит обратную проекцию для выпрямленного RGB-D кадра.
    """
    v, u = np.indices(shape, dtype=np.float32)
    x = (u - k[0, 2]) / k[0, 0]
    y = (v - k[1, 2]) / k[1, 1]
    return np.stack((x, y, np.ones_like(x)), axis=-1)


def surface_normals(xyz: np.ndarray) -> np.ndarray:
    """
    Вход: xyz (ndarray) — организованное облако точек в мм.
    Выход: ndarray — единичные нормали или нули у разрывов глубины.
    Описание функции: оценивает наклон поверхности по соседним точкам.
    """
    left, right = xyz[2:-2, :-4], xyz[2:-2, 4:]
    up, down = xyz[:-4, 2:-2], xyz[4:, 2:-2]
    dx, dy = right - left, down - up
    good = (np.abs(dx[..., 2]) < 35) & (np.abs(dy[..., 2]) < 35)
    for neighbor in (left, right, up, down):
        good &= neighbor[..., 2] > 0

    cross = np.cross(dx, dy)
    length = np.linalg.norm(cross, axis=-1)
    normals = np.zeros_like(xyz)
    valid = good & (length > 1e-6)
    normals[2:-2, 2:-2][valid] = cross[valid] / length[valid, None]
    return normals


def support_plane(xyz: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    Вход: xyz (ndarray) — облако, mask (ndarray) — бинарная маска объекта.
    Выход: tuple — нормаль (ndarray), смещение (float, мм), доля опоры (float).
    Описание функции: ищет стол методом RANSAC вокруг маски и уточняет плоскость.
    """
    width = max(12, min(mask.shape) // 10)
    image = mask.astype(np.uint8)
    outer = cv2.dilate(image, np.ones((2 * width + 1,) * 2, np.uint8))
    inner = cv2.dilate(image, np.ones((11, 11), np.uint8))
    ring = (outer > inner) & (xyz[..., 2] > 0)
    points = xyz[ring].astype(float)
    if len(points) < 250:
        raise Rejected("insufficient_table_depth")

    rng = np.random.default_rng(42)
    if len(points) > 3000:
        points = points[rng.choice(len(points), 3000, replace=False)]

    best = np.zeros(len(points), bool)
    for a, b, c in points[rng.integers(len(points), size=(96, 3))]:
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 100:
            continue
        inliers = np.abs((points - a) @ (normal / norm)) < 5
        if inliers.sum() > best.sum():
            best = inliers

    if best.mean() < 0.55:
        raise Rejected("unstable_support")
    surface = points[best]
    origin = surface.mean(axis=0)
    _, spread, vt = np.linalg.svd(surface - origin, full_matrices=False)
    if spread[1] / np.sqrt(len(surface)) < 20:
        raise Rejected("support_too_narrow")
    normal = vt[-1]
    if normal @ origin > 0:
        normal = -normal
    return normal, float(-normal @ origin), float(best.mean())


def basis(normal: np.ndarray) -> np.ndarray:
    """
    Вход: normal (ndarray) — единичная нормаль к столу.
    Выход: ndarray (3, 3) — ортонормированный базис.
    Описание функции: задаёт нулевой yaw проекцией оси X камеры на стол.
    """
    x = np.array([1., 0., 0.]) - normal * normal[0]
    if np.linalg.norm(x) < 0.1:
        raise Rejected("grazing_view")
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(normal, x), normal))


def rectangle(xy: np.ndarray) -> np.ndarray:
    """
    Вход: xy (ndarray) — проекция точек на стол, мм.
    Выход: ndarray (2, 2) — направления длины и ширины.
    Описание функции: минимизирует площадь прямоугольника с отсечением выбросов.
    """
    sample = xy[::max(1, len(xy) // 2000)]
    angle, area = 0., np.inf
    result = np.eye(2)
    for step in (3, 0.25):
        angles = np.arange(0, 90, step) if step == 3 else np.arange(angle - 3, angle + 3.1, step)
        for candidate in angles:
            t = np.deg2rad(candidate)
            rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            lo, hi = np.percentile(sample @ rot, [0.5, 99.5], axis=0)
            value = np.prod(hi - lo)
            if value < area:
                angle, area = candidate, value
                result = rot
    return result


def fit_box(points: np.ndarray, normal: np.ndarray, offset: float,
            height: float, opened: bool) -> Box:
    """
    Вход: points (ndarray) — точки корпуса, normal (ndarray) и offset (float) —
    плоскость стола, height (float) — высота в мм, opened (bool) — открытый верх.
    Выход: Box — габариты, центр и оси корпуса.
    Описание функции: ставит основание на стол и закрепляет X за длинной стороной.
    """
    axes = basis(normal)
    reference = axes[:, 0].copy()
    axes[:, :2] = axes[:, :2] @ rectangle(points @ axes[:, :2])
    lo, hi = np.percentile(points @ axes[:, :2], [0.3, 99.7], axis=0)
    center = axes[:, :2] @ ((lo + hi) / 2) + normal * (height / 2 - offset)
    length, width = hi - lo
    if width > length:
        length, width = width, length
        axes[:, :2] = axes[:, [1, 0]] * [1, -1]
    if axes[:, 0] @ reference < 0:
        axes[:, :2] *= -1
    return Box(center, axes, np.array([length, width, height]), opened)


def candidates(xyz: np.ndarray, normals: np.ndarray, mask: np.ndarray,
               normal: np.ndarray, offset: float) -> list[Box]:
    """
    Вход: xyz и normals (ndarray) — точки и нормали, mask (ndarray) — объект,
    normal (ndarray) и offset (float) — параметры стола.
    Выход: list[Box] — возможные модели корпуса.
    Описание функции: сравнивает сплошной объём с корпусом по вертикальным стенкам.
    """
    points = xyz[mask]
    heights = points @ normal + offset
    raised = (points[:, 2] > 0) & (heights > 8)
    if raised.sum() < 150:
        raise Rejected("no_object_above_table")

    top = np.percentile(heights[raised], 99)
    closed = fit_box(points[raised], normal, offset, top, False)
    options = [closed]
    directions = normals[mask]
    walls = raised & (np.linalg.norm(directions, axis=1) > 0.9)
    walls &= np.abs(directions @ normal) < 0.24
    if walls.sum() >= 150:
        rim = np.percentile(heights[walls], 98.5)
        body = fit_box(points[walls], normal, offset, rim, True)
        if body.size[1] >= 25 and rim >= 20:
            options.append(body)

    return [box for box in options if min(box.size) >= 20]
