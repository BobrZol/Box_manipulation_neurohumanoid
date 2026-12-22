"""Проверка гипотез по RGB-D кадру и стабилизация измерений."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .geometry import Box, Rejected, basis, candidates, support_plane, surface_normals


@dataclass
class Evidence:
    silhouette_iou: float
    depth_agreement: float
    surface_agreement: float
    normal_agreement: float

    def score(self) -> float:
        """
        Вход: self (Evidence) — четыре меры совпадения с кадром.
        Выход: float — эвристическая оценка от нуля до единицы.
        Описание функции: отдаёт наибольший вес совпадению глубины и силуэта.
        """
        return (0.30 * self.silhouette_iou + 0.40 * self.depth_agreement
                + 0.15 * self.surface_agreement + 0.15 * self.normal_agreement)


def render(box: Box, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Вход: box (Box) — гипотеза, rays (ndarray) — лучи камеры.
    Выход: tuple[ndarray, ndarray] — глубина в мм и индекс оси видимой грани.
    Описание функции: пересекает лучи с объёмом, пропуская крышку открытой коробки.
    """
    origin = -box.center @ box.axes
    direction = rays @ box.axes
    direction = np.where(np.abs(direction) < 1e-10, 1e-10, direction)
    t0 = (-box.size / 2 - origin) / direction
    t1 = (box.size / 2 - origin) / direction
    near = np.minimum(t0, t1)
    far = np.maximum(t0, t1)
    entry = near.max(axis=-1)
    exit_depth = far.min(axis=-1)
    face = near.argmax(axis=-1)
    visible = (entry > 0) & (entry <= exit_depth)
    if box.opened:
        inside = (face == 2) & (direction[..., 2] < 0)
        entry = np.where(inside, exit_depth, entry)
        face = np.where(inside, far.argmin(axis=-1), face)
    return np.where(visible, entry, 0), face


def verify(box: Box, rays: np.ndarray, xyz: np.ndarray,
           normals: np.ndarray, mask: np.ndarray) -> Evidence:
    """
    Вход: box (Box) — гипотеза, rays, xyz, normals, mask (ndarray) —
    лучи, точки, нормали и маска исходного кадра.
    Выход: Evidence — согласие модели с наблюдением.
    Описание функции: сравнивает проекцию корпуса и данные глубины на сетке пикселей.
    """
    grid = np.s_[::3, ::3]
    expected, face = render(box, rays[grid])
    observed = xyz[grid][..., 2]
    silhouette = expected > 0
    common = mask[grid] & silhouette
    valid = common & (observed > 0)
    iou = common.sum() / max(1, (mask[grid] | silhouette).sum())
    if valid.sum() < 30:
        return Evidence(float(iou), 0., 0., 0.)

    tolerance = np.maximum(10., 0.012 * observed[valid])
    depth_match = np.abs(expected[valid] - observed[valid]) <= tolerance
    local = box.local(xyz[grid][valid])
    margin = box.size / 2 - np.abs(local)
    if box.opened:
        margin[:, 2] = local[:, 2] + box.size[2] / 2
    surface_match = np.abs(margin.min(axis=1)) <= tolerance

    directions = normals[grid][valid]
    usable = np.linalg.norm(directions, axis=1) > 0.9
    alignment = np.sum(directions * box.axes.T[face[valid]], axis=1)
    normal_match = (np.abs(alignment) > 0.85) & usable
    return Evidence(float(iou), float(depth_match.mean()), float(surface_match.mean()),
                    float(normal_match.sum() / max(1, usable.sum())))


def reliable(evidence: Evidence) -> bool:
    """
    Вход: evidence (Evidence) — результаты обратной проекции.
    Выход: bool — проходит ли гипотеза минимальные требования.
    Описание функции: исключает сильное расхождение маски или глубины.
    """
    return (evidence.silhouette_iou >= 0.48 and evidence.depth_agreement >= 0.65
            and evidence.score() >= 0.67)


class History:
    """Короткая история одной неподвижной относительно камеры коробки."""

    def __init__(self):
        """
        Вход: нет параметров.
        Выход: None.
        Описание функции: создаёт очередь принятых наблюдений.
        """
        self.frames = deque(maxlen=30)

    def update(self, time_s: float, box: Box) -> Box:
        """
        Вход: time_s (float) — время записи, box (Box) — текущее измерение.
        Выход: Box — сглаженный корпус.
        Описание функции: усредняет последние 0,2 с с учётом симметрии на 180°.
        """
        while self.frames and time_s - self.frames[0][0] > 0.2:
            self.frames.popleft()
        if self.frames:
            last_time, last = self.frames[-1]
            if (time_s <= last_time or last.opened != box.opened
                    or np.linalg.norm(last.center - box.center) > 25
                    or np.max(np.abs(last.size - box.size)) > 20
                    or abs(last.axes[:, 0] @ box.axes[:, 0]) < 0.97
                    or last.axes[:, 2] @ box.axes[:, 2] < 0.99):
                self.frames.clear()

        self.frames.append((time_s, box))
        aligned = []
        for _, item in self.frames:
            axes = item.axes.copy()
            if axes[:, 0] @ box.axes[:, 0] < 0:
                axes[:, :2] *= -1
            aligned.append(axes)

        u, _, vt = np.linalg.svd(np.mean(aligned, axis=0))
        axes = u @ vt
        size = np.median([item.size for _, item in self.frames], axis=0)
        center = np.median([item.center for _, item in self.frames], axis=0)
        return Box(center, axes, size, box.opened)


def describe(box: Box, xyz: np.ndarray, mask: np.ndarray) -> dict:
    """
    Вход: box (Box) — оценка корпуса, xyz и mask (ndarray) — точки и маска.
    Выход: dict — поза, видимый габарит и геометрические кандидаты контактов.
    Описание функции: описывает корпус и выступы в его локальных осях.
    """
    length, width, height = box.size
    z = box.axes[:, 2]
    direction = basis(z).T @ box.axes[:, 0]
    yaw = np.degrees(np.arctan2(direction[1], direction[0]))
    observable = length / width > 1.08

    local = box.local(xyz[mask & (xyz[..., 2] > 0)])
    local = local[local[:, 2] > -height / 2 - 5]
    low, high = np.percentile(local, [0.5, 99.5], axis=0)
    lower = np.minimum(low, -box.size / 2)
    upper = np.maximum(high, box.size / 2)
    outside = np.any(np.abs(local) > box.size / 2 + 12, axis=1)
    interior = np.all(np.abs(local[:, :2]) < box.size[:2] / 2 - 12, axis=1)
    recess = None
    if box.opened and interior.sum() >= 30:
        recess = float(np.clip(height / 2 - np.percentile(local[interior, 2], 5), 0, height))

    contacts = []
    for sign in (-1, 1):
        target = np.array([0., sign * width / 2, 0.])
        patch = np.abs(local - target)
        observed = np.all(patch < [20, 8, 20], axis=1).sum() >= 12
        contacts.append({
            "point_mm": (box.center + box.axes @ target).tolist(),
            "outward_normal": (sign * box.axes[:, 1]).tolist(),
            "depth_supported": bool(observed),
        })

    return {
        "class": "box",
        "hypothesis": "open" if box.opened else "closed",
        "center_mm": box.center.tolist(),
        "dimensions_mm": dict(zip("LWH", box.size.tolist())),
        "axis_x": box.axes[:, 0].tolist(),
        "axis_y": box.axes[:, 1].tolist(),
        "axis_z": z.tolist(),
        "yaw_observable": bool(observable),
        "yaw_deg": float(yaw) if observable else None,
        "top_center_mm": (box.center + z * height / 2).tolist(),
        "top_corners_mm": box.corners()[4:].tolist(),
        "visible_recess_mm": recess,
        "visible_envelope_lwh_mm": (upper - lower).tolist(),
        "outside_body_fraction": float(outside.mean()),
        "contact_candidates": contacts if observable else [],
    }


def estimate(rays: np.ndarray, xyz: np.ndarray, mask: np.ndarray,
             time_s: float, history: History) -> tuple[Box, dict]:
    """
    Вход: rays, xyz, mask (ndarray) — лучи, облако и маска, time_s (float) —
    время кадра, history (History) — история измерений.
    Выход: tuple[Box, dict] — проверенная геометрия и её показатели.
    Описание функции: выбирает корпус и повторно проверяет результат сглаживания.
    """
    if mask.sum() < 300:
        raise Rejected("mask_too_small")
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        raise Rejected("truncated_box")
    coverage = float((xyz[..., 2][mask] > 0).mean())
    if coverage < 0.60:
        raise Rejected("insufficient_box_depth")

    normal, offset, support = support_plane(xyz, mask)
    normals = surface_normals(xyz)
    options = candidates(xyz, normals, mask, normal, offset)
    if not options:
        raise Rejected("degenerate_dimensions")

    evidence = [verify(item, rays, xyz, normals, mask) for item in options]
    scores = [item.score() for item in evidence]
    accepted = [i for i, item in enumerate(evidence) if reliable(item)]
    if not accepted:
        raise Rejected("poor_reprojection")
    index = max(accepted, key=scores.__getitem__)
    box, checks = options[index], evidence[index]

    smooth = history.update(time_s, box)
    if len(history.frames) > 1:
        updated = verify(smooth, rays, xyz, normals, mask)
        if reliable(updated) and updated.score() >= checks.score() - 0.03:
            box, checks = smooth, updated
        else:
            history.frames.clear()
            history.update(time_s, box)

    return box, {
        **describe(box, xyz, mask),
        "geometry_confidence": checks.score(),
        "score_margin": abs(scores[0] - scores[1]) if len(scores) == 2 else None,
        "verification": vars(checks),
        "support_inlier_fraction": support,
        "depth_coverage": coverage,
        "candidate_scores": {
            "open" if option.opened else "closed": score
            for option, score in zip(options, scores)
        },
        "history_frames": len(history.frames),
    }
