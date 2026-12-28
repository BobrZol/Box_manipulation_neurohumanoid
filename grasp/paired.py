"""Совместный путь двух рук над кромкой стола."""

import numpy as np

from .optimization import ranked_poses
from .robot import Dynamics

MIRROR = np.array([1., -1., -1., 1., -1., 1., -1.])


def paired_path(start: np.ndarray, target: np.ndarray, model: Dynamics,
                back: float, clearance: float) -> list:
    """
    Вход: start, target (ndarray) — позы SDK, model (Dynamics) — кинематика,
    back, clearance (float) — отвод плеч и дополнительное сгибание локтей в рад.
    Выход: list — общий путь или пустой список за пределами суставов.
    Описание функции: формирует зеркальные промежуточные позы с общей фазой.
    """
    initial = (start[15:22] + MIRROR * start[22:]) / 2
    final = (target[15:22] + MIRROR * target[22:]) / 2
    ready = initial.copy()
    ready[1] += .30
    ready[2] = (initial[2] + final[2]) / 2
    ready[3] += .30
    ready[6] = final[6]
    bent = ready.copy()
    bent[0] += .20
    bent[5] = final[5]
    raised = final.copy()
    raised[0] += back
    raised[1] += .18
    raised[3] -= back + clearance
    knots = [start]
    for arm in (ready, bent, raised):
        knots.append(np.r_[start[:15], arm, MIRROR * arm])
    knots.append(target)
    low = model.model.lowerPositionLimit[model.iq]
    high = model.model.upperPositionLimit[model.iq]
    if np.any(knots < low) or np.any(knots > high):
        return []
    path = [start.copy()]
    for end in knots[1:]:
        begin = path[-1]
        steps = max(1, int(np.ceil(np.max(abs(end - begin)) / .007)))
        path.extend(np.linspace(begin, end, steps + 1)[1:])
    return path


def path_cost(path: list, model: Dynamics, limits: np.ndarray) -> tuple:
    """
    Вход: path (list) — общие точки, model (Dynamics) — модель, limits (ndarray) — Н·м.
    Выход: tuple — стоимость, пиковая доля лимита, рассогласование высоты в мм.
    Описание функции: оценивает тяжесть и парность на каждом шаге до отправки команд.
    """
    gravity = np.empty((len(path), 14))
    palms = np.empty((len(path), 2, 3))
    for i, q in enumerate(path):
        gravity[i] = model.update(q)
        palms[i] = model.palms()
    load = np.abs(gravity) / limits
    peak = float(load.max())
    # Отличия в начале и конце задаются измеренной позой и ориентацией коробки.
    diff = palms[:, 0] - palms[:, 1] * [1., -1., 1.]
    mismatch = np.linalg.norm(diff, axis=1)
    height = float(np.max(abs(diff[:, 2])))
    cost = 100 * peak**2 + 30 * np.mean(load.max(axis=1)**2)
    cost += np.mean((mismatch / 30)**2) + (height / 25)**2
    return float(cost), peak, height


def ranked_paths(model: Dynamics, start: np.ndarray, goals: list, limits: np.ndarray):
    """
    Вход: model (Dynamics), start (ndarray), goals (list), limits (ndarray) — профиль рук.
    Выход: list — пути по возрастанию стоимости, с метриками.
    Описание функции: сравнивает решения IK и варианты обхода края столешницы.
    """
    variants = []
    for pose_cost, target in ranked_poses(model, start, goals):
        for back, clearance in ((.75, 0.), (.9, .08), (.65, .12)):
            path = paired_path(start, target, model, back, clearance)
            if not path:
                continue
            score, peak, height = path_cost(path, model, limits)
            if peak < 1.:
                variants.append((score + pose_cost, peak, height, path))
    return sorted(variants, key=lambda row: row[0])
