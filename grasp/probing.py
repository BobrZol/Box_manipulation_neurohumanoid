"""Измерение боковых граней RH56DFTP в системе координат коробки."""

from dataclasses import dataclass

import numpy as np

from .controller import Skin, Stop
from .robot import Dynamics, Layout, SIDES, TIPS

# Порядок из read_skin в ros/box_bridge/src/palms.inc.
# Номер площадки URDF идёт от основания к кончику пальца.
ZONES = {"palm_force_sensor": slice(0, 112)}
for finger, name in enumerate(("little", "ring", "middle", "index")):
    start = 112 + 185 * finger
    ZONES[name + "_force_sensor_3"] = slice(start, start + 9)
    ZONES[name + "_force_sensor_2"] = slice(start + 9, start + 105)
    ZONES[name + "_force_sensor_1"] = slice(start + 105, start + 185)

# Большие пальцы учитываются в полной силе и контакте, но не измеряют кромку.
THUMB = slice(852, 1062)


@dataclass
class Reading:
    active: np.ndarray
    centers: np.ndarray
    radii: np.ndarray
    palms: np.ndarray
    lateral: np.ndarray

    def sides(self) -> np.ndarray:
        """
        Вход: self (Reading) — активные площадки с координатами FK.
        Выход: ndarray — левая и правая стенки, мм от исходной оси коробки.
        Описание функции: оценивает стенки по поверхностям касавшихся площадок.
        """
        if not self.active.any(axis=1).all():
            raise Stop("no_probe_reference")
        return np.array([np.median(row[used]) for row, used in zip(self.lateral, self.active)])


def reading(skin: Skin, raw: np.ndarray, dyn: Dynamics, layout: Layout, patches: dict) -> Reading:
    """
    Вход: skin (Skin), raw (ndarray) — фон и пара сканов, dyn (Dynamics) — FK скана,
    layout (Layout) — коробка, patches (dict) — центры и размеры площадок в мм.
    Выход: Reading — активность и продольные координаты площадок двух рук.
    Описание функции: проецирует реальные положения датчиков относительно передней грани.
    """
    hot = raw.astype(float) - skin.zero > skin.tau
    if np.any(hot[:, THUMB].sum(axis=1) >= skin.k):
        raise Stop("thumb_contact")
    active = np.stack([hot[:, zone].sum(axis=1) >= skin.k for zone in ZONES.values()], axis=1)
    centers = np.empty(active.shape)
    radii = np.empty_like(centers)
    lateral = np.empty_like(centers)
    palms = (dyn.palms() - layout.front_center) @ layout.axes
    for i, side in enumerate(SIDES):
        tip = dyn.data.oMf[dyn.model.getFrameId(TIPS[i])]
        axes = tip.rotation.T @ layout.axes
        inward = -1 if i == 0 else 1
        for j, name in enumerate(ZONES):
            center, radius = patches[side + "_" + name]
            xyz = palms[i] + center @ axes
            extent = radius @ abs(axes)
            centers[i, j], radii[i, j] = xyz[0], extent[0]
            lateral[i, j] = xyz[1] + inward * extent[1]
    return Reading(active, centers, radii, palms[:, 0], lateral)


@dataclass
class Depth:
    mm: float
    intervals: np.ndarray
    zones: list[str]
    sides: np.ndarray


def measure_depth(probe, first: float, epsilon: float) -> Depth:
    """
    Вход: probe (Callable) — отдельное касание и отвод в заданных двух позициях, мм,
    first (float) — начальное смещение ладони, epsilon (float) — шаг уточнения в мм.
    Выход: Depth — оценка глубины, интервалы слева и справа, названия площадок.
    Описание функции: находит переход контакт → свободно и уточняет его с двух сторон.
    """
    stations = np.full(2, first, dtype=float)
    initial = probe(stations.copy())
    rows = np.arange(2)
    walls = [initial.sides()]
    index = np.where(initial.active, initial.centers, -np.inf).argmax(axis=1)
    if np.any(index == 0):
        raise Stop("missing_finger_reference")
    zones = [list(ZONES)[i] for i in index]
    lo, hi = stations.copy(), np.full(2, np.inf)
    inside = initial.centers[rows, index] - initial.radii[rows, index]
    outside = np.full(2, np.inf)
    # До 650 мм по принятому диапазону коробок. Шаг меньше расстояния до ладони.
    stride = np.minimum(30., (initial.centers[rows, index] - initial.palms) / 2)
    if np.any(stride <= 0):
        raise Stop("invalid_probe_axis")
    while np.any(hi - lo > epsilon):
        pending = hi - lo > epsilon
        for i in np.flatnonzero(pending):
            stations[i] = (lo[i] + hi[i])/2 if np.isfinite(hi[i]) else lo[i] + stride[i]
        if np.any(stations > 650):
            raise Stop("rear_edge_not_found")
        sample = probe(stations.copy())
        for i in np.flatnonzero(pending):
            j = index[i]
            position, radius = sample.centers[i, j], sample.radii[i, j]
            if sample.active[i, j]:
                lo[i] = stations[i]
                inside[i] = max(inside[i], position - radius)
            else:
                # Пропадание всей кисти не доказывает, что пройден край.
                proximal = sample.centers[i] + sample.radii[i] < position - radius
                if not np.any(sample.active[i] & proximal):
                    raise Stop("lost_probe_support")
                hi[i] = stations[i]
                outside[i] = min(outside[i], position + radius)
        walls.append(sample.sides())
    # Повторяем обе стороны перехода после бинарного поиска.
    yes, no = probe(lo.copy()), probe(hi.copy())
    walls.extend([yes.sides(), no.sides()])
    for i, j in enumerate(index):
        support = no.centers[i] + no.radii[i] < no.centers[i, j] - no.radii[i, j]
        if not yes.active[i, j] or no.active[i, j] or not (support & no.active[i]).any():
            raise Stop("unstable_rear_edge")
        if no.centers[i, j] <= yes.centers[i, j]:
            raise Stop("probe_not_advanced")
        inside[i] = max(inside[i], yes.centers[i, j] - yes.radii[i, j])
        outside[i] = min(outside[i], no.centers[i, j] + no.radii[i, j])
    low, high = inside.max(), outside.min()
    if not low <= high:
        raise Stop("inconsistent_rear_edges")
    estimate = float((low + high) / 2)
    if not 100 <= estimate <= 650:
        raise Stop("depth_out_of_range")
    return Depth(estimate, np.column_stack((inside, outside)), zones, np.median(walls, axis=0))
