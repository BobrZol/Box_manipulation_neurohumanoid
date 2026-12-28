"""Расстояния до стола по геометрии раскрытых кистей G1."""

import numpy as np

from .robot import Dynamics, Layout, URDF


class Clearance:
    def __init__(self, dyn: Dynamics, tracking: float = 0.):
        """
        Вход: dyn (Dynamics) — модель G1, tracking (float) — допуск слежения, рад.
        Выход: None.
        Описание функции: строит охватывающие параллелепипеды звеньев из URDF.
        """
        geom = dyn.pin.buildGeomFromUrdf(
            dyn.model, str(URDF), dyn.pin.GeometryType.COLLISION,
            package_dirs=[str(URDF.parents[2])],
        )
        self.geom = geom
        self.collision_data = None
        frames = []
        centers = []
        radii = []
        self.names = []
        for obj in geom.geometryObjects:
            frame = dyn.model.frames[obj.parentFrame]
            if not frame.name.startswith(("left_", "right_")):
                continue
            if frame.name.split("_")[1] not in {
                "shoulder", "elbow", "wrist", "base", "palm", "thumb", "index", "middle", "ring", "little"
            }:
                continue
            obj.geometry.computeLocalAABB()
            bounds = obj.geometry.aabb_local
            low, high = np.array(bounds.min_), np.array(bounds.max_)
            local = frame.placement.inverse() * obj.placement
            centers.append(local.act((high + low) / 2))
            radii.append(abs(local.rotation) @ ((high - low) / 2))
            frames.append(obj.parentFrame)
            self.names.append(frame.name)
        self.frames = frames
        self.centers = np.array(centers)
        self.radii = np.array(radii)
        # Запас на отклонение одной оси запястья с наибольшим плечом.
        dyn.update(np.zeros(29))
        self.reserve = POSITION_MM
        self.drop = 0.
        self.reach = 0.
        self.inset = 0.
        self.thumb_reach = 0.
        self.patches = {}
        for i, name in enumerate(self.names):
            side, part = name.split("_")[:2]
            if part in ("shoulder", "elbow", "wrist"):
                continue
            point = dyn.data.oMf[frames[i]].act(self.centers[i])
            tip = dyn.data.oMf[dyn.model.getFrameId(side + "_palm_ee")]
            frame = dyn.data.oMf[frames[i]]
            center = 1000 * tip.actInv(point)
            radius = 1000 * abs(tip.rotation.T @ frame.rotation) @ self.radii[i]
            self.drop = max(self.drop, radius[2] - center[2])
            self.reach = max(self.reach, center[0] + radius[0])
            if part == "thumb":
                self.thumb_reach = max(self.thumb_reach, center[0] + radius[0])
            inward = -1 if side == "left" else 1
            self.inset = max(self.inset, inward * center[1] + radius[1])
            if "force_sensor" in name:
                self.patches[name] = (center, radius)
            lengths = []
            for axis in ("roll", "pitch", "yaw"):
                joint = dyn.model.getJointId(f"{side}_wrist_{axis}_joint")
                lengths.append(np.linalg.norm(point - dyn.data.oMi[joint].translation)
                               + np.linalg.norm(self.radii[i]))
            self.reserve = max(self.reserve, POSITION_MM +
                               2000 * np.sin(tracking / 2) * max(lengths))

    def self_clear(self, dyn: Dynamics, q: np.ndarray) -> bool:
        """
        Вход: dyn (Dynamics), q (ndarray) — модель и углы SDK.
        Выход: bool — отсутствие самоколлизий.
        Описание функции: применяет к геометрии Pinocchio пары исключений MoveIt из SRDF.
        """
        pin = dyn.pin
        if self.collision_data is None:
            srdf = URDF.parents[2] / "g1_moveit_desc_ftp/config" / URDF.with_suffix(".srdf").name
            self.geom.addAllCollisionPairs()
            pin.removeCollisionPairs(dyn.model, self.geom, str(srdf))
            self.collision_data = pin.GeometryData(self.geom)
        full = dyn.neutral.copy()
        full[dyn.iq] = q
        return not pin.computeCollisions(
            dyn.model, dyn.data, self.geom, self.collision_data, full, True
        )

    def bounds(self, dyn: Dynamics, axes: np.ndarray) -> tuple:
        """
        Вход: dyn (Dynamics) — обновлённая FK, axes (ndarray) — оси сцены.
        Выход: tuple — центры и полуширины звеньев в мм.
        Описание функции: проецирует охватывающие объёмы на оси стола.
        """
        poses = [dyn.data.oMf[i] for i in self.frames]
        rotation = np.array([p.rotation for p in poses])
        center = np.array([p.translation for p in poses])
        center += np.einsum("nij,nj->ni", rotation, self.centers)
        radius = np.einsum("nij,nj->ni", abs(axes.T @ rotation), self.radii)
        return center @ axes * 1000, radius * 1000

    def planes(self, dyn: Dynamics, layout: Layout) -> tuple:
        """
        Вход: dyn (Dynamics) — FK, layout (Layout) — модель стола.
        Выход: tuple — зазоры по передней кромке и сверху для каждого звена, мм.
        Описание функции: исключает проход под столешницей и сквозь её опоры.
        """
        centers, radii = self.bounds(dyn, layout.axes)
        table = layout.table_center @ layout.axes
        front = table[0] - layout.table_size[0] / 2
        top = table[2] + layout.table_size[2] / 2
        return front - centers[:, 0] - radii[:, 0], centers[:, 2] - radii[:, 2] - top

    def distances(self, dyn: Dynamics, layout: Layout) -> np.ndarray:
        """
        Вход: dyn (Dynamics) — FK, layout (Layout) — стол.
        Выход: ndarray — расстояния до защитной зоны, мм.
        Описание функции: каждое звено должно находиться перед кромкой или выше стола.
        """
        return np.maximum(*self.planes(dyn, layout))

    def gap(self, dyn: Dynamics, layout: Layout, q: np.ndarray) -> float:
        """
        Вход: dyn (Dynamics), layout (Layout), q (ndarray) — модель, стол и поза.
        Выход: float — минимальный зазор до защитной зоны, мм.
        Описание функции: проверяет все звенья по фактической или плановой позе.
        """
        dyn.update(q)
        return float(self.distances(dyn, layout).min())


# Бюджет ошибки слежения равен допуску достижения ладонями цели.
POSITION_MM = 15.


def palm_trim(dyn: Dynamics, measured: np.ndarray, expected: np.ndarray,
              max_step: float) -> np.ndarray:
    """
    Вход: dyn (Dynamics), measured (ndarray) — энкодеры, expected (ndarray) — две цели в мм,
    max_step (float) — разрешённый шаг суставов в рад.
    Выход: ndarray — поправка для 14 суставов рук в рад.
    Описание функции: решает дифференциальную IK с нулевым заданием вращения кисти.
    """
    from .robot import TIPS

    dyn.update(measured)
    delta = np.zeros(14)
    for side, error in enumerate(expected - dyn.palms()):
        distance = np.linalg.norm(error)
        if distance <= POSITION_MM:
            continue
        task = np.r_[error * ((distance - POSITION_MM / 2) / distance / 1000), np.zeros(3)]
        arm = slice(side * 7, side * 7 + 7)
        jac = dyn.pin.getFrameJacobian(
            dyn.model, dyn.data, dyn.model.getFrameId(TIPS[side]),
            dyn.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )[:, dyn.iv[15:][arm]]
        delta[arm] = np.linalg.lstsq(jac, task, rcond=1e-3)[0]
    return delta * min(1., max_step / max(abs(delta).max(), 1e-12))
