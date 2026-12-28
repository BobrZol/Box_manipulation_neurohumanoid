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
        frames = []
        centers = []
        radii = []
        self.names = []
        for obj in geom.geometryObjects:
            frame = dyn.model.frames[obj.parentFrame]
            if not frame.name.startswith(("left_", "right_")):
                continue
            if frame.name.split("_")[1] not in {
                "elbow", "wrist", "base", "palm", "thumb", "index", "middle", "ring", "little"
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
        for i, name in enumerate(self.names):
            side, part = name.split("_")[:2]
            if part in ("elbow", "wrist"):
                continue
            point = dyn.data.oMf[frames[i]].act(self.centers[i])
            tip = dyn.data.oMf[dyn.model.getFrameId(side + "_palm_ee")]
            frame = dyn.data.oMf[frames[i]]
            low = tip.actInv(point)[2] - abs(tip.rotation.T @ frame.rotation)[2] @ self.radii[i]
            self.drop = max(self.drop, -1000 * low)
            lengths = []
            for axis in ("roll", "pitch", "yaw"):
                joint = dyn.model.getJointId(f"{side}_wrist_{axis}_joint")
                lengths.append(np.linalg.norm(point - dyn.data.oMi[joint].translation)
                               + np.linalg.norm(self.radii[i]))
            self.reserve = max(self.reserve, POSITION_MM +
                               2000 * np.sin(tracking / 2) * max(lengths))

    def margins(self, count: int) -> np.ndarray:
        """
        Вход: count (int) — длина пути.
        Выход: ndarray — требуемый запас в мм.
        Описание функции: плавно наращивает запас при выходе из тесной начальной позы.
        """
        phase = np.sin(np.minimum(np.linspace(0., np.pi, count), np.pi / 2))**2
        return POSITION_MM + (self.reserve - POSITION_MM) * phase

    def distances(self, dyn: Dynamics, layout: Layout,
                  blend: float | None = None) -> np.ndarray:
        """
        Вход: dyn (Dynamics) — FK текущих углов, layout (Layout) — стол, blend (float | None) — фаза обхода.
        Выход: ndarray — нижняя оценка зазора в мм до расширенной модели стола.
        Описание функции: проецирует границы каждого звена на оси столешницы.
        """
        poses = [dyn.data.oMf[i] for i in self.frames]
        rotation = np.array([p.rotation for p in poses])
        center = np.array([p.translation for p in poses])
        center += np.einsum("nij,nj->ni", rotation, self.centers)
        radius = np.einsum("nij,nj->ni", abs(layout.axes.T @ rotation), self.radii)
        delta = (center * 1000 - layout.table_center) @ layout.axes
        if blend is not None:
            # Положительная выпуклая комбинация означает разделение хотя бы по одной оси.
            front = -delta[:, 0] - radius[:, 0] * 1000 - layout.table_size[0] / 2
            top = delta[:, 2] - radius[:, 2] * 1000 - layout.table_size[2] / 2
            return (1 - blend) * front + blend * top
        return (abs(delta) - radius * 1000 - layout.table_size / 2).max(axis=1)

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


def route_around_edge(path: list, dyn: Dynamics, layout: Layout, guard: Clearance) -> list:
    """
    Вход: path (list) — парный путь, dyn (Dynamics), layout (Layout), guard (Clearance).
    Выход: list — путь с запасом на ошибку слежения либо пустой список.
    Описание функции: ищет парные поправки плеч и локтей по расстоянию звеньев до стола.
    """
    from scipy.optimize import minimize
    from scipy.interpolate import PchipInterpolator

    points = np.array(path, copy=True)
    margins = guard.margins(len(points))
    if guard.gap(dyn, layout, points[-1]) < guard.reserve:
        return []
    # Одинаковый поворот обоих плеч и обоих локтей в каждом узле.
    joints = np.array([[15, 18, 16, 17], [22, 25, 23, 24]])
    signs = np.array([[1., 1., 1., 1.], [1., 1., -1., -1.]])
    dyn.update(points[0])
    initial = abs(dyn.palms()[:, 1])
    dyn.update(points[-1])
    lateral = np.minimum(initial, abs(dyn.palms()[:, 1]))
    indices = np.array(dyn.iq)[joints]
    low = dyn.model.lowerPositionLimit[indices]
    high = dyn.model.upperPositionLimit[indices]
    knots = np.unique(np.r_[0:len(points):16, len(points)-1])
    shifts = np.zeros((len(knots), 4))
    for k, i in enumerate(knots[1:-1], 1):
        pose = points[i].copy()

        def margin(delta: np.ndarray) -> np.ndarray:
            """
            Вход: delta (ndarray) — общие поправки плеча и локтя в рад.
            Выход: ndarray — запас каждого звена в мм.
            Описание функции: вычисляет ограничения по обеим рукам в одной точке.
            """
            pose[joints] = points[i, joints] + signs * delta
            dyn.update(pose)
            phase = i / (len(points) - 1)
            blend = np.sin(np.pi / 2 * phase) ** 2
            table = guard.distances(dyn, layout, blend) - margins[i] - POSITION_MM
            sides = dyn.palms()[:, 1] * [1., -1.] - lateral
            return np.r_[table, sides]

        def cost(delta: np.ndarray) -> float:
            """
            Вход: delta (ndarray) — поправка четырёх суставов.
            Выход: float — стоимость изменения позы.
            Описание функции: штрафует отклонение от пути и скачки между узлами.
            """
            return float(delta @ delta + np.sum((delta - shifts[k-1])**2))

        if margin(np.zeros(4)).min() >= 0 and abs(shifts[k-1]).max() < .001:
            continue
        a = signs * (low - points[i, joints])
        b = signs * (high - points[i, joints])
        bounds = list(zip(np.minimum(a, b).max(0), np.maximum(a, b).min(0)))
        solution = minimize(cost, shifts[k-1], method="SLSQP", bounds=bounds,
                            constraints={"type": "ineq", "fun": margin})
        if not solution.success:
            return []
        shifts[k] = solution.x
    shift = PchipInterpolator(knots, shifts)(np.arange(len(points)))
    points[:, joints] += signs * shift[:, None, :]
    if np.any(points[:, joints] < low) or np.any(points[:, joints] > high):
        return []
    result = [points[0]]
    for end in points[1:]:
        begin = result[-1]
        steps = int(np.ceil(abs(end - begin).max() / .007))
        if steps > 1:
            result.extend(np.linspace(begin, end, steps + 1)[1:-1])
        result.append(end)
    return result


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
        task = np.r_[error * ((distance - POSITION_MM / 2) / distance / 1000), np.zeros(4)]
        arm = slice(side * 7, side * 7 + 7)
        jac = dyn.pin.getFrameJacobian(
            dyn.model, dyn.data, dyn.model.getFrameId(TIPS[side]),
            dyn.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )[:, dyn.iv[15:][arm]]
        delta[arm] = np.linalg.lstsq(jac, task, rcond=1e-3)[0]
    return delta * min(1., max_step / max(abs(delta).max(), 1e-12))
