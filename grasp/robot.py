"""Геометрия двуручного захвата, кинематика и измерение нагрузки G1."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .controller import Stop
from .sensing import Scene

SIDES = ("left", "right")
LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARMS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw")
BODY = ([f"{side}_{part}_joint" for side in SIDES for part in LEGS]
        + [f"waist_{part}_joint" for part in ("yaw", "roll", "pitch")])
JOINTS = [f"{side}_{part}_joint" for side in SIDES for part in ARMS]
TIPS = [f"{side}_palm_ee" for side in SIDES]


class Dynamics:
    def __init__(self, urdf: Path):
        """
        Вход: urdf (Path) — модель Inspire FTP.
        Выход: None.
        Описание функции: сопоставляет индексы SDK с суставами Pinocchio по именам.
        """
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(urdf))
        self.data = self.model.createData()
        self.neutral = pin.neutral(self.model)
        self.iq, self.iv = [], []
        for name in BODY + JOINTS:
            if not self.model.existJointName(name):
                raise Stop(name)
            joint = self.model.joints[self.model.getJointId(name)]
            self.iq.append(joint.idx_q)
            self.iv.append(joint.idx_v)

    def update(self, measured: np.ndarray) -> np.ndarray:
        """
        Вход: measured (ndarray) — 29 углов SDK, рад.
        Выход: ndarray — гравитационные моменты 14 приводов, Н·м.
        Описание функции: обновляет кинематику и якобианы в системе pelvis.
        """
        q = self.neutral.copy()
        q[self.iq] = measured
        pin, model, data = self.pin, self.model, self.data
        gravity = pin.computeGeneralizedGravity(model, data, q).copy()
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        self.gravity = gravity[self.iv[15:]]
        return self.gravity

    def camera(self) -> tuple:
        """
        Вход: self (Dynamics) — FK после update.
        Выход: tuple — R и t оптической системы в pelvis, мм.
        Описание функции: преобразует оси optical (вправо, вниз, вперёд) в оси URDF.
        """
        link = self.data.oMf[self.model.getFrameId("d435_link")]
        optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        return link.rotation @ optical, link.translation.copy() * 1000

    def palms(self) -> np.ndarray:
        """
        Вход: self (Dynamics) — текущая FK.
        Выход: ndarray — положения двух palm_ee в мм.
        Описание функции: измеряет фактический подъём по энкодерам.
        """
        return np.array([self.data.oMf[self.model.getFrameId(t)].translation for t in TIPS]) * 1000


URDF = (Path(__file__).resolve().parents[1] / "external/unitreeG1_action_API/src"
        / "g1_robot_description/urdf/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf")


class Layout:
    def __init__(self, scene: Scene, args):
        """
        Вход: scene (Scene) — измерения, args (Namespace) — габариты и высота подхода.
        Выход: None.
        Описание функции: привязывает рабочую полосу ладоней к корпусу ниже клапанов.
        """
        self.up, self.side = scene.up, scene.side
        self.axes = np.column_stack((-scene.front, -scene.side, scene.up))
        self.inward = np.stack((self.side, -self.side))
        if abs(scene.front[0]) < .74:
            raise Stop("ambiguous_front")
        # Оцениваем корпус по нижней части, исключая верхние клапаны.
        h = scene.xyz @ self.up - scene.level
        band = scene.mask & (h > 10) & (h < args.height + 45)
        # Для разведения достаточно границы перед занятой областью.
        # Размеры нужны только для прохода вдоль боковых стенок.
        points = scene.xyz[band] @ self.axes
        if len(points) < 200:
            points = scene.xyz[scene.face] @ self.axes
        lo, hi = np.percentile(points, [1, 99], axis=0)
        silhouette = scene.mask[band.any(axis=1)]
        left, right = silhouette[:, :3].any(), silhouette[:, -3:].any()
        cropped = left or right
        visible = hi[1] - lo[1]
        self.width = None
        self.contact_issue = None
        if band.sum() < 200 or band[0].any() or band[-1].any():
            self.contact_issue = "не видна полоса захвата"
        elif cropped and (left and right or not args.width or args.width < visible):
            self.contact_issue = "боковая граница вне кадра"
        elif not cropped and args.width and abs(args.width - visible) > 20:
            self.contact_issue = "заданная ширина расходится с измерением"
        elif not 80 <= (args.width or visible) <= args.span - 60:
            self.contact_issue = "размер корпуса вне диапазона захвата"
        else:
            self.width = float(args.width or visible)
            if left:
                hi[1] = lo[1] + self.width
            elif right:
                lo[1] = hi[1] - self.width

        if self.width is None:
            # Ось разведения проходит через проекцию таза, не через центр обрезка.
            lateral = 0.
            body = scene.xyz[scene.face] @ self.axes
            lo[0] = min(lo[0], np.percentile(body[:, 0], 1))
        else:
            lateral = (lo[1] + hi[1]) / 2
        front = self.axes @ np.array([lo[0], lateral, scene.level + args.height])
        if np.percentile(h[scene.face], 3) > args.height:
            self.contact_issue = self.contact_issue or "стенка не видна на высоте захвата"
        if np.percentile(h[scene.face], 98) < args.height + 45:
            self.contact_issue = self.contact_issue or "не виден зазор до клапанов"
        if args.depth is not None and hi[0] - lo[0] > args.depth + 25:
            self.contact_issue = self.contact_issue or "заданная глубина меньше видимой"
        self.height = args.height
        self.front_center = front
        self.set_spread(70., args.height)
        self.depth = None if self.contact_issue else args.depth
        # При неизвестной глубине закрываем для MoveIt всю зону позади грани
        # в пределах рабочего пространства. Это не оценка размера коробки.
        extent = self.depth if self.depth is not None else 1000.
        self.obstacle_center = front + self.axes[:, 0] * (extent / 2)
        self.center = self.obstacle_center if self.depth is not None else None
        if self.width is not None:
            self.size = np.array([extent, self.width, 2 * args.height])
        else:
            # Перекрываем всю рабочую ширину и высоту рук за передней гранью.
            self.size = np.array([extent, 3000., 2000.])
            self.obstacle_center = front + self.axes @ [extent / 2, 0., 1000. - args.height]
        table = scene.xyz[scene.table] @ self.axes
        lower, upper = np.percentile(table, [1, 99], axis=0)
        base = self.obstacle_center @ self.axes
        lower[:2] = np.minimum(lower[:2], base[:2]-self.size[:2]/2) - 30
        upper[:2] = np.maximum(upper[:2], base[:2]+self.size[:2]/2) + 30
        # Наблюдаемая верхняя часть, включая выступающие клапаны.
        visible = scene.mask if scene.obstacle_mask is None else scene.obstacle_mask
        upper_mask = visible & (h > args.height + 45)
        self.flaps = None
        if upper_mask.sum() > 100:
            top = scene.xyz[upper_mask] @ self.axes
            a, b = np.percentile(top, [1, 99], axis=0)
            a[2] = scene.level + args.height + 45
            self.flaps = (self.axes @ ((a+b)/2), np.maximum(b-a, 5.) + 8.)
        # Боковые края могут быть вне кадра. Закрываем всю ширину досягаемости
        # и полосу 55 мм под столешницей. Верхний запас 25 мм, передний — 30 мм.
        self.table_center = self.axes @ np.array([
            (lower[0] + upper[0]) / 2, 0., scene.level - 15.,
        ])
        self.table_size = np.array([upper[0] - lower[0], 3000., 80.])
        # +X palm_ee вдоль пальцев, +Y у левой и -Y у правой направлены наружу.
        self.quat = Rotation.from_matrix(self.axes).as_quat()

    def set_spread(self, offset: float, height: float) -> None:
        """
        Вход: offset (float) — отступ от стенки, height (float) — высота ладоней, мм.
        Выход: None.
        Описание функции: меняет только позу разведения, сохраняя препятствия и точку хвата.
        """
        self.offset = offset
        self.spread_height = height
        self.spread_center = (self.front_center - offset * self.axes[:, 0]
                              + (height - self.height) * self.up)

    def spread_targets(self, gaps: np.ndarray) -> list:
        """
        Вход: gaps (ndarray) — расстояния ладоней от оси в мм.
        Выход: list — цели обеих ладоней перед передней гранью.
        Описание функции: задаёт позу разведения без оценки глубины коробки.
        """
        return [((self.spread_center - n*gap)/1000, self.quat)
                for n, gap in zip(self.inward, gaps)]

    def targets(self, gaps: np.ndarray, lift: float, retreat: float = 0.) -> list:
        """
        Вход: gaps (ndarray) — расстояния ладоней от оси, lift, retreat (float) — мм.
        Выход: list — позиции в метрах и кватернионы XYZW.
        Описание функции: формирует симметричные цели вдоль стола с независимым ходом.
        """
        if self.center is None:
            raise Stop("unknown_contact_depth")
        center = self.center + lift*self.up - retreat*self.axes[:, 0]
        return [((center-n*gap)/1000, self.quat) for n, gap in zip(self.inward, gaps)]
