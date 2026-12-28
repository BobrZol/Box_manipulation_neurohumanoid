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
        if band.sum() < 200:
            raise Stop("no_body")
        if band[0].any() or band[-1].any():
            raise Stop("vertical_crop")
        if np.percentile(h[scene.face], 98) < args.height + 45:
            raise Stop("no_flap_clearance")
        # У края RealSense часто отсутствует глубина даже внутри цветной маски.
        rows = np.flatnonzero(band.any(axis=1))
        silhouette = scene.mask[rows]
        left, right = silhouette[:, :3].any(), silhouette[:, -3:].any()
        if left and right:
            raise Stop("both_sides_missing")
        points = scene.xyz[band] @ self.axes
        lo, hi = np.percentile(points, [1, 99], axis=0)
        if left or right:
            if not args.width or args.width < hi[1] - lo[1]:
                raise Stop("supply_actual_width_mm")
            if left:
                hi[1] = lo[1] + args.width
            else:
                lo[1] = hi[1] - args.width
        elif args.width and abs(args.width - (hi[1]-lo[1])) > 20:
            raise Stop("width_mismatch")
        self.width = args.width or float(hi[1] - lo[1])
        if self.width < 80 or self.width + 60 > args.span:
            raise Stop("invalid_span")
        # Глубина нужна для положения контакта, когда задняя стенка не видна.
        depth = args.depth
        if hi[0] - lo[0] > depth + 25:
            raise Stop("depth_mismatch")
        self.center = self.axes @ np.array([lo[0] + depth/2, (lo[1]+hi[1])/2,
                                            scene.level + args.height])
        self.height = args.height
        self.size = np.array([depth, self.width, 2 * args.height])
        table = scene.xyz[scene.table] @ self.axes
        lower, upper = np.percentile(table, [1, 99], axis=0)
        base = self.center @ self.axes
        lower[:2] = np.minimum(lower[:2], base[:2]-self.size[:2]/2) - 30
        upper[:2] = np.maximum(upper[:2], base[:2]+self.size[:2]/2) + 30
        # Наблюдаемая верхняя часть, включая выступающие клапаны.
        upper_mask = scene.mask & (h > args.height + 45)
        self.flaps = None
        if upper_mask.sum() > 100:
            top = scene.xyz[upper_mask] @ self.axes
            a, b = np.percentile(top, [1, 99], axis=0)
            a[2] = scene.level + args.height + 45
            self.flaps = (self.axes @ ((a+b)/2), np.maximum(b-a, 5.) + 8.)
        self.table_center = self.axes @ np.r_[(lower[:2]+upper[:2])/2, scene.level-25]
        self.table_size = np.r_[upper[:2]-lower[:2], 60.]
        # +X palm_ee вдоль пальцев, +Y у левой и -Y у правой направлены наружу.
        self.quat = Rotation.from_matrix(self.axes).as_quat()

    def targets(self, gaps: np.ndarray, lift: float, retreat: float = 0.) -> list:
        """
        Вход: gaps (ndarray) — расстояния ладоней от оси, lift, retreat (float) — мм.
        Выход: list — позиции в метрах и кватернионы XYZW.
        Описание функции: формирует симметричные цели вдоль стола с независимым ходом.
        """
        center = self.center + lift*self.up - retreat*self.axes[:, 0]
        return [((center-n*gap)/1000, self.quat) for n, gap in zip(self.inward, gaps)]
