"""Геометрия двуручного захвата, кинематика и измерение нагрузки G1."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from supportframe.geometry import Box

from .controller import Command, Palm, Stop

SIDES = ("left", "right")
LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARMS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw")
BODY = ([f"{side}_{part}_joint" for side in SIDES for part in LEGS]
        + [f"waist_{part}_joint" for part in ("yaw", "roll", "pitch")])
JOINTS = [f"{side}_{part}_joint" for side in SIDES for part in ARMS]
TIPS = [f"{side}_palm_ee" for side in SIDES]


def rotation(matrix: list) -> np.ndarray:
    """
    Вход: matrix (list) — матрица 3×3.
    Выход: ndarray — проверенная правая ортонормированная система.
    Описание функции: отклоняет отражения и некорректную калибровку.
    """
    r = np.asarray(matrix, dtype=float)
    if (r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(r), 1.)):
        raise Stop("invalid_rotation")
    return r


class Layout:
    def __init__(self, box: Box, cfg: dict, clearance: float):
        """
        Вход: box (Box) — корпус, cfg (dict) — калибровка, clearance (float) — зазор в мм.
        Выход: None.
        Описание функции: выбирает боковые грани и строит системы раскрытых ладоней.
        """
        r = rotation(cfg["camera_rotation"])
        self.center = r @ box.center + np.array(cfg["camera_xyz_mm"])
        axes = r @ box.axes
        self.up = axes[:, 2]
        if self.up[2] < 0.98:
            raise Stop("tilted_support")
        index = int(np.argmax(np.abs(axes[1, :2])))
        lateral = axes[:, index] * np.sign(axes[1, index])
        self.inward = np.stack([-lateral, lateral])
        self.half = box.size[index] / 2
        self.height = box.size[2]
        self.axes = axes
        self.size = box.size.copy()
        self.opened = box.opened
        self.clamp_axis = index
        self.clearance = clearance
        self.rotations = []
        self.offsets = np.asarray(cfg["contact_from_ee_mm"], dtype=float)
        if self.offsets.shape != (2, 3) or not np.isfinite(self.offsets).all():
            raise Stop("contact_offsets")
        if min(self.height, box.size[1 - index]) < cfg["min_face_mm"]:
            raise Stop("face_too_small")
        for i, normal in enumerate(self.inward):
            tangent = np.cross(normal, self.up)
            contact = np.column_stack((tangent, normal, self.up))
            self.rotations.append(contact @ rotation(cfg["contact_R_ee"][i]))

    def targets(self, cmd: Command) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Вход: cmd (Command) — сближение каждой ладони и общая высота.
        Выход: list[tuple[ndarray, ndarray]] — позиции EE в м и кватернионы XYZW.
        Описание функции: превращает ход ладоней в парные цели MoveIt.
        """
        goals = []
        for i, r in enumerate(self.rotations):
            distance = self.half + self.clearance - cmd.inward_mm[i]
            tip = self.center + self.up * cmd.height_mm - self.inward[i] * distance
            goals.append(((tip - r @ self.offsets[i]) / 1000, Rotation.from_matrix(r).as_quat()))
        return goals


class Dynamics:
    def __init__(self, urdf: Path, cfg: dict):
        """
        Вход: urdf (Path) — модель Inspire FTP, cfg (dict) — измеренные поправки.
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
        self.cfg = cfg
        self.bias = np.asarray(cfg["tau_bias_nm"], float)
        if self.bias.shape != (14,) or not np.isfinite(self.bias).all():
            raise Stop("tau_bias")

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

    def observe(self, layout: Layout, tau: np.ndarray, pads: list) -> list[Palm]:
        """
        Вход: layout (Layout) — геометрия, tau (ndarray) — моменты 14 приводов,
        pads (list) — касание, сила и смещение по каждой ладони.
        Выход: list[Palm] — измеренное состояние двух контактов.
        Описание функции: оценивает квазистатическую силу через Jᵀ после вычитания тяжести.
        """
        residual = tau - self.gravity - self.bias
        result = []
        for side, tip in enumerate(TIPS):
            sl = slice(7 * side, 7 * side + 7)
            frame = self.model.getFrameId(tip)
            pose = self.data.oMf[frame]
            offset = pose.rotation @ layout.offsets[side] / 1000
            point = (pose.translation + offset) * 1000
            jac = self.pin.getFrameJacobian(
                self.model, self.data, frame, self.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )[:, self.iv[15:][sl]]
            linear = jac[:3] - self.pin.skew(offset) @ jac[3:]
            force, _, rank, singular = np.linalg.lstsq(linear.T, residual[sl], rcond=None)
            if rank < 3 or singular[-1] < self.cfg["min_singular_m"]:
                raise Stop("singular_contact")
            if np.linalg.norm(linear.T @ force - residual[sl]) > self.cfg["max_residual_nm"]:
                raise Stop("unreliable_load")
            direction = layout.inward[side]
            contact, pressure, drift = pads[side]
            normal = float(force @ direction)
            if abs(normal - pressure) > self.cfg["max_disagreement_n"]:
                raise Stop("force_disagreement")
            delta = point - layout.center
            result.append(Palm(
                contact, pressure, float(force @ layout.up), float(delta @ layout.up),
                float(delta @ direction + layout.half + layout.clearance), drift,
            ))
        return result
