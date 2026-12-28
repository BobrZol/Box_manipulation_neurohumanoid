"""Подбор позы обеих рук на модели G1 без обращения к приводам."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .robot import Dynamics, TIPS


def arm_candidates(model: Dynamics, start: np.ndarray, side: int, goal: tuple) -> list:
    """
    Вход: model (Dynamics) — модель G1, start (ndarray) — 29 углов SDK,
    side (int) — индекс руки, goal (tuple) — положение в метрах и кватернион XYZW.
    Выход: list — пары стоимости и семи углов в радианах.
    Описание функции: ищет решения с учётом тяжести, хода и запаса до упоров.
    """
    pin, robot = model.pin, model.model
    data = robot.createData()
    arm = slice(15 + 7 * side, 22 + 7 * side)
    iq, iv = model.iq[arm], model.iv[arm]
    low, high = robot.lowerPositionLimit[iq], robot.upperPositionLimit[iq]
    effort = robot.effortLimit[iv]
    q = model.neutral.copy()
    q[model.iq] = start
    initial = start[arm]
    frame = robot.getFrameId(TIPS[side])
    position, quat = goal
    target = pin.SE3(Rotation.from_quat(quat).as_matrix(), position)
    span = high - low

    weights = np.sqrt(effort.max() / effort)
    prefix = ("left_", "right_")[side]
    elbow = robot.getJointId(prefix + "elbow_joint")
    shoulder = robot.getJointId(prefix + "shoulder_pitch_joint")
    outward = 1 if side == 0 else -1

    def residual(x: np.ndarray, bias: float = 1.) -> np.ndarray:
        """
        Вход: x (ndarray) — семь углов руки, bias (float) — вес хода запястья.
        Выход: ndarray — ошибки позы, движения, нагрузки и близости к упорам.
        Описание функции: вычисляет слагаемые целевой функции в одной позе.
        """
        q[iq] = x
        pin.forwardKinematics(robot, data, q)
        pose = pin.updateFramePlacement(robot, data, frame)
        error = pin.log6(target.inverse() * pose).vector.copy()
        # Дополнительная степень свободы — вывод локтя из объёма корпуса.
        origin = data.oMi[shoulder].translation
        lateral = outward * (data.oMi[elbow].translation[1] - origin[1])
        outside = max(0., outward * (position[1] - origin[1]))
        penalty = max(0., outside - lateral)
        torque = pin.computeGeneralizedGravity(robot, data, q)[iv]
        margin = np.minimum(x - low, high - x) / span
        # Слабые оси получают больший штраф за перемещение и нагрузку.
        movement = (x - initial) * weights
        movement[4] *= bias
        return np.concatenate((
            error[:3] * 2000, error[3:] * 1000,
            [penalty * 100], movement, 4 * torque / effort, 10 * np.maximum(0., .12 - margin),
        ))

    solutions = []
    for seed, bias in ((initial, 1.), ((low + high) / 2, .35)):
        fit = least_squares(residual, np.clip(seed, low, high),
                            bounds=(low, high), args=(bias,), max_nfev=90)
        if (np.linalg.norm(fit.fun[:3]) > 2 or np.linalg.norm(fit.fun[3:6]) > 2
                or not np.isfinite(fit.cost)):
            continue
        if not any(np.max(abs(fit.x - x)) < .001 for _, x in solutions):
            error = residual(fit.x)
            solutions.append((float(error @ error), fit.x.copy()))
    return solutions


def ranked_poses(model: Dynamics, start: np.ndarray, goals: list) -> list:
    """
    Вход: model (Dynamics) — модель G1, start (ndarray) — измеренная поза,
    goals (list) — цели обеих ладоней.
    Выход: list — парные позы SDK в порядке возрастания стоимости.
    Описание функции: объединяет решения без изменения положения корпуса.
    """
    left, right = [arm_candidates(model, start, i, goal) for i, goal in enumerate(goals)]
    pairs = [(a + b, np.concatenate((start[:15], l, r)))
             for a, l in left for b, r in right]
    return sorted(pairs, key=lambda item: item[0])

