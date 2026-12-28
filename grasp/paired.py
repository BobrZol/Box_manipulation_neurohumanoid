"""Совместный путь двух рук над кромкой стола."""

import numpy as np

from scipy.optimize import least_squares

from .clearance import Clearance, POSITION_MM
from .controller import Stop
from .robot import Dynamics

MIRROR = np.array([1., -1., -1., 1., -1., 1., -1.])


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


STEP_RAD = .007


def interpolate(begin: np.ndarray, end: np.ndarray) -> np.ndarray:
    """
    Вход: begin, end (ndarray) — две полные позы G1 в радианах.
    Выход: ndarray — синхронные точки после начальной, включая конечную.
    Описание функции: ограничивает шаг по самой быстро движущейся оси.
    """
    steps = max(1, int(np.ceil(abs(end - begin).max() / STEP_RAD)))
    return np.linspace(begin, end, steps + 1)[1:]


class StagedPlanner:
    def __init__(self, model: Dynamics, guard: Clearance, layout, limits: np.ndarray):
        """
        Вход: model (Dynamics), guard (Clearance), layout (Layout), limits (ndarray) — пределы Н·м.
        Выход: None.
        Описание функции: готовит ограничения сцены для парного планирования.
        """
        self.dyn, self.guard, self.layout, self.limits = model, guard, layout, limits
        self.low = model.model.lowerPositionLimit[model.iq[15:]]
        self.high = model.model.upperPositionLimit[model.iq[15:]]
        self.axes = layout.axes
        self.boxes = [(layout.obstacle_center @ self.axes, layout.size / 2)]
        if layout.flaps is not None:
            center, size = layout.flaps
            self.boxes.append((center @ self.axes, size / 2))
        self.ends = {}

    def anchor(self, q: np.ndarray, target: np.ndarray, stage: str) -> np.ndarray:
        """
        Вход: q, target (ndarray) — вход и конечная поза, stage (str) — фаза.
        Выход: ndarray — промежуточная поза обеих рук.
        Описание функции: решает позиционную IK без фиксированных углов и поворота кистей.
        """
        dyn, guard = self.dyn, self.guard
        dyn.update(target)
        final = dyn.palms() @ self.axes
        dyn.update(q)
        xyz = dyn.palms() @ self.axes
        desired = xyz.copy()
        if stage == "back":
            desired[:, 0] -= guard.reserve
        else:
            desired[:, 1] = [1., -1.] * np.maximum(abs(xyz[:, 1]), abs(final[:, 1]))
        if stage == "raise":
            desired[:, 2] = final[:, 2] + POSITION_MM
        initial = (q[15:22] + MIRROR * q[22:]) / 2
        pose = q.copy()

        def residual(arm: np.ndarray) -> np.ndarray:
            """
            Вход: arm (ndarray) — семь углов левой руки, рад.
            Выход: ndarray — отклонения от плоскостей, цели и допустимой нагрузки.
            Описание функции: решает зеркальную задачу с учётом наклона столешницы.
            """
            pose[15:22], pose[22:] = arm, arm * MIRROR
            load = abs(dyn.update(pose)) / self.limits
            front, top = guard.planes(dyn, self.layout)
            gap = np.minimum(front, top) if stage == "raise" else front
            position = dyn.palms() @ self.axes
            route = []
            if stage == "raise":
                # Формируем позу перехода с учётом входящей и выходящей дуг.
                # OMPL и полная проверка по-прежнему обрабатывают все участки.
                for endpoint, plane in ((q, 0), (target, 1)):
                    for t in (.25, .5, .75):
                        moment = dyn.update(pose + t * (endpoint - pose))
                        margins = guard.planes(dyn, self.layout)[plane]
                        hands = dyn.palms() @ self.axes
                        route.extend((
                            np.minimum(margins - guard.reserve, 0),
                            100 * np.maximum(abs(moment) / self.limits - .9, 0),
                            .15 * np.array([hands[0, 2] - hands[1, 2]]),
                        ))
            return np.concatenate((
                *route, np.minimum(gap - guard.reserve - POSITION_MM, 0),
                .15 * (position - desired).ravel(),
                5 * (arm - initial), 100 * np.maximum(load - .9, 0),
            ))

        low = np.maximum(self.low[:7], np.minimum(MIRROR*self.low[7:], MIRROR*self.high[7:]))
        high = np.minimum(self.high[:7], np.maximum(MIRROR*self.low[7:], MIRROR*self.high[7:]))
        seed = initial
        if stage == "raise":
            seed = (target[15:22] + target[22:] * MIRROR) / 2
        fit = least_squares(residual, seed.clip(low, high), bounds=(low, high), max_nfev=60)
        pose[15:22], pose[22:] = fit.x, fit.x * MIRROR
        return pose

    def valid(self, q: np.ndarray, stage: str) -> bool:
        """
        Вход: q (ndarray) — поза SDK, stage (str) — участок пути.
        Выход: bool — допустимость узла в локальной сцене.
        Описание функции: проверяет суставы, гравитацию, стол, коробку и самоколлизии.
        """
        if not np.all((q[15:] >= self.low) & (q[15:] <= self.high)):
            return False
        if np.any(abs(self.dyn.update(q)) >= self.limits):
            return False
        front, top = self.guard.planes(self.dyn, self.layout)
        if stage == "over":
            if top.min() < POSITION_MM:
                return False
        elif front.min() < POSITION_MM:
            return False
        centers, radii = self.guard.bounds(self.dyn, self.axes)
        for center, half in self.boxes:
            if np.any(np.all(abs(centers - center) <= radii + half, axis=1)):
                return False
        return self.guard.self_clear(self.dyn, q)

    def plan(self, start: np.ndarray, target: np.ndarray) -> list:
        """
        Вход: start, target (ndarray) — измеренная и целевая позы.
        Выход: list — путь с общей фазой двух рук.
        Описание функции: отводит руки, разводит, поднимает и только затем подаёт вперёд.
        """
        self.ends = {}
        path = [start.copy()]
        self.dyn.update(start)
        above = self.guard.planes(self.dyn, self.layout)[1].min() >= POSITION_MM
        stages = ["over"] if above else ["back", "wide", "raise", "over"]
        for stage in stages:
            begin = path[-1]
            end = target if stage == "over" else self.anchor(begin, target, stage)
            segment = connect(begin, end, self, stage)
            for right in segment:
                path.extend(interpolate(path[-1], right))
            self.ends[stage] = len(path) - 1
        return path

    def evaluate(self, path: list) -> dict:
        """
        Вход: path (list) — все интерполированные точки последнего плана.
        Выход: dict — зазоры, стоимость, нагрузка, рассогласование и границы этапов.
        Описание функции: проверяет также промежутки между пробами OMPL.
        """
        boundary = self.ends.get("raise", 0)
        minimum = np.inf
        for index, q in enumerate(path):
            stage = "over" if index >= boundary else "back"
            if not self.valid(q, stage):
                raise Stop(f"invalid_segment_{stage}_{index}")
            front, top = self.guard.planes(self.dyn, self.layout)
            margin = top.min() if stage == "over" else front.min()
            minimum = min(minimum, margin)
        cost, peak, height = path_cost(path, self.dyn, self.limits)
        return dict(cost=cost, gravity_fraction=peak, height_delta_mm=height,
                    clearance_mm=float(minimum), stages=self.ends.copy())


def connect(begin: np.ndarray, end: np.ndarray, planner: StagedPlanner, stage: str) -> list:
    """
    Вход: begin, end (ndarray) — позы, planner (StagedPlanner) — сцена, stage (str) — фаза.
    Выход: list — узлы участка без стартового.
    Описание функции: проверяет прямое ребро OMPL и ищет обход RRTConnect при блокировке.
    """
    from ompl import base, geometric

    if not planner.valid(begin, stage) or not planner.valid(end, stage):
        raise Stop(f"invalid_anchor_{stage}")
    # Семь общих углов и плавная доля асимметрии между входом и выходом.
    space = base.RealVectorStateSpace(8)
    bounds = base.RealVectorBounds(8)
    for i, (low, high) in enumerate(zip(planner.low[:7], planner.high[:7])):
        bounds.setLow(i, float(low))
        bounds.setHigh(i, float(high))
    bounds.setLow(7, 0.)
    bounds.setHigh(7, 1.)
    space.setBounds(bounds)
    a, b = space.allocState(), space.allocState()
    for i in range(7):
        a[i], b[i] = float(begin[i+15]), float(end[i+15])
    a[7], b[7] = 0., 1.
    initial = begin[22:] - begin[15:22] * MIRROR
    final = end[22:] - end[15:22] * MIRROR

    def decode(state) -> np.ndarray:
        """
        Вход: state (State) — узел OMPL.
        Выход: ndarray — углы G1.
        Описание функции: сохраняет исходное положение корпуса и связь между руками.
        """
        q = begin.copy()
        q[15:22] = [state[i] for i in range(7)]
        q[22:] = q[15:22] * MIRROR + (1 - state[7]) * initial + state[7] * final
        return q

    def valid(state) -> bool:
        """
        Вход: state (State) — проба OMPL.
        Выход: bool — доступность узла.
        Описание функции: переводит пробу в позу обеих рук для проверки.
        """
        return bool(planner.valid(decode(state), stage))

    setup = geometric.SimpleSetup(space)
    setup.setStateValidityChecker(valid)
    setup.setStartAndGoalStates(a, b)
    info = setup.getSpaceInformation()
    info.setStateValidityCheckingResolution(.04 / space.getMaximumExtent())
    setup.setPlanner(geometric.RRTConnect(info))
    setup.setup()
    if info.checkMotion(a, b):
        return [end]
    setup.solve(2.)
    if not setup.haveExactSolutionPath():
        raise Stop(f"no_path_{stage}")
    solution = setup.getSolutionPath()
    nodes = solution.getStates()
    return [decode(state) for state in nodes[1:-1]] + [end]
