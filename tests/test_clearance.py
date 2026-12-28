"""Проверка геометрии рук без подключения к роботу."""

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from grasp.clearance import Clearance, POSITION_MM, palm_trim
from grasp.robot import Dynamics, URDF


class HandGeometry(unittest.TestCase):
    def setUp(self):
        """
        Вход: self (HandGeometry) — тест кинематики.
        Выход: None.
        Описание функции: загружает ту же модель, что и планировщик.
        """
        self.dyn = Dynamics(URDF)
        self.guard = Clearance(self.dyn, .08)
        self.q = np.zeros(29)
        self.q[[18, 25]] = .6
        self.dyn.update(self.q)

    def test_trim(self):
        """
        Вход: self (HandGeometry) — модель двух рук.
        Выход: None.
        Описание функции: уменьшает ошибку правой ладони без смещения левой.
        """
        expected = self.dyn.palms().copy()
        expected[1, 0] += 22.
        delta = palm_trim(self.dyn, self.q, expected, .007)
        np.testing.assert_array_equal(delta[:7], 0.)
        self.assertLessEqual(abs(delta).max(), .007001)
        self.q[15:] += delta
        self.dyn.update(self.q)
        self.assertLess(np.linalg.norm(expected[1] - self.dyn.palms()[1]), 22.)

    def test_finger(self):
        """
        Вход: self (HandGeometry) — модель с открытыми пальцами.
        Выход: None.
        Описание функции: проверяет отказ при пересечении края мизинцем.
        """
        g = self.guard
        i = g.names.index("right_little_2")
        center = self.dyn.data.oMf[g.frames[i]].act(g.centers[i]) * 1000
        table = SimpleNamespace(axes=np.eye(3), table_size=np.ones(3), table_center=center)
        self.assertLess(g.gap(self.dyn, table, self.q), 0.)
        self.assertTrue(g.self_clear(self.dyn, self.q))
        self.assertGreater(g.reserve, POSITION_MM)
        table.table_center[0] += 1000
        self.assertGreater(g.gap(self.dyn, table, self.q), g.reserve)

    def test_complete_route(self):
        """
        Вход: self (HandGeometry) — горизонтальный стол и G1 с опущенными руками.
        Выход: None.
        Описание функции: проверяет весь путь OMPL с реальными мешами и ограничениями G1.
        """
        self.check_route(np.eye(3), -50., 0.)

    def test_rrt_detour(self):
        """
        Вход: self (HandGeometry) — препятствие на прямом отрезке в пространстве суставов.
        Выход: None.
        Описание функции: заставляет OMPL искать обход и проверяет его между узлами.
        """
        from grasp.paired import MIRROR, connect, interpolate

        def valid(q, stage):
            """
            Вход: q (ndarray) — углы, stage (str) — участок пути.
            Выход: bool — поза за пределами цилиндра.
            Описание функции: исключает пересечение диска в плоскости двух углов.
            """
            return np.linalg.norm(q[15:17]) > .25

        router = SimpleNamespace(low=-np.ones(14), high=np.ones(14), valid=valid)
        begin, end = np.zeros(29), np.zeros(29)
        begin[[15, 22]], end[[15, 22]] = -.75, .75
        nodes = connect(begin, end, router, "wide")
        self.assertGreater(len(nodes), 1)
        for goal in nodes:
            for q in interpolate(begin, goal):
                self.assertTrue(valid(q, "wide"))
                np.testing.assert_allclose(q[15:22] * MIRROR, q[22:])
            begin = goal
        np.testing.assert_array_equal(nodes[-1], end)

    def test_tilted_route(self):
        """
        Вход: self (HandGeometry) — ориентация из журнала 17:26:29, модельная поза.
        Выход: None.
        Описание функции: проверяет подход к наклонённому столу со смещённой коробкой.
        """
        axes = np.array([
            [.99598565, -.08132362, -.03740380],
            [.08181355, .99657830, .01175718],
            [.03631967, -.01477012, .99923107],
        ])
        self.check_route(axes, -45.813, -55.)

    def check_route(self, axes, level, offset):
        """
        Вход: axes (ndarray) — оси коробки, level, offset (float) — стол и сдвиг в мм.
        Выход: None.
        Описание функции: проверяет все точки плана и смену плоскости контроля.
        """
        from grasp.paired import StagedPlanner, STEP_RAD
        from grasp.optimization import ranked_poses

        start = np.zeros(29)
        start[[16, 23]] = [.2, -.2]
        start[[18, 25]] = 1.45
        scene = SimpleNamespace(
            axes=axes, table_center=axes @ [700., 0., level - 15.],
            table_size=np.array([1000., 3000., 80.]),
            obstacle_center=axes @ [850., offset, level + 120.],
            size=np.array([1000., 350., 240.]), flaps=None,
        )
        limits = np.array([12., 12., 9., 9., 4., 2., 2.] * 2)
        planner = StagedPlanner(self.dyn, self.guard, scene, limits)
        quat = Rotation.from_matrix(axes).as_quat()
        x = 350. - np.ceil(self.guard.reach + POSITION_MM)
        goals = [(axes @ [x, y + offset, level + 120.] / 1000, quat) for y in [325., -325.]]
        _, target = ranked_poses(self.dyn, start, goals)[0]
        path = planner.plan(start, target)
        report = planner.evaluate(path)
        self.assertEqual(list(planner.ends), ["back", "wide", "raise", "over"])
        self.assertLessEqual(abs(np.diff(path, axis=0)).max(), STEP_RAD + 1e-9)
        self.assertGreaterEqual(report["clearance_mm"], POSITION_MM)
        self.assertLess(report["gravity_fraction"], 1.)
        np.testing.assert_allclose(path[-1], target)
        self.dyn.update(path[planner.ends["raise"]])
        front, top = self.guard.planes(self.dyn, scene)
        self.assertGreaterEqual(min(front.min(), top.min()), POSITION_MM)
