"""Регрессионные проверки на G1 без подключения к приводам."""

import unittest

import numpy as np

from grasp.controller import Skin, Stop, correction
from grasp.sensing import basis, observe, plane
from supportframe.records import Frame


class GraspTests(unittest.TestCase):
    def test_axes(self):
        """
        Вход: self (GraspTests) — тест.
        Выход: None.
        Описание функции: проверяет одинаковую ориентацию для четырёх видимых граней.
        """
        up = np.array([0., 0., 1.])
        expected = np.array([-np.cos(.3), -np.sin(.3), 0])
        side = np.cross(up, expected)
        for wall in (expected, -expected, side, -side):
            front, actual = basis(up, wall)
            np.testing.assert_allclose(front, expected)
            np.testing.assert_allclose(actual, side)

    def test_outliers(self):
        """
        Вход: self (GraspTests) — тест.
        Выход: None.
        Описание функции: оценивает две плоскости с выбросами и проверяет вырождение.
        """
        rng = np.random.default_rng(18)
        up = np.array([0., 0., 1.])
        for axis in (0, 2):
            points = rng.uniform(-200, 200, (2000, 3))
            points[:1500, axis] = rng.normal(100, 1, 1500)
            normal, d = plane(points, up, axis == 0)
            self.assertGreater(abs(normal[axis]), .999)
            self.assertAlmostEqual(abs(d), 100, delta=1)
        with self.assertRaises(Stop):
            plane(np.zeros((400, 3)), up, False)

    def test_skin(self):
        """
        Вход: self (GraspTests) — тест.
        Выход: None.
        Описание функции: проверяет пороги, вклад пальцев, ладоней и отрицательные дельты.
        """
        raw = np.full((2, 1062), 100.)
        sensor = Skin(np.repeat(raw[None], 24, axis=0), 35, 4)
        raw[0, :4] += 35
        raw[1, -4:] += 36
        raw[:, 200] -= 50
        hit, signal = sensor.read(raw)
        np.testing.assert_array_equal(hit, [False, True])
        np.testing.assert_array_equal(signal, [140, 144])
        raw[0, 0] = 4096
        with self.assertRaises(Stop):
            sensor.read(raw)

    def test_regulator(self):
        """
        Вход: self (GraspTests) — тест.
        Выход: None.
        Описание функции: проверяет раздельные направления коррекции и насыщение.
        """
        np.testing.assert_allclose(correction(np.array([1, 2500]), 1200, .05), [.1, -.1])
        np.testing.assert_allclose(correction(np.array([1100, 1250]), 1200, .05), [0, 0])

    def test_orientation_with_hidden_lower_edge(self):
        """
        Вход: self (GraspTests) — камера над столом и частично видимая стенка.
        Выход: None.
        Описание функции: проверяет оси без нижнего края и отказ без глубины стенки.
        """
        rows, cols = np.indices((240, 320))
        k = np.array([[180., 0., 160.], [0., 180., 60.], [0., 0., 1.]])
        pose = (np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]),
                np.array([0., 0., 500.]))
        depth = 500 * 180 / np.maximum(rows - 60, 1)
        mask = (cols > 70) & (cols < 250) & (rows > 95) & (rows < 190)
        depth[mask] = 600.
        frame = Frame(np.zeros((240, 320, 3), np.uint8), depth, k, 1.)
        scene = observe(frame, pose, mask, .9)
        self.assertGreater(scene.wall_low_mm, 45)
        np.testing.assert_allclose(scene.front, [-1., 0., 0.], atol=1e-6)
        np.testing.assert_allclose(scene.up, [0., 0., 1.], atol=1e-6)
        depth[mask] = 0
        with self.assertRaisesRegex(Stop, "no_box_depth"):
            observe(frame, pose, mask, .9)

    def test_spread_without_depth(self):
        """
        Вход: self (GraspTests) — плоская передняя стенка на столе.
        Выход: None.
        Описание функции: проверяет независимость разведения от скрытой глубины.
        """
        from types import SimpleNamespace
        from grasp.robot import Layout

        y, z = np.meshgrid(np.arange(-200, 201), np.arange(201))
        xyz = np.stack([np.full_like(y, 400), y, z], axis=2).astype(float)
        face = abs(y) < 150
        scene = SimpleNamespace(xyz=xyz, up=np.array([0., 0., 1.]), level=0.,
                                front=np.array([-1., 0., 0.]), side=np.array([0., -1., 0.]),
                                mask=face, face=face, table=z == 0, obstacle_mask=None)
        args = SimpleNamespace(span=650, height=85, width=None, depth=None)
        layout = Layout(scene, args)
        gaps = np.array([300., 300.])
        actual = np.array([p for p, _ in layout.spread_targets(gaps)])
        np.testing.assert_allclose(actual, [[.33, .3, .085], [.33, -.3, .085]])
        with self.assertRaisesRegex(Stop, "unknown_contact_depth"):
            layout.targets(gaps, 0.)
        args.depth = 240
        known = Layout(scene, args)
        np.testing.assert_allclose([p for p, _ in known.targets(gaps, 0., 190)], actual)

    def test_spread_offsets(self):
        """
        Вход: self (GraspTests) — сцена в осях таза.
        Выход: None.
        Описание функции: проверяет знаки сторон и непрерывность стыка с подводом.
        """
        from grasp.robot import Layout
        layout = Layout.__new__(Layout)
        layout.axes = np.eye(3)
        layout.height = 85
        layout.up = layout.axes[:, 2]
        layout.front_center = np.array([420., 0., 85.])
        layout.center = np.array([520., 0., 85.])
        layout.inward = np.array([[0., -1., 0.], [0., 1., 0.]])
        layout.quat = np.array([0., 0., 0., 1.])
        gaps = np.array([325., 325.])
        for offset in (70, 110, 150, 190):
            for height in (65, 85, 105):
                layout.set_spread(offset, height)
                spread = [p for p, _ in layout.spread_targets(gaps)]
                start = layout.targets(gaps, height-85, offset+100)
                np.testing.assert_allclose(spread, [p for p, _ in start])
                self.assertGreater(spread[0][1], spread[1][1])

    def test_parallel_spread(self):
        """
        Вход: self (GraspTests) — симметричная цель.
        Выход: None.
        Описание функции: проверяет зеркальность каждого шага и нагрузку в середине.
        """
        from grasp.robot import Dynamics, URDF
        from grasp.paired import MIRROR, paired_path, path_cost

        model = Dynamics(URDF)
        q = np.zeros(29)
        end = q.copy()
        end[15:22] = [.2, .2, .5, .7, -.3, -.5, -1.]
        end[22:] = MIRROR * end[15:22]
        path = np.array(paired_path(q, end, model, .75, 0.))
        np.testing.assert_allclose(path[:, 15:22] * MIRROR, path[:, 22:])
        np.testing.assert_allclose(path[-1], end)
        self.assertLessEqual(abs(np.diff(path, axis=0)).max(), .007001)
        limits = np.ones(14)
        _, peak, _ = path_cost(path, model, limits)
        expected = max(abs(model.update(x)).max() for x in path)
        self.assertAlmostEqual(peak, expected)

    def test_wrist_load(self):
        """
        Вход: self (GraspTests) — одинаковое задание при разной нагрузке.
        Выход: None.
        Описание функции: проверяет замедление обеих рук при росте момента слева.
        """
        from grasp.session import advance_pair

        start = np.zeros(14)
        end = np.full(14, .007)
        torque = np.zeros(14)
        limits = [2.] * 14
        free = advance_pair(start, end, start, torque, limits, .25, .04, .08)
        torque[5] = -1.9
        loaded = advance_pair(start, end, start, torque, limits, .25, .04, .08)
        self.assertTrue(np.all(loaded < free))
        np.testing.assert_allclose(loaded[:7], loaded[7:])

    def test_profile_speed(self):
        """
        Вход: self (GraspTests) — профиль скорости и синтетические энкодеры.
        Выход: None.
        Описание функции: проверяет скорость, общий прогресс и запас по углу.
        """
        from grasp.session import advance_pair

        zero = np.zeros(14)
        target = zero.copy()
        target[[0, 7]] = [.007, -.0035]
        measured = zero.copy()
        measured[4] = -.06
        limits = [2.] * 14
        free = advance_pair(zero, target, measured, zero, limits, .25, .02, .08)
        np.testing.assert_allclose(free[[0, 7]], [.005, -.0025])
        measured[0] = -.079
        slow = advance_pair(zero, target, measured, zero, limits, .25, .02, .08)
        self.assertLessEqual(slow[0] - measured[0], .08)
        self.assertAlmostEqual(slow[0], -2 * slow[7])
        measured[0] = .06
        back = advance_pair(zero, target, measured, zero, limits, .25, .02, .08)
        np.testing.assert_allclose(back, free)
