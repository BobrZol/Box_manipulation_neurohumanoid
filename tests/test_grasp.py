"""Регрессионные проверки на G1 без подключения к приводам."""

import unittest

import numpy as np

from grasp.controller import Skin, Stop, correction
from grasp.sensing import basis, plane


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
