"""Проверка геометрии рук без подключения к роботу."""

import unittest
from types import SimpleNamespace

import numpy as np

from grasp.clearance import Clearance, POSITION_MM, palm_trim, route_around_edge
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
        self.assertFalse(route_around_edge([self.q] * 3, self.dyn, table, g))
        self.assertGreater(g.reserve, POSITION_MM)
        table.table_center += 1000
        self.assertGreater(g.gap(self.dyn, table, self.q), g.reserve)
