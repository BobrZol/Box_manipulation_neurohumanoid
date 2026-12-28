"""Дискретный поиск кромки без ROS и приводов."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from grasp.clearance import Clearance
from grasp.controller import Skin, Stop
from grasp.probing import Reading, ZONES, measure_depth, reading
from grasp.robot import Dynamics, URDF
from grasp.session import Session


class EdgeTests(unittest.TestCase):
    def setUp(self):
        """
        Вход: self (EdgeTests) — тест.
        Выход: None.
        Описание функции: задаёт две стороны и постоянное смещение энкодеров.
        """
        self.edges = np.array([223., 223.])
        self.observations = []

    def probe(self, stations: np.ndarray) -> Reading:
        """
        Вход: stations (ndarray) — запрошенные положения ладоней.
        Выход: Reading — отклики трёх зон каждой руки.
        Описание функции: моделирует отставание ладоней и переход через край.
        """
        self.observations.append(stations.copy())
        palms = stations + np.array([4., -3.])
        x = palms[:, None] + [0., 110., 55.]
        active = (x <= self.edges[:, None]) & (x >= 0)
        walls = np.broadcast_to([[175.], [-175.]], x.shape)
        return Reading(active, x, np.full_like(x, 2.), palms, walls)

    def test_depth_from_fk(self):
        """
        Вход: self (EdgeTests) — стенка с неизвестной глубиной.
        Выход: None.
        Описание функции: проверяет оценку по FK, повторное касание и бинарное уточнение.
        """
        for depth in [110., 223., 351., 620.]:
            self.edges[:] = depth
            result = measure_depth(self.probe, -40., 5.)
            self.assertAlmostEqual(result.mm, depth, delta=2.5)
            np.testing.assert_allclose(result.sides, [175., -175.])
            self.assertTrue(np.all(result.intervals[:, 0] <= depth))
            self.assertTrue(np.all(result.intervals[:, 1] >= depth))
            self.assertTrue(np.all(self.observations[-1] - self.observations[-2] <= 5.))

    def test_no_edge(self):
        """
        Вход: self (EdgeTests) — бесконечная стенка или разные края.
        Выход: None.
        Описание функции: исключает подстановку произвольного размера вместо измерения.
        """
        self.edges[:] = [200., 260.]
        with self.assertRaisesRegex(Stop, "inconsistent_rear_edges"):
            measure_depth(self.probe, -40., 5.)
        self.edges[:] = 1000.
        with self.assertRaisesRegex(Stop, "rear_edge_not_found"):
            measure_depth(self.probe, -40., 5.)

    def test_lost_hand(self):
        """
        Вход: self (EdgeTests) — потеря касания всей рукой.
        Выход: None.
        Описание функции: требует наличия контакта на ближних участках ладони.
        """
        first = self.probe(np.array([-40., -40.]))
        lost = self.probe(np.array([0., 0.]))
        lost.active[1] = False
        with self.assertRaisesRegex(Stop, "lost_probe_support"):
            measure_depth(Mock(side_effect=[first, lost]), -40., 5.)

    def test_center(self):
        """
        Вход: self (EdgeTests) — сеанс измерения без исполнительного моста.
        Выход: None.
        Описание функции: проверяет перенос половины глубины в координаты таза.
        """
        s = Session.__new__(Session)
        s.gaps = np.full(2, 325.)
        s.args = SimpleNamespace(epsilon=5.)
        s.move = Mock()
        s.move.guard.inset = 44.
        s.layout = SimpleNamespace(width=350., front_center=np.array([320., 0., 80.]), axes=np.eye(3))
        s.first_station = -40.
        s.probe_wall = self.probe
        s.event, s.move_along = Mock(), Mock()
        s.scan()
        np.testing.assert_allclose(s.layout.center, [431.5, 0., 80.], atol=1.25)
        np.testing.assert_allclose(s.move_along.call_args.args[0], 111.5, atol=1.25)

    def test_mapping(self):
        """
        Вход: self (EdgeTests) — нулевой фон и искусственные ячейки двух кистей.
        Выход: None.
        Описание функции: проверяет физическую привязку сканов и исключение большого пальца.
        """
        dyn = Dynamics(URDF)
        guard = Clearance(dyn)
        skin = Skin(np.zeros((20, 2, 1062)), 35., 4)
        layout = SimpleNamespace(axes=np.eye(3), front_center=np.zeros(3))
        raw = np.zeros((2, 1062))
        raw[:, :4] = 36
        raw[:, 482:486] = 36
        data = reading(skin, raw, dyn, layout, guard.patches)
        j = list(ZONES).index("middle_force_sensor_3")
        self.assertTrue(data.active[:, [0, j]].all())
        self.assertEqual(data.active.sum(), 4)
        self.assertTrue((data.centers[:, j] > data.centers[:, 0]).all())
        raw[:, 852:856] = 36
        with self.assertRaisesRegex(Stop, "thumb_contact"):
            reading(skin, raw, dyn, layout, guard.patches)

    def test_scan_cycle(self):
        """
        Вход: self (EdgeTests) — симуляция тактильной обратной связи без ROS.
        Выход: None.
        Описание функции: проверяет касания, освобождение перед ходом, возврат и новый захват.
        """
        from grasp.robot import Layout, TIPS

        s = Session.__new__(Session)
        s.layout = Layout.__new__(Layout)
        s.layout.width = 300.
        s.layout.front_center = np.array([300., 0., 60.])
        s.layout.axes = np.eye(3)
        s.layout.up = s.layout.axes[:, 2]
        s.layout.inward = np.array([[0., -1., 0.], [0., 1., 0.]])
        s.layout.quat = np.array([0., 0., 0., 1.])
        s.gaps = np.full(2, 158.)
        s.first_station = -40.
        s.along = np.full(2, s.first_station)
        s.target, s.pause_s, s.z = 1200., 0., 0.
        s.args = SimpleNamespace(epsilon=5., span=316)
        s.event = Mock()
        s.skin = Skin(np.zeros((20, 2, 1062)), 35., 4)
        s.dyn, s.move, s.api = Mock(), Mock(), Mock()
        s.dyn.model.getFrameId.side_effect = TIPS.index
        s.dyn.data.oMf = [SimpleNamespace(rotation=np.eye(3))] * 2
        s.move.guard.inset = 44.
        s.move.guard.patches = {}
        for side in ("left", "right"):
            for zone in ZONES:
                x = 110. if zone.endswith("_3") else 0.
                s.move.guard.patches[side+"_"+zone] = (np.array([x, 0., 0.]), np.ones(3))
        s.goal = np.zeros(29)
        s.move.solve.return_value = s.goal
        s.check_above = Mock()

        def sample():
            """
            Вход: текущее положение имитатора.
            Выход: tuple — поза, контакт, сила и период.
            Описание функции: формирует сырые отклики на стенке глубиной 160 мм.
            """
            targets = s.layout.stations(s.gaps, s.along)
            s.dyn.palms.return_value = np.array([p * 1000 for p, _ in targets])
            s.raw = np.zeros((2, 1062))
            for i, x in enumerate(s.along):
                if s.gaps[i] <= 150:
                    if 0 <= x <= 160:
                        s.raw[i, :4] = 40
                    if 0 <= x+110 <= 160:
                        s.raw[i, 482:486] = 40
            contact, signal = s.skin.read(s.raw)
            return s.goal, contact, signal, .05

        s.sample = sample
        s.scan()
        self.assertAlmostEqual(s.layout.depth, 160., delta=2.5)
        report = s.event.call_args.kwargs
        self.assertAlmostEqual(report["tactile_width_mm"], 298., delta=.7)
        self.assertEqual(report["vision_width_mm"], 300.)
        np.testing.assert_allclose(s.along, 80., atol=1.25)
        self.assertFalse(sample()[1].any())
        s.close()
        self.assertTrue(sample()[1].all())
        self.assertTrue(np.all(s.at_contact <= 150.))
