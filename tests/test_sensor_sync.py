"""Проверка рассинхронизации без ROS и приводов."""

import unittest
from threading import Lock
from unittest.mock import Mock

import numpy as np

from grasp.controller import Stop
from grasp.ros_io import ArmsAPI
from grasp.session import Session


class SensorSync(unittest.TestCase):
    def setUp(self):
        """
        Вход: self (SensorSync) — тестовый контур.
        Выход: None.
        Описание функции: создаёт два свежих потока с рассинхроном 40 мс.
        """
        s = self.s = Session.__new__(Session)
        s.active = False
        s.above_table = False
        s.start = np.zeros(29)
        s.goal = s.start.copy()
        s.gaps = np.ones(2)
        s.sensors = s.z = s.target = 0
        s.last_scan = 9.95
        s.event, s.dyn, s.args = Mock(), Mock(), Mock(cap=3500)
        s.skin = Mock()
        s.skin.read.return_value = np.zeros(2, bool), np.zeros(2)
        api = s.api = Mock(lock=Lock())
        api.now_s.return_value = 10.
        api.states = [(9.955, s.start, s.start, np.zeros(14))]
        api.pads = [(9.995, np.zeros((2, 1062)))]
        api.get_state.side_effect = lambda **kw: ArmsAPI.get_state(api, **kw)

    def test_spread(self):
        """
        Вход: self (SensorSync) — разведение.
        Выход: None.
        Описание функции: пропускает сдвиг, отклоняет устаревшие данные.
        """
        self.s.phase = "spread"
        self.assertGreater(self.s.sample()[-1], 0.)
        self.s.api.send.assert_not_called()
        self.s.api.now_s.return_value = 10.03
        with self.assertRaisesRegex(Stop, "суставы"):
            self.s.api.get_state()

    def test_wait(self):
        """
        Вход: self (SensorSync) — подвод и сведение.
        Выход: None.
        Описание функции: два пропуска удерживают цель, возобновление без скачка.
        """
        s = self.s
        api = s.api

        def next_scan(goal, gravity):
            """
            Вход: goal (ndarray) — углы, gravity (Mock) — компенсация.
            Выход: None.
            Описание функции: восстанавливает поток после двух пропусков.
            """
            np.testing.assert_array_equal(goal, np.zeros(29))
            now = api.now_s.return_value + .03
            api.now_s.return_value = now
            api.pads.append((now, api.pads[-1][1]))
            lag = .04 if api.send.call_count == 1 else .002
            api.states.append((now - lag, s.start, s.start, np.zeros(14)))

        api.send.side_effect = next_scan
        for s.phase in ("approach", "close"):
            api.send.reset_mock()
            now = api.now_s.return_value
            api.states = [(now - .045, s.start, s.start, np.zeros(14))]
            s.last_scan = now - .05
            self.assertEqual(s.sample()[-1], 0.)
            self.assertEqual(api.send.call_count, 2)

    def test_contact(self):
        """
        Вход: self (SensorSync) — преждевременное касание.
        Выход: None.
        Описание функции: контроль контакта работает и при рассинхроне.
        """
        self.s.phase = "approach"
        self.s.skin.read.return_value = np.array([True, False]), np.zeros(2)
        with self.assertRaisesRegex(Stop, "early_contact"):
            self.s.sample()
        self.s.api.send.assert_not_called()

    def test_table_stop(self):
        """
        Вход: self (SensorSync) — показания в защитной зоне.
        Выход: None.
        Описание функции: проверяет остановку до новой команды даже без тактильного контакта.
        """
        s = self.s
        s.active = True
        s.phase = "spread"
        s.move = Mock()
        s.move.guard.names = ["right_little_2"]
        s.move.guard.planes.return_value = (np.array([-14.]), np.array([32.]))
        s.dyn.palms.return_value = np.zeros((2, 3))
        with self.assertRaisesRegex(Stop, "table_clearance"):
            s.sample()
        s.api.send.assert_not_called()
        self.assertEqual(s.event.call_args.kwargs["nearest"], "right_little_2")
