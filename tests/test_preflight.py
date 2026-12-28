"""Проверки допуска рук без запуска узлов и приводов."""

import unittest
from threading import Lock
from unittest.mock import Mock, patch

import numpy as np

from grasp.controller import Stop
from grasp.ros_io import ArmsAPI
from grasp.session import Session


class PreflightTests(unittest.TestCase):
    def setUp(self):
        """
        Вход: self (PreflightTests) — тест.
        Выход: None.
        Описание функции: создаёт свежую пару данных после длительного перерыва.
        """
        session = Session.__new__(Session)
        session.args = Mock(guided=False)
        api = session.api = Mock(lock=Lock())
        api.count_publishers.side_effect = lambda name: 0
        api.get_publishers_info_by_topic.return_value = []
        api.now_s.return_value = 10.
        api.states = [(9.99, np.zeros(29), np.zeros(29), np.zeros(14))]
        api.pads = [(1., np.zeros((2, 1062))), (9.99, np.zeros((2, 1062)))]
        api.get_state.side_effect = lambda: ArmsAPI.get_state(api)
        self.session = session

    def test_current_data(self):
        """
        Вход: self (PreflightTests) — клиент с реальным методом проверки времени.
        Выход: None.
        Описание функции: старый пропуск не мешает, просроченный скан блокирует.
        """
        with patch("grasp.session.Bridge.profile"):
            self.assertEqual(self.session.preflight(), [])
            self.session.api.pads.pop()
            issues = self.session.preflight()
            self.assertEqual(len(issues), 1)
            self.assertIn("кисти", issues[0])
        self.session.api.send.assert_not_called()

    def test_motion_interlocks(self):
        """
        Вход: self (PreflightTests) — клиент без разрешения.
        Выход: None.
        Описание функции: проверяет запрет при чужом издателе и отключённых приводах.
        """
        self.session.api.count_publishers.side_effect = lambda name: int(name == "/arm_sdk")
        with patch("grasp.session.Bridge.profile", side_effect=Stop("disabled")):
            issues = self.session.preflight()
        self.assertEqual(len(issues), 2)
        self.assertIn("/arm_sdk", issues[1])
        self.session.api.send.assert_not_called()

    def test_service_identity(self):
        """
        Вход: self (PreflightTests) — сведения об участниках DDS.
        Выход: None.
        Описание функции: требует совпадения сервиса на двух каналах и одного издателя.
        """
        from grasp.bridge import arm_service
        api = self.session.api
        peer = Mock(endpoint_gid=bytes(range(24)), node_name="_CREATED_BY_BARE_DDS_APP_")
        api.get_publishers_info_by_topic.return_value = [peer]
        self.assertTrue(arm_service(api))
        api.get_publishers_info_by_topic.side_effect = [[peer], [peer], []]
        self.assertFalse(arm_service(api))
        api.get_publishers_info_by_topic.side_effect = [[peer, peer]]
        self.assertFalse(arm_service(api))
