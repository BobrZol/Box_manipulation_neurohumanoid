"""Переходы одного сеанса без камеры, сети и команд роботу."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from grasp.controller import Stop
from grasp.session import Session


class Transitions(unittest.TestCase):
    def setUp(self):
        """
        Вход: self (Transitions) — тест переходов.
        Выход: None.
        Описание функции: задаёт план из разведения и отдельного подвода.
        """
        s = self.s = Session.__new__(Session)
        s.args = SimpleNamespace(
            vision=False, port=8765, depth=None, tau=35, k=4, increment=400,
            cap=3500, probe=20, lift=45, epsilon=5, attempts=2,
        )
        s.api, s.move, s.skin = Mock(execute=True), Mock(), Mock()
        s.layout = SimpleNamespace(width=350., offset=143., spread_height=120.)
        s.skin.noise = np.zeros(2)
        s.target, s.split, s.first_station = 1200, 2, -35.
        s.gaps, s.scan_depth, s.contact_issue = np.full(2, 325.), True, None
        s.prepare = Mock(return_value=[0, 1, 2])
        s.preflight = Mock(return_value=[])
        s.event = Mock()
        s.regulate = Mock(side_effect=Stop("end_test"))
        self.history = Mock()
        for name in ("confirm", "spread", "wait_at_target", "follow", "scan", "close", "lift"):
            setattr(s, name, getattr(self.history, name))
        self.bridge = Mock(spread_only=False)

    def run_session(self):
        """
        Вход: self (Transitions) — имитатор моста.
        Выход: None.
        Описание функции: выполняет настоящий диспетчер этапов с заменой аппаратных вызовов.
        """
        with patch("grasp.session.Bridge", return_value=self.bridge):
            self.s.run()

    def test_guided(self):
        """
        Вход: self (Transitions) — коробка неизвестной глубины.
        Выход: None.
        Описание функции: проверяет порядок подтверждений, касаний и переход к удержанию.
        """
        with self.assertRaisesRegex(Stop, "end_test"):
            self.run_session()
        events = [args[0] if key == "confirm" else key
                  for key, args, _ in self.history.mock_calls]
        self.assertEqual(events, [
            "spread", "spread", "scan", "wait_at_target", "follow",
            "wait_at_target", "scan", "close", "lift", "lift",
        ])
        self.s.follow.assert_called_once_with([2])
        self.s.regulate.assert_called_once()

    def test_known_depth(self):
        """
        Вход: self (Transitions) — заданная глубина 240 мм.
        Выход: None.
        Описание функции: проверяет подвод в центр без сканирования.
        """
        s = self.s
        s.scan_depth, s.args.depth, s.first_station = False, 240., 120.
        with self.assertRaisesRegex(Stop, "end_test"):
            self.run_session()
        s.scan.assert_not_called()
        self.assertEqual(s.confirm.call_args_list[1].args[0], "close")
        np.testing.assert_array_equal(s.along, [120., 120.])

    def test_denial(self):
        """
        Вход: self (Transitions) — отказ перед этапом 2, 3 или 4.
        Выход: None.
        Описание функции: исключает выполнение неподтверждённого движения.
        """
        for count in range(3):
            self.history.reset_mock()
            self.s.confirm.side_effect = [None] * count + [Stop("operator_stop")]
            with self.assertRaisesRegex(Stop, "operator_stop"):
                self.run_session()
            self.assertEqual(self.s.spread.called, count >= 1)
            self.assertEqual(self.s.follow.called, count >= 2)
            self.assertEqual(self.s.close.called, count >= 2)
            self.s.lift.assert_not_called()

    def test_partial(self):
        """
        Вход: self (Transitions) — ограничение профиля или недоступный подвод.
        Выход: None.
        Описание функции: после разведения не переходит к неподтверждённому касанию.
        """
        for restricted in (True, False):
            self.history.reset_mock()
            self.bridge.spread_only = restricted
            self.s.contact_issue = None if restricted else "collision"
            self.run_session()
            self.assertEqual(self.s.confirm.call_args.args[0], "hold")
            self.s.follow.assert_not_called()
            self.s.close.assert_not_called()

    def test_retry_lift(self):
        """
        Вход: self (Transitions) — первая проба со скольжением и успешный повтор.
        Выход: None.
        Описание функции: проверяет возврат к опоре до усиления прижима и переход в carry.
        """
        s = self.s
        s.z, s.dyn, s.squeeze = 0., Mock(), Mock()
        s.scene = SimpleNamespace(up=np.array([0., 0., 1.]))
        s.dyn.palms.side_effect = lambda: np.array([[0., 0., s.z]] * 2)
        s.api.camera.get_frame.return_value = SimpleNamespace(time_s=1.)
        history = []

        def regulate(dz=0.):
            """
            Вход: dz (float) — запрос по высоте в мм.
            Выход: None.
            Описание функции: обновляет имитатор высоты и сохраняет смены уставки.
            """
            s.z += dz
            history.append((s.phase, s.target, s.z))

        s.regulate = regulate
        with patch("grasp.session.Tracker") as tracker:
            tracker.return_value.track.side_effect = [0.] + [20.] * 3 + [45.] * 3
            Session.lift(s)
        self.assertEqual(s.phase, "carry")
        self.assertIn(("return", 1200, 0.), history)
        self.assertEqual(history[-1], ("lift", 1600, 45.))
        self.assertEqual(s.squeeze.call_count, 2)
