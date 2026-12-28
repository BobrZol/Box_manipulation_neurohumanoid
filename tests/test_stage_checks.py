"""Проверки этапов без запуска ROS, камеры и приводов."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from grasp.controller import Stop
from grasp.ros_io import ArmsAPI
from grasp.session import Session


class StageChecks(unittest.TestCase):
    def setUp(self):
        """
        Вход: self (StageChecks) — тест без аппаратных узлов.
        Выход: None.
        Описание функции: задаёт план разведения с единственным доступным размахом.
        """
        s = self.s = Session.__new__(Session)
        s.active = False
        s.api, s.move, s.event = Mock(), Mock(), Mock()
        s.dyn = Mock()
        s.move.guard.gap.return_value = 30.
        s.args = SimpleNamespace(span=400, height=85, depth=200, execute=True, out=Path("."))
        s.capture = Mock(return_value=Mock(obstacle_mask=None, wall_low_mm=20))
        s.api.joints.return_value = np.zeros(29)
        s.move.approach.return_value = [np.zeros(29), np.ones(29) * .01]
        self.layout = Mock(width=340, contact_issue=None, spread_center=np.zeros(3))
        self.layout.spread_targets.return_value = [(np.zeros(3), None)] * 2

    def test_retry_vision(self):
        """
        Вход: self (StageChecks) — разовая ошибка RANSAC.
        Выход: None.
        Описание функции: проверяет замену неудачного измерения и запрет повтора в движении.
        """
        self.s.capture.side_effect = [Stop("bad_normal"), "fresh", Stop("bad_normal")]
        self.assertEqual(self.s.measure_scene(), "fresh")
        self.s.active = True
        with self.assertRaisesRegex(Stop, "bad_normal"):
            self.s.measure_scene()

    def test_open(self):
        """
        Вход: self (StageChecks) — раскрытые кисти.
        Выход: None.
        Описание функции: проверяет отсутствие повторной проверки для пальцев без команды.
        """
        api, before = Mock(), Mock()
        api.hand_angles.return_value = np.full((2, 6), 990)
        api.open_status = ArmsAPI.open_status
        ArmsAPI.open_hands(api, before)
        api.hand_angles.assert_called_once()
        before.assert_not_called()
        api.set_hand.call_async.assert_not_called()

    def test_only_spread(self):
        """
        Вход: self (StageChecks) — профиль разведения.
        Выход: None.
        Описание функции: проверяет отсутствие расчёта подвода даже с заданной глубиной.
        """
        profile = b"box_arms: {ros__parameters: {spread_only: true}}"
        with patch("grasp.session.Layout", return_value=self.layout), patch("numpy.save"), \
                patch("grasp.session.Bridge.profile", return_value=profile):
            path = self.s.prepare()
        self.s.move.solve.assert_not_called()
        self.assertEqual(self.s.split, len(path))

    def test_partial_path_discarded(self):
        """
        Вход: self (StageChecks) — обрыв расчёта после первой точки подвода.
        Выход: None.
        Описание функции: оставляет только проверенное разведение, исключая частичный подвод.
        """
        self.s.args.execute = False
        self.s.candidates = Mock(return_value=[(400., 150., 85.)])
        self.s.move.solve.side_effect = [np.ones(29) * .015, Stop("collision")]
        with patch("grasp.session.Layout", return_value=self.layout), patch("numpy.save"):
            path = self.s.prepare()
        self.assertEqual(len(path), 2)
        self.assertEqual(len(path), self.s.split)
        self.assertFalse(self.s.contact_visible)

    def test_collision(self):
        """
        Вход: self (StageChecks) — коллизия при разведении.
        Выход: None.
        Описание функции: исключает выдачу пути при отсутствии безопасного разведения.
        """
        self.s.args.execute = False
        self.s.move.approach.side_effect = Stop("collision")
        with patch("grasp.session.Layout", return_value=self.layout), patch("numpy.save") as save:
            with self.assertRaisesRegex(Stop, "no_reachable_span"):
                self.s.prepare()
            save.assert_not_called()

    def test_partial_width(self):
        """
        Вход: self (StageChecks) — стенка с одним или двумя скрытыми краями.
        Выход: None.
        Описание функции: проверяет разведение без выдуманной ширины и без подвода.
        """
        from grasp.robot import Layout

        y, z = np.meshgrid(np.arange(-200, 201), np.arange(201))
        xyz = np.stack([np.full_like(y, 400), y, z], axis=2).astype(float)
        args = SimpleNamespace(span=650, height=85, width=None, depth=240)
        for mask in (y < 150, y > -150, abs(y) <= 200):
            scene = SimpleNamespace(
                xyz=xyz, up=np.array([0., 0., 1.]), level=0.,
                front=np.array([-1., 0., 0.]), side=np.array([0., -1., 0.]),
                mask=mask, face=mask, table=z == 0, obstacle_mask=None,
            )
            layout = Layout(scene, args)
            self.assertIsNone(layout.width)
            self.assertIsNone(layout.center)
            self.assertGreater(layout.size[1], args.span)
            layout.set_spread(150, 85)
            goals = layout.spread_targets(np.full(2, 325.))
            np.testing.assert_allclose([p for p, _ in goals],
                                       [[.25, .325, .085], [.25, -.325, .085]])

    def test_crop_recheck(self):
        """
        Вход: self (StageChecks) — повторный кадр с пропавшим краем.
        Выход: None.
        Описание функции: разрешает только повторно проверенный путь.
        """
        s = self.s
        s.planned_scene = SimpleNamespace(up=np.array([0., 0., 1.]), level=0.,
                                          front=np.array([-1., 0., 0.]))
        s.measure_scene = Mock(return_value=s.planned_scene)
        s.layout = self.layout
        s.layout.side = np.array([0., -1., 0.])
        current = Mock(width=None, side=s.layout.side, spread_center=np.array([0., 70., 0.]))
        with patch("grasp.session.Layout", return_value=current):
            s.verify_scene([np.zeros(29)])
            self.assertFalse(s.contact_visible)
            s.move.check.assert_called_once()
            s.move.check.side_effect = Stop("collision")
            with self.assertRaisesRegex(Stop, "collision"):
                s.verify_scene([np.zeros(29)])
        s.api.send.assert_not_called()
