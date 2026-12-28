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
        s.contact_issue = None
        s.split = 2
        s.stages = {"raise": 1}
        s.api, s.move, s.event = Mock(), Mock(), Mock()
        s.dyn = Mock()
        s.move.guard.gap.return_value = 30.
        s.move.guard.reach = 135.
        s.move.guard.drop = 49.
        s.move.guard.reserve = 45.
        s.move.guard.inset = 44.
        s.move.guard.thumb_reach = 29.
        s.move.guard.planes.return_value = (np.array([30.]), np.array([30.]))
        s.move.path_metrics = {"stages": s.stages}
        s.args = SimpleNamespace(span=400, height=85, depth=200, execute=True, out=Path("."))
        s.geometry_args = s.args
        s.capture = Mock(return_value=Mock(wall_low_mm=20))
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
        self.assertTrue(self.s.contact_issue)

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
                mask=mask, face=mask, table=z == 0,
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
            self.assertTrue(s.contact_issue)
            s.move.check.assert_called_once()
            s.move.check.side_effect = Stop("collision")
            with self.assertRaisesRegex(Stop, "collision"):
                s.verify_scene([np.zeros(29)])
        s.api.send.assert_not_called()

    def test_automatic_scan(self):
        """
        Вход: self (StageChecks) — ширина известна, глубина неизвестна.
        Выход: None.
        Описание функции: строит подвод к первому касанию без выдуманной глубины.
        """
        s = self.s
        s.args.execute = False
        s.args.depth = None
        s.move.solve.return_value = np.ones(29) * .01
        with patch("grasp.session.Layout", return_value=self.layout), patch("numpy.save"):
            path = s.prepare()
        self.assertTrue(s.scan_depth)
        self.assertLess(s.split, len(path))
        self.assertIsNone(s.args.depth)
        self.assertEqual(s.first_station, -44.)
        self.assertEqual(s.geometry_args.height, 119)
        s.api.send.assert_not_called()

    def test_recheck_boundary(self):
        """
        Вход: self (StageChecks) — повторная сцена и граница разведения.
        Выход: None.
        Описание функции: отделяет коллизию после разведения от отказа на самом разведении.
        """
        s = self.s
        s.layout = self.layout
        s.layout.side = np.array([0., -1., 0.])
        s.planned_scene = SimpleNamespace(up=np.array([0., 0., 1.]), level=0.)
        s.measure_scene = Mock(return_value=s.planned_scene)
        points = [np.zeros(29)] * 3
        with patch("grasp.session.Layout", return_value=self.layout):
            s.move.check.side_effect = [None, None, Stop("collision")]
            s.verify_scene(points)
            self.assertIn("коллизия", s.contact_issue)
            self.assertEqual(s.event.call_args.kwargs["rechecked_points"], 2)
            s.move.check.side_effect = [None, Stop("collision")]
            with self.assertRaisesRegex(Stop, "collision"):
                s.verify_scene(points)
            s.move.check.side_effect = None
            s.move.guard.planes.return_value = (np.array([40.]), np.array([-1.]))
            with self.assertRaisesRegex(Stop, "table_clearance"):
                s.verify_scene(points)
        s.api.send.assert_not_called()

    def test_planner_exit(self):
        """
        Вход: self (StageChecks) — завершившийся процесс MoveIt до появления сервисов.
        Выход: None.
        Описание функции: исключает бесконечное ожидание отсутствующего процесса.
        """
        s = self.s
        s.move.valid.wait_for_service.return_value = False
        with patch.dict("os.environ", BOX_PLANNER_PID="123"), \
                patch("grasp.session.os.kill", side_effect=ProcessLookupError):
            with self.assertRaisesRegex(Stop, "moveit.log"):
                s.prepare()
        s.api.send.assert_not_called()
