"""Регрессия по записанным и синтетическим наблюдениям, без доступа к ROS."""

import unittest

import numpy as np

from grasp.controller import Grasp, Limits, Palm, Sample, Stop
from grasp.demo import demo
from grasp.sensing import LiftTracker, Tactile
from supportframe.demo import demo_frame
from supportframe.geometry import Box, camera_rays
from supportframe.estimate import render


class ControllerTests(unittest.TestCase):
    def setUp(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: подготавливает ограничители и свободную ладонь.
        """
        self.grasp = Grasp(Limits(5., 12., 25., 8.))
        self.free = Palm(False, 0., 0., 0., 0.)

    def test_first_lift(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: проверяет пробу, подъём, удержание и возврат без повторов.
        """
        log = list(demo(4.))
        phases = [e["command"]["phase"] for e in log]
        self.assertIn("hold", phases)
        self.assertEqual(phases[-1], "done")
        self.assertTrue(log[-1]["success"])
        self.assertEqual(log[-1]["command"]["attempt"], 1)
        self.assertEqual(log[-1]["command"]["inward_mm"], [0., 0.])

    def test_retry_only_on_table(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: проверяет ограничение повтора и оценку трения.
        """
        log = list(demo(6.5))
        second = next(e for e in log if e["command"]["attempt"] == 2)
        self.assertEqual(second["sample"]["box_mm"], 0)
        self.assertEqual(second["command"]["height_mm"], 0)
        self.assertIsNone(second["load_n"])
        self.assertAlmostEqual(second["mu_est"], 0.5)
        self.assertTrue(log[-1]["success"])

    def test_too_heavy(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: исключает третью попытку и бесконечное сжатие.
        """
        log = list(demo(30.))
        self.assertEqual(log[-1]["command"]["phase"], "done")
        self.assertFalse(log[-1]["success"])
        self.assertEqual(max(e["command"]["attempt"] for e in log), 2)
        self.assertLess(max(e["command"]["target_n"] for e in log), 12.)

    def test_one_contact(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: первая ладонь останавливается, вторая продолжает сближение.
        """
        left = Palm(True, 0.5, 0., 0., 0.)
        self.grasp.step(Sample(0., left, self.free, 0.))
        cmd = self.grasp.step(Sample(0.04, left, self.free, 0.))
        self.assertEqual(cmd.inward_mm[0], 0.)
        self.assertGreater(cmd.inward_mm[1], 0.)
        with self.assertRaisesRegex(Stop, "contact_lost"):
            self.grasp.step(Sample(0.08, self.free, self.free, 0.))

    def test_fault_latched(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: не возобновляет движение после исчезновения датчика.
        """
        self.grasp.step(Sample(0., self.free, self.free, 0.))
        for time_s in (1., 1.04):
            with self.assertRaisesRegex(Stop, "stale_sample"):
                self.grasp.step(Sample(time_s, self.free, self.free, 0.))

    def test_pressure_limit(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: останавливает подведение при перегрузке одной стороны.
        """
        palm = Palm(True, 12., 0., 0., 0.)
        with self.assertRaisesRegex(Stop, "pressure_limit"):
            self.grasp.step(Sample(0., palm, self.free, 0.))

    def test_airborne_slip(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: проверяет оценку трения и предел коррекции при известной нагрузке.
        """
        control = self.grasp
        control.touch = [35., 35.]
        control.cmd.inward_mm = [36., 36.]
        control.cmd.height_mm = 20.
        control.load = 8.
        control.change("lift", 0.)
        palm = Palm(True, 5., 2., 20., 36.)
        for t in (0., 0.06, 0.12, 0.16):
            control.step(Sample(t, palm, palm, 16.))
        self.assertAlmostEqual(control.friction, 0.4)
        self.assertAlmostEqual(control.cmd.target_n, 6.75)
        self.assertEqual(control.cmd.height_mm, 20.)
        control.step(Sample(0.2, palm, palm, 13.))
        self.assertEqual(control.cmd.phase, "lower")
        self.assertTrue(control.retry)

    def test_compression_limit(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: исключает смятие при слабом сигнале давления.
        """
        self.grasp.touch = [35., 35.]
        self.grasp.change("preload", 0.)
        palm = Palm(True, 1., 0., 0., 39.)
        with self.assertRaisesRegex(Stop, "deformation_limit"):
            self.grasp.step(Sample(0., palm, palm, 0.))

    def test_pads(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: проверяет суммарное давление, смещение и защиту ячейки.
        """
        pads = Tactile(np.zeros((25, 2, 8, 14)), 3., 50., [0.1, 0.1], 4)
        pair = np.zeros((2, 8, 14))
        pair[0, :2, :2] = 10
        left, right = pads.read(pair, 0.)
        self.assertEqual(left, (True, 4., 0.))
        self.assertFalse(right[0])
        shifted = np.roll(pair, 2, axis=1)
        self.assertAlmostEqual(pads.read(shifted, 0.05)[0][2], 2.)
        pair[1, 0, 0] = 50
        with self.assertRaisesRegex(Stop, "tactile_peak"):
            pads.read(pair, 0.1)

    def test_in_hand_height(self):
        """
        Вход: self (ControllerTests) — тест.
        Выход: None.
        Описание функции: поднимает синтетический корпус и проверяет сохранение размеров.
        """
        frame = demo_frame(False)
        tracker = LiftTracker(None)
        box = tracker.acquire(frame)
        rays = camera_rays(frame.mask.shape, frame.k)
        moved = Box(box.center + 20 * box.axes[:, 2], box.axes, box.size, False)
        depth, _ = render(moved, rays)
        table = (np.array([0., 48., 1064.]) @ box.axes[:, 2]) / (rays @ box.axes[:, 2])
        frame.mask = depth > 0
        frame.depth_mm = np.where(frame.mask, depth, table)
        self.assertAlmostEqual(tracker.track(frame), 20., delta=2.)
        self.assertAlmostEqual(tracker.box.size[2], 160., delta=3.)
