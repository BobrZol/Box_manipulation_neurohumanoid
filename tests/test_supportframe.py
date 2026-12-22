"""Проверки без камеры, весов и GPU."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from supportframe.__main__ import process
from supportframe.demo import demo_frame
from supportframe.estimate import History, render
from supportframe.geometry import Box
from supportframe.records import Segmenter, recordings
from supportframe.view import preview


class SupportFrameTests(unittest.TestCase):
    def setUp(self):
        """
        Вход: self (SupportFrameTests) — текущий тест.
        Выход: None.
        Описание функции: создаёт отдельную историю без загрузки сети.
        """
        self.history = History()
        self.detector = Segmenter(Path("unused.pt"), 0.35, "cpu")

    def test_closed_and_open(self):
        """
        Вход: self (SupportFrameTests) — текущий тест.
        Выход: None.
        Описание функции: сверяет размеры, центр, поворот и визуализацию с эталоном.
        """
        for opened in (False, True):
            with self.subTest(opened=opened):
                frame = demo_frame(opened)
                report, xyz, mask, box = process(frame, self.detector, self.history, False)
                self.assertFalse(report["reject_flag"], report)
                self.assertEqual(box.opened, opened)
                np.testing.assert_allclose(box.size, [320, 200, 160], atol=12)
                np.testing.assert_allclose(box.center, [0, 0, 1000], atol=10)
                np.testing.assert_allclose(box.axes.T @ box.axes, np.eye(3), atol=1e-6)
                self.assertAlmostEqual(np.linalg.det(box.axes), 1., places=5)
                self.assertAlmostEqual(report["yaw_deg"], 26., delta=3.)
                if opened:
                    self.assertGreater(report["visible_envelope_lwh_mm"][0], 370)
                    self.assertGreater(report["visible_recess_mm"], 100)
                image = preview(frame, xyz, mask, box, report, 30.)
                self.assertEqual(image.shape, (480, 1280, 3))
                json.dumps(report, allow_nan=False)

    def test_ray_through_open_top(self):
        """
        Вход: self (SupportFrameTests) — текущий тест.
        Выход: None.
        Описание функции: проверяет глубину крышки и дна по центральному лучу.
        """
        box = Box(np.array([0., 0., 900.]), np.diag([1., -1., -1.]),
                  np.array([300., 200., 100.]), False)
        rays = np.array([[0., 0., 1.], [1., 1., 1.]])
        np.testing.assert_allclose(render(box, rays)[0], [850., 0.])
        box.opened = True
        np.testing.assert_allclose(render(box, rays)[0], [950., 0.])

    def test_square(self):
        """
        Вход: self (SupportFrameTests) — текущий тест.
        Выход: None.
        Описание функции: исключает фиктивную длинную ось квадратной коробки.
        """
        frame = demo_frame(False, width=320.)
        report, *_ = process(frame, self.detector, self.history, False)
        self.assertFalse(report["yaw_observable"])
        self.assertIsNone(report["yaw_deg"])
        self.assertEqual(report["contact_candidates"], [])

    def test_reject_and_reset(self):
        """
        Вход: self (SupportFrameTests) — текущий тест.
        Выход: None.
        Описание функции: исключает перенос старых координат при потере глубины.
        """
        frame = demo_frame(False)
        process(frame, self.detector, self.history, False)
        self.assertTrue(self.history.frames)
        frame.depth_mm[frame.mask] = np.nan
        report, *_ = process(frame, self.detector, self.history, False)
        self.assertEqual(report["reason"], "insufficient_box_depth")
        self.assertNotIn("center_mm", report)
        self.assertFalse(self.history.frames)

        frame = demo_frame(False)
        frame.depth_mm[~frame.mask] = 0
        report, *_ = process(frame, self.detector, self.history, False)
        self.assertEqual(report["reason"], "insufficient_table_depth")
        frame.mask[0, 0] = True
        report, *_ = process(frame, self.detector, self.history, False)
        self.assertEqual(report["reason"], "truncated_box")

    def test_history(self):
        """
        Вход: self (SupportFrameTests) — текущий тест.
        Выход: None.
        Описание функции: проверяет симметрию осей, окно времени и сброс при скачке.
        """
        center = np.array([0., 0., 1000.])
        size = np.array([320., 200., 160.])
        first = Box(center, np.eye(3), size, False)
        second = Box(center + 2, np.diag([-1., -1., 1.]), size, False)
        self.history.update(0., first)
        result = self.history.update(0.1, second)
        np.testing.assert_allclose(result.center, center + 1)
        self.assertAlmostEqual(np.linalg.det(result.axes), 1.)
        self.history.update(0.4, first)
        self.assertEqual(len(self.history.frames), 1)
        moved = Box(center + 100, np.eye(3), size, False)
        result = self.history.update(0.5, moved)
        np.testing.assert_allclose(result.center, moved.center)

    def test_recordings(self):
        """
        Вход: self (SupportFrameTests) — текущий тест.
        Выход: None.
        Описание функции: проверяет порядок кадров NPZ и размеры глубины.
        """
        with TemporaryDirectory() as folder:
            path = Path(folder)
            for i in (1, 0):
                frame = demo_frame(False, i)
                np.savez(path / f"{i:06d}.npz", bgr=frame.bgr, K=frame.k,
                         mask=frame.mask, depth_mm=frame.depth_mm, time_s=frame.time_s)
            frames = list(recordings(path))
            self.assertEqual([item.time_s for item in frames], [0., 1 / 30])
            frames[0].depth_mm = frames[0].depth_mm[:-1]
            with self.assertRaises(ValueError):
                frames[0].validate()
