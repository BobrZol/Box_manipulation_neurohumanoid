"""Проверки обработки масок и каналов камеры без оборудования."""

import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from supportframe.geometry import Rejected
from supportframe.records import G1_RED_GAIN, Segmenter, select_box


class BoxMaskTests(unittest.TestCase):
    def setUp(self):
        """
        Вход: self (BoxMaskTests) — тест.
        Выход: None.
        Описание функции: создаёт две соседние части плоской стенки.
        """
        self.masks = np.zeros((2, 100, 100), dtype=bool)
        self.masks[0, 10:20, 10:90] = True
        self.masks[1, 20:80, 10:90] = True
        self.scores = np.array([0.9, 0.7])
        self.depth = np.full((100, 100), 600, dtype=np.uint16)

    def test_strip(self):
        """
        Вход: self (BoxMaskTests) — тест.
        Выход: None.
        Описание функции: сохраняет оценку стенки при любом порядке масок.
        """
        for step in (1, -1):
            mask, score = select_box(self.masks[::step], self.scores[::step], self.depth)
            np.testing.assert_array_equal(mask, self.masks.any(axis=0))
            self.assertEqual(score, 0.7)

    def test_pixel_gap(self):
        """
        Вход: self (BoxMaskTests) — тест.
        Выход: None.
        Описание функции: закрывает разрыв в один пиксель, но отклоняет более широкий.
        """
        self.masks[1, 20] = False
        mask, _ = select_box(self.masks, self.scores, self.depth)
        self.assertTrue(mask[20, 10:90].all())
        self.masks[1, 21] = False
        with self.assertRaisesRegex(Rejected, "multiple_boxes"):
            select_box(self.masks, self.scores, self.depth)

    def test_depth(self):
        """
        Вход: self (BoxMaskTests) — тест.
        Выход: None.
        Описание функции: запрещает объединение без глубины и при скачке расстояния.
        """
        for value in (0, 500, 700, None):
            depth = self.depth.copy()
            if value is not None:
                depth[:20] = value
            with self.assertRaisesRegex(Rejected, "multiple_boxes"):
                select_box(self.masks, self.scores, None if value is None else depth)

    def test_distinct(self):
        """
        Вход: self (BoxMaskTests) — тест.
        Выход: None.
        Описание функции: проверяет отказ для раздельных и сопоставимых по размеру объектов.
        """
        for start, end in ((0, 10), (20, 80)):
            masks = self.masks.copy()
            masks[0] = False
            masks[0, start:end, 10:90] = True
            with self.assertRaisesRegex(Rejected, "multiple_boxes"):
                select_box(masks, self.scores, self.depth)

    def test_red(self):
        """
        Вход: self (BoxMaskTests) — тест.
        Выход: None.
        Описание функции: проверяет насыщение красного и неизменность исходного BGR.
        """
        detector = Segmenter(Path("unused.pt"), 0.35, "cpu", G1_RED_GAIN)
        detector.model = Mock()
        detector.model.predict.return_value = [Mock(boxes=None)]
        image = np.array([[[40, 50, 100], [60, 70, 240]]], dtype=np.uint8)
        original = image.copy()
        with self.assertRaisesRegex(Rejected, "no_box"):
            detector.predict(image)
        corrected = detector.model.predict.call_args.kwargs["source"]
        np.testing.assert_array_equal(corrected[0], [[40, 50, 127], [60, 70, 255]])
        np.testing.assert_array_equal(image, original)
