"""Проверки обработки масок и каналов камеры без оборудования."""

import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from supportframe.geometry import Rejected
from supportframe.records import G1_RED_GAIN, Segmenter, select_box


class BoxMaskTests(unittest.TestCase):
    def test_union(self):
        """
        Вход: self (BoxMaskTests) — корпус, клапан и верхняя полоса.
        Выход: None.
        Описание функции: проверяет объединение без заполнения промежутков.
        """
        masks = np.zeros((3, 100, 100), dtype=bool)
        masks[0, 10:80, :80] = True
        masks[1, :40, 78:] = True
        masks[2, :5, 10:60] = True
        scores = np.array([.80, .77, .48])
        for n in (1, 2, 3):
            mask, score = select_box(masks[:n][::-1], scores[:n][::-1])
            np.testing.assert_array_equal(mask, masks[:n].any(axis=0))
            self.assertEqual(score, .80)

    def test_empty(self):
        """
        Вход: self (BoxMaskTests) — пустые маски.
        Выход: None.
        Описание функции: не допускает расчёт без пикселей коробки.
        """
        for n in (0, 2):
            with self.assertRaisesRegex(Rejected, "missing_mask"):
                select_box(np.zeros((n, 10, 10), bool), np.zeros(n))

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
        calls = detector.model.predict.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1].kwargs["source"][0, 0, 2], 165)
        corrected = calls[0].kwargs["source"]
        np.testing.assert_array_equal(corrected[0], [[40, 50, 127], [60, 70, 255]])
        np.testing.assert_array_equal(image, original)
