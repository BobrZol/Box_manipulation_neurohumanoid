"""Измерение подъёма относительно стола и контакта по ладоням RH56DFTP."""

from collections import deque

import cv2
import numpy as np

from supportframe.estimate import History, estimate, render
from supportframe.geometry import Box, Rejected, camera_rays
from supportframe.records import Frame, Segmenter

from .controller import Stop


class LiftTracker:
    def __init__(self, detector: Segmenter | None, on_mask=None):
        """
        Вход: detector (Segmenter | None) — сегментатор или режим готовых масок.
        on_mask (Callable | None) — передача исходной маски в журнал.
        Выход: None.
        Описание функции: создаёт трекер для неподвижной камеры над столом.
        """
        self.detector = detector
        self.on_mask = on_mask
        self.box = None
        self.history = History()

    def points(self, frame: Frame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Вход: frame (Frame) — кадр совмещённой глубины и BGR.
        Выход: tuple[ndarray, ndarray, ndarray] — лучи, точки и маска.
        Описание функции: использует готовую маску или YOLOE.
        """
        frame.validate()
        mask = frame.mask
        confidence = None
        if mask is None:
            if self.detector is None:
                raise Stop("missing_detector")
            mask, confidence = self.detector.predict(frame.bgr, frame.depth_mm)
        mask = mask.astype(bool)
        if self.on_mask is not None:
            self.on_mask(frame, mask, confidence)
        if mask[[0, -1]].any() or mask[:, [0, -1]].any():
            raise Rejected("truncated_box")
        rays = camera_rays(mask.shape, frame.k)
        depth = np.where(np.isfinite(frame.depth_mm) & (frame.depth_mm > 0),
                         frame.depth_mm, 0)
        return rays, rays * depth[..., None], mask

    def acquire(self, frame: Frame) -> Box:
        """
        Вход: frame (Frame) — исходный кадр до движения рук.
        Выход: Box — корпус с опорой на стол.
        Описание функции: фиксирует размеры, положение и видимую горизонтальную грань.
        """
        rays, xyz, mask = self.points(frame)
        box, info = estimate(rays, xyz, mask, frame.time_s, self.history)
        if not info["yaw_observable"]:
            raise Stop("ambiguous_grasp_axis")
        self.box = box
        self.k = frame.k.copy()
        self.shape = mask.shape
        self.coverage = int(mask.sum())
        self.level, self.count = self.face_level(xyz, mask)
        self.table = cv2.dilate(mask.astype(np.uint8), np.ones((71, 71), np.uint8))
        self.table = (self.table > 0) & ~mask & (xyz[..., 2] > 0)
        local = box.local(xyz[self.table])
        self.table[self.table.copy()] = np.abs(local[:, 2] + box.size[2] / 2) < 5
        if self.table.sum() < 250:
            raise Stop("missing_table_reference")
        return box

    def face_level(self, xyz: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
        """
        Вход: xyz, mask (ndarray) — облако и маска.
        Выход: tuple[float, int] — уровень видимой грани и число согласованных точек.
        Описание функции: ищет крышку или дно в центральной зоне вдали от рук.
        """
        box = self.box
        points = box.local(xyz[mask & (xyz[..., 2] > 0)])
        central = np.all(np.abs(points[:, :2]) < 0.37 * box.size[:2], axis=1)
        z = points[central, 2]
        if len(z) < 100:
            raise Stop("hidden_horizontal_face")
        level = np.median(z)
        inliers = np.abs(z - level) < 4
        if inliers.mean() < 0.65 or np.any(
                np.ptp(points[central][inliers, :2], axis=0) < 0.16 * box.size[:2]):
            raise Stop("unreliable_horizontal_face")
        return float(np.median(z[inliers])), int(inliers.sum())

    def track(self, frame: Frame) -> float:
        """
        Вход: frame (Frame) — кадр захвата после фиксации размеров.
        Выход: float — смещение корпуса по нормали к столу, мм.
        Описание функции: переносит весь корпус без повторной привязки его дна к столу.
        """
        rays, xyz, mask = self.points(frame)
        if mask.shape != self.shape or not np.allclose(frame.k, self.k):
            raise Stop("camera_changed")
        box = self.box
        level, count = self.face_level(xyz, mask)
        if count < 0.45 * self.count or not 0.5 < mask.sum() / self.coverage < 1.6:
            raise Stop("occlusion")
        table = self.table & ~mask & (xyz[..., 2] > 0)
        residual = box.local(xyz[table])[:, 2] + box.size[2] / 2
        if (np.abs(residual) < 5).sum() < self.table.sum() * 0.4:
            raise Stop("camera_or_table_moved")
        dz = level - self.level
        moved = Box(box.center + box.axes[:, 2] * dz, box.axes, box.size, box.opened)
        grid = np.s_[::4, ::4]
        expected, _ = render(moved, rays[grid])
        measured = xyz[grid][..., 2]
        visible = (expected > 0) & mask[grid] & (measured > 0)
        matched = visible & (np.abs(measured - expected) < 12)
        if matched.sum() < 0.55 * max(1, (expected > 0).sum()):
            raise Stop("lost_box")
        return dz


class Tactile:
    def __init__(self, baseline: np.ndarray, threshold: float, peak: float,
                 gains: list[float], min_cells: int):
        """
        Вход: baseline (ndarray) — серия без контакта, threshold и peak (float) —
        порог и предел ячейки, gains (list[float]) — Н на отсчёт, min_cells (int) — площадь.
        Выход: None.
        Описание функции: оценивает нули 224 каналов до подведения рук.
        """
        if baseline.shape[1:] != (2, 8, 14) or len(baseline) < 20:
            raise Stop("invalid_baseline")
        self.zero = np.median(baseline, axis=0)
        if np.max(np.abs(baseline - self.zero)) >= threshold:
            raise Stop("unstable_zero")
        self.threshold = threshold
        self.peak = peak
        self.gains = np.asarray(gains)
        self.min_cells = min_cells
        self.tracks = [deque(), deque()]

    def read(self, pair: np.ndarray, t: float) -> list[tuple[bool, float, float]]:
        """
        Вход: pair (ndarray) — два поля 8×14, t (float) — время в секундах.
        Выход: list[tuple[bool, float, float]] — касание, прижим в Н и дрейф центра.
        Описание функции: удаляет фон и контролирует локальные пики независимо от суммы.
        """
        values = pair.astype(float) - self.zero
        if (not np.isfinite(values).all() or values.max() >= self.peak
                or np.any(pair == 65535)):
            raise Stop("tactile_peak")
        result = []
        for side, pad in enumerate(values):
            active = pad >= self.threshold
            field = np.where(active, pad, 0.)
            total = field.sum()
            track = self.tracks[side]
            shift = 0.
            if active.sum() >= self.min_cells:
                center = np.sum(np.indices(field.shape) * field, axis=(1, 2)) / total
                while track and t - track[0][0] > 0.15:
                    track.popleft()
                track.append((t, center))
                shift = float(np.linalg.norm(center - track[0][1]))
            else:
                track.clear()
            result.append((bool(track), float(total * self.gains[side]), shift))
        return result
