"""Регулирование прижима в сырых единицах матрицы RH56DFTP."""

import numpy as np


class Stop(RuntimeError):
    """Продолжение движения запрещено."""


class Skin:
    MIN_SAMPLES = 20

    def __init__(self, samples: np.ndarray, tau: float, k: int):
        """
        Вход: samples (ndarray) — свободные кисти N×2×1062, tau (float) — порог,
        k (int) — минимум ячеек для контакта.
        Выход: None.
        Описание функции: оценивает фон каждой ячейки и шум суммы при запуске.
        """
        if samples.shape[1:] != (2, 1062) or len(samples) < self.MIN_SAMPLES:
            raise Stop("short_baseline")
        self.zero = np.median(samples, axis=0)
        self.tau, self.k = tau, k
        self.noise = np.maximum(samples - self.zero, 0).sum(axis=2).max(axis=0)
        if np.any((np.abs(samples - self.zero) > tau).sum(axis=2) >= k):
            raise Stop("unstable_baseline")

    def read(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Вход: raw (ndarray) — два полных скана.
        Выход: ndarray — контакты, ndarray — две суммы S, без перевода в ньютоны.
        Описание функции: учитывает только положительные отклонения от фона.
        """
        if raw.shape != self.zero.shape or not np.all((raw >= 0) & (raw <= 4095)):
            raise Stop("invalid_skin")
        delta = np.maximum(raw - self.zero, 0)
        return (delta > self.tau).sum(axis=1) >= self.k, delta.sum(axis=1)


def correction(signal: np.ndarray, target: float, dt: float) -> np.ndarray:
    """
    Вход: signal (ndarray) — S обеих рук, target (float) — уставка, dt (float) — с.
    Выход: ndarray — поправки хода каждой ладони в мм.
    Описание функции: ограничивает скорость до 2 мм/с с мёртвой зоной 10%.
    """
    error = (target - signal) / target
    return np.where(abs(error) <= 0.1, 0., np.clip(5 * error, -2., 2.) * dt)
