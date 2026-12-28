"""Чтение записей и запуск одно-классовой модели из Kaggle."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Rejected

DEFAULT_WEIGHTS = (Path(__file__).resolve().parents[1] / "artifacts" /
                   "jrbrdh8383/yoloe26s-boxes-640/3/best_single_model.pt")


@dataclass
class Frame:
    bgr: np.ndarray
    depth_mm: np.ndarray
    k: np.ndarray
    time_s: float
    mask: np.ndarray | None = None

    def validate(self) -> None:
        """
        Вход: self (Frame) — цвет, глубина, калибровка, время и необязательная маска.
        Выход: None. Ошибки формата вызывают ValueError.
        Описание функции: проверяет согласованность массивов и параметры камеры.
        """
        shape = self.depth_mm.shape
        if len(shape) != 2 or min(shape) < 16 or self.bgr.shape != (*shape, 3):
            raise ValueError("Нужны совмещённые depth_mm H×W и bgr H×W×3")
        if self.bgr.dtype != np.uint8 or self.depth_mm.dtype.kind not in "uif":
            raise ValueError("Ожидаются bgr uint8 и числовая глубина в мм")
        if self.mask is not None and self.mask.shape != shape:
            raise ValueError("Размер маски должен совпадать с глубиной")
        if (self.k.shape != (3, 3) or not np.isfinite(self.k).all()
                or min(self.k[0, 0], self.k[1, 1]) <= 0
                or not np.allclose(self.k[2], [0, 0, 1])
                or not np.allclose([self.k[0, 1], self.k[1, 0]], 0)):
            raise ValueError("Некорректная матрица K для pinhole-камеры")
        if not np.isfinite(self.time_s):
            raise ValueError("Некорректное время кадра")


G1_RED_GAIN = 1.27


def rear_strip(strip: np.ndarray, body: np.ndarray, depth: np.ndarray) -> bool:
    """
    Вход: strip, body (ndarray) — верхняя и основная маски, depth (ndarray) — мм.
    Выход: bool — подтверждён ли дальний фрагмент у верхней границы.
    Описание функции: сравнивает глубины внутри двух масок вдали от шумного шва.
    """
    height, width = strip.shape
    rows, cols = np.nonzero(strip)
    if (not strip[0].any() or rows.max() >= height * .08 or
            np.ptp(cols) < 6 * (rows.max() + 1) or body.sum() < height * width * .2):
        return False
    x = np.flatnonzero(strip.any(axis=0) & body.any(axis=0))
    if len(x) < max(48, .95 * strip.any(axis=0).sum()):
        return False
    edge = height - 1 - strip[::-1].argmax(axis=0)[x]
    upper, lower = edge - 8, edge + 10
    valid = (upper >= 0) & (lower < height)
    x, upper, lower = x[valid], upper[valid], lower[valid]
    back = depth[upper, x].astype(float)
    front = depth[lower, x].astype(float)
    good = (strip[upper, x] & body[lower, x] & (front > 120) & (front < 2000)
            & (back > 120) & (back < 2000))
    if good.sum() < max(48, .5 * strip.any(axis=0).sum()):
        return False
    delta = (back - front)[good]
    return bool(np.mean(delta > 50) >= .8 and np.percentile(delta, 5) >= -20)


def select_box(masks: np.ndarray, scores: np.ndarray,
               depth_mm: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """
    Вход: masks (ndarray) — маски YOLO, scores (ndarray) — оценки частей,
    depth_mm (ndarray | None) — глубина для совместимости, на объединение не влияет.
    Выход: tuple[ndarray, float] — общая маска и максимальная оценка части.
    Описание функции: объединяет все обнаруженные части единственной коробки.
    """
    if masks.ndim != 3 or len(masks) != len(scores):
        raise Rejected("missing_mask")
    merged = masks.any(axis=0)
    if not merged.any():
        raise Rejected("missing_mask")
    return merged, float(scores.max())


class Segmenter:
    """Ленивая загрузка весов позволяет исследовать готовые маски без PyTorch."""

    def __init__(self, weights: Path, conf: float, device: str | None,
                 red_gain: float = 1.0):
        """
        Вход: weights (Path) — веса, conf (float) — порог, device (str | None) — устройство.
        red_gain (float) — множитель красного канала перед YOLO.
        Выход: None.
        Описание функции: сохраняет настройки детектора для серии кадров.
        """
        self.weights = weights
        self.conf = conf
        self.device = device
        self.model = None
        if not 0 < red_gain <= 2:
            raise ValueError("red_gain должен быть в диапазоне (0, 2]")
        self.red_gain = red_gain
        self.gains = (red_gain, 1.65) if red_gain == G1_RED_GAIN else (red_gain,)
        self.scores = []
        self.masks = None
        self.decision = "rejected"

    def predict(self, bgr: np.ndarray,
                depth_mm: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """
        Вход: bgr (ndarray) — исходное цветное изображение uint8,
        depth_mm (ndarray | None) — совмещённая глубина.
        Выход: tuple[ndarray, float] — маска в разрешении глубины и уверенность.
        Описание функции: получает ровно одну маску box при входе YOLOE 640×640.
        """
        if self.model is None:
            if not self.weights.is_file():
                raise FileNotFoundError(self.weights)
            from ultralytics import YOLOE

            self.model = YOLOE(str(self.weights))
            if self.model.names != {0: "box"}:
                raise ValueError("Нужна модель с единственным классом box")

        self.scores = []
        self.masks = None
        self.decision = "rejected"
        # Повторяем только пустую детекцию на исходном кадре с тем же порогом.
        for gain in self.gains:
            self.red_gain = gain
            image = bgr.copy()
            lut = np.minimum(np.arange(256) * gain, 255).astype(np.uint8)
            image[:, :, 2] = lut[bgr[:, :, 2]]
            result = self.model.predict(
                source=image, imgsz=640, rect=False, retina_masks=True,
                conf=self.conf, device=self.device, verbose=False,
            )[0]
            if result.boxes is not None and len(result.boxes):
                break
        else:
            raise Rejected("no_box")
        self.scores = result.boxes.conf.cpu().tolist()
        if result.masks is None:
            raise Rejected("missing_mask")
        masks = result.masks.data.cpu().numpy() > 0.5
        if masks.shape[1:] != bgr.shape[:2]:
            raise Rejected("unaligned_mask")
        self.masks = masks
        mask, score = select_box(masks, np.asarray(self.scores), depth_mm)
        self.decision = "single" if len(masks) == 1 else "merged"
        return mask, score
