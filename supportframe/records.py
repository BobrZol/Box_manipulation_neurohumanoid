"""Чтение записей и запуск одно-классовой модели из Kaggle."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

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


def recordings(path: Path) -> Iterator[Frame]:
    """
    Вход: path (Path) — файл NPZ или каталог последовательности.
    Выход: Iterator[Frame] — по одному кадру в порядке имён.
    Описание функции: читает совмещённые кадры без загрузки всей записи в память.
    """
    files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"Нет кадров NPZ в {path}")
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            frame = Frame(
                bgr=data["bgr"],
                depth_mm=data["depth_mm"],
                k=data["K"].astype(float),
                time_s=float(data["time_s"].item()),
                mask=data["mask"].astype(bool) if "mask" in data else None,
            )
            frame.validate()
            yield frame


G1_RED_GAIN = 1.27


def select_box(masks: np.ndarray, scores: np.ndarray,
               depth_mm: np.ndarray | None) -> tuple[np.ndarray, float]:
    """
    Вход: masks (ndarray) — маски YOLO, scores (ndarray) — их оценки,
    depth_mm (ndarray | None) — совмещённая глубина в миллиметрах.
    Выход: tuple[ndarray, float] — маска и оценка основной части.
    Описание функции: присоединяет узкую верхнюю часть при непрерывной глубине.
    """
    if len(masks) != len(scores) or not masks.any(axis=(1, 2)).all():
        raise Rejected("missing_mask")
    if len(masks) == 1:
        return masks[0], float(scores[0])
    if len(masks) != 2 or depth_mm is None or depth_mm.shape != masks.shape[1:]:
        raise Rejected("multiple_boxes")

    small, large = np.argsort(masks.sum(axis=(1, 2)))
    strip, body = masks[small], masks[large]
    ratio = strip.sum() / body.sum()
    if not 0.05 <= ratio <= 0.3 or (strip & body).sum() > 0.25 * strip.sum():
        raise Rejected("multiple_boxes")

    # Обе части должны занимать почти одну и ту же ширину.
    top_cols, body_cols = strip.any(axis=0), body.any(axis=0)
    x = np.flatnonzero(top_cols & body_cols)
    if len(x) < max(32, 0.9 * (top_cols | body_cols).sum()):
        raise Rejected("multiple_boxes")

    # Сравниваем глубину по обе стороны нижней кромки верхней маски.
    height = strip.shape[0]
    y = height - 1 - strip[::-1].argmax(axis=0)[x]
    valid = (y >= 3) & (y + 3 < height)
    required = 0.9 * len(x)
    x, y = x[valid], y[valid]
    above = depth_mm[y - 3, x].astype(float)
    below = depth_mm[y + 3, x].astype(float)
    # Допускаем однопиксельный зазор после масштабирования масок YOLO.
    joined = strip[y - 3, x] & body[y + 3, x] & (body[y + 1, x] | body[y + 2, x])
    continuous = (above > 0) & (below > 0) & (np.abs(above - below) <= 15)
    if np.count_nonzero(joined & continuous) < required:
        raise Rejected("multiple_boxes")
    merged = strip | body
    seam = joined & continuous & body[y + 2, x] & (depth_mm[y + 1, x] > 0)
    merged[y[seam] + 1, x[seam]] = True
    return merged, float(scores[large])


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
        self.red_lut = np.minimum(np.arange(256) * red_gain, 255).astype(np.uint8)
        self.scores = []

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

        image = bgr.copy()
        image[:, :, 2] = self.red_lut[bgr[:, :, 2]]
        self.scores = []
        result = self.model.predict(
            source=image, imgsz=640, rect=False, retina_masks=True,
            conf=self.conf, device=self.device, verbose=False,
        )[0]
        if result.boxes is None or not len(result.boxes):
            raise Rejected("no_box")
        self.scores = result.boxes.conf.cpu().tolist()
        if result.masks is None:
            raise Rejected("missing_mask")
        masks = result.masks.data.cpu().numpy() > 0.5
        if masks.shape[1:] != bgr.shape[:2]:
            raise Rejected("unaligned_mask")
        return select_box(masks, np.asarray(self.scores), depth_mm)
