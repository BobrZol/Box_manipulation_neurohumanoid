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


class Segmenter:
    """Ленивая загрузка весов позволяет исследовать готовые маски без PyTorch."""

    def __init__(self, weights: Path, conf: float, device: str | None):
        """
        Вход: weights (Path) — веса, conf (float) — порог, device (str | None) — устройство.
        Выход: None.
        Описание функции: сохраняет настройки детектора для серии кадров.
        """
        self.weights = weights
        self.conf = conf
        self.device = device
        self.model = None

    def predict(self, bgr: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Вход: bgr (ndarray) — исходное цветное изображение uint8.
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

        result = self.model.predict(
            source=np.ascontiguousarray(bgr), imgsz=640, rect=False, retina_masks=True,
            conf=self.conf, device=self.device, verbose=False,
        )[0]
        if result.boxes is None or not len(result.boxes):
            raise Rejected("no_box")
        if len(result.boxes) != 1:
            raise Rejected("multiple_boxes")
        if result.masks is None:
            raise Rejected("missing_mask")
        mask = result.masks.data[0].cpu().numpy() > 0.5
        if mask.shape != bgr.shape[:2]:
            raise Rejected("unaligned_mask")
        return mask, float(result.boxes.conf[0].item())
