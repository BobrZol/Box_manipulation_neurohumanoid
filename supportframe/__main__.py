"""Интерфейс для записей RGB-D и контрольных сцен."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .demo import demo_frame
from .estimate import History, estimate
from .geometry import Box, Rejected, camera_rays
from .records import DEFAULT_WEIGHTS, Frame, Segmenter, recordings
from .view import preview
from .window import Window


def arguments() -> argparse.Namespace:
    """
    Вход: аргументы командной строки.
    Выход: argparse.Namespace — параметры записи и вывода.
    Описание функции: выбирает источник кадров, веса и режим визуализации.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Кадр NPZ или каталог кадров")
    source.add_argument("--demo", choices=["closed", "open"], help="Синтетическая сцена")
    parser.add_argument("--frames", type=int, default=1, help="Длина демонстрации")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", help="Например, cpu или 0")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--predict", action="store_true", help="Игнорировать готовые маски")
    parser.add_argument("--show", action="store_true", help="Интерактивный просмотр")
    parser.add_argument("--play", action="store_true", help="Воспроизведение по времени записи")
    parser.add_argument("--out", type=Path, help="Новый каталог JSONL и PNG")
    args = parser.parse_args()
    if not 0 < args.conf < 1 or args.frames < 1:
        parser.error("Требуются 0 < conf < 1 и frames >= 1")
    return args


def process(frame: Frame, detector: Segmenter, history: History,
            predict: bool) -> tuple[dict, np.ndarray, np.ndarray | None, Box | None]:
    """
    Вход: frame (Frame) — кадр, detector (Segmenter) — YOLOE, history (History) —
    история, predict (bool) — принудительно использовать сеть.
    Выход: tuple — отчёт (dict), точки (ndarray), маска (ndarray | None), корпус (Box | None).
    Описание функции: обрабатывает один кадр и сбрасывает историю после отказа.
    """
    frame.validate()
    depth = frame.depth_mm.astype(np.float32)
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    rays = camera_rays(depth.shape, frame.k)
    xyz = rays * depth[..., None]
    mask = None if predict else frame.mask
    result = {
        "time_s": frame.time_s,
        "frame_id": "camera_optical",
        "mask_source": "yoloe" if mask is None else "provided",
        "segmentation_confidence": None,
        "reject_flag": True,
    }
    try:
        if mask is None:
            mask, result["segmentation_confidence"] = detector.predict(frame.bgr)
        mask = mask.astype(bool)
        box, metrics = estimate(rays, xyz, mask, frame.time_s, history)
    except Rejected as error:
        history.frames.clear()
        result["reason"] = str(error)
        return result, xyz, mask, None

    result.update(metrics, reject_flag=False)
    return result, xyz, mask, box


def main() -> None:
    """
    Вход: параметры командной строки через arguments().
    Выход: None. Пишет JSON в терминал и по запросу сохраняет результаты.
    Описание функции: последовательно воспроизводит кадры с общей историей.
    """
    args = arguments()
    window = Window() if args.show or args.play else None
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    if args.demo:
        frames = (demo_frame(args.demo == "open", i) for i in range(args.frames))
    else:
        frames = recordings(args.input)

    detector = Segmenter(args.weights, args.conf, args.device)
    history = History()
    azimuth = 30.
    previous_time = None
    paused = not args.play
    for i, frame in enumerate(frames):
        result, xyz, mask, box = process(frame, detector, history, args.predict)
        line = json.dumps(dict(index=i, **result), allow_nan=False)
        print(line, flush=True)
        if args.out:
            with (args.out / "results.jsonl").open("a", encoding="utf-8") as file:
                file.write(line + "\n")
            image = preview(frame, xyz, mask, box, result, azimuth)
            if not cv2.imwrite(str(args.out / f"{i:06d}.png"), image):
                raise OSError("Не удалось записать изображение")
        if window is not None:
            if previous_time is not None and not paused:
                interval = max(0., frame.time_s - previous_time)
                remaining = last_display + interval - time.monotonic()
                if remaining > 0:
                    time.sleep(min(remaining, 1.))
            previous_time = frame.time_s
            while True:
                image = preview(frame, xyz, mask, box, result, azimuth)
                last_display = time.monotonic()
                key = window.show(image, paused)
                if key in ("escape", "q"):
                    window.root.destroy()
                    return
                if key == "space":
                    paused = not paused
                    if paused:
                        continue
                if key not in ("a", "d"):
                    break
                azimuth += 10 if key == "d" else -10
    if window is not None:
        window.root.destroy()


if __name__ == "__main__":
    main()
