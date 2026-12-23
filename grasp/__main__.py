"""Локальная проверка и ROS 2 клиент для захвата коробки."""

import argparse
import json
from pathlib import Path

from .demo import demo


def main() -> None:
    """
    Вход: параметры CLI — режим, профиль, веса и устройство.
    Выход: None. Печатает события или подробный журнал JSONL.
    Описание функции: по умолчанию выполняет только числовую демонстрацию.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["demo", "record", "plan", "robot"], default="demo")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--required-n", type=float, default=6.5)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.execute != (args.mode == "robot"):
        parser.error("Флаги --execute и --mode robot применяются только вместе")
    if args.mode == "demo":
        previous = None
        for event in demo(args.required_n):
            phase = event["command"]["phase"]
            if args.trace or phase != previous:
                print(json.dumps(event, allow_nan=False))
            previous = phase
        return

    if args.mode == "record":
        if args.out is None or args.frames <= 0:
            parser.error("Нужны --out и положительное число кадров")
        from .ros_io import record

        record(args.out, args.frames)
        return
    if not args.config:
        parser.error("Нужен калиброванный профиль --config")
    from supportframe.records import DEFAULT_WEIGHTS, G1_RED_GAIN, Segmenter
    from .session import run_ros

    detector = Segmenter(args.weights or DEFAULT_WEIGHTS, 0.35, args.device, G1_RED_GAIN)
    run_ros(args.config, args.execute, detector)


if __name__ == "__main__":
    main()
