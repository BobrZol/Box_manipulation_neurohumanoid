"""Управление одним сеансом на G1."""

import argparse
import json
import sys
from pathlib import Path
from threading import Thread
from time import sleep

import rclpy
from rclpy.executors import SingleThreadedExecutor

from .controller import Stop
from .display import serve
from .ros_io import ArmsAPI
from .session import Session


def options():
    """
    Вход: CLI — режим, механические размеры в мм и пороги датчиков.
    Выход: Namespace — проверенные параметры.
    Описание функции: разделяет просмотр, расчёт без приводов и управление.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--vision", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--plan", action="store_true")
    parser.add_argument("--guided", action="store_true", help="Поэтапный сеанс из launch.sh")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=float, help="Фактическая ширина при обрезанном крае, мм")
    parser.add_argument("--depth", type=float, help="Глубина корпуса от передней стенки, мм")
    bounds = {
        "span": (650, 180, 1000), "height": (85, 65, 200),
        "tau": (35, 1, 4094), "k": (4, 1, 112),
        "signal": (1200, 1, 50000), "increment": (400, 1, 10000),
        "cap": (3500, 2, 60000), "probe": (20, 10, 35),
        "lift": (45, 10, 120), "epsilon": (5, 1, 10),
        "attempts": (3, 1, 5),
    }
    for name, (default, _, _) in bounds.items():
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--conf", type=float, default=0.50)
    args = parser.parse_args()
    args.vision = not (args.plan or args.execute)
    for name, (_, low, high) in bounds.items():
        if not low <= getattr(args, name) <= high:
            parser.error(f"--{name} вне диапазона {low}…{high}")
    if args.guided and (not sys.stdin.isatty() or args.vision):
        parser.error("Для диалога нужен терминал в режиме plan или execute")
    if args.depth is not None and not 100 <= args.depth <= 650:
        parser.error("Укажите --depth в мм (100…650)")
    if args.width is not None and not 80 <= args.width < args.span:
        parser.error("Проверьте --width и --span")
    if not (0 < args.conf <= 1 and 2*args.epsilon < args.probe <= args.lift and
            args.k*args.tau < args.signal < args.cap and 1024 <= args.port <= 65535):
        parser.error("Несогласованные параметры")
    if args.execute and (not sys.stdin.isatty() or args.once):
        parser.error("Для движения нужен интерактивный терминал без --once")
    return args


def main():
    """
    Вход: аргументы CLI.
    Выход: None.
    Описание функции: запускает ROS и закрывает поток управления с блокировкой при ошибке.
    """
    args = options()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "parameters.json").write_text(json.dumps(vars(args), default=str, indent=2))
    server = serve(args.port)
    print(f"Просмотр на G1 http://127.0.0.1:{args.port}", flush=True)
    rclpy.init(args=[])
    api = ArmsAPI(args.execute)
    executor = SingleThreadedExecutor()
    executor.add_node(api)
    thread = Thread(target=executor.spin)
    thread.start()
    session = None
    try:
        session = Session(api, args)
        session.run()
    except BaseException as exc:
        if session and session.active and rclpy.ok():
            api.stop()
            sleep(.08)
        if session:
            session.event(fault=str(exc) or type(exc).__name__)
        if isinstance(exc, Stop):
            raise SystemExit(f"Сеанс остановлен — {exc}") from None
        raise
    finally:
        if session and session.bridge:
            session.bridge.finish(session.active, session.phase)
        if session:
            session.log.close()
        executor.shutdown()
        thread.join()
        api.destroy_node()
        rclpy.try_shutdown()
        server.shutdown()


if __name__ == "__main__":
    main()
