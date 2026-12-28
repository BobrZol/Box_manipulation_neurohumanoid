"""Проверка завершённой записи G1 без подключения к оборудованию."""

import argparse
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image

from supportframe.geometry import Rejected
from supportframe.records import DEFAULT_WEIGHTS, G1_RED_GAIN, Segmenter
from .controller import Stop
from .ros_io import aligned_frame, stamp
from unitree_hg.msg import LowState

from .display import draw, save_masks
from .robot import Dynamics, URDF
from .sensing import observe


def main() -> None:
    """
    Вход: folder (Path) — каталог сеанса, samples (int) — число кадров.
    conf (float) — минимальная уверенность YOLO для проверки записи.
    red_gain (float) — усиление красного канала для камеры G1.
    Выход: None. Печатает JSON и сохраняет маски в каталоге inspection.
    Описание функции: сопоставляет RGB-D по меткам ROS и ищет коробку на записи.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--conf", type=float, default=0.50)
    parser.add_argument("--red-gain", type=float, default=G1_RED_GAIN)
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("Порог должен быть больше 0 и не выше 1")
    out = args.folder / "inspection" / f"red-{args.red_gain}-conf-{args.conf}"
    out.mkdir(parents=True, exist_ok=True)
    topics = ["image_raw", "depth/image_raw", "camera_info"]
    paths = ["/camera/down/" + name for name in topics]
    frames = {}
    for db in sorted((args.folder / "bag").glob("*.db3")):
        with sqlite3.connect(db.resolve().as_uri() + "?mode=ro") as conn:
            query = """SELECT name, messages.id, substr(data,5,8) FROM messages
                       JOIN topics ON topics.id=topic_id WHERE name IN (?,?,?)"""
            for name, index, key in conn.execute(query, paths):
                frames.setdefault(key, {})[name] = (db, index)
    pairs = [row for row in frames.values() if len(row) == 3]
    settings = {"red_gain": args.red_gain, "conf": args.conf,
                "matched": len(pairs), "unique_stamps": len(frames)}
    print(json.dumps(settings), flush=True)
    if not pairs or args.samples < 1:
        raise SystemExit("Нет кадров для анализа")
    dyn = Dynamics(URDF)
    detector = Segmenter(DEFAULT_WEIGHTS, args.conf, "cpu", args.red_gain)
    for i in np.linspace(0, len(pairs)-1, min(args.samples, len(pairs)), dtype=int):
        messages = []
        for name, kind in zip(paths, (Image, Image, CameraInfo)):
            db, index = pairs[i][name]
            with sqlite3.connect(db.resolve().as_uri() + "?mode=ro") as conn:
                data, = conn.execute("SELECT data FROM messages WHERE id=?", (index,)).fetchone()
            messages.append(deserialize_message(data, kind))
        color, depth, info = messages
        result = {"frame": int(i), "stamp": stamp(color)}
        frame = None
        detector.scores = []
        try:
            frame = aligned_frame(color, depth, info)
            mask, confidence = detector.predict(frame.bgr, frame.depth_mm)
            result.update(confidence=confidence, merged=detector.decision == "merged")
            cv2.imwrite(str(out / f"{i}.png"), mask.astype(np.uint8) * 255)
            with sqlite3.connect(db.resolve().as_uri() + "?mode=ro") as conn:
                state = conn.execute("""SELECT data FROM messages JOIN topics ON topics.id=topic_id
                    WHERE name='/lowstate' AND timestamp BETWEEN ? AND ?
                    ORDER BY abs(timestamp-?) LIMIT 1""",
                    (int((stamp(color)-.035)*1e9), int((stamp(color)+.035)*1e9),
                     int(stamp(color)*1e9))).fetchone()
            if not state:
                raise Stop("no_synchronized_joints")
            motors = deserialize_message(state[0], LowState).motor_state
            dyn.update(np.array([motor.q for motor in motors[:29]]))
            scene = observe(frame, dyn.camera(), mask, score=confidence)
            result.update(scene.report())
            cv2.imwrite(str(out / f"{i}.jpg"), draw(scene))
        except (Rejected, Stop) as error:
            result["rejected"] = str(error)
        if frame is not None:
            result["selection"] = detector.decision
            save_masks(out / "segmentation", frame, detector, result.get("rejected", ""))
        result["scores"] = detector.scores
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
