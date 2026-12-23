"""Разбор локальной записи SQLite3 без издателей ROS и связи с роботом."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from .robot import JOINTS
from .ros_io import pixels, stamp


def messages(folder: Path, topics: list[str]):
    """
    Вход: folder (Path) — сеанс, topics (list[str]) — нужные каналы.
    Выход: Iterator[tuple] — имя канала, сообщение, время записи в секундах.
    Описание функции: последовательно читает rosbag без публикации команд.
    """
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(folder / "bag"), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("", ""))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()
             if t.name in topics}
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    while reader.has_next():
        name, data, ns = reader.read_next()
        yield name, deserialize_message(data, types[name]), ns / 1e9


def telemetry(folder: Path) -> dict:
    """
    Вход: folder (Path) — каталог сеанса.
    Выход: dict — смещения масок на диске по метке времени.
    Описание функции: экспортирует команды, реальные углы, моменты и события.
    """
    offsets = {}
    with (folder / "joints.csv").open("w", newline="") as file, \
            (folder / "masks.bin").open("wb") as masks, \
            (folder / "nodes.jsonl").open("w") as log:
        table = csv.writer(file)
        table.writerow(["receive_s", "topic", "quantity", *JOINTS])
        topics = ["/lowstate", "/box/targets", "/arm_sdk", "/box/mask", "/rosout",
                  "/box/arm_status", "/camera/error", "/box/palms"]
        for name, msg, t in messages(folder, topics):
            if name == "/box/mask":
                ok, png = cv2.imencode(".png", pixels(msg, "mono8"))
                if ok:
                    offsets[round(stamp(msg) * 1e6)] = (masks.tell(), png.nbytes)
                    masks.write(png.tobytes())
            elif name == "/lowstate":
                for field in ("q", "dq", "tau_est"):
                    table.writerow([t, name, field, *[getattr(m, field) for m in msg.motor_state[15:29]]])
            elif name == "/arm_sdk":
                table.writerow([t, name, "q", *[m.q for m in msg.motor_cmd[15:29]]])
            elif name == "/box/targets":
                target = dict(zip(msg.name, msg.position))
                table.writerow([t, name, "q", *[target.get(j) for j in JOINTS]])
            elif name == "/box/palms":
                pads = pixels(msg, "16UC1").reshape(2, -1)
                log.write(json.dumps(dict(receive_s=t, topic=name, peak=pads.max(1).tolist())) + "\n")
            else:
                data = (dict(node=msg.name, level=msg.level, text=msg.msg)
                        if name == "/rosout" else dict(text=msg.data))
                log.write(json.dumps(dict(receive_s=t, topic=name, **data), ensure_ascii=False) + "\n")
    return offsets


def review(folder: Path) -> None:
    """
    Вход: folder (Path) — каталог одного прогона.
    Выход: None. Сохраняет видео и таблицы.
    Описание функции: совмещает фактические маски с кадрами по времени камеры.
    """
    offsets = telemetry(folder)
    events = {}
    path = folder / "events.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "sample" in item:
                events[round(item["sample"]["time_s"] * 1e6)] = item
    writer = None
    count = matches = 0
    try:
        with (folder / "masks.bin").open("rb") as masks, (folder / "frames.csv").open("w") as f:
            frames = csv.writer(f)
            frames.writerow(["frame", "camera_s", "mask", "phase", "box_mm", "slip_mm"])
            for _, msg, _ in messages(folder, ["/camera/down/image_raw"]):
                image = pixels(msg, "bgr8")
                key = round(stamp(msg) * 1e6)
                if writer is None:
                    writer = cv2.VideoWriter(str(folder / "review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             30., (msg.width, msg.height))
                    if not writer.isOpened():
                        raise OSError("Кодек mp4v недоступен")
                if key in offsets:
                    start, size = offsets[key]
                    masks.seek(start)
                    mask = cv2.imdecode(np.frombuffer(masks.read(size), np.uint8), 0) > 0
                    image[mask] = 0.6 * image[mask] + [0, 90, 50]
                    matches += 1
                event = events.get(key, {})
                phase = event.get("command", {}).get("phase", "")
                height = event.get("sample", {}).get("box_mm")
                slip = event.get("slip_mm")
                frames.writerow([count, stamp(msg), int(key in offsets), phase, height, slip])
                title = f"#{count}  {phase}"
                if slip is not None:
                    title += f"  Z {height:.1f} mm  slip {slip:.1f} mm"
                cv2.putText(image, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
                writer.write(image)
                count += 1
    finally:
        if writer is not None:
            writer.release()
        (folder / "masks.bin").unlink(missing_ok=True)
    print(f"Кадров {count}, совпавших масок {matches}, событий управления {len(events)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    review(parser.parse_args().folder)
