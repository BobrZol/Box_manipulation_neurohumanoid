"""Просмотр RGB по SSH с записью исходных данных на G1."""

import os
import select
import signal
import subprocess
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def send_frame(msg: Image) -> None:
    """
    Вход: msg (Image) — цветной кадр RealSense.
    Выход: None, JPEG отправляется в stdout.
    Описание функции: сжимает только копию для просмотра на ноутбуке.
    """
    if msg.encoding != "bgr8":
        raise ValueError(msg.encoding)
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    image = rows[:, :3 * msg.width].reshape(msg.height, msg.width, 3)
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if ok:
        sys.stdout.buffer.write(jpeg.tobytes())
        sys.stdout.buffer.flush()


def main() -> None:
    """
    Вход: stdin (поток SSH) — закрытие соединения завершает запись.
    Выход: None, поток MJPEG в stdout и путь к логам в stderr.
    Описание функции: запускает запись и подписывается на тот же поток камеры.
    """
    rclpy.init()
    node = Node("box_preview", enable_rosout=False)
    node.create_subscription(Image, "/camera/down/image_raw", send_frame,
                             qos_profile_sensor_data)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    recorder = subprocess.Popen(
        ["bash", "start_robot.sh", "--log"], stdin=subprocess.DEVNULL,
        stdout=sys.stderr, start_new_session=True,
    )
    try:
        while rclpy.ok() and recorder.poll() is None:
            if select.select([0], [], [], 0)[0] and not os.read(0, 1024):
                break
            rclpy.spin_once(node, timeout_sec=0.25)
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        if recorder.poll() is None:
            recorder.terminate()
        recorder.wait()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
