"""Проверка box_hands через два локальных соединения Modbus TCP."""

import os
import signal
import socketserver
import struct
import subprocess
from pathlib import Path
from threading import Thread
from time import monotonic


class SimulatedPalm(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        """
        Вход: self (SimulatedPalm) — локальный запрос Modbus TCP.
        Выход: None.
        Описание функции: отвечает только на чтение 112 регистров с адреса 4900.
        """
        try:
            while header := self.rfile.read(12):
                transaction, protocol, length, unit, fn, start, count = struct.unpack(
                    ">HHHBBHH", header
                )
                if (protocol, length, fn, start, count) != (0, 6, 3, 4900, 112):
                    return
                data = struct.pack(">112H", *range(112))
                self.wfile.write(struct.pack(">HHHBBB", transaction, 0, 227, unit, 3, 224) + data)
        except ConnectionError:
            return


def main() -> None:
    """
    Вход: нет параметров.
    Выход: None. При неверном порядке ячеек возбуждается AssertionError.
    Описание функции: проверяет C++ драйвер без доступа к настоящим кистям.
    """
    os.environ["ROS_DOMAIN_ID"] = "184"
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    for name in ("ROS_STATIC_PEERS", "ROS_LOCALHOST_ONLY", "ROS_DISCOVERY_SERVER"):
        os.environ.pop(name, None)

    import numpy as np
    import rclpy
    from ament_index_python.packages import get_package_prefix
    from sensor_msgs.msg import Image

    binary = Path(get_package_prefix("box_bridge")) / "lib/box_bridge/box_hands"
    rclpy.init(args=[])
    node = rclpy.create_node("test_listener")
    frames = []
    node.create_subscription(Image, "/sf_test/palms", frames.append, 1)
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), SimulatedPalm) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        process = subprocess.Popen([
            str(binary), "--ros-args", "-r", "__ns:=/sf_test", "-r", "/box/palms:=/sf_test/palms",
            "-p", "left_ip:=127.0.0.1", "-p", "right_ip:=127.0.0.1",
            "-p", f"modbus_port:={server.server_address[1]}",
        ])
        try:
            deadline = monotonic() + 8
            while len(frames) < 5 and monotonic() < deadline and process.poll() is None:
                rclpy.spin_once(node, timeout_sec=0.1)
            if len(frames) < 5:
                raise TimeoutError("Нет данных от локального box_hands")
            expected = np.arange(112).reshape(14, 8).T[::-1]
            for frame in frames:
                data = np.frombuffer(frame.data, "<u2").reshape(16, 14)
                np.testing.assert_array_equal(data, np.vstack((expected, expected)))
            print("OK  box_hands → ROS 2, проверены 5 пар 8×14")
        finally:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            server.shutdown()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
