"""Клиентские обёртки камеры, кистей и двух рук."""

from collections import deque
from pathlib import Path
from threading import Lock, Thread
from time import monotonic, sleep

import cv2
import numpy as np
import rclpy
from message_filters import Subscriber, TimeSynchronizer
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from service_interfaces.srv import Getposact, Setpos
from std_msgs.msg import Bool, String
from unitree_hg.msg import LowState

from supportframe.records import Frame

from .controller import Stop
from .moveit import call
from .robot import JOINTS


def stamp(msg) -> float:
    """
    Вход: msg (Image | CameraInfo) — сообщение с меткой времени ROS.
    Выход: float — время захвата в секундах.
    Описание функции: приводит метки к общей шкале.
    """
    return Time.from_msg(msg.header.stamp).nanoseconds * 1e-9


def pixels(msg: Image, encoding: str) -> np.ndarray:
    """
    Вход: msg (Image) — кадр ROS, encoding (str) — bgr8 или 16UC1.
    Выход: ndarray — изображение без выравнивающих байтов.
    Описание функции: учитывает размер строки и порядок байтов.
    """
    if msg.encoding != encoding or len(msg.data) != msg.height * msg.step:
        raise Stop("image_format")
    data = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    if encoding == "mono8":
        return data[:, :msg.width].copy()
    if encoding == "bgr8":
        return data[:, :3 * msg.width].reshape(msg.height, msg.width, 3).copy()
    return data[:, :2 * msg.width].view(">u2" if msg.is_bigendian else "<u2").astype(float)


class CameraAPI:
    def __init__(self, node: Node):
        """
        Вход: node (Node) — узел подписчика.
        Выход: None.
        Описание функции: синхронизирует точные метки трёх топиков нижней камеры.
        """
        self.latest = None
        self.previous = -1.
        self.node = node
        topics = [(Image, "image_raw"), (Image, "depth/image_raw"), (CameraInfo, "camera_info")]
        self.subs = [
            Subscriber(node, kind, "/camera/down/" + suffix, qos_profile=qos_profile_sensor_data)
            for kind, suffix in topics
        ]
        self.sync = TimeSynchronizer(self.subs, 5)
        self.sync.registerCallback(self.receive)

    def receive(self, color: Image, depth: Image, info: CameraInfo) -> None:
        """
        Вход: color и depth (Image) — совмещённая пара, info (CameraInfo) — калибровка.
        Выход: None.
        Описание функции: заменяет кадр целиком без очереди устаревших изображений.
        """
        self.latest = (color, depth, info)

    def get_frame(self, timeout: float = 0.15) -> Frame:
        """
        Вход: timeout (float) — лимит ожидания в секундах.
        Выход: Frame — следующий выпрямленный RGB-D кадр.
        Описание функции: исключает старые кадры и неподдерживаемую дисторсию.
        """
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            pair = self.latest
            if pair is not None and stamp(pair[0]) > self.previous:
                break
            sleep(0.002)
        else:
            raise Stop("camera_timeout")
        color, depth, info = pair
        self.previous = stamp(color)
        return aligned_frame(color, depth, info)


def aligned_frame(color: Image, depth: Image, info: CameraInfo) -> Frame:
    """
    Вход: color и depth (Image) — RGB-D, info (CameraInfo) — параметры камеры.
    Выход: Frame — совмещённый кадр без дисторсии.
    Описание функции: одинаково обрабатывает данные ROS и запись.
    """
    pair = (color, depth, info)
    if (any(m.header.frame_id != "camera_down_optical_frame" for m in pair)
            or any((m.height, m.width) != (info.height, info.width) for m in pair)):
        raise Stop("camera_alignment")
    k = np.array(info.k).reshape(3, 3)
    bgr, z = pixels(color, "bgr8"), pixels(depth, "16UC1")
    if np.any(info.d):
        if info.distortion_model not in ("plumb_bob", "brown_conrady"):
            raise Stop("unsupported_distortion")
        maps = cv2.initUndistortRectifyMap(k, np.array(info.d), None, k,
                                          (info.width, info.height), cv2.CV_32FC1)
        bgr = cv2.remap(bgr, *maps, cv2.INTER_LINEAR)
        z = cv2.remap(z, *maps, cv2.INTER_NEAREST)
    return Frame(bgr, z, k, stamp(color))


class ArmsAPI(Node):
    def __init__(self, execute: bool):
        """
        Вход: execute (bool) — явный аппаратный режим.
        Выход: None.
        Описание функции: разделяет наблюдение и доступ к командам ROS.
        """
        super().__init__("box_client")
        self.execute = execute
        self.lock = Lock()
        self.states = deque(maxlen=250)
        self.pads = deque(maxlen=60)
        self.status = ("unknown", 0.)
        self.enabled = 0.
        self.camera = CameraAPI(self)
        self.create_subscription(LowState, "/lowstate", self.state, qos_profile_sensor_data)
        self.create_subscription(Image, "/box/palms", self.tactile, 1)
        self.create_subscription(String, "/box/arm_status", self.bridge, 1)
        self.create_subscription(Bool, "/box/deadman", self.permit, 1)
        self.get_hand = self.create_client(Getposact, "/Getposact")
        if execute:
            self.set_hand = self.create_client(Setpos, "/Setpos")
            self.targets = self.create_publisher(JointState, "/box/targets", 1)
            self.stop_pub = self.create_publisher(Bool, "/box/stop", 1)
            self.handover = self.create_publisher(Bool, "/box/handover", 1)

    def now_s(self) -> float:
        """
        Вход: self (ArmsAPI) — клиент ROS.
        Выход: float — время ROS в секундах.
        Описание функции: читает часы, общие с камерой и мостом.
        """
        return self.get_clock().now().nanoseconds * 1e-9

    def state(self, msg: LowState) -> None:
        """
        Вход: msg (LowState) — телеметрия G1.
        Выход: None.
        Описание функции: сохраняет время получения, углы, скорости и оценки моментов.
        """
        motors = msg.motor_state[:29]
        with self.lock:
            self.states.append((self.now_s(), np.array([m.q for m in motors], float),
                                np.array([m.dq for m in motors], float),
                                np.array([m.tau_est for m in motors[15:]], float)))

    def tactile(self, msg: Image) -> None:
        """
        Вход: msg (Image) — две тактильные матрицы.
        Выход: None.
        Описание функции: сохраняет синхронную пару ладоней.
        """
        with self.lock:
            self.pads.append((stamp(msg), pixels(msg, "16UC1").reshape(2, 8, 14)))

    def bridge(self, msg: String) -> None:
        """
        Вход: msg (String) — состояние аппаратного узла.
        Выход: None.
        Описание функции: запоминает режим моста и свежесть сообщения.
        """
        self.status = (msg.data, monotonic())

    def permit(self, msg: Bool) -> None:
        """
        Вход: msg (Bool) — состояние внешнего разрешения.
        Выход: None.
        Описание функции: запрещает команды при отпускании кнопки оператора.
        """
        self.enabled = monotonic() if msg.data else 0.

    def guard(self) -> None:
        """
        Вход: self (ArmsAPI) — клиент.
        Выход: None. При блокировке возбуждается Stop.
        Описание функции: проверяет свежесть аппаратного допуска.
        """
        mode, last = self.status
        if (not self.execute or mode not in ("idle", "arming", "active")
                or monotonic() - last > 0.15 or monotonic() - self.enabled > 0.15):
            raise Stop("hardware_not_ready")

    def get_state(self, at: float | None = None) -> tuple:
        """
        Вход: at (float | None) — метка камеры или запрос последнего отсчёта.
        Выход: tuple — q, dq, tau_est и пара тактильных матриц (ndarray).
        Описание функции: выбирает ближайшие к кадру отсчёты без экстраполяции.
        """
        with self.lock:
            now = self.now_s()
            if not self.states or not self.pads:
                raise Stop("missing_feedback")
            if at is None:
                at = self.pads[-1][0]
            if not (0 <= now - self.states[-1][0] < 0.06 and
                    0 <= now - self.pads[-1][0] < 0.08 and 0 <= now - at < 0.15):
                raise Stop("expired_feedback")
            state = self.states[int(np.argmin([abs(row[0] - at) for row in self.states]))]
            ts, pads = self.pads[int(np.argmin([abs(row[0] - at) for row in self.pads]))]
        if abs(ts - at) > 0.035 or abs(state[0] - at) > 0.025:
            raise Stop("sensor_skew")
        if not all(np.isfinite(v).all() for v in state[1:]):
            raise Stop("invalid_joints")
        return (*state[1:], pads)

    def open_hands(self, positions: list, tolerance: int) -> None:
        """
        Вход: positions (list) — две проверенные шестёрки Setpos, tolerance (int) — допуск.
        Выход: None.
        Описание функции: раскрывает ладони и проверяет ответ каждой кисти.
        """
        for side, values in enumerate(positions, start=1):
            self.guard()
            request = Setpos.Request(id=side, status="set_pos")
            for index, value in enumerate(values):
                setattr(request, f"pos{index}", int(value))
            answer = call(self.set_hand, request, 0.3)
            if not answer.success or not answer.pos_accepted:
                raise Stop("hand_command")
        deadline = monotonic() + 3
        while monotonic() < deadline:
            self.guard()
            ready = True
            for side, values in enumerate(positions, start=1):
                response = call(self.get_hand, Getposact.Request(id=side), 0.3)
                actual = np.asarray(response.curpos, int)
                ready &= bool(np.all(actual >= 0) and np.max(np.abs(actual - values)) <= tolerance)
            if ready:
                return
            sleep(0.05)
        raise Stop("hands_not_open")

    def send(self, q: np.ndarray, gravity: np.ndarray) -> None:
        """
        Вход: q (ndarray) — полная цель в рад, gravity (ndarray) — 14 моментов в Н·м.
        Выход: None.
        Описание функции: публикует парную уставку без прямой записи в arm_sdk.
        """
        self.guard()
        msg = JointState(name=JOINTS, position=q[15:].tolist(), effort=gravity.tolist())
        msg.header.stamp = self.get_clock().now().to_msg()
        self.targets.publish(msg)

    def stop(self) -> None:
        """
        Вход: self (ArmsAPI) — клиент.
        Выход: None.
        Описание функции: блокирует новые уставки без автоматического раскрытия рук.
        """
        if self.execute:
            self.stop_pub.publish(Bool(data=True))


def record(folder: Path, count: int) -> None:
    """
    Вход: folder (Path) — новый каталог, count (int) — число кадров.
    Выход: None. Записывает совместимые с SupportFrame файлы NPZ.
    Описание функции: собирает совмещённую телеметрию без доступа к командам.
    """
    folder.mkdir(parents=True, exist_ok=False)
    rclpy.init(args=[])
    api = ArmsAPI(execute=False)
    executor = SingleThreadedExecutor()
    executor.add_node(api)
    worker = Thread(target=executor.spin, daemon=True)
    worker.start()
    try:
        deadline = monotonic() + 10.
        while (not api.states or not api.pads) and monotonic() < deadline:
            sleep(0.02)
        for index in range(count):
            frame = api.camera.get_frame(3.)
            q, dq, tau, pads = api.get_state(frame.time_s)
            np.savez(folder / f"{index:06d}.npz", bgr=frame.bgr, depth_mm=frame.depth_mm,
                     K=frame.k, time_s=frame.time_s, q=q, dq=dq, tau_est=tau, palms=pads)
    finally:
        executor.shutdown()
        worker.join(timeout=1)
        api.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
