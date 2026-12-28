"""Клиентские обёртки камеры, кистей и двух рук."""

from collections import deque
from collections.abc import Callable
from threading import Lock
from time import monotonic, sleep

import cv2
import numpy as np
from message_filters import Subscriber, TimeSynchronizer
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from service_interfaces.srv import Getangleact, Setpos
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
        age = self.node.get_clock().now().nanoseconds * 1e-9 - self.previous
        if not 0 <= age <= .25:
            raise Stop("stale_camera")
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


SAMPLE_AGE_S = .15
PAIR_SKEW_S = .025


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
        self.states = deque(maxlen=600)
        self.pads = deque(maxlen=60)
        self.status = ("unknown", 0.)
        self.camera = CameraAPI(self)
        self.create_subscription(LowState, "/lowstate", self.state, qos_profile_sensor_data)
        self.create_subscription(Image, "/box/touch", self.tactile, 1)
        self.create_subscription(String, "/box/arm_status", self.bridge, 1)
        self.get_angles = self.create_client(Getangleact, "/box/hand_angles")
        if execute:
            self.set_hand = self.create_client(Setpos, "/Setpos")
            self.targets = self.create_publisher(JointState, "/box/targets", 1)
            self.stop_pub = self.create_publisher(Bool, "/box/stop", 1)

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
        Вход: msg (Image) — две строки матриц ладоней и пальцев.
        Выход: None.
        Описание функции: сохраняет синхронную пару ладоней.
        """
        if (msg.height, msg.width, msg.step) != (2, 1062, 2124):
            return
        with self.lock:
            if self.pads and stamp(msg) <= self.pads[-1][0]:
                return
            self.pads.append((stamp(msg), pixels(msg, "16UC1").reshape(2, 1062)))

    def bridge(self, msg: String) -> None:
        """
        Вход: msg (String) — состояние аппаратного узла.
        Выход: None.
        Описание функции: запоминает режим моста и свежесть сообщения.
        """
        self.status = (msg.data, monotonic())

    def guard(self) -> None:
        """
        Вход: self (ArmsAPI) — клиент.
        Выход: None. При блокировке возбуждается Stop.
        Описание функции: проверяет свежесть статуса моста.
        """
        mode, last = self.status
        if (not self.execute or mode not in ("idle", "arming", "active")
                or monotonic() - last > 0.15):
            age_ms = (monotonic() - last) * 1000 if last else float("inf")
            raise Stop(f"hardware_not_ready mode={mode} status_age_ms={age_ms:.1f} "
                       f"limit_ms=150 execute={self.execute}")

    def joints(self, at: float) -> np.ndarray:
        """
        Вход: at (float) — время кадра ROS.
        Выход: ndarray — 29 углов в рад.
        Описание функции: выбирает ближайший отсчёт независимо от состояния кистей.
        """
        with self.lock:
            if not self.states:
                raise Stop("missing_lowstate")
            t, q, _, _ = min(self.states, key=lambda row: abs(row[0] - at))
        if abs(t - at) > .035 or not np.isfinite(q).all():
            raise Stop("joint_camera_skew")
        return q

    def get_state(self, *, pair: bool = False) -> tuple:
        """
        Вход: pair (bool) — искать суставы на момент последнего скана кистей.
        Выход: q, dq, tau_est, pads (ndarray), время скана и рассинхрон (float, с).
        Описание функции: читает оба потока под общей блокировкой.
        """
        with self.lock:
            now = self.now_s()
            if not self.states:
                raise Stop("нет данных суставов /lowstate")
            if not self.pads:
                raise Stop("нет тактильных данных /box/touch")
            at, pads = self.pads[-1]
            state = self.states[-1]
            for name, age, limit in (
                ("суставы", now - state[0], .06),
                ("кисти", now - at, SAMPLE_AGE_S),
            ):
                if not 0 <= age < limit:
                    raise Stop(f"{name} — возраст {age*1000:.0f} мс, предел {limit*1000:.0f} мс")
            if pair:
                state = min(self.states, key=lambda row: abs(row[0] - at))
            skew = abs(state[0] - at)
            if pair and skew > PAIR_SKEW_S:
                # На паузе проверяем текущее положение, без продвижения по пути.
                state = self.states[-1]
        if not all(np.isfinite(v).all() for v in state[1:]):
            raise Stop("invalid_joints")
        return (*state[1:], pads, at, skew)

    def hand_angles(self) -> np.ndarray:
        """
        Вход: self (ArmsAPI) — клиент ROS кистей.
        Выход: ndarray формы (2, 6) — ANGLE_ACT левой и правой кисти.
        Описание функции: читает углы и исключает сбой Modbus до любой команды.
        """
        rows = []
        for side in (1, 2):
            request = Getangleact.Request(id=side, status="get_angle_act")
            reply = call(self.get_angles, request, .3)
            row = np.asarray(reply.curangle, dtype=int)
            if row.shape != (6,) or np.any((row < 0) | (row > 1000)):
                raise Stop(f"ANGLE_ACT — ошибка чтения кисти {side}: {row.tolist()}")
            rows.append(row)
        return np.stack(rows)

    @staticmethod
    def open_status(angles: np.ndarray) -> np.ndarray:
        """
        Вход: angles (ndarray) — два набора нормированных углов 0…1000.
        Выход: ndarray — признак раскрытия для каждой кисти.
        Описание функции: допускает отклонение до 2% шкалы от полного раскрытия.
        """
        return np.all((angles >= 980) & (angles <= 1000), axis=1)

    def open_hands(self, before_open: Callable[[], None]) -> None:
        """
        Вход: before_open (Callable) — проверка сцены перед командой пальцам.
        Выход: None. При незавершённом раскрытии сообщает фактические углы.
        Описание функции: раскрывает только закрытые кисти и проверяет результат по ANGLE_ACT.
        """
        angles = self.hand_angles()
        ready = self.open_status(angles)
        if ready.all():
            print(f"Обе кисти уже раскрыты — {angles.tolist()}", flush=True)
            return
        before_open()
        print(f"Углы перед раскрытием — {angles.tolist()}", flush=True)
        for side, opened in enumerate(ready, start=1):
            if opened:
                continue
            self.guard()
            request = Setpos.Request(id=side, status="set_pos")
            for index in range(6):
                setattr(request, f"pos{index}", 0)
            answer = call(self.set_hand, request, .3)
            if not answer.success or not answer.pos_accepted:
                raise Stop(f"Кисть {side} не приняла команду раскрытия")
        deadline = monotonic() + 3
        while monotonic() < deadline:
            self.guard()
            angles = self.hand_angles()
            if self.open_status(angles).all():
                print(f"Обе кисти раскрыты — {angles.tolist()}", flush=True)
                return
            sleep(.05)
        raise Stop(f"Раскрытие не подтверждено. ANGLE_ACT по кистям — {angles.tolist()}")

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
