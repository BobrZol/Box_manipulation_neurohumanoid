"""Сеанс ROS 2 с подготовкой подхода и обратной связью."""

import json
from dataclasses import asdict
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import Bool
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data

from supportframe.records import Segmenter

from .controller import Command, Grasp, Limits, Sample, Stop
from .moveit import MoveIt
from .robot import Dynamics, Layout, rotation
from .ros_io import ArmsAPI
from .sensing import LiftTracker, Tactile

URDF = (Path(__file__).resolve().parents[1] / "external/unitreeG1_action_API/src"
        / "g1_robot_description/urdf/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf")


def validate(cfg: dict, execute: bool) -> Limits:
    """
    Вход: cfg (dict) — профиль робота, execute (bool) — разрешение записи.
    Выход: Limits — проверенные пределы.
    Описание функции: блокирует физический запуск без измеренных параметров.
    """
    if execute and cfg["commissioned"] is not True:
        raise Stop("uncommissioned")
    rotation(cfg["camera_rotation"])
    for index in range(2):
        rotation(cfg["contact_R_ee"][index])
    for key, shape in (("camera_xyz_mm", (3,)), ("contact_from_ee_mm", (2, 3)),
                       ("table_center_mm", (3,)), ("table_size_mm", (3,)),
                       ("flap_keepout_mm", (3,)), ("tau_bias_nm", (14,))):
        data = np.asarray(cfg[key], float)
        if data.shape != shape or not np.isfinite(data).all():
            raise Stop(key)
    if min(*cfg["table_size_mm"], *cfg["flap_keepout_mm"]) <= 0:
        raise Stop("workspace_size")
    pos = np.asarray(cfg["open_positions"])
    if pos.shape != (2, 6) or pos.dtype.kind not in "iu" or pos.min() < 0 or pos.max() > 2000:
        raise Stop("open_positions")
    pad = cfg["palm"]
    if len(pad["gains"]) != 2 or not 1 <= pad["min_cells"] <= 112:
        raise Stop("palm_calibration")
    values = [cfg[key] for key in ("position_tolerance", "max_speed_rad_s", "min_face_mm",
                                   "max_mismatch_mm", "contact_allowance_mm", "min_singular_m",
                                   "max_residual_nm", "max_disagreement_n")]
    values.extend([*pad["gains"], pad["threshold"], pad["peak"]])
    if not all(np.isfinite(x) and x > 0 for x in values) or pad["peak"] <= pad["threshold"]:
        raise Stop("invalid_calibration")
    limits = Limits(**cfg["limits"])
    if (cfg["max_speed_rad_s"] > 1 or cfg["max_mismatch_mm"] >= limits.clearance_mm
            or cfg["contact_allowance_mm"] >= limits.clearance_mm
            or limits.max_compression_mm >= limits.clearance_mm
            or limits.max_gap_s >= 0.25):
        raise Stop("invalid_motion_limits")
    return limits


class Session:
    def __init__(self, api: ArmsAPI, cfg: dict, detector: Segmenter):
        """
        Вход: api (ArmsAPI) — клиент, cfg (dict) — профиль, detector (Segmenter) — YOLOE.
        Выход: None.
        Описание функции: собирает модули вокруг одного источника калибровки.
        """
        self.api, self.cfg = api, cfg
        self.limits = validate(cfg, api.execute)
        self.move = MoveIt(api)
        self.dyn = Dynamics(URDF, cfg)
        self.masks = api.create_publisher(Image, "/box/mask", qos_profile_sensor_data)
        self.vision = LiftTracker(detector, self.log_mask)
        self.tactile = None
        self.layout = None

    def log_mask(self, frame, mask: np.ndarray, confidence: float | None) -> None:
        """
        Вход: frame (Frame) — кадр, mask (ndarray) — маска, confidence (float | None) — оценка сети.
        Выход: None.
        Описание функции: публикует фактическую маску с временем исходной камеры.
        """
        msg = Image()
        ns = round(frame.time_s * 1e9)
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 10**9)
        msg.header.frame_id = "camera_down_optical_frame"
        msg.height, msg.width = mask.shape
        msg.encoding, msg.step = "mono8", msg.width
        msg.data = (mask.astype(np.uint8) * 255).tobytes()
        self.masks.publish(msg)
        print(json.dumps({"time_s": frame.time_s, "confidence": confidence,
                          "mask_pixels": int(mask.sum())}), flush=True)

    def acquire(self) -> None:
        """
        Вход: self (Session) — сеанс с работающей камерой.
        Выход: None.
        Описание функции: проверяет устойчивость нескольких измерений и положение стола.
        """
        previous = None
        for _ in range(4):
            frame = self.api.camera.get_frame(5.)
            box = self.vision.acquire(frame)
            if previous is not None and (
                np.linalg.norm(box.center - previous.center) > self.limits.slip_mm
                or np.max(np.abs(box.size - previous.size)) > 5
                or box.opened != previous.opened
                or abs(box.axes[:, 0] @ previous.axes[:, 0]) < 0.995
            ):
                raise Stop("unstable_box")
            previous = box
        self.layout = Layout(box, self.cfg, self.limits.clearance_mm)
        base = self.layout.center - self.layout.up * box.size[2] / 2
        relative = base - self.cfg["table_center_mm"]
        half = np.asarray(self.cfg["table_size_mm"]) / 2
        if abs(relative[2] - half[2]) > 10 or np.any(np.abs(relative[:2]) > half[:2]):
            raise Stop("table_calibration")
        if box.opened and np.any(np.asarray(self.cfg["flap_keepout_mm"])[:2] < box.size[:2]):
            raise Stop("flap_clearance")
        print(json.dumps({"time_s": frame.time_s, "axes_pelvis": self.layout.axes.tolist(),
                          "center_pelvis_mm": self.layout.center.tolist(),
                          "dimensions_mm": box.size.tolist(), "open": box.opened}))

    def zero(self) -> None:
        """
        Вход: self (Session) — сеанс с раскрытыми свободными ладонями.
        Выход: None.
        Описание функции: получает отдельные исходные отсчёты и проверяет связь.
        """
        start = self.api.now_s()
        deadline = monotonic() + 3.
        while monotonic() < deadline:
            with self.api.lock:
                rows = [v for t, v in self.api.pads if t >= start]
            if len(rows) >= 25:
                self.tactile = Tactile(np.stack(rows), **self.cfg["palm"])
                return
            sleep(0.02)
        raise Stop("tactile_timeout")

    def free(self) -> np.ndarray:
        """
        Вход: self (Session) — текущая подготовка к хвату.
        Выход: ndarray — измеренная поза.
        Описание функции: отклоняет касание до начала сближения.
        """
        q, _, _, raw = self.api.get_state()
        pads = self.tactile.read(raw, self.api.now_s())
        if any(contact or force >= self.limits.preload_n for contact, force, _ in pads):
            raise Stop("unexpected_contact")
        if np.max(np.abs(q[:15] - self.start[:15])) > 0.025:
            raise Stop("base_moved")
        return q

    def follow(self, path: list[np.ndarray]) -> None:
        """
        Вход: path (list[ndarray]) — проверенные точки MoveIt.
        Выход: None.
        Описание функции: передаёт траекторию подвода с ограничением скорости.
        """
        deadline = monotonic() + 3
        while self.api.status[0] != "active":
            if monotonic() > deadline or np.max(np.abs(self.free() - self.start)) > 0.018:
                raise Stop("arming_failed")
            self.api.send(self.start, self.dyn.update(self.start))
            sleep(0.02)
        for start, end in zip(path, path[1:]):
            delta = end - start
            duration = max(0.02, np.max(np.abs(delta)) / self.cfg["max_speed_rad_s"])
            steps = int(np.ceil(duration / 0.02))
            for n in range(1, steps + 1):
                target = start + delta * (n / steps)
                q = self.free()
                if np.max(np.abs(q[15:] - target[15:])) > 0.08:
                    raise Stop("approach_tracking")
                self.api.send(target, self.dyn.update(q))
                sleep(0.02)
        for _ in range(15):
            self.api.send(path[-1], self.dyn.update(self.free()))
            sleep(0.02)

    def loop(self, initial: np.ndarray) -> bool:
        """
        Вход: initial (ndarray) — цель в конце подвода.
        Выход: bool — достигнут ли заданный подъём с удержанием и возвратом.
        Описание функции: синхронизирует обратную связь и передаёт короткие парные цели.
        """
        grasp = Grasp(self.limits)
        previous = initial
        first = True
        while True:
            frame = self.api.camera.get_frame()
            dz = self.vision.track(frame)
            q, dq, tau, raw = self.api.get_state(frame.time_s)
            if (np.max(np.abs(q[:15] - self.start[:15])) > 0.025
                    or np.max(np.abs(dq[15:])) > self.cfg["max_speed_rad_s"]):
                raise Stop("not_quasistatic")
            gravity = self.dyn.update(q)
            pads = self.tactile.read(raw, frame.time_s)
            left, right = self.dyn.observe(self.layout, tau, pads)
            if first:
                if left.contact or right.contact:
                    raise Stop("pregrasp_contact")
                if max(abs(left.inward_mm), abs(right.inward_mm), abs(left.height_mm),
                       abs(right.height_mm), abs(dz)) > self.cfg["max_mismatch_mm"]:
                    raise Stop("pregrasp_mismatch")
                first = False
            sample = Sample(frame.time_s, left, right, dz)
            if self.api.status[0] != "active":
                raise Stop("bridge_not_active")
            cmd = grasp.step(sample)
            print(json.dumps({"sample": asdict(sample), "command": asdict(cmd),
                              "slip_mm": grasp.slip, "mu_est": grasp.friction,
                              "load_n": grasp.load, "success": grasp.success},
                             allow_nan=False), flush=True)
            if cmd.phase == "done":
                return grasp.success
            target = self.move.solve(previous, self.layout.targets(cmd))
            if np.max(np.abs(target - previous)) > 0.035:
                raise Stop("ik_jump")
            self.move.check((previous + target) / 2)
            if not 0 <= self.api.now_s() - frame.time_s <= self.limits.max_gap_s:
                raise Stop("late_command")
            self.api.send(target, gravity)
            previous = target

    def run(self) -> None:
        """
        Вход: self (Session) — созданный сеанс.
        Выход: None.
        Описание функции: отделяет предварительную проверку IK от аппаратного выполнения.
        """
        self.acquire()
        self.start = self.api.get_state()[0]
        goals = self.layout.targets(Command())
        if not self.api.execute:
            self.move.obstacles(self.layout, self.cfg, contact=False)
            path = self.move.approach(self.start, goals)
            print(json.dumps({"preview_only": True, "waypoints": len(path),
                              "time_s": self.api.now_s(),
                              "approach_rad": [point[15:].tolist() for point in path],
                              "arm_goal_rad": path[-1][15:].tolist()}))
            return

        if self.api.status[0] != "idle":
            raise Stop("bridge_busy")
        self.free_before_open()
        self.api.open_hands(self.cfg["open_positions"], self.cfg["position_tolerance"])
        self.zero()
        self.move.obstacles(self.layout, self.cfg, contact=False)
        path = self.move.approach(self.start, goals)
        print(json.dumps({"time_s": self.api.now_s(), "phase": "planned",
                          "approach_rad": [point[15:].tolist() for point in path]}), flush=True)
        dz = self.vision.track(self.api.camera.get_frame())
        if abs(dz) > self.limits.slip_mm:
            raise Stop("box_moved_before_start")
        print(json.dumps({"time_s": self.api.now_s(), "phase": "follow"}), flush=True)
        self.follow(path)
        self.move.obstacles(self.layout, self.cfg, contact=True)
        success = self.loop(path[-1])
        self.api.handover.publish(Bool(data=True))
        deadline = monotonic() + 0.2
        while self.api.status[0] != "handover":
            if monotonic() > deadline:
                raise Stop("handover_not_confirmed")
            sleep(0.01)
        deadline = monotonic() + 1.5
        while self.api.status[0] != "released":
            if monotonic() > deadline:
                raise Stop("handover_incomplete")
            sleep(0.02)
        print(json.dumps({"completed": True, "lift_success": success}))

    def free_before_open(self) -> None:
        """
        Вход: self (Session) — аппаратный сеанс перед раскрытием.
        Выход: None.
        Описание функции: исключает открытие кистей при изменении позы или движении.
        """
        q, dq, _, _ = self.api.get_state()
        if np.max(np.abs(q - self.start)) > 0.018 or np.max(np.abs(dq[15:])) > 0.05:
            raise Stop("not_at_rest")


def run_ros(path: Path, execute: bool, detector: Segmenter) -> None:
    """
    Вход: path (Path) — профиль, execute (bool) — аппаратный допуск, detector (Segmenter) — сеть.
    Выход: None.
    Описание функции: запускает ROS-обмен и фиксирует отказ при прерывании движения.
    """
    cfg = json.loads(path.read_text(encoding="utf-8"))
    validate(cfg, execute)
    rclpy.init(args=[])
    api = ArmsAPI(execute)
    executor = SingleThreadedExecutor()
    executor.add_node(api)
    thread = Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        Session(api, cfg, detector).run()
    except BaseException as exc:
        if rclpy.ok():
            api.stop()
            sleep(0.05)
        print(json.dumps({"time_s": api.now_s() if rclpy.ok() else None,
                          "fault": str(exc)}), flush=True)
        raise
    finally:
        executor.shutdown()
        thread.join(timeout=1)
        api.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
