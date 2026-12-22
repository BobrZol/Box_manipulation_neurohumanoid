"""Изолированная проверка ROS 2 без подключения камер и приводов."""

import os
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np


def main() -> None:
    """
    Вход: нет параметров.
    Выход: None. При ошибке обмена процесс завершается с исключением.
    Описание функции: проверяет публикации камеры, приём телеметрии и вызовы сервисов.
    """
    os.environ["ROS_DOMAIN_ID"] = "183"
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "OFF"
    os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    for name in ("ROS_STATIC_PEERS", "ROS_LOCALHOST_ONLY", "ROS_DISCOVERY_SERVER"):
        os.environ.pop(name, None)

    import rclpy
    from g1_control.nodes.camera_node import CameraNode
    from moveit_msgs.srv import GetPositionIK, GetStateValidity
    from rclpy.executors import SingleThreadedExecutor
    from sensor_msgs.msg import Image
    from service_interfaces.srv import Getposact
    from unitree_hg.msg import LowState

    from supportframe.demo import demo_frame
    from .moveit import MoveIt, call
    from .robot import Dynamics
    from .ros_io import ArmsAPI
    from .session import URDF

    args = ["--ros-args", "-p", "front_enabled:=false", "-p", "down_enabled:=false"]
    topics = (
        "camera/down/image_raw", "camera/down/depth/image_raw", "camera/down/camera_info",
        "camera/get_snapshot", "camera/error", "lowstate", "box/palms", "Getposact",
        "compute_ik", "check_state_validity",
    )
    for topic in topics:
        args.extend(["-r", f"/{topic}:=/sf_test/{topic}"])
    rclpy.init(args=args)
    camera = CameraNode()
    api = ArmsAPI(execute=False)
    move = MoveIt(api)
    executor = SingleThreadedExecutor()
    executor.add_node(camera)
    executor.add_node(api)

    sample = demo_frame(False)
    depth = np.rint(sample.depth_mm).astype("<u2")
    info = SimpleNamespace(width=640, height=480, fx=575., fy=575., ppx=320.,
                           ppy=240., model="none", coeffs=[0.] * 5)
    state_pub = camera.create_publisher(LowState, "/lowstate", 1)
    pad_pub = camera.create_publisher(Image, "/box/palms", 1)
    motors = LowState()
    motors.motor_state[15].tau_est = 1.25
    raw = np.arange(224, dtype="<u2").reshape(16, 14)
    requests = []

    def publish() -> None:
        """
        Вход: нет параметров.
        Выход: None.
        Описание функции: передаёт синтетические данные через реальные типы сообщений.
        """
        camera.store("down", sample.bgr, depth, info)
        stamp_ns = camera.get_clock().now().nanoseconds
        motors.tick += 1
        state_pub.publish(motors)
        pad_pub.publish(camera.image_message("down", stamp_ns, raw, "16UC1"))

    def hand(request, response):
        """
        Вход: request и response (Getposact) — запрос и заготовка ответа.
        Выход: Getposact.Response — контрольные позиции пальцев.
        Описание функции: имитирует только чтение кисти.
        """
        response.curpos = [request.id] * 6
        return response

    def ik(request, response):
        """
        Вход: request и response (GetPositionIK) — запрос и заготовка ответа.
        Выход: GetPositionIK.Response — поза из запроса.
        Описание функции: проверяет формат обмена с MoveIt без вычисления IK.
        """
        requests.append(request.ik_request.group_name)
        response.solution = request.ik_request.robot_state
        response.error_code.val = 1
        return response

    def valid(request, response):
        """
        Вход: request и response (GetStateValidity) — запрос и заготовка ответа.
        Выход: GetStateValidity.Response — результат проверки длины вектора.
        Описание функции: подтверждает получение состояния всех 29 суставов.
        """
        response.valid = len(request.robot_state.joint_state.position) == 29
        return response

    camera.create_service(Getposact, "/Getposact", hand)
    camera.create_service(GetPositionIK, "/compute_ik", ik)
    camera.create_service(GetStateValidity, "/check_state_validity", valid)
    camera.create_timer(0.02, publish)
    worker = Thread(target=executor.spin, daemon=True)
    worker.start()
    try:
        deadline = monotonic() + 5
        while len(api.states) < 3 or len(api.pads) < 3:
            if monotonic() >= deadline:
                raise TimeoutError("Нет телеметрии")
            sleep(0.01)
        for _ in range(5):
            frame = api.camera.get_frame(timeout=2)
            q, _, tau, pads = api.get_state(frame.time_s)
            np.testing.assert_array_equal(frame.bgr, sample.bgr)
            np.testing.assert_array_equal(frame.depth_mm, depth)
            np.testing.assert_array_equal(frame.k, sample.k)
            np.testing.assert_array_equal(pads, raw.reshape(2, 8, 14))
            np.testing.assert_equal(tau[0], 1.25)
        print("OK  5 × RGB-D + K, LowState, 2 × 112 тактильных отсчётов")

        for client in (api.get_hand, move.ik, move.valid):
            if not client.wait_for_service(timeout_sec=3):
                raise TimeoutError(client.srv_name)
        response = call(api.get_hand, Getposact.Request(id=2), timeout=1)
        np.testing.assert_array_equal(response.curpos, [2] * 6)
        goal = (np.zeros(3), np.array([0., 0., 0., 1.]))
        np.testing.assert_array_equal(move.solve(q, [goal, goal]), q)
        np.testing.assert_array_equal(requests, ["arm_l", "arm_r"])
        print("OK  Сервисы Getposact, compute_ik и check_state_validity (заглушки)")

        dyn = Dynamics(URDF, {"tau_bias_nm": [0.] * 14})
        gravity = dyn.update(q)
        if gravity.shape != (14,) or not np.isfinite(gravity).all():
            raise ValueError("Некорректная динамика")
        print("OK  Pinocchio, URDF G1, 14 гравитационных моментов")
    finally:
        executor.shutdown()
        worker.join(timeout=2)
        api.destroy_node()
        camera.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
