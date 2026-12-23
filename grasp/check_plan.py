"""Проверка двуручной IK на виртуальной позе G1 без подключения приводов."""

from threading import Thread

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from .moveit import MoveIt
from .robot import Dynamics, TIPS
from .session import URDF


def main() -> None:
    """
    Вход: нет параметров.
    Выход: None. Печатает количество проверенных положений.
    Описание функции: строит достижимые цели прямой кинематикой и проверяет путь MoveIt.
    """
    model = Dynamics(URDF, {"tau_bias_nm": [0.] * 14})
    start = np.zeros(29)
    start[15:] = [-.4, .3, 0, -.4, 0, 0, 0, -.4, -.3, 0, -.4, 0, 0, 0]
    end = start.copy()
    end[[15, 22]] -= .15
    model.update(end)
    goals = []
    for name in TIPS:
        pose = model.data.oMf[model.model.getFrameId(name)]
        goals.append((pose.translation.copy(), Rotation.from_matrix(pose.rotation).as_quat()))

    rclpy.init()
    node = rclpy.create_node("check_plan")
    planner = MoveIt(node)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    thread = Thread(target=executor.spin)
    thread.start()
    try:
        for client in (planner.plan, planner.valid, planner.ik, planner.scene):
            if not client.wait_for_service(timeout_sec=60):
                raise RuntimeError(client.srv_name)
        planner.check(start)
        path = planner.approach(start, goals)
        print(f"Проверено положений обеих рук: {len(path)}")
    finally:
        executor.shutdown()
        thread.join()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
