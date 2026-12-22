"""Планирование через штатный move_group из g1_moveit_desc_ftp."""

from threading import Event

import numpy as np
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, Constraints, JointConstraint, RobotState
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetPositionIK, GetStateValidity
from shape_msgs.msg import SolidPrimitive
from scipy.spatial.transform import Rotation
from rclpy.node import Node

from .controller import Stop
from .robot import BODY, JOINTS, TIPS, Layout

GROUPS = ("arm_l", "arm_r")


def call(client, request, timeout: float = 0.08):
    """
    Вход: client (Client) — ROS 2 клиент, request (Request) — запрос, timeout (float) — секунды.
    Выход: Response — ответ сервиса.
    Описание функции: ограничивает ожидание при отдельном потоке ROS executor.
    """
    if not client.service_is_ready():
        raise Stop(f"Нет сервиса {client.srv_name}")
    done = Event()
    future = client.call_async(request)

    def ready(_future):
        """
        Вход: _future (Future) — завершённый запрос.
        Выход: None.
        Описание функции: уведомляет управляющий поток.
        """
        done.set()

    future.add_done_callback(ready)
    if not done.wait(timeout):
        future.cancel()
        raise Stop(f"Таймаут {client.srv_name}")
    return future.result()


def state(q: np.ndarray) -> RobotState:
    """
    Вход: q (ndarray) — 29 углов SDK, рад.
    Выход: RobotState — состояние робота в обозначениях URDF.
    Описание функции: задаёт MoveIt обе руки, корпус и ноги одновременно.
    """
    robot = RobotState()
    robot.joint_state.name = BODY + JOINTS
    robot.joint_state.position = q.tolist()
    return robot


class MoveIt:
    def __init__(self, node: Node):
        """
        Вход: node (Node) — клиентский узел ROS 2.
        Выход: None.
        Описание функции: подключает IK, планирование подхода и общую проверку коллизий.
        """
        self.ik = node.create_client(GetPositionIK, "/compute_ik")
        self.valid = node.create_client(GetStateValidity, "/check_state_validity")
        self.plan = node.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.scene = node.create_client(ApplyPlanningScene, "/apply_planning_scene")

    def obstacles(self, layout: Layout, cfg: dict, contact: bool) -> None:
        """
        Вход: layout (Layout) — поза, cfg (dict) — габариты, contact (bool) — этап прижима.
        Выход: None.
        Описание функции: учитывает стол, корпус и зону клапанов в выделенной сцене MoveIt.
        """
        request = ApplyPlanningScene.Request()
        request.scene.is_diff = True
        request.scene.robot_state.is_diff = True
        obj = CollisionObject()
        obj.id = "supportframe_workspace"
        obj.header.frame_id = "pelvis"
        obj.operation = CollisionObject.ADD
        obj.pose.orientation.w = 1.
        dims = layout.size.copy()
        if contact:
            dims[layout.clamp_axis] -= 2 * cfg["contact_allowance_mm"]
        parts = [(cfg["table_center_mm"], cfg["table_size_mm"], np.eye(3)),
                 (layout.center, dims, layout.axes)]
        if layout.opened:
            keepout = np.asarray(cfg["flap_keepout_mm"])
            parts.append((layout.center + layout.up * (layout.height + keepout[2]) / 2,
                          keepout, layout.axes))
        for center, size, axes in parts:
            if np.min(size) <= 0:
                raise Stop("obstacle_dimensions")
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (np.asarray(center) / 1000).tolist()
            quat = Rotation.from_matrix(axes).as_quat().tolist()
            r = pose.orientation
            r.x, r.y, r.z, r.w = quat
            obj.primitives.append(SolidPrimitive(
                type=SolidPrimitive.BOX, dimensions=(np.asarray(size) / 1000).tolist()
            ))
            obj.primitive_poses.append(pose)
        request.scene.world.collision_objects = [obj]
        if not call(self.scene, request, 1.).success:
            raise Stop("planning_scene")

    def check(self, q: np.ndarray) -> None:
        """
        Вход: q (ndarray) — полная поза в радианах.
        Выход: None. При коллизии возбуждается Stop.
        Описание функции: проверяет обе руки относительно общей planning scene.
        """
        if not np.isfinite(q).all():
            raise Stop("nonfinite_target")
        response = call(self.valid, GetStateValidity.Request(robot_state=state(q)))
        if not response.valid:
            raise Stop("collision")

    def solve(self, q: np.ndarray, goals: list) -> np.ndarray:
        """
        Вход: q (ndarray) — начальная поза, goals (list) — две пары XYZ и XYZW.
        Выход: ndarray — общая проверенная поза робота, рад.
        Описание функции: решает IK ладоней через KDL и проверяет итог для всего робота.
        """
        target = q.copy()
        for i, (position, quat) in enumerate(goals):
            request = GetPositionIK.Request()
            ik = request.ik_request
            ik.group_name, ik.ik_link_name = GROUPS[i], TIPS[i]
            ik.robot_state = state(target)
            ik.avoid_collisions = True
            ik.timeout.nanosec = 35_000_000
            ik.pose_stamped.header.frame_id = "pelvis"
            pose = ik.pose_stamped.pose
            pose.position.x, pose.position.y, pose.position.z = position.tolist()
            orientation = pose.orientation
            orientation.x, orientation.y, orientation.z, orientation.w = quat.tolist()
            answer = call(self.ik, request)
            if answer.error_code.val != 1:
                raise Stop(f"IK {TIPS[i]}: {answer.error_code.val}")
            js = answer.solution.joint_state
            result = dict(zip(js.name, js.position))
            for j in range(i * 7, i * 7 + 7):
                target[15 + j] = result[JOINTS[j]]
        self.check(target)
        return target

    def approach(self, q: np.ndarray, goals: list) -> list[np.ndarray]:
        """
        Вход: q (ndarray) — измеренная поза, goals (list) — цели перед коробкой.
        Выход: list[ndarray] — проверенные точки подвода в порядке SDK.
        Описание функции: планирует по одной группе SRDF с учётом предыдущей руки.
        """
        target = self.solve(q, goals)
        path = [q.copy()]
        for i, group in enumerate(GROUPS):
            request = GetMotionPlan.Request()
            plan = request.motion_plan_request
            plan.start_state = state(path[-1])
            plan.group_name = group
            plan.allowed_planning_time = 3.
            plan.num_planning_attempts = 3
            plan.max_velocity_scaling_factor = 0.1
            plan.max_acceleration_scaling_factor = 0.1
            constraints = Constraints()
            for j in range(7 * i, 7 * i + 7):
                constraints.joint_constraints.append(JointConstraint(
                    joint_name=JOINTS[j], position=float(target[15 + j]),
                    tolerance_above=0.001, tolerance_below=0.001, weight=1.,
                ))
            plan.goal_constraints = [constraints]
            result = call(self.plan, request, 5.).motion_plan_response
            trajectory = result.trajectory.joint_trajectory
            if (result.error_code.val != 1 or not trajectory.points
                    or set(trajectory.joint_names) != set(JOINTS[7*i:7*i+7])):
                raise Stop("approach_plan")
            indices = [15 + JOINTS.index(name) for name in trajectory.joint_names]
            for point in trajectory.points:
                end = path[-1].copy()
                end[indices] = point.positions
                start = path[-1]
                steps = max(1, int(np.ceil(np.max(np.abs(end - start)) / 0.015)))
                for waypoint in np.linspace(start, end, steps + 1)[1:]:
                    self.check(waypoint)
                    path.append(waypoint)
        if np.max(np.abs(target - path[-1])) > 0.005:
            raise Stop("incomplete_path")
        return path
