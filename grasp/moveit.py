"""Планирование через штатный move_group из g1_moveit_desc_ftp."""

from pathlib import Path
from threading import Event

import yaml

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, RobotState
from moveit_msgs.srv import ApplyPlanningScene, GetPositionIK, GetStateValidity
from shape_msgs.msg import SolidPrimitive
from scipy.spatial.transform import Rotation
from rclpy.node import Node

from .controller import Stop
from .paired import ranked_paths, path_cost
from .clearance import Clearance, POSITION_MM, route_around_edge
from .robot import URDF, BODY, JOINTS, TIPS, Layout, Dynamics

GROUPS = ("arm_l", "arm_r")


class ServiceUnavailable(Stop):
    """Потеря сервиса не определяет достижимость цели."""


def call(client, request, timeout: float | None = 0.08):
    """
    Вход: client (Client) — ROS 2 клиент, request (Request) — запрос, timeout (float | None) — секунды или ожидание без лимита.
    Выход: Response — ответ сервиса.
    Описание функции: ждёт ответ без лимита при планировании, с ограничением при движении.
    """
    if not client.service_is_ready():
        raise ServiceUnavailable(f"Нет сервиса {client.srv_name}")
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
    if timeout is None:
        # Периодически проверяем доступность ROS, не прерывая долгий расчёт.
        while not done.wait(.25):
            if not rclpy.ok() or not client.service_is_ready():
                future.cancel()
                raise ServiceUnavailable(f"Потерян сервис {client.srv_name}")
    elif not done.wait(timeout):
        future.cancel()
        raise ServiceUnavailable(f"Таймаут {client.srv_name} за {timeout:g} с")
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
        self.guard = None
        self.layout = None
        self.ik = node.create_client(GetPositionIK, "/compute_ik")
        self.valid = node.create_client(GetStateValidity, "/check_state_validity")
        self.scene = node.create_client(ApplyPlanningScene, "/apply_planning_scene")

    def configure_guard(self, model: Dynamics) -> None:
        """
        Вход: model (Dynamics) — модель рук.
        Выход: None.
        Описание функции: рассчитывает запас по профилю используемого моста.
        """
        if self.guard is None:
            profile = Path("limits.local.yaml")
            tracking = 0.
            if profile.is_file():
                params = yaml.safe_load(profile.read_text())["box_arms"]["ros__parameters"]
                tracking = float(params["tracking_rad"])
            self.guard = Clearance(model, tracking)

    def obstacles(self, layout: Layout, contact: bool) -> None:
        """
        Вход: layout (Layout) — поза и габариты, contact (bool) — этап прижима.
        Выход: None.
        Описание функции: учитывает стол и корпус в выделенной сцене MoveIt.
        """
        self.layout = layout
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
            dims[1] -= 24.  # Зона контакта по 12 мм с каждой стороны.
        parts = [(layout.table_center, layout.table_size, layout.axes),
                 (layout.obstacle_center, dims, layout.axes)]
        if layout.flaps is not None:
            parts.append((*layout.flaps, layout.axes))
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
        if not call(self.scene, request, 1. if contact else None).success:
            raise Stop("planning_scene")

    def check(self, q: np.ndarray, timeout: float | None = .08) -> None:
        """
        Вход: q (ndarray) — полная поза в радианах, timeout (float | None) — секунды или ожидание без лимита.
        Выход: None. При коллизии возбуждается Stop.
        Описание функции: проверяет обе руки относительно общей planning scene.
        """
        if not np.isfinite(q).all():
            raise Stop("nonfinite_target")
        response = call(self.valid, GetStateValidity.Request(robot_state=state(q)), timeout)
        if not response.valid:
            print("Коллизия", q[15:22].round(2), [(c.contact_body_1, c.contact_body_2) for c in response.contacts[:2]], flush=True)
            raise Stop("collision")

    def solve(self, q: np.ndarray, goals: list, timeout: float | None = .08) -> np.ndarray:
        """
        Вход: q (ndarray) — начальная поза, goals (list) — две пары XYZ и XYZW, timeout (float | None) — секунды или ожидание без лимита.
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
            answer = call(self.ik, request, timeout)
            if answer.error_code.val != 1:
                raise Stop(f"IK {TIPS[i]}: {answer.error_code.val}")
            js = answer.solution.joint_state
            result = dict(zip(js.name, js.position))
            for j in range(i * 7, i * 7 + 7):
                target[15 + j] = result[JOINTS[j]]
        self.check(target, timeout)
        return target

    def approach(self, q: np.ndarray, goals: list,
                 model: Dynamics | None = None) -> list[np.ndarray]:
        """
        Вход: q (ndarray) — начальная поза, goals (list) — две цели XYZ и XYZW,
        model (Dynamics | None) — модель G1 для поиска допустимых поз.
        Выход: list[ndarray] — проверенная траектория обоих плеч и кистей.
        Описание функции: перебирает пары решений по стоимости до первого свободного пути.
        """
        if model is None:
            model = Dynamics(URDF)
        profile = Path("limits.local.yaml")
        limits = model.model.effortLimit[model.iv[15:]]
        if profile.is_file():
            params = yaml.safe_load(profile.read_text())["box_arms"]["ros__parameters"]
            limits = np.minimum(limits, np.tile(params["torque_limit_nm"], 2))
        if self.layout is not None and self.guard is None:
            self.configure_guard(model)
        candidates = ranked_paths(model, q, goals, limits)
        for rank, (cost, peak, height, path) in enumerate(candidates, 1):
            try:
                # Сначала конечная поза и редкая сетка, затем все оставшиеся точки.
                self.check(path[-1], timeout=None)
                if self.layout is not None:
                    path = route_around_edge(path, model, self.layout, self.guard)
                    if not path:
                        continue
                    _, peak, height = path_cost(path, model, limits)
                    if peak >= 1.:
                        continue
                    gaps = np.array([self.guard.gap(model, self.layout, x) for x in path])
                    gap = float(gaps.min())
                    if not np.all(gaps >= self.guard.margins(len(path))):
                        continue
                for waypoint in path[1:-1:16]:
                    self.check(waypoint, timeout=None)
                for i in range(2, len(path)-1):
                    if (i-1) % 16:
                        self.check(path[i], timeout=None)
            except ServiceUnavailable:
                raise
            except Stop as exc:
                if str(exc) != "collision":
                    raise
                continue
            self.path_metrics = dict(rank=rank, variants=len(candidates),
                                     gravity_fraction=peak, height_delta_mm=height)
            if self.layout is not None:
                self.path_metrics["clearance_mm"] = gap
            print(f"Парный IK {rank}/{len(candidates)}, пик компенсации {peak:.0%}, "
                  f"перепад высот до {height:.1f} мм", flush=True)
            return path
        raise Stop("collision" if candidates else "нет допустимого парного пути")
