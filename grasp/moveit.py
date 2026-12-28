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
from .paired import StagedPlanner, interpolate, path_cost
from .optimization import ranked_poses
from .clearance import Clearance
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
            if not profile.is_file():
                profile = Path(__file__).resolve().parents[1] / "ros/box_bridge/limits.example.yaml"
            params = yaml.safe_load(profile.read_text())["box_arms"]["ros__parameters"]
            self.guard = Clearance(model, float(params["tracking_rad"]))
            self.limits = np.minimum(model.model.effortLimit[model.iv[15:]],
                                     np.tile(params["torque_limit_nm"], 2))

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
        model = model or Dynamics(URDF)
        self.configure_guard(model)
        if self.layout is None:
            # Диагностика check_plan без реальной сцены и приводов.
            end = self.solve(q, goals, timeout=None)
            path = [q, *interpolate(q, end)]
            for point in path:
                self.check(point, timeout=None)
            return path

        candidates = ranked_poses(model, q, goals)
        try:
            kdl = self.solve(q, goals, timeout=None)
            if not any(np.allclose(kdl, pose, atol=.001) for _, pose in candidates):
                candidates.append((0., kdl))
        except ServiceUnavailable:
            raise
        except Stop as exc:
            print(f"KDL — {exc}", flush=True)

        error = "no_pair_ik"
        routes = []
        for rank, (_, pose) in enumerate(candidates, 1):
            try:
                self.check(pose, timeout=None)
                planner = StagedPlanner(model, self.guard, self.layout, self.limits)
                path = planner.plan(q, pose)
                cost, _, _ = path_cost(path, model, self.limits)
                routes.append((cost, rank, planner, path))
            except ServiceUnavailable:
                raise
            except Stop as exc:
                error = str(exc)
        # Полная проверка мешей дороже, чем вычисление нагрузки для всех точек.
        for _, rank, planner, path in sorted(routes, key=lambda item: item[0]):
            try:
                metrics = planner.evaluate(path)
                metrics.update(rank=rank, variants=len(candidates))
                for waypoint in path:
                    self.check(waypoint, timeout=None)
            except ServiceUnavailable:
                raise
            except Stop as exc:
                error = str(exc)
                continue
            self.path_metrics = metrics
            print(f"OMPL, минимальный запас {metrics['clearance_mm']:.1f} мм, "
                  f"пик компенсации {metrics['gravity_fraction']:.0%}", flush=True)
            return path
        raise Stop(error)
