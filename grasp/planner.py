"""Локальный MoveIt для G1 без контроллеров и исполнения траекторий."""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "external/unitreeG1_action_API/src"


def main() -> None:
    """
    Вход: нет параметров.
    Выход: None, процесс заменяется на move_group.
    Описание функции: загружает модель G1, KDL и OMPL из локальной установки ROS.
    """
    from ament_index_python.packages import get_package_prefix

    prefix = Path(get_package_prefix("moveit_ros_move_group"))
    binary = prefix / "lib/moveit_ros_move_group/move_group"
    if not binary.is_file():
        raise FileNotFoundError(f"Установите MoveIt: {binary}")

    work = ROOT / "build" / "planner"
    work.mkdir(parents=True, exist_ok=True)
    description = SRC / "g1_robot_description"
    config = SRC / "g1_moveit_desc_ftp/config"
    model = "g1_29dof_rev_1_0_with_inspire_hand_FTP"
    params = {
        "robot_description": (description / "urdf" / f"{model}.urdf").read_text(),
        "robot_description_semantic": (config / f"{model}.srdf").read_text(),
        "robot_description_kinematics": yaml.safe_load((config / "kinematics.yaml").read_text()),
        "allow_trajectory_execution": False,
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "moveit_manage_controllers": False,
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": {"planning_plugin": "ompl_interface/OMPLPlanner"},
    }
    path = work / "planner.yaml"
    path.write_text(yaml.safe_dump({"/**": {"ros__parameters": params}}, width=1000000))
    os.execl(binary, str(binary), "--ros-args", "--params-file", str(path))


if __name__ == "__main__":
    main()
