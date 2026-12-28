#!/usr/bin/env bash
# На G1 с ROS Humble и установленными рабочими пространствами Unitree и MoveIt.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ $(uname -m) == aarch64 ]] || { echo "Запустите на G1"; exit 1; }
mkdir -p build
exec 8>build/box-session.lock
flock -n 8 || { echo "Сначала завершите текущий сеанс"; exit 1; }
source /opt/ros/humble/setup.bash
source "$HOME/unitree_ros2/setup.sh"
source "$HOME/ws_moveit2/install/local_setup.bash"
ros2 pkg prefix moveit_ros_move_group
git submodule update --init --recursive
if [[ ! -e limits.local.yaml ]]; then
    cp ros/box_bridge/limits.example.yaml limits.local.yaml
    echo "Создан limits.local.yaml. Приводы отключены до проверки лимитов."
fi
if [[ ! -d build/rs256/pyrealsense2 ]]; then
    python3 -m pip install --target build/rs256 --no-deps pyrealsense2==2.56.5.9235
fi
export PYTHONPATH="$PWD/build/rs256:${PYTHONPATH:-}"
if [[ ! -e .env.robot ]]; then
    serial=${DOWN_SERIAL:-$(python3 - <<'PY'
import pyrealsense2 as rs
devices = [d for d in rs.context().devices if "D435" in d.get_info(rs.camera_info.name)]
if len(devices) != 1:
    raise SystemExit("Укажите DOWN_SERIAL нужной камеры")
print(devices[0].get_info(rs.camera_info.serial_number))
PY
)}
    [[ -n "$serial" ]] || exit 1
    {
        printf 'DOWN_SERIAL=%q\nLEFT_IP=%q\nRIGHT_IP=%q\n' "$serial" \
            "${LEFT_IP:-192.168.123.210}" "${RIGHT_IP:-192.168.123.211}"
        echo 'source "$HOME/unitree_ros2/setup.sh"'
        echo 'export PYTHONPATH="$PWD/build/rs256:${PYTHONPATH:-}"'
    } > .env.robot
fi
bash scripts/install_robot.sh "${@}"
bash scripts/install_compute.sh
source scripts/robot_env.sh
python3 -m unittest discover -s tests
python3 -m grasp --help
