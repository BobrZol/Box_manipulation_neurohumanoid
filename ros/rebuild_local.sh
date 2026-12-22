#!/usr/bin/env bash
# Пересборка пакетов репозитория поверх установленной ROS 2 Jazzy.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source /home/sasha/Documents/venv/bin/activate
: "${VIRTUAL_ENV:?Требуется активное окружение}"

export LIBRARY_PATH="$VIRTUAL_ENV/jazzy/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CMAKE_BUILD_PARALLEL_LEVEL=2
for pkg in unitree_hg moveit_msgs; do
    ros2 pkg prefix "$pkg" >/dev/null
done

colcon build --merge-install --parallel-workers 1 \
    --build-base build \
    --install-base "$VIRTUAL_ENV/box-ros" \
    --base-paths ros external/neurohumanoid_ROS external/unitreeG1_action_API/src \
    --packages-select g1_interfaces g1_control g1_robot_description \
        g1_moveit_desc_ftp service_interfaces box_bridge \
    --cmake-args -DBUILD_TESTING=OFF -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python" \
        -DCMAKE_BUILD_TYPE=Release
