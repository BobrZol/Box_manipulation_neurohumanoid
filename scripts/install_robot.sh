#!/usr/bin/env bash
# Сборка узлов робота. Не запускает оборудование.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -z ${ROS_DISTRO:-} ]]; then
    for distro in humble jazzy; do
        if [[ -f /opt/ros/$distro/setup.bash ]]; then
            source "/opt/ros/$distro/setup.bash"
            break
        fi
    done
fi
: "${ROS_DISTRO:?Сначала подключите ROS 2 Humble или Jazzy}"
git submodule update --init --recursive
if [[ ${1:-} == --deps ]]; then
    sudo apt-get update
    sudo apt-get install -y libmodbus-dev python3-colcon-common-extensions \
        "ros-$ROS_DISTRO-ros-base" "ros-$ROS_DISTRO-urdf" \
        "ros-$ROS_DISTRO-rosbag2" python3-opencv python3-numpy
fi
python3 -c 'import rclpy, cv2, numpy, pyrealsense2' || {
    echo 'Проверьте Python ROS 2 и установку RealSense SDK с pyrealsense2' >&2
    exit 1
}
paths=(ros external/neurohumanoid_ROS external/unitreeG1_action_API/src)
packages=(g1_interfaces g1_control g1_robot_description g1_moveit_desc_ftp service_interfaces box_bridge)
if ! ros2 pkg prefix unitree_hg >/dev/null 2>&1; then
    vendor=build/vendor/g1-sdk
    mkdir -p build/vendor
    if [[ ! -d $vendor/.git ]]; then
        git clone --filter=blob:none --no-checkout https://github.com/unitreerobotics/unitree_ros2.git "$vendor"
    fi
    revision=668d1ec5a05d1c38d3306bdca7d59f2ba3581a88
    dir=cyclonedds_ws/src/unitree/unitree_hg
    mkdir -p build/robot-interfaces
    git -C "$vendor" archive "$revision" "$dir" | tar -x -C build/robot-interfaces
    pkg="build/robot-interfaces/$dir"
    # Оставляем штатную генерацию rosidl без дополнительного экспорта Connext.
    sed -i '/find_package(rosidl_generator_dds_idl REQUIRED)/d; /^rosidl_generate_dds_interfaces(/,/^if(BUILD_TESTING)/cif(BUILD_TESTING)' "$pkg/CMakeLists.txt"
    paths+=("$pkg")
    packages+=(unitree_hg)
fi
export CMAKE_BUILD_PARALLEL_LEVEL=2
colcon build --base-paths "${paths[@]}" --packages-select "${packages[@]}" \
    --parallel-workers 1 --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
source install/local_setup.bash
ros2 pkg executables box_bridge
