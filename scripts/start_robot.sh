#!/usr/bin/env bash
# Только сенсоры и драйвер кистей. Управляющий мост запускает Session.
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
source install/setup.bash
if [[ -f .env.robot ]]; then source .env.robot; fi
: "${DOWN_SERIAL:?Укажите DOWN_SERIAL нижней RealSense}"
: "${LEFT_IP:?Укажите LEFT_IP левой кисти}"
: "${RIGHT_IP:?Укажите RIGHT_IP правой кисти}"
[[ $# == 0 || ( $# == 1 && $1 == --log ) ]] || exit 2
exec 9>build/box-sensors.lock
flock -n 9 || { echo "Сенсоры уже запущены" >&2; exit 1; }
dir="${BOX_LOG_DIR:-$PWD/logs/robot-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
mkdir -p "$dir"
export ROS_LOG_DIR="$dir/ros"
echo "Логи робота $dir"
git rev-parse HEAD > "$dir/revision"
pids=()
# Вход: нет. Выход: код завершения. Останавливает запущенные дочерние процессы.
cleanup_nodes() {
    if [[ -n ${recorder:-} ]]; then
        kill -INT "$recorder" 2>/dev/null || true
        wait "$recorder" || true
        [[ -s "$dir/bag/metadata.yaml" ]] || echo "Проверьте $dir/recorder.log" >&2
    fi
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup_nodes EXIT
trap 'exit 130' INT TERM
camera="$(ros2 pkg prefix g1_control)/lib/g1_control/camera_node"
bridge="$(ros2 pkg prefix box_bridge)/lib/box_bridge"
# После обновления сервиса углов пересобираем только драйвер кистей до старта датчиков.
if [[ ros/box_bridge/src/palms.inc -nt "$bridge/box_hands" ]]; then
    echo "Сборка драйвера кистей"
    cmake --build build/box_bridge --target box_hands --parallel 2
    install -m 755 build/box_bridge/box_hands "$bridge/box_hands.new"
    mv "$bridge/box_hands.new" "$bridge/box_hands"
fi
# На Jetson поэлементные проверки массивов в Python ROS замедляют публикацию RGB-D.
# Ограничиваем multicast камеры обнаружением узлов. RGB-D передаём адресно.
camera_dds='<CycloneDDS><Domain><General><AllowMulticast>spdp</AllowMulticast></General></Domain></CycloneDDS>'
CYCLONEDDS_URI="$camera_dds" PYTHONOPTIMIZE=1 "$camera" --ros-args -p "fps:=${DOWN_FPS:-30}" \
    -p front_enabled:=false -p "down_serial:='$DOWN_SERIAL'" \
    >"$dir/camera.log" 2>&1 &
pids+=("$!")
"$bridge/box_hands" --ros-args -p "left_ip:=$LEFT_IP" -p "right_ip:=$RIGHT_IP" \
    >"$dir/hands.log" 2>&1 &
pids+=("$!")
if [[ ${1:-} == --log ]]; then
    topics=(/camera/down/image_raw /camera/down/camera_info /camera/down/depth/image_raw
            /lowstate /lowcmd /box/touch /box/palms /box/mask /box/targets /arm_sdk /box/arm_status
            /box/stop /box/handover /camera/error /rosout /tf /tf_static)
    if [[ $ROS_DISTRO != humble ]]; then topics=(--topics "${topics[@]}"); fi
    env --default-signal=INT ros2 bag record -s sqlite3 -o "$dir/bag" \
        "${topics[@]}" < /dev/null >"$dir/recorder.log" 2>&1 &
    recorder=$!
fi
wait -n
echo "Узел завершился. Проверьте $dir" >&2
exit 1
