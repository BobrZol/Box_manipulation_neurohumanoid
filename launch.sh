#!/usr/bin/env bash
# Один сеанс на G1. Каждый физический этап требует отдельного согласия.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ $# == 0 ]]; then
    [[ -t 0 ]] || { echo "Нужен интерактивный терминал"; exit 2; }
    read -rp "1/4. Запустить зрение и показать оси коробки без движения? [да/нет] " choice
    case "${choice,,}" in
        да|yes|y) set -- --execute --guided ;;
        *) exit 0 ;;
    esac
fi
case "${1:-}" in
    --help|-h) source scripts/robot_env.sh; exec python3 -m grasp --help ;;
    --execute|--plan|--vision) mode="$1"; shift ;;
    *) mode=--vision ;;
esac
[[ $(uname -m) == aarch64 ]] || { echo "Запустите на G1"; exit 1; }
[[ -s .env.robot ]] || { echo "Выполните bash deploy.sh"; exit 1; }
source scripts/robot_env.sh
if [[ ${1:-} == --guided ]]; then
    if [[ -n ${BOX_DEPTH_MM:-} ]]; then set -- "$@" --depth "$BOX_DEPTH_MM"; fi
    if [[ -n ${BOX_WIDTH_MM:-} ]]; then set -- "$@" --width "$BOX_WIDTH_MM"; fi
    set -- "$@" --span "${BOX_SPAN_MM:-650}" --height "${BOX_HEIGHT_MM:-85}"
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export BOX_LOG_DIR="$PWD/logs/robot-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$BOX_LOG_DIR"
dir="$BOX_LOG_DIR"
exec 8>build/box-session.lock
flock -n 8 || { echo "Сеанс уже открыт"; exit 1; }
if [[ $mode == --execute ]]; then
    binary=install/box_bridge/lib/box_bridge/box_arms
    source_file=ros/box_bridge/src/arms.cpp
    if [[ ! -x $binary || $source_file -nt $binary ]]; then
        echo "Обновление моста рук"
        cmake --build build/box_bridge --target box_arms --parallel 2
        install -m 755 build/box_bridge/box_arms "$binary.new"
        mv -f "$binary.new" "$binary"
    fi
fi
export BOX_SENSOR_PID
export ROS_LOG_DIR="$dir/ros"
echo "Журнал $dir"
# Вход: нет. Выход: код остановки. Закрывает только свой rosbag и планировщик.
finish_session() {
    if [[ -n ${planner:-} ]]; then kill -INT "$planner" 2>/dev/null || true; fi
    if [[ -n ${sensors:-} ]]; then kill -TERM "$sensors" 2>/dev/null || true; fi
    wait || true
}
trap finish_session EXIT
trap 'exit 130' INT TERM HUP
bash scripts/start_robot.sh --log >"$dir/sensors.log" 2>&1 &
sensors=$!
BOX_SENSOR_PID=$sensors
if [[ $mode != --vision ]]; then
    env --default-signal=INT python3 -m grasp.planner >"$dir/moveit.log" 2>&1 &
    planner=$!
    export BOX_PLANNER_PID="$planner"
fi
# Первая сборка драйвера на G1 может занять больше 30 секунд.
while [[ ! -d "$dir/bag" ]]; do
    kill -0 "$sensors" || { cat "$dir/sensors.log"; exit 1; }
    sleep .5
done
python3 -u -m grasp "$mode" --out "$dir" "$@" \
    2> >(tee "$dir/errors.log" >&2) | tee "$dir/console.log"
