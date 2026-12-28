#!/usr/bin/env bash
# Выполняется на G1. Без параметров открывает меню, Enter выбирает обзор.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ $# == 0 && -t 0 ]]; then
    echo "Enter — только обзор, plan — расчёт, execute — поэтапный запуск с приводами."
    read -r choice
    case "$choice" in
        ""|vision) set -- --vision ;;
        plan|execute)
            read -rp "Глубина корпуса в мм: " depth
            read -rp "Ширина в мм, Enter если видны обе стороны: " width
            read -rp "Максимальный размах в мм [650]: " span
            read -rp "Высота ладоней над столом в мм [85]: " height
            set -- "--$choice" --depth "$depth" --span "${span:-650}" --height "${height:-85}"
            if [[ -n $width ]]; then set -- "$@" --width "$width"; fi
            if [[ $choice == execute ]]; then
                read -rp "Индекс кнопки /joy, Enter для внешнего /box/deadman: " button
                if [[ -n $button ]]; then set -- "$@" --button "$button"; fi
            fi ;;
        *) echo "Неизвестный режим"; exit 2 ;;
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
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export BOX_LOG_DIR="$PWD/logs/robot-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$BOX_LOG_DIR"
dir="$BOX_LOG_DIR"
exec 8>build/box-session.lock
flock -n 8 || { echo "Сеанс уже открыт"; exit 1; }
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
fi
for attempt in {1..60}; do
    kill -0 "$sensors" || { cat "$dir/sensors.log"; exit 1; }
    if [[ -e "$dir/bag/metadata.yaml" || -d "$dir/bag" ]]; then break; fi
    sleep .5
done
test -d "$dir/bag" || { echo "Проверьте recorder.log"; exit 1; }
python3 -u -m grasp "$mode" --out "$dir" "$@" \
    2> >(tee "$dir/errors.log" >&2) | tee "$dir/console.log"
