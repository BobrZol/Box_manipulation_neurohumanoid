#!/usr/bin/env bash
# На ноутбуке. Без аргументов только планирование. --log-only для наблюдения.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source "${BOX_VENV:-/home/sasha/Documents/venv}/bin/activate"
case "${1:-}" in
    "") mode=(--mode plan) ;;
    --execute) mode=(--mode robot --execute) ;;
    --log-only) mode=() ;;
    *) echo 'Допустимы --log-only или --execute' >&2; exit 2 ;;
esac
if (( ${#mode[@]} )); then
    test -s grasp.local.json || { echo 'Нужен grasp.local.json' >&2; exit 1; }
    bash fetch_model.sh
fi
dir="$PWD/logs/run-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$dir"
echo "Журнал $dir"
git rev-parse HEAD > "$dir/revision"
git submodule status >> "$dir/revision"
export ROS_LOG_DIR="$dir/ros"
topics=(/camera/down/image_raw /camera/down/camera_info /camera/down/depth/image_raw
        /lowstate /box/palms /box/mask /box/targets /arm_sdk /box/arm_status
        /box/deadman /box/stop /box/handover /camera/error /rosout /tf /tf_static)
env --default-signal=INT ros2 bag record --disable-keyboard-controls -s sqlite3 -o "$dir/bag" \
    --topics "${topics[@]}" >"$dir/recorder.log" 2>&1 &
recorder=$!
# Вход: нет. Выход: статус процесса. Закрывает базу и сохраняет метаданные rosbag.
finish_recording() {
    if kill -0 "$recorder" 2>/dev/null; then
        kill -INT "$recorder" 2>/dev/null || true
    fi
    wait "$recorder" || true
    [[ -s "$dir/bag/metadata.yaml" ]] || echo "Проверьте $dir/recorder.log" >&2
}
trap finish_recording EXIT
trap 'exit 130' INT TERM
sleep 2
kill -0 "$recorder" || { cat "$dir/recorder.log"; exit 1; }
if (( ${#mode[@]} == 0 )); then
    wait "$recorder"
else
    python -u -m grasp "${mode[@]}" --config grasp.local.json \
        2> >(tee "$dir/errors.log" >&2) | tee "$dir/events.jsonl"
fi
