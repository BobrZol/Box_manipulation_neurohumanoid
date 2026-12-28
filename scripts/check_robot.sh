#!/usr/bin/env bash
# Только расчёт в отдельном домене ROS. Без аппаратных узлов.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/robot_env.sh
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1
unset CYCLONEDDS_URI
folder=${1:?Передайте путь к завершённому сеансу logs/robot-...}
test -s "$folder/bag/metadata.yaml" || { echo "Запись ещё не закрыта"; exit 1; }
dir="$folder/check-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$dir"
echo "Отчёт $dir"
env --default-signal=INT python3 -m grasp.planner >"$dir/moveit.log" 2>&1 &
planner=$!
# Вход: нет. Выход: нет. Закрывает только собственный планировщик.
stop_planner() {
    kill -INT "$planner" 2>/dev/null || true
    wait "$planner" || true
}
trap stop_planner EXIT
python3 -m grasp.check_plan 2>&1 | tee "$dir/plan.log"
python3 -u -m grasp.inspect_bag "$folder" --samples "${SAMPLES:-10}" \
    2>"$dir/vision.log" | tee "$dir/frames.jsonl"
