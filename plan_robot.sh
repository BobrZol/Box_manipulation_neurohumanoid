#!/usr/bin/env bash
# Расчёт подхода на G1 по уже публикуемым данным. Драйверы не запускаются.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
test -s grasp.local.json || { echo 'Нужна измеренная калибровка grasp.local.json'; exit 1; }
source robot_env.sh
dir="logs/plan-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$dir"
echo "Результаты $dir"
env --default-signal=INT python3 -m grasp.planner >"$dir/moveit.log" 2>&1 &
planner=$!
trap 'kill -INT "$planner" 2>/dev/null || true; wait "$planner" || true' EXIT
for attempt in {1..90}; do
    kill -0 "$planner" || exit 1
    if grep -q 'You can start planning now' "$dir/moveit.log"; then
        python3 -u -m grasp --mode plan --config grasp.local.json \
            2>"$dir/errors.log" | tee "$dir/events.jsonl"
        exit 0
    fi
    sleep 1
done
echo "Таймаут MoveIt. Проверьте $dir/moveit.log" >&2
exit 1
