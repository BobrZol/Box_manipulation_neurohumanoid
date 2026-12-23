#!/usr/bin/env bash
# Запускать на ноутбуке. Видео приходит через SSH, rosbag остаётся на G1.
set -eo pipefail
command -v ffplay >/dev/null || { echo "Для просмотра нужен ffplay" >&2; exit 1; }
ssh -T -S "$HOME/.ssh/g1-control" "${G1_HOST:-unitree@192.168.1.122}" '
    set -e
    cd ~/Box_manipulation_neurohumanoid
    {
        source /opt/ros/humble/setup.bash
        source install/setup.bash
        source .env.robot
    } >&2
    export RCUTILS_LOGGING_USE_STDOUT=0
    exec python3 -u -m grasp.stream
' | ffplay -hide_banner -loglevel error -fflags nobuffer -flags low_delay \
    -probesize 32 -analyzeduration 0 -f mjpeg -framerate 30 \
    -window_title "G1 RealSense | RGB-D recording" -autoexit -i pipe:0
