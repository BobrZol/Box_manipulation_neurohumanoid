#!/usr/bin/env bash
# Для G1 с Humble, готовым ws_moveit2 и системными NumPy 1.26, OpenCV.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
test -f "$HOME/ws_moveit2/install/local_setup.bash"
bash scripts/fetch_model.sh "$@"
[[ -d build/planning/ompl-2.0.3.dist-info ]] || python3 -m pip install --target build/planning --no-deps ompl==2.0.3
[[ -d build/science/scipy ]] || python3 -m pip install --target build/science --no-deps scipy==1.13.1
[[ -d build/dynamics/cmeel.prefix ]] || python3 -m pip install --target build/dynamics pin==2.7.0 numpy==1.26.4
[[ -d build/vision/ultralytics ]] || python3 -m pip install --target build/vision --no-deps \
    torch==2.5.1 torchvision==0.20.1 ultralytics==8.4.251 \
    ultralytics-thop polars==1.31.0
source scripts/robot_env.sh
python3 -c 'from ompl import geometric; import grasp.session, pinocchio, torch, torchvision, ultralytics'
