# Подключать из корня проекта на G1.
source /opt/ros/humble/setup.bash
source "$HOME/ws_moveit2/install/local_setup.bash"
source install/local_setup.bash
source "$HOME/unitree_ros2/setup.sh"
pin="$PWD/build/dynamics/cmeel.prefix"
export PYTHONPATH="$PWD/build/planning:$PWD/build/science:$PWD/build/vision:$pin/lib/python3.10/site-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$pin/lib:${LD_LIBRARY_PATH:-}"
export YOLO_CONFIG_DIR="$PWD/build/yolo"
export YOLO_AUTOINSTALL=false
