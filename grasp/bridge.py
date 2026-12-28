"""Жизненный цикл аппаратного моста и физическое разрешение."""

from pathlib import Path
import subprocess
from time import monotonic, sleep

import yaml
from ament_index_python.packages import get_package_prefix
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool

from .controller import Stop


class Bridge:
    def __init__(self, api, args):
        """
        Вход: api (ArmsAPI), args (Namespace) — параметры аппаратного сеанса.
        Выход: None.
        Описание функции: отслеживает внешний допуск или кнопку физического геймпада.
        """
        self.api = api
        self.args = args
        profile = Path("limits.local.yaml")
        if not profile.is_file():
            raise Stop("Нет limits.local.yaml. Выполните bash deploy.sh и проверьте лимиты.")
        data = profile.read_bytes()
        settings = yaml.safe_load(data)["box_arms"]["ros__parameters"]
        if settings.get("enable_hardware") is not True:
            raise Stop("Приводы отключены в limits.local.yaml. Доступны vision и plan.")
        self.snapshot = args.out / "limits.yaml"
        self.snapshot.write_bytes(data)
        self.process = None
        self.released = False
        if args.button is not None:
            self.permit = api.create_publisher(Bool, "/box/deadman", 1)
            api.create_subscription(Joy, "/joy", self.button, qos_profile_sensor_data)

    def button(self, msg: Joy):
        """
        Вход: msg (Joy) — состояние физического геймпада.
        Выход: None.
        Описание функции: требует отпускания перед первым нажатием и свежих сообщений.
        """
        index = self.args.button
        valid = 0 <= index < len(msg.buttons)
        if valid and msg.buttons[index] == 0:
            self.released = True
        age = self.api.now_s() - msg.header.stamp.sec - msg.header.stamp.nanosec*1e-9
        held = valid and self.released and msg.buttons[index] == 1 and 0 <= age < .12
        self.permit.publish(Bool(data=bool(held)))

    def start(self):
        """
        Вход: self (Bridge) — подтверждённый запуск.
        Выход: None.
        Описание функции: требует единственный источник управления и ждёт физическую кнопку.
        """
        if self.api.count_publishers("/arm_sdk") or self.api.count_publishers("/box/arm_status"):
            raise Stop("arm_sdk_busy")
        binary = Path(get_package_prefix("box_bridge")) / "lib/box_bridge/box_arms"
        with (self.args.out / "arms.log").open("w") as log:
            self.process = subprocess.Popen(
                [str(binary), "--ros-args", "--params-file", str(self.snapshot)],
                stdout=log, stderr=log, start_new_session=True, stdin=subprocess.DEVNULL,
            )
        print("Удерживайте физическую кнопку разрешения до разгрузки рук.", flush=True)
        deadline = monotonic()+30
        while monotonic() < deadline:
            if self.process.poll() is not None or self.api.status[0] == "fault":
                raise Stop("check_arms_log")
            if (self.api.status[0] == "idle" and monotonic()-self.api.enabled < .1
                    and self.api.count_publishers("/box/deadman") == 1
                    and self.api.count_publishers("/arm_sdk") == 1):
                return
            sleep(.04)
        raise Stop("no_deadman")

    def finish(self, active: bool):
        """
        Вход: active (bool) — начата передача целей.
        Выход: None.
        Описание функции: после ошибки оставляет нагруженные руки под защитой watchdog.
        """
        if self.process is None or self.process.poll() is not None:
            return
        if active:
            print(f"Мост PID {self.process.pid} оставлен в режиме блокировки. "
                  "Поддержите груз перед передачей управления.", flush=True)
            return
        self.process.terminate()
        self.process.wait(timeout=4)
