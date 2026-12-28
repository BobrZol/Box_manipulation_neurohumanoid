"""Жизненный цикл аппаратного моста."""

from pathlib import Path
import subprocess
from time import monotonic, sleep

import yaml
from ament_index_python.packages import get_package_prefix

from .controller import Stop


def arm_service(api) -> bool:
    """
    Вход: api (Node) — граф ROS.
    Выход: bool — единственный издатель совпадает с участником сервиса рук G1.
    Описание функции: сверяет первые 12 байт DDS GID на трёх топиках.
    """
    writers = api.get_publishers_info_by_topic("/arm_sdk")
    if len(writers) != 1 or writers[0].node_name != "_CREATED_BY_BARE_DDS_APP_":
        return False
    prefix = bytes(writers[0].endpoint_gid[:12])
    return any(prefix) and all(
        any(bytes(peer.endpoint_gid[:12]) == prefix
            for peer in api.get_publishers_info_by_topic(topic))
        for topic in ("/api/arm/response", "/arm/action/state")
    )


class Bridge:
    def __init__(self, api, args):
        """
        Вход: api (ArmsAPI), args (Namespace) — параметры аппаратного сеанса.
        Выход: None.
        Описание функции: сохраняет профиль приводов для подтверждённого этапа.
        """
        self.api = api
        self.args = args
        data = self.profile()
        self.spread_only = self.only_spread(data)
        profile = yaml.safe_load(data)["box_arms"]["ros__parameters"]
        self.torque_limits = list(profile["torque_limit_nm"]) * 2
        self.speed = float(profile["speed_rad_s"])
        self.tracking = float(profile["tracking_rad"])
        self.snapshot = args.out / "limits.yaml"
        self.snapshot.write_bytes(data)
        self.process = None

    @staticmethod
    def only_spread(data: bytes) -> bool:
        """
        Вход: data (bytes) — содержимое профиля G1.
        Выход: bool — разрешено только разведение.
        Описание функции: определяет последний разрешённый этап до планирования.
        """
        params = yaml.safe_load(data)["box_arms"]["ros__parameters"]
        return params.get("spread_only", True) is not False

    @staticmethod
    def profile() -> bytes:
        """
        Вход: нет.
        Выход: bytes — локальная конфигурация с разрешением на работу.
        Описание функции: проверяет допуск без запуска моста и публикации команд.
        """
        profile = Path("limits.local.yaml")
        if not profile.is_file():
            raise Stop("Нет limits.local.yaml. Выполните bash deploy.sh и проверьте лимиты.")
        data = profile.read_bytes()
        settings = yaml.safe_load(data)["box_arms"]["ros__parameters"]
        if settings.get("enable_hardware") is not True:
            raise Stop("Приводы отключены в limits.local.yaml. Доступны vision и plan.")
        return data

    def start(self):
        """
        Вход: self (Bridge) — подтверждённый запуск.
        Выход: None.
        Описание функции: проверяет единственность управления и готовность моста.
        """
        service = arm_service(self.api)
        if (self.api.count_publishers("/arm_sdk") != int(service)
                or self.api.count_publishers("/box/arm_status")):
            raise Stop("arm_sdk_busy")
        binary = Path(get_package_prefix("box_bridge")) / "lib/box_bridge/box_arms"
        with (self.args.out / "arms.log").open("w") as log:
            self.process = subprocess.Popen(
                [str(binary), "--ros-args", "--params-file", str(self.snapshot)],
                stdout=log, stderr=log, start_new_session=True, stdin=subprocess.DEVNULL,
            )
        ready_after = monotonic() + 2.
        deadline = monotonic()+30
        while monotonic() < deadline:
            if self.process.poll() is not None or self.api.status[0] == "fault":
                raise Stop("check_arms_log")
            mode, stamp = self.api.status
            if (mode == "idle" and monotonic() - stamp < .15
                    and self.api.count_publishers("/box/arm_status") == 1
                    and monotonic() >= ready_after
                    and self.api.count_publishers("/arm_sdk") == 1 + int(service)):
                return
            sleep(.04)
        raise Stop("arm_bridge_not_ready")

    def finish(self, active: bool, phase: str = "unknown"):
        """
        Вход: active (bool) — начата передача целей, phase (str) — этап сеанса.
        Выход: None.
        Описание функции: после ошибки оставляет нагруженные руки под защитой watchdog.
        """
        if self.process is None:
            return
        path = self.args.out / "arms.log"
        print(f"Журнал моста — {path}", flush=True)
        try:
            with path.open(errors="replace") as log:
                for line in log:
                    if "ARM_FAULT" in line:
                        print(line[line.index("ARM_FAULT"):].strip(), flush=True)
                        break
        except OSError as exc:
            print(f"Не удалось прочитать журнал моста — {exc}", flush=True)
        if self.process.poll() is not None:
            return
        if active:
            print(f"Мост PID {self.process.pid} остаётся запущенным. "
                  "Проверьте статус перед передачей управления.", flush=True)
            if phase in {"probe", "lift", "carry", "return"}:
                print("Если коробка поднята, обеспечьте ей опору.", flush=True)
            return
        self.process.terminate()
        self.process.wait(timeout=4)
