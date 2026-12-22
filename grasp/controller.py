"""Состояния захвата. Единицы измерения — мм, Н, секунды."""

from dataclasses import dataclass, field
from math import isfinite


class Stop(RuntimeError):
    """Защёлкиваемый отказ. Продолжать прежнюю траекторию нельзя."""


@dataclass(frozen=True)
class Limits:
    # Силовые ограничения задаются по результатам калибровки конкретной коробки.
    preload_n: float
    max_normal_n: float
    max_load_n: float
    max_compression_mm: float
    clearance_mm: float = 35.
    search_speed: float = 6.
    squeeze_speed: float = 2.
    lift_speed: float = 12.
    probe_mm: float = 12.
    lift_mm: float = 40.
    slip_mm: float = 3.
    severe_mm: float = 6.
    hold_s: float = 3.
    timeout_s: float = 20.
    max_gap_s: float = 0.18

    def __post_init__(self):
        """
        Вход: self (Limits) — параметры захвата.
        Выход: None, при ошибке ValueError.
        Описание функции: исключает противоречивые ограничения движения.
        """
        if (not all(isfinite(v) and v > 0 for v in vars(self).values())
                or not self.preload_n < 0.8 * self.max_normal_n
                or not self.slip_mm < self.severe_mm < self.probe_mm <= self.lift_mm):
            raise ValueError("Неверные ограничения захвата")


@dataclass(frozen=True)
class Palm:
    contact: bool
    normal_n: float
    load_n: float
    height_mm: float
    inward_mm: float
    cop_shift: float = 0.  # Смещение центра давления в ячейках за окно наблюдений.


@dataclass(frozen=True)
class Sample:
    time_s: float
    left: Palm
    right: Palm
    box_mm: float  # Подъём корпуса относительно стола.


@dataclass
class Command:
    phase: str = "approach"
    inward_mm: list[float] = field(default_factory=lambda: [0., 0.])
    height_mm: float = 0.
    target_n: float = 0.
    attempt: int = 1


class Grasp:
    def __init__(self, limits: Limits):
        """
        Вход: limits (Limits) — ограничения эксперимента.
        Выход: None.
        Описание функции: начинает сближение из проверенной позы перед коробкой.
        """
        self.limits = limits
        self.cmd = Command(target_n=limits.preload_n)
        self.previous = None
        self.entered = 0.
        self.stable_since = None
        self.touch = [None, None]
        self.reference = 0.
        self.loss_since = None
        self.adjusted = False
        self.friction = None
        self.load = None
        self.slip = 0.
        self.last_slip = 0.
        self.retry = False
        self.success = False
        self.fault = None

    def change(self, phase: str, now: float) -> None:
        """
        Вход: phase (str) — следующее состояние, now (float) — время наблюдения.
        Выход: None.
        Описание функции: начинает новый этап и сбрасывает таймер подтверждения.
        """
        self.cmd.phase = phase
        self.entered = now
        self.stable_since = None
        self.loss_since = None
        self.adjusted = False

    def stable(self, condition: bool, now: float, seconds: float) -> bool:
        """
        Вход: condition (bool) — признак, now и seconds (float) — время и интервал.
        Выход: bool — сохраняется ли признак достаточно долго.
        Описание функции: отбрасывает одиночные всплески.
        """
        if not condition:
            self.stable_since = None
        elif self.stable_since is None:
            self.stable_since = now
        return self.stable_since is not None and now - self.stable_since >= seconds

    def step(self, sample: Sample) -> Command:
        """
        Вход: sample (Sample) — синхронный набор измерений.
        Выход: Command — текущие цели обеих рук. При отказе возбуждается Stop.
        Описание функции: блокирует дальнейшие движения после первой ошибки.
        """
        if self.fault:
            raise Stop(self.fault)
        try:
            self.advance(sample)
        except Stop as error:
            self.fault = str(error)
            self.cmd.phase = "fault"
            raise
        return self.cmd

    def advance(self, sample: Sample) -> None:
        """
        Вход: sample (Sample) — свежие данные ладоней и камеры.
        Выход: None.
        Описание функции: проверяет пределы и выполняет один шаг регулятора.
        """
        t, c, lim = sample.time_s, self.cmd, self.limits
        palms = (sample.left, sample.right)
        if not all(isfinite(x) for x in (t, sample.box_mm, *vars(sample.left).values(),
                                         *vars(sample.right).values())):
            raise Stop("invalid_sensor")
        if self.previous is None:
            self.entered = t
        dt = t - self.previous if self.previous is not None else 0.
        if self.previous is not None and not 0 < dt <= lim.max_gap_s:
            raise Stop("stale_sample")
        self.previous = t
        if t - self.entered > lim.timeout_s:
            raise Stop("phase_timeout")
        if any(p.normal_n >= lim.max_normal_n or p.normal_n < 0 for p in palms):
            raise Stop("pressure_limit")
        if sum(abs(p.load_n) for p in palms) >= lim.max_load_n:
            raise Stop("load_limit")
        if abs(sample.left.height_mm - sample.right.height_mm) > lim.severe_mm:
            raise Stop("uneven_hands")
        if c.phase == "done":
            return

        if c.phase == "release":
            if (abs(sample.box_mm) > lim.slip_mm
                    or sum(abs(p.load_n) for p in palms) >= lim.preload_n):
                raise Stop("box_not_supported")
            c.inward_mm = [max(0., x - lim.search_speed * dt) for x in c.inward_mm]
            if max(c.inward_mm) == 0 and all(not p.contact and abs(p.inward_mm) < 2 for p in palms):
                self.change("done", t)
            return

        if c.phase == "approach":
            if abs(sample.box_mm) > lim.slip_mm:
                raise Stop("box_moved")
            for i, palm in enumerate(palms):
                if palm.contact:
                    if self.touch[i] is None:
                        self.touch[i] = palm.inward_mm
                        c.inward_mm[i] = palm.inward_mm
                elif self.touch[i] is not None:
                    raise Stop("contact_lost")
                else:
                    c.inward_mm[i] += lim.search_speed * dt
                    if c.inward_mm[i] > lim.clearance_mm + lim.max_compression_mm / 2:
                        raise Stop("no_contact")
            if self.stable(all(p.contact for p in palms), t, 0.1):
                self.change("preload", t)
            return

        if not all(p.contact for p in palms):
            raise Stop("contact_lost")
        measured = sum(p.inward_mm for p in palms) - sum(self.touch)
        if measured >= lim.max_compression_mm:
            raise Stop("deformation_limit")

        height = (sample.left.height_mm + sample.right.height_mm) / 2
        self.last_slip = self.slip
        self.slip = height - self.reference - sample.box_mm
        if c.phase in ("probe", "lift", "hold"):
            self.monitor(sample, height)
        if c.phase != "lower":
            self.regulate(palms, dt)
        if c.phase == "preload":
            if abs(sample.box_mm) > lim.slip_mm:
                raise Stop("unsupported_preload")
            ready = all(abs(p.normal_n - c.target_n) <= 0.15 * c.target_n for p in palms)
            if self.stable(ready, t, 0.2):
                self.reference = height
                self.change("probe", t)
        elif c.phase in ("probe", "lift"):
            goal = lim.probe_mm if c.phase == "probe" else lim.lift_mm
            if self.loss_since is None and min(p.normal_n for p in palms) >= 0.8 * c.target_n:
                c.height_mm = min(goal, c.height_mm + lim.lift_speed * dt)
            reached = (abs(sample.box_mm - goal) < lim.slip_mm
                       and abs(height - self.reference - goal) < lim.slip_mm
                       and self.loss_since is None and c.height_mm >= goal)
            if self.stable(reached, t, 0.3):
                self.load = max(0., sample.left.load_n + sample.right.load_n)
                self.change("lift" if c.phase == "probe" else "hold", t)
        elif c.phase == "hold":
            stable = (self.loss_since is None and abs(self.slip) < lim.slip_mm
                      and abs(sample.box_mm - lim.lift_mm) < lim.slip_mm)
            if self.stable(stable, t, lim.hold_s):
                self.success = True
                self.change("lower", t)
        elif c.phase == "lower":
            c.height_mm = max(0., c.height_mm - lim.lift_speed * dt)
            seated = (c.height_mm == 0 and abs(height - self.reference) < lim.slip_mm
                      and abs(sample.box_mm) < lim.slip_mm
                      and sum(abs(p.load_n) for p in palms) < lim.preload_n)
            if self.stable(seated, t, 0.25):
                if self.retry:
                    c.attempt += 1
                    self.retry = False
                    self.change("preload", t)
                else:
                    self.change("release", t)

    def regulate(self, palms: tuple[Palm, Palm], dt: float) -> None:
        """
        Вход: palms (tuple[Palm, Palm]) — две стороны, dt (float) — время шага.
        Выход: None.
        Описание функции: корректирует прижим смещением рук с ограничением хода.
        """
        c, lim = self.cmd, self.limits
        for i, palm in enumerate(palms):
            error = (c.target_n - palm.normal_n) / c.target_n
            if abs(error) > 0.05:
                delta = max(-1., min(1., 2 * error)) * lim.squeeze_speed * dt
                c.inward_mm[i] = max(self.touch[i], c.inward_mm[i] + delta)
        if sum(c.inward_mm) - sum(self.touch) >= lim.max_compression_mm:
            raise Stop("command_compression_limit")

    def monitor(self, sample: Sample, height: float) -> None:
        """
        Вход: sample (Sample) — измерения, height (float) — средняя высота рук.
        Выход: None.
        Описание функции: оценивает трение при скольжении и ограничивает повтор.
        """
        lim, c = self.limits, self.cmd
        t, left, right = sample.time_s, sample.left, sample.right
        if self.slip < -lim.severe_mm:
            raise Stop("inconsistent_height")
        drift = max(left.cop_shift, right.cop_shift) > 1.
        if self.slip < lim.slip_mm * (0.75 if drift else 1.):
            self.loss_since = None
            self.adjusted = False
            return
        if self.loss_since is None:
            self.loss_since = t
        normal = left.normal_n + right.normal_n
        vertical = left.load_n + right.load_n
        if (self.slip > self.last_slip and vertical > 0 and normal > 0
                and min(left.load_n, right.load_n) >= 0):
            self.friction = vertical / normal
        severe = self.slip >= lim.severe_mm
        if not severe and t - self.loss_since < 0.10:
            return

        target = 1.20 * c.target_n
        if self.load and self.friction:
            target = max(target, 1.15 * self.load / (2 * self.friction))
        proposed = min(target, 1.35 * c.target_n, 0.8 * lim.max_normal_n)

        if severe or t - self.loss_since > 0.45 or proposed <= c.target_n:
            self.retry = c.attempt == 1 and proposed > c.target_n
            if self.retry:
                c.target_n = proposed
            c.height_mm = max(0., min(c.height_mm, height - self.reference))
            self.change("lower", t)
        elif not self.adjusted:
            # Одно изменение на эпизод. Не умножаем прижим на каждом кадре.
            c.target_n = proposed
            self.adjusted = True
