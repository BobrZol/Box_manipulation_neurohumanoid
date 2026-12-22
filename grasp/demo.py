"""Детерминированный стенд для проверки логики без ROS и железа."""

from dataclasses import asdict
from typing import Iterator

from .controller import Grasp, Limits, Palm, Sample, Stop


def demo(required_n: float, dt: float = 0.04) -> Iterator[dict]:
    """
    Вход: required_n (float) — требуемый прижим каждой стороны, dt (float) — период.
    Выход: Iterator[dict] — журнал состояний, измерений и команд.
    Описание функции: имитирует податливый картон и порог сухого трения без камеры.
    """
    limits = Limits(preload_n=5., max_normal_n=12., max_load_n=25.,
                    max_compression_mm=8., hold_s=1.)
    control = Grasp(limits)
    friction = 0.5
    stiffness = 2.5
    if not 0 < required_n <= 100:
        raise ValueError("Требуется положительная пороговая сила до 100 Н")
    for index in range(2000):
        current = control.cmd
        forces = [max(0., x - limits.clearance_mm) * stiffness for x in current.inward_mm]
        held = min(forces) >= required_n
        height = current.height_mm
        lift = height if held else 0.
        palms = []
        for inward, force in zip(current.inward_mm, forces):
            load = friction * min(force, required_n) if height > 0 else 0.
            palms.append(Palm(inward >= limits.clearance_mm, force, load, height, inward))
        sample = Sample(index * dt, *palms, lift)
        command = control.step(sample)
        yield {"sample": asdict(sample), "command": asdict(command), "slip_mm": control.slip,
               "mu_est": control.friction, "load_n": control.load, "success": control.success}
        if command.phase == "done":
            return
    raise Stop("simulation_timeout")
