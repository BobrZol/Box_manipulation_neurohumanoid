"""Последовательная работа G1. Единицы расстояний — мм, времени — секунды."""

import json
import os
import select
import sys
import termios
from time import monotonic, sleep

import cv2
import numpy as np
from sensor_msgs.msg import Image

from supportframe.geometry import Rejected
from supportframe.records import Segmenter, DEFAULT_WEIGHTS, G1_RED_GAIN, rear_strip
from .controller import Skin, Stop, correction
from .bridge import Bridge, arm_service
from .clearance import Clearance, POSITION_MM, palm_trim
from .display import draw, Viewer, save_masks
from .moveit import MoveIt, ServiceUnavailable
from .robot import BODY, JOINTS, Dynamics, Layout, URDF
from .sensing import Tracker, observe
from .ros_io import PAIR_SKEW_S, SAMPLE_AGE_S


def advance_pair(start, end, measured, torque, limits, speed, dt, tracking):
    """
    Вход: start, end, measured (ndarray) — уставка, цель и углы в рад,
    torque (ndarray), limits (list) — моменты и пределы в Н·м,
    speed (float) — предел скорости в рад/с, dt (float) — шаг в секундах.
    tracking (float) — допустимое отставание из профиля моста, рад.
    Выход: ndarray — следующая парная уставка.
    Описание функции: синхронно снижает темп при нагрузке или отставании запястий.
    """
    delta = end - start
    distance = float(np.max(np.abs(delta)))
    if distance == 0:
        return end.copy()
    load = float(np.max(np.abs(torque) / limits))
    # Не тормозим всю пару из-за неподвижного запястья. Учитываем только
    # отставание в направлении следующего шага. Жёсткий предел проверяет мост.
    lag = float(np.max((start - measured) * np.sign(delta)))
    reserve = max(0., tracking - lag)
    scale = np.clip(min((1. - load) / .30, reserve / (tracking / 2)), .10, 1.)
    step = min(.007, speed * dt * scale, reserve)
    return start + delta * min(1., step / distance)


class Session:
    def __init__(self, api, args):
        """
        Вход: api (ArmsAPI) — ROS, args (Namespace) — настройки запуска.
        Выход: None.
        Описание функции: создаёт общий контур всех стадий и журнал команд.
        """
        self.api, self.args = api, args
        self.dyn = Dynamics(URDF)
        self.move = MoveIt(api)
        self.detector = Segmenter(DEFAULT_WEIGHTS, args.conf, "cpu", G1_RED_GAIN)
        self.publisher = api.create_publisher(Image, "/box/mask", 1)
        self.phase = "vision"
        self.target = args.signal
        self.z = 0.
        self.log = (args.out / "control.jsonl").open("w", buffering=1)
        self.last_scan = -1.
        self.images = args.out / "segmentation"
        print(f"Маски YOLO: {self.images.resolve()}", flush=True)
        self.active = False
        self.sensors = int(os.environ.get("BOX_SENSOR_PID", "0"))
        self.bridge = None

    def event(self, **fields):
        """
        Вход: fields (dict) — измерения или смена стадии.
        Выход: None.
        Описание функции: пишет JSONL по времени ROS.
        """
        row = dict(t=self.api.now_s(), phase=self.phase, **fields)
        self.log.write(json.dumps(row, allow_nan=False) + "\n")
        if "q" not in fields and "blocked" not in fields:
            print(row, flush=True)

    def capture(self):
        """
        Вход: self (Session) — камера и сегментатор.
        Выход: Scene — согласованная с FK пара плоскостей.
        Описание функции: записывает исходник, маску, панель и численные оси.
        """
        deadline = monotonic() + 5.
        while True:
            try:
                frame = self.api.camera.get_frame(max(.01, deadline - monotonic()))
                break
            except Stop as exc:
                if str(exc) != "stale_camera" or monotonic() >= deadline:
                    raise
        self.detector.scores = []
        self.detector.masks = None
        self.detector.decision = "not_run"
        try:
            joints = self.api.joints(frame.time_s)
            mask, score = self.detector.predict(frame.bgr, frame.depth_mm)
            scene = self.measure(frame, joints, mask, score)
            # Глубина дальней полосы влияет только на допуск к контакту.
            for part in self.detector.masks:
                if part.any() and rear_strip(part, mask & ~part, frame.depth_mm):
                    scene.obstacle_mask = mask
                    break
        except (Rejected, Stop) as exc:
            image = save_masks(self.images, frame, self.detector, str(exc))
            self.show(image, frame.time_s)
            raise
        save_masks(self.images, frame, self.detector)
        self.event(selection=self.detector.decision, scores=self.detector.scores,
                   red_gain=self.detector.red_gain)
        self.event(**scene.report())
        self.show(draw(scene), frame.time_s)
        return scene

    def measure_scene(self):
        """
        Вход: self (Session) — сеанс до начала движения.
        Выход: Scene — геометрия одного нового RGB-D кадра.
        Описание функции: при разовом сбое зрения берёт следующий кадр без участия оператора.
        """
        try:
            return self.capture()
        except (Stop, Rejected) as exc:
            if self.active or str(exc) not in {
                "bad_normal", "weak_plane", "narrow_plane", "no_wall", "no_table",
                "few_depth_points", "few_wall_points", "no_box_depth", "no_box",
                "stale_camera", "joint_camera_skew", "camera_timeout",
            }:
                raise
            self.event(rejected=str(exc), retry="next_frame")
            return self.capture()

    def preflight(self) -> list[str]:
        """
        Вход: self (Session) — клиент ROS с готовым планом.
        Выход: list[str] — причины запрета реального движения.
        Описание функции: проверяет допуск, владельца рук и текущие измерения.
        """
        issues = []
        try:
            Bridge.profile()
        except Stop as exc:
            issues.append(str(exc))
        if self.api.count_publishers("/box/arm_status"):
            issues.append("Уже работает мост управления руками.")
        elif self.api.count_publishers("/arm_sdk") and not arm_service(self.api):
            issues.append("На /arm_sdk зарегистрирован другой издатель. Его активность неизвестна.")
        try:
            self.api.get_state()
        except Stop as exc:
            issues.append(f"Обратная связь — {exc}")
        return issues

    def measure(self, frame, joints, mask, score):
        """
        Вход: frame (Frame), joints, mask (ndarray), score (float) — данные кадра.
        Выход: Scene — геометрия коробки и стола.
        Описание функции: публикует выбранную маску и восстанавливает плоскости.
        """
        self.dyn.update(joints)
        pose = self.dyn.camera()
        msg = Image(height=mask.shape[0], width=mask.shape[1], step=mask.shape[1],
                    encoding="mono8", data=(mask.astype(np.uint8)*255).tobytes())
        msg.header.frame_id = "camera_down_optical_frame"
        msg.header.stamp.sec = int(frame.time_s)
        msg.header.stamp.nanosec = int((frame.time_s-int(frame.time_s))*1e9)
        self.publisher.publish(msg)
        frame.mask = mask
        return observe(frame, pose, mask, score)

    def show(self, image: np.ndarray, stamp: float):
        """
        Вход: image (ndarray) — панель BGR, stamp (float) — время кадра.
        Выход: None.
        Описание функции: сохраняет кадр и обновляет браузер.
        """
        ok, jpg = cv2.imencode(".jpg", image)
        if not ok:
            raise Stop("jpeg")
        Viewer.jpeg = jpg.tobytes()
        (self.args.out / f"{stamp:.6f}.jpg").write_bytes(Viewer.jpeg)

    def vision(self):
        """
        Вход: self (Session) — наблюдатель без команд.
        Выход: None.
        Описание функции: обновляет панель и явно показывает причины отказа.
        """
        while True:
            try:
                self.capture()
            except (Rejected, Stop) as exc:
                self.event(rejected=str(exc))
                if self.args.once:
                    raise
            if self.args.once:
                return

    def prepare(self):
        """
        Вход: self (Session) — конфигурация подхода.
        Выход: list — полная траектория до разведённых ладоней.
        Описание функции: ищет наибольший доступный размах в заданном диапазоне.
        """
        for client in (self.move.valid, self.move.ik, self.move.scene):
            if not client.wait_for_service():
                raise Stop(client.srv_name)
        self.scene = self.measure_scene()
        print("Оси G1. Стол, передняя грань, сведение рук:")
        for axis in (self.scene.up, self.scene.front, self.scene.side):
            print(np.round(axis, 4))
        self.planned_scene = self.scene
        self.layout = Layout(self.scene, self.args)
        self.contact_visible = (
            self.layout.contact_issue is None and self.scene.obstacle_mask is None
        )
        # Этап 3 не должен ограничивать план разведения в профиле spread_only.
        plan_contact = self.contact_visible and self.args.depth is not None
        if plan_contact and self.args.execute:
            try:
                plan_contact = not Bridge.only_spread(Bridge.profile())
            except Stop:
                # Без допуска режим просмотра и расчёт разведения остаются доступны.
                plan_contact = False
        self.start = self.api.joints(self.api.now_s())
        self.move.obstacles(self.layout, contact=False)
        self.move.check(self.start, timeout=None)
        return self.find_path(plan_contact)

    def candidates(self):
        """
        Вход: self (Session) — габариты, предел размаха и заданная высота.
        Выход: итератор кортежей (float, float, float) — размах, отступ, высота в мм.
        Описание функции: перебирает позы от широких к узким в пределах рабочего диапазона.
        """
        minimum = self.layout.width + 60 if self.layout.width is not None else 180.
        self.move.configure_guard(self.dyn)
        guard = self.move.guard
        base = self.args.height
        if isinstance(guard, Clearance):
            top = self.layout.table_center @ self.layout.up + self.layout.table_size[2] / 2
            base = max(base, int(np.ceil(top - self.scene.level + guard.drop + guard.reserve)))
        heights = list(range(base, 201, 20))
        if base < 200 and heights[-1] != 200:
            heights.append(200)
        for span in np.append(np.arange(self.args.span, minimum, -20.), minimum):
            for height in heights:
                for offset in (150., 110., 70., 190.):
                    yield float(span), offset, height

    def find_path(self, plan_contact: bool) -> list:
        """
        Вход: plan_contact (bool) — требуется ли подвод к боковым граням.
        Выход: list — проверенный путь от измеренной позы.
        Описание функции: ищет первую допустимую комбинацию с проверкой всего пути.
        """
        spread_path = None
        for span, offset, height in self.candidates():
            self.layout.set_spread(offset, height)
            variant = dict(span_mm=span, offset_mm=offset, height_mm=height, ik="optimized")
            self.gaps = np.full(2, span/2)
            try:
                goals = self.layout.spread_targets(self.gaps)
                path = self.move.approach(self.start, goals, model=self.dyn)
                variant["path_metrics"] = self.move.path_metrics
                split = len(path)
                if spread_path is None:
                    spread_path = path.copy(), self.gaps.copy(), goals, variant
                retreat = 0.
                if plan_contact:
                    retreat = self.args.depth / 2 + offset
                # До подвода вернуть ладони на высоту хвата перед коробкой.
                dz = height - self.args.height
                points = [(v, retreat) for v in np.linspace(dz, 0, int(abs(dz)/4)+1)[1:]] if plan_contact else []
                points.extend((0., r) for r in np.linspace(retreat, 0, int(np.ceil(retreat/4))+1)[1:])
                for z, r in points:
                    end = self.move.solve(path[-1], self.layout.targets(self.gaps, z, r), timeout=None)
                    delta = np.max(abs(end - path[-1]))
                    if delta > .12:
                        raise Stop("discontinuous_approach")
                    steps = max(1, int(np.ceil(delta/.012)))
                    for q in np.linspace(path[-1], end, steps+1)[1:-1]:
                        self.move.check(q, timeout=None)
                        path.append(q)
                    # Конечную точку уже проверил MoveIt.solve.
                    path.append(end)
            except ServiceUnavailable as exc:
                self.event(**variant, service_error=str(exc))
                raise
            except Stop as exc:
                self.event(**variant, unavailable=str(exc))
                continue
            break
        else:
            if spread_path is None:
                raise Stop("no_reachable_span")
            # Не планируем касание по частично рассчитанной траектории.
            path, self.gaps, goals, variant = spread_path
            self.layout.set_spread(variant["offset_mm"], variant["height_mm"])
            split = len(path)
            self.contact_visible = False
            print("До касания путь не найден. Сохранён проверенный путь разведения.")
        self.split = split
        self.event(spread_points=split, **variant,
                   wrist_roll_rad=path[split-1][[19, 26]].tolist(),
                   spread_center_mm=self.layout.spread_center.tolist(), points=len(path),
                   width_mm=self.layout.width, goals_mm=[(1000*p).tolist() for p, _ in goals])
        np.save(self.args.out / "approach.npy", path)
        return path

    def sample(self):
        """
        Вход: self (Session) — текущий этап управления.
        Выход: q, контакт, S (ndarray), шаг (float, с).
        Описание функции: при подводе удерживает цель до согласованного скана.
        """
        paused = None
        self.pause_s = 0.
        while True:
            q, contact, signal, dt, skew = self.read_scan()
            if self.phase == "spread" or skew <= PAIR_SKEW_S:
                if paused is not None:
                    self.pause_s = monotonic() - paused
                    self.event(sync_resumed_s=self.pause_s)
                    dt = 0.
                return q, contact, signal, dt

            if self.phase not in ("approach", "close"):
                raise Stop("sensor_skew")
            if self.phase == "approach" and contact.any():
                raise Stop("early_contact")
            self.api.send(self.goal, self.dyn.update(q))
            if paused is None:
                paused = monotonic()
                self.event(sync_wait_ms=round(skew * 1000, 1))

    def read_scan(self):
        """
        Вход: self (Session) — датчики и допуск.
        Выход: tuple — q, контакт, S, шаг времени и рассинхрон в секундах.
        Описание функции: принимает только новый скан, проверяет перегрузку и положение.
        """
        if self.sensors:
            os.kill(self.sensors, 0)
        # Пока нет свежей пары, не выдаём следующую цель. Мост следит за потоком целей.
        deadline = monotonic() + .25
        while True:
            self.api.guard()
            if self.api.pads:
                t = self.api.pads[-1][0]
                if t > self.last_scan and 0 <= self.api.now_s() - t < SAMPLE_AGE_S:
                    break
            if monotonic() >= deadline:
                raise Stop("no_new_scan")
            sleep(.002)
        q, _, self.measured_tau, raw, t, skew = self.api.get_state(
            pair=self.phase != "spread"
        )
        dt = min(t-self.last_scan, .06)
        self.last_scan = t
        contact, signal = self.skin.read(raw)
        if np.any(signal >= self.args.cap):
            self.event(overload=signal.tolist())
            raise Stop("S_limit")
        if self.phase != "carry" and np.max(abs(q[:15]-self.start[:15])) > .04:
            index = int(np.argmax(abs(q[:15] - self.start[:15])))
            self.event(joint=BODY[index], q=q.tolist(), scan=t, contact=contact.tolist())
            raise Stop(f"base_moved joint={BODY[index]} "
                       f"delta_rad={q[index]-self.start[index]:.5f} limit_rad=0.04")
        geometry = {}
        if self.active and self.phase in ("spread", "approach", "close"):
            self.dyn.update(q)
            distances = self.move.guard.distances(self.dyn, self.move.layout)
            nearest = int(distances.argmin())
            self.gap_mm = float(distances[nearest])
            geometry = dict(palms_mm=self.dyn.palms().tolist(), gap_mm=self.gap_mm,
                            nearest=self.move.guard.names[nearest])
            if not np.isfinite(self.gap_mm) or self.gap_mm <= 0:
                self.event(**geometry)
                raise Stop("table_clearance")
        self.event(**geometry, tau_nm=self.measured_tau.tolist(), q=q.tolist(),
                   goal=self.goal[15:].tolist(), scan=t, S=signal.tolist(),
                   contact=contact.tolist(), target=self.target, z=self.z, gaps=self.gaps.tolist())
        return q, contact, signal, dt, skew

    def verify_scene(self, path: list):
        """
        Вход: path (list) — подтверждённые точки разведения.
        Выход: None. При смещении сцены прерывает выполнение.
        Описание функции: сравнивает новый кадр с исходным планом после паузы.
        """
        current_scene = self.measure_scene()
        current = Layout(current_scene, self.args)
        current.set_spread(self.layout.offset, self.layout.spread_height)
        if (self.planned_scene.up @ current_scene.up < .998 or
                abs(self.planned_scene.level - current_scene.level) > 10 or
                current.side @ self.layout.side < .998):
            raise Stop("scene_changed")
        shift = current.spread_center - self.layout.spread_center
        if current.width is None or self.layout.width is None:
            # У обрезка нет измеренного бокового центра. Проверяем весь путь
            # с новой геометрией, не выдавая новую цель без подтверждения.
            if abs(shift @ current_scene.front) > 10:
                raise Stop("scene_changed")
            self.contact_visible = False
        elif np.linalg.norm(shift) > 10 or abs(current.width-self.layout.width) > 12:
            raise Stop("scene_changed")
        # Повторный снимок может изменить границу стола даже при известной ширине.
        self.move.obstacles(current, contact=False)
        minimum = float("inf")
        for waypoint in path:
            self.move.check(waypoint, timeout=None)
            gap = self.move.guard.gap(self.dyn, current, waypoint)
            minimum = min(minimum, gap)
            if not gap >= POSITION_MM:
                raise Stop("table_clearance")
        self.event(rechecked_spread=len(path), min_gap_mm=minimum)
        self.contact_visible = (self.contact_visible and current_scene.obstacle_mask is None
                                and current.contact_issue is None)
        self.scene = current_scene

    def check_start_pose(self, q: np.ndarray) -> None:
        """
        Вход: q (ndarray) — 29 измеренных углов G1 в радианах.
        Выход: None. При отклонении сообщает сустав и предел.
        Описание функции: проверяет позу корпуса и рук относительно начала пути.
        """
        delta = np.abs(q - self.start)
        for names, errors, limit in ((BODY, delta[:15], .04), (JOINTS, delta[15:], .018)):
            i = int(np.argmax(errors))
            if not np.isfinite(errors[i]) or errors[i] > limit:
                raise Stop(f"pose_changed joint={names[i]} delta_rad={errors[i]:.5f} "
                           f"limit_rad={limit}")

    def collect_baseline(self) -> np.ndarray:
        """
        Вход: self (Session) — сеанс с раскрытыми кистями.
        Выход: ndarray — парные сканы после стабилизации пальцев.
        Описание функции: ждёт достаточную выборку вместо проверки в фиксированный момент.
        """
        sleep(.4)
        start = self.api.now_s()
        deadline = monotonic() + 1.4
        while True:
            self.api.guard()
            with self.api.lock:
                samples = [pad for stamp, pad in self.api.pads if stamp >= start]
            if len(samples) >= Skin.MIN_SAMPLES:
                return np.stack(samples)
            if monotonic() >= deadline:
                if self.sensors:
                    os.kill(self.sensors, 0)
                if not samples:
                    raise Stop("нет новых сканов обеих кистей")
                deadline = monotonic() + 1.4
                with self.api.lock:
                    last = self.api.pads[-1][0]
                if self.api.now_s() - last >= SAMPLE_AGE_S:
                    raise Stop("потерян поток кистей при измерении фона")
            sleep(.01)

    def spread(self, path: list):
        """
        Вход: path (list) — проверенный путь.
        Выход: None.
        Описание функции: раскрывает кисти, измеряет фон и выполняет плавный подход.
        """
        self.phase = "spread"
        self.check_start_pose(self.api.get_state()[0])
        self.api.guard()
        if self.api.status[0] != "idle":
            raise Stop("bridge_busy")
        # POS_SET=0 — раскрытие RH56DFTP.
        self.api.open_hands(lambda: self.verify_scene(path))
        raw = self.collect_baseline()
        self.skin = Skin(raw, self.args.tau, self.args.k)
        if np.any(self.skin.noise >= self.target * .6):
            # Сумма S применяется при сжатии. Контакт по ячейкам проверяет Skin.
            self.contact_visible = False
            self.event(contact_disabled="baseline_noise", noise=self.skin.noise.tolist())
        np.save(self.args.out / "baseline.npy", raw)
        self.verify_scene(path)
        self.gap_mm = POSITION_MM
        self.goal = self.start.copy()
        deadline = monotonic()+4
        while self.api.status[0] != "active":
            q, touch, _, _ = self.sample()
            if touch.any():
                raise Stop(f"arming_contact sides={touch.tolist()}")
            self.check_start_pose(q)
            if monotonic() > deadline:
                raise Stop(f"arming_timeout mode={self.api.status[0]}")
            self.api.send(self.goal, self.dyn.update(q))
            self.active = True
        self.check_start_pose(self.api.get_state()[0])
        self.follow(path[1:])
        self.wait_at_target(spread=True)

    def wait_at_target(self, spread: bool):
        """
        Вход: spread (bool) — проверять разведение или подвод к бокам.
        Выход: None. При отклонении или контакте блокирует переход.
        Описание функции: проверяет по энкодерам, что обе ладони дошли до цели.
        """
        goals = (self.layout.spread_targets(self.gaps) if spread
                 else self.layout.targets(self.gaps, 0.))
        expected = 1000 * np.array([g[0] for g in goals])
        deadline = monotonic() + 2
        stable = 0
        nominal = self.goal.copy()
        while monotonic() < deadline:
            q, touch, _, dt = self.sample()
            deadline += self.pause_s
            if touch.any():
                raise Stop("early_contact")
            gravity = self.dyn.update(q)
            error = np.linalg.norm(self.dyn.palms() - expected, axis=1)
            if spread and self.bridge.spread_only and error.max() > POSITION_MM:
                self.correct_spread(q, expected, nominal, dt)
            self.api.send(self.goal, gravity)
            stable = stable + 1 if error.max() <= POSITION_MM else 0
            if stable >= 3:
                return
        raise Stop(f"approach_incomplete error_mm={error.round(1).tolist()}")

    def correct_spread(self, q: np.ndarray, expected: np.ndarray,
                       nominal: np.ndarray, dt: float) -> None:
        """
        Вход: q (ndarray) — измеренная поза, expected (ndarray) — цель в мм,
        nominal (ndarray) — конец пути, dt (float) — шаг в секундах.
        Выход: None.
        Описание функции: ограничивает коррекцию по FK и проверяет её перед публикацией.
        """
        if dt <= 0 or self.gap_mm < POSITION_MM:
            return
        limit = min(.007, dt * self.bridge.speed)
        delta = palm_trim(self.dyn, q, expected, limit)
        candidate = self.goal.copy()
        candidate[15:] += delta
        if (abs(candidate[15:] - nominal[15:]).max() >= self.bridge.tracking
                or abs(candidate[15:] - q[15:]).max() >= self.bridge.tracking):
            return
        proposed = q.copy()
        proposed[15:] += delta
        for pose in (proposed, candidate):
            if (np.any(pose < self.dyn.model.lowerPositionLimit[self.dyn.iq])
                    or np.any(pose > self.dyn.model.upperPositionLimit[self.dyn.iq])):
                return
            gap = self.move.guard.gap(self.dyn, self.move.layout, pose)
            if not gap >= POSITION_MM:
                return
            if np.any(abs(self.dyn.gravity) >= self.bridge.torque_limits):
                return
            self.move.check(pose)
        if np.linalg.norm(self.dyn.palms() - expected, axis=1).max() > POSITION_MM:
            return
        self.goal = candidate
        self.event(trim_rad=delta.tolist(), gap_mm=self.gap_mm)


    def follow(self, points: list):
        """
        Вход: points (list) — очередной участок проверенной траектории суставов.
        Выход: None.
        Описание функции: исполняет только подтверждённый участок с контролем контакта.
        """
        for end in points:
            while np.max(np.abs(end[15:] - self.goal[15:])) > 1e-9:
                q, touch, _, dt = self.sample()
                if touch.any():
                    raise Stop("early_contact")
                command = self.goal.copy()
                command[15:] = advance_pair(
                    self.goal[15:], end[15:], q[15:], self.measured_tau,
                    self.bridge.torque_limits, self.bridge.speed,
                    dt * min(1., self.gap_mm / POSITION_MM), self.bridge.tracking,
                )
                # Следующий шаг с текущим отклонением суставов от уставки.
                predicted = q.copy()
                predicted[15:] += command[15:] - self.goal[15:]
                gap = self.move.guard.gap(self.dyn, self.move.layout, predicted)
                if not gap > 0:
                    self.event(predicted_gap_mm=gap, gap_mm=self.gap_mm)
                    raise Stop("table_clearance")
                self.goal = command
                self.api.send(command, self.dyn.update(q))

    def step(self, q: np.ndarray, delta: np.ndarray, dz: float = 0.):
        """
        Вход: q (ndarray) — энкодеры, delta (ndarray) — сведение, dz (float) — подъём, мм.
        Выход: None.
        Описание функции: проверяет ход, IK и скачки до отправки пары целей.
        """
        self.gaps -= delta
        self.z += dz
        if np.any(self.gaps < self.layout.width/2 - 10) or np.any(self.gaps > self.args.span/2+1):
            raise Stop("search_limit")
        if hasattr(self, "at_contact") and np.any(abs(self.gaps-self.at_contact) > 6):
            raise Stop("compression_limit")
        if delta.any() or dz:
            seed = self.goal.copy()
            seed[:15] = q[:15]
            goal = self.move.solve(seed, self.layout.targets(self.gaps, self.z))
            if np.max(abs(goal[15:]-self.goal[15:])) > .025:
                raise Stop("ik_jump")
            self.goal = goal
        self.api.send(self.goal, self.dyn.update(q))

    def close(self):
        """
        Вход: self (Session) — разведённые руки.
        Выход: None.
        Описание функции: останавливает каждую ладонь независимо, ждёт три парных скана.
        """
        self.wait_at_target(spread=False)
        self.phase = "close"
        self.move.obstacles(self.layout, contact=True)
        deadline = monotonic()+self.args.span/10+5
        count = 0
        while monotonic() < deadline:
            q, contact, _, dt = self.sample()
            deadline += self.pause_s
            self.step(q, (~contact).astype(float)*6*dt)
            count = count+1 if contact.all() else 0
            if count >= 3:
                self.at_contact = self.gaps.copy()
                self.event(contact_mm=self.gaps.tolist())
                return
        raise Stop("contact_timeout")

    def regulate(self, dz: float = 0.):
        """
        Вход: dz (float) — желаемое изменение высоты, мм.
        Выход: tuple — две суммы и текущий контакт.
        Описание функции: поддерживает S на обеих кистях с ограничением скорости подъёма.
        """
        q, contact, signal, dt = self.sample()
        if not contact.all():
            raise Stop("contact_lost")
        self.step(q, correction(signal, self.target, dt), np.clip(dz, -12*dt, 12*dt))
        return signal, contact

    def squeeze(self):
        """
        Вход: self (Session) — контакт обеих рук.
        Выход: None.
        Описание функции: ждёт стабилизации отклика обеих кистей в пределах 15%.
        """
        self.phase = "squeeze"
        deadline = monotonic()+8
        count = 0
        while monotonic() < deadline:
            signal, _ = self.regulate()
            count = count+1 if np.max(abs(signal-self.target)) <= .15*self.target else 0
            if count >= 4:
                return
        raise Stop("squeeze_timeout")

    def lift(self):
        """
        Вход: self (Session) — контакт, целевой отклик и предел попыток.
        Выход: None.
        Описание функции: сверяет LK с измеренной FK и при проскальзывании возвращает руки.
        """
        for attempt in range(1, self.args.attempts+1):
            self.squeeze()
            frame = self.api.camera.get_frame()
            self.dyn.update(self.api.joints(frame.time_s))
            start = self.dyn.palms() @ self.scene.up
            tracker = Tracker(self.scene, frame, self.dyn.camera())
            self.phase = "probe"
            settled = 0
            deadline = monotonic()+self.args.lift/6+6
            passed = False
            while monotonic() < deadline:
                height = self.args.lift if passed else self.args.probe
                self.regulate(height-self.z)
                frame = self.api.camera.get_frame(.1)
                self.dyn.update(self.api.joints(frame.time_s))
                hand = self.dyn.palms() @ self.scene.up - start
                box = tracker.track(frame, self.dyn.camera())
                mismatch = float(np.max(abs(hand-box)))
                self.event(attempt=attempt, time_s=frame.time_s, box_mm=box,
                           hands_mm=hand.tolist(), error_mm=mismatch)
                if abs(hand[0]-hand[1]) > self.args.epsilon:
                    raise Stop("uneven_lift")
                if mismatch >= self.args.epsilon:
                    break
                reached = min(hand) >= height-self.args.epsilon and box >= height-self.args.epsilon
                settled = settled+1 if reached and self.z >= height-.01 else 0
                if settled >= 3:
                    if passed:
                        self.phase = "carry"
                        self.event(holding=self.target)
                        return
                    self.phase, passed, settled = "lift", True, 0
            else:
                raise Stop("lift_timeout")
            self.phase = "return"
            while self.z > .01:
                self.regulate(-self.z)
            # Не повышаем S до подтверждения возврата в исходное положение.
            for _ in range(4):
                self.regulate()
            frame = self.api.camera.get_frame()
            self.dyn.update(self.api.joints(frame.time_s))
            if np.max(abs(self.dyn.palms() @ self.scene.up - start)) > self.args.epsilon:
                raise Stop("return_tracking")
            if attempt == self.args.attempts or self.target+self.args.increment >= self.args.cap:
                raise Stop("retry_limit")
            self.target += self.args.increment
            self.event(next_target=self.target)

    def confirm(self, action: str, details: dict):
        """
        Вход: action (str) — следующая стадия, details (dict) — параметры перехода.
        Выход: None.
        Описание функции: принимает явное подтверждение в терминале, продолжая опрос кистей.
        """
        if self.active:
            q, _, _, raw, _, _ = self.api.get_state()
            self.dyn.update(q)
            details["palms_mm"] = self.dyn.palms().round(1).tolist()
            details["measured_S"] = self.skin.read(raw)[1].tolist()
        self.event(next_stage=action, **details)
        questions = {
            "hold": "Удержание разведённых рук. Для блокировки новых целей введите stop.",
            "spread": "2/4. Раскрыть кисти и РАЗВЕСТИ руки перед коробкой?",
            "close": "3/4. ПОДВЕСТИ руки вдоль стола и СВЕСТИ до касания?",
            "lift": "4/4. ПРИЖАТЬ, выполнить пробный подъём с повторами и ПОДНЯТЬ?",
        }
        # Ввод до появления вопроса не считается разрешением следующего этапа.
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        print(questions[action], "" if action == "hold" else "[да/нет]", flush=True)
        while True:
            if self.active:
                q, contact, signal, _ = self.sample()
                if self.phase == "spread" and contact.any():
                    raise Stop("unexpected_contact")
                if self.phase == "close" and not contact.all():
                    raise Stop("contact_lost")
                self.api.send(self.goal, self.dyn.update(q))
            if select.select([sys.stdin], [], [], 0 if self.active else .2)[0]:
                line = sys.stdin.readline()
                if action == "hold" or line.strip().lower() not in ("да", "yes", "y"):
                    raise Stop("operator_stop")
                self.event(confirmed=action)
                return

    def run(self):
        """
        Вход: self (Session) — единый сеанс от зрения до удержания.
        Выход: None.
        Описание функции: передаёт между стадиями геометрию, FK, фон и уставки без перезапуска.
        """
        if self.args.vision:
            self.vision()
            return
        if not self.api.execute:
            self.prepare()
            return
        self.event(confirmed="vision")
        while True:
            try:
                path = self.prepare()
            except (Rejected, Stop) as exc:
                self.event(rejected=str(exc))
                if self.sensors:
                    os.kill(self.sensors, 0)
                print("Расчёт не завершён. Enter — новый кадр, нет — выход.")
                if sys.stdin.readline() != "\n":
                    return
                continue
            width = f"{self.layout.width:.0f} мм" if self.layout.width is not None else "неизвестна"
            if self.layout.contact_issue:
                print(f"Только разведение — {self.layout.contact_issue}.")
            print(f"Разведение рассчитано. Размах {self.gaps.sum():.0f} мм, "
                  f"ширина коробки {width}, точек {self.split}.")
            print(f"Панель http://127.0.0.1:{self.args.port}/")
            # Кисти читаются непосредственно перед раскрытием.
            while issues := self.preflight():
                self.event(blocked=issues)
                for issue in issues:
                    print(" •", issue)
                print("Enter — повторить проверку без пересчёта пути, нет — выйти.")
                if sys.stdin.readline() != "\n":
                    return
            if self.split == len(path):
                print("Доступно только разведение. Руки останутся в разведённой позе.")
            self.confirm("spread", dict(span_mm=float(self.gaps.sum()), height_mm=self.layout.spread_height,
                                       offset_mm=self.layout.offset, depth_mm=self.args.depth, width_mm=self.layout.width))
            self.bridge = Bridge(self.api, self.args)
            self.bridge.start()
            try:
                self.spread(path[:self.split])
                break
            except (Stop, Rejected) as exc:
                if self.active or self.api.status[0] != "idle":
                    raise
                self.bridge.finish(False, self.phase)
                self.bridge = None
                self.phase = "vision"
                self.event(rejected=str(exc))
                print("Цели рукам не отправлены. Enter — новый план, нет — выход.")
                if sys.stdin.readline() != "\n":
                    return
        if self.bridge.spread_only:
            print("Разведение завершено. Профиль разрешает только этап 2.")
            self.confirm("hold", dict(span_mm=float(self.gaps.sum())))
            return
        if self.split == len(path) or not self.contact_visible:
            reason = "нет глубины корпуса" if self.args.depth is None else "неоднозначная зона контакта"
            print(f"Разведение завершено. Подвод и сжатие заблокированы — {reason}.")
            self.confirm("hold", dict(span_mm=float(self.gaps.sum())))
            return
        self.confirm("close", dict(tau=self.args.tau, k=self.args.k, speed_mm_s=6,
                                   noise=self.skin.noise.tolist()))
        self.wait_at_target(spread=True)
        self.phase = "approach"
        self.follow(path[self.split:])
        self.close()
        self.confirm("lift", dict(S=self.target, step=self.args.increment, cap=self.args.cap,
                                  probe_mm=self.args.probe, lift_mm=self.args.lift,
                                  epsilon_mm=self.args.epsilon, attempts=self.args.attempts))
        self.lift()
        print("Удержание S активно. Ходьбой управляет оператор. Ctrl+C блокирует цели.",
              flush=True)
        while True:
            self.regulate()
