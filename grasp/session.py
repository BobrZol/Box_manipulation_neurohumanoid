"""Последовательная работа G1. Единицы расстояний — мм, времени — секунды."""

import json
import os
import select
import sys
from time import monotonic, sleep

import cv2
import numpy as np
from sensor_msgs.msg import Image

from supportframe.geometry import Rejected
from supportframe.records import Segmenter, DEFAULT_WEIGHTS, G1_RED_GAIN
from .controller import Skin, Stop, correction
from .bridge import Bridge
from .display import draw, Viewer
from .moveit import MoveIt
from .robot import Dynamics, Layout, URDF
from .sensing import Tracker, observe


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
        self.last_frame = None
        self.active = False
        self.sensors = int(os.environ.get("BOX_SENSOR_PID", "0"))
        self.bridge = Bridge(api, args) if api.execute else None

    def event(self, **fields):
        """
        Вход: fields (dict) — измерения или смена стадии.
        Выход: None.
        Описание функции: пишет JSONL по времени ROS.
        """
        row = dict(t=self.api.now_s(), phase=self.phase, **fields)
        self.log.write(json.dumps(row, allow_nan=False) + "\n")
        if "q" not in fields:
            print(row, flush=True)

    def capture(self):
        """
        Вход: self (Session) — камера и сегментатор.
        Выход: Scene — согласованная с FK пара плоскостей.
        Описание функции: записывает исходник, маску, панель и численные оси.
        """
        frame = self.api.camera.get_frame(5.)
        self.last_frame = frame
        self.dyn.update(self.api.joints(frame.time_s))
        pose = self.dyn.camera()
        mask, score = self.detector.predict(frame.bgr, frame.depth_mm)
        msg = Image(height=mask.shape[0], width=mask.shape[1], step=mask.shape[1],
                    encoding="mono8", data=(mask.astype(np.uint8)*255).tobytes())
        msg.header.frame_id = "camera_down_optical_frame"
        msg.header.stamp.sec = int(frame.time_s)
        msg.header.stamp.nanosec = int((frame.time_s-int(frame.time_s))*1e9)
        self.publisher.publish(msg)
        frame.mask = mask
        scene = observe(frame, pose, mask, score)
        self.event(**scene.report())
        self.show(draw(scene))
        return scene

    def show(self, image: np.ndarray):
        """
        Вход: image (ndarray) — панель BGR.
        Выход: None.
        Описание функции: сохраняет кадр и обновляет браузер.
        """
        ok, jpg = cv2.imencode(".jpg", image)
        if not ok:
            raise Stop("jpeg")
        Viewer.jpeg = jpg.tobytes()
        (self.args.out / f"{self.last_frame.time_s:.6f}.jpg").write_bytes(Viewer.jpeg)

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
                if self.last_frame is not None:
                    image = self.last_frame.bgr.copy()
                    mask = self.last_frame.mask
                    if mask is not None:
                        image[mask] = image[mask]*.6 + [10, 65, 95]
                    cv2.putText(image, str(exc), (20, 45), 0, .8, (0, 80, 255), 2)
                    self.show(image)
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
        for client in (self.move.plan, self.move.valid, self.move.ik, self.move.scene):
            if not client.wait_for_service(timeout_sec=60):
                raise Stop(client.srv_name)
        self.scene = self.capture()
        self.layout = Layout(self.scene, self.args)
        if self.api.execute:
            self.start = self.api.get_state()[0]
        else:
            self.start = self.api.joints(self.api.now_s())
        self.move.obstacles(self.layout, contact=False)
        self.move.check(self.start)
        minimum = self.layout.width + 60
        spans = np.arange(self.args.span, minimum, -20.)
        for span in np.append(spans, minimum):
            self.gaps = np.full(2, span/2)
            try:
                retreat = self.args.depth/2 + 70
                path = self.move.approach(self.start, self.layout.targets(self.gaps, 0., retreat))
                for r in np.linspace(retreat, 0, int(np.ceil(retreat/4))+1)[1:]:
                    end = self.move.solve(path[-1], self.layout.targets(self.gaps, 0., r))
                    delta = np.max(abs(end - path[-1]))
                    if delta > .12:
                        raise Stop("discontinuous_approach")
                    for q in np.linspace(path[-1], end, max(2, int(np.ceil(delta/.012))+1))[1:]:
                        self.move.check(q)
                        path.append(q)
            except Stop as exc:
                self.event(span_mm=span, unavailable=str(exc))
                continue
            self.event(span_mm=span, center_mm=self.layout.center.tolist(), points=len(path),
                       width_mm=self.layout.width,
                       goals_mm=[(1000*p).tolist() for p, _ in self.layout.targets(self.gaps, 0.)])
            np.save(self.args.out / "approach.npy", path)
            return path
        raise Stop("no_reachable_span")

    def sample(self):
        """
        Вход: self (Session) — датчики и допуск.
        Выход: tuple — q, контакт, S и шаг времени.
        Описание функции: принимает только новый скан, проверяет перегрузку и положение.
        """
        if self.sensors:
            os.kill(self.sensors, 0)
        self.api.guard()
        deadline = monotonic()+.12
        while not self.api.pads or self.api.pads[-1][0] <= self.last_scan:
            if monotonic() > deadline:
                raise Stop("no_new_scan")
            sleep(.002)
        t = self.api.pads[-1][0]
        q, _, _, raw = self.api.get_state(t)
        dt = min(t-self.last_scan, .06)
        self.last_scan = t
        contact, signal = self.skin.read(raw)
        if np.any(signal >= self.args.cap):
            self.event(overload=signal.tolist())
            raise Stop("S_limit")
        if self.phase != "carry" and np.max(abs(q[:15]-self.start[:15])) > .04:
            raise Stop("base_moved")
        if np.max(abs(q[15:]-self.goal[15:])) > .075:
            raise Stop("tracking")
        self.event(q=q.tolist(), goal=self.goal[15:].tolist(), scan=t, S=signal.tolist(),
                   contact=contact.tolist(), target=self.target, z=self.z, gaps=self.gaps.tolist())
        return q, contact, signal, dt

    def spread(self, path: list):
        """
        Вход: path (list) — проверенный путь.
        Выход: None.
        Описание функции: раскрывает кисти, измеряет фон и выполняет плавный подход.
        """
        self.phase = "spread"
        if np.max(abs(self.api.get_state()[0]-self.start)) > .018:
            raise Stop("pose_changed")
        self.api.guard()
        if self.api.status[0] != "idle":
            raise Stop("bridge_busy")
        # POS_SET=0 — раскрытие RH56DFTP.
        self.api.open_hands([[0]*6, [0]*6], 50)
        sleep(.4)
        with self.api.lock:
            self.api.pads.clear()
        sleep(1.4)
        with self.api.lock:
            if len(self.api.pads) < 20:
                raise Stop("short_baseline")
            raw = np.stack([p for _, p in self.api.pads])
        self.skin = Skin(raw, self.args.tau, self.args.k)
        if np.any(self.skin.noise >= self.target * .6):
            raise Stop("baseline_noise")
        np.save(self.args.out / "baseline.npy", raw)
        # Проверяем сцену повторно после длительного планирования.
        current_scene = self.capture()
        current = Layout(current_scene, self.args)
        if (np.linalg.norm(current.center - self.layout.center) > 10 or
                current.side @ self.layout.side < .998 or
                abs(current.width-self.layout.width) > 12):
            raise Stop("scene_changed")
        self.scene = current_scene
        self.goal = self.start.copy()
        deadline = monotonic()+4
        while self.api.status[0] != "active":
            q, touch, _, _ = self.sample()
            if touch.any() or np.max(abs(q-self.start)) > .018 or monotonic() > deadline:
                raise Stop("arming")
            self.api.send(self.goal, self.dyn.update(q))
            self.active = True
        for end in path[1:]:
            steps = max(1, int(np.ceil(np.max(abs(end-self.goal)) / .007)))
            for point in np.linspace(self.goal, end, steps+1)[1:]:
                q, touch, _, _ = self.sample()
                if touch.any():
                    raise Stop("early_contact")
                self.goal = point
                self.api.send(point, self.dyn.update(q))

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
        # До первого бокового движения проверяем, что подход действительно закончен.
        q = self.api.get_state()[0]
        self.dyn.update(q)
        goals = self.layout.targets(self.gaps, 0.)
        error = self.dyn.palms() - 1000*np.array([g[0] for g in goals])
        if np.max(np.linalg.norm(error, axis=1)) > 15:
            raise Stop("approach_incomplete")
        self.phase = "close"
        self.move.obstacles(self.layout, contact=True)
        deadline = monotonic()+self.args.span/10+5
        count = 0
        while monotonic() < deadline:
            q, contact, _, dt = self.sample()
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
            q, _, _, raw = self.api.get_state()
            self.dyn.update(q)
            details["palms_mm"] = self.dyn.palms().round(1).tolist()
            details["measured_S"] = self.skin.read(raw)[1].tolist()
        self.event(next_stage=action, **details)
        print(f"Для перехода введите {action} и Enter. stop — блокировка.", flush=True)
        while True:
            if self.phase == "carry":
                self.regulate()
            elif self.active:
                q, contact, signal, _ = self.sample()
                if self.phase == "spread" and contact.any():
                    raise Stop("unexpected_contact")
                if self.phase == "close" and not contact.all():
                    raise Stop("contact_lost")
                self.api.send(self.goal, self.dyn.update(q))
            if select.select([sys.stdin], [], [], 0 if self.active else .2)[0]:
                line = sys.stdin.readline()
                if not line or line.strip() == "stop":
                    raise Stop("operator_stop")
                if line.strip() == action:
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
        path = self.prepare()
        if not self.api.execute:
            return
        self.confirm("spread", dict(span_mm=float(self.gaps.sum()), height_mm=self.args.height,
                                    depth_mm=self.args.depth, width_mm=self.layout.width))
        self.bridge.start()
        self.spread(path)
        self.confirm("close", dict(tau=self.args.tau, k=self.args.k, speed_mm_s=6,
                                   noise=self.skin.noise.tolist()))
        self.close()
        self.confirm("lift", dict(S=self.target, step=self.args.increment, cap=self.args.cap,
                                  probe_mm=self.args.probe, lift_mm=self.args.lift,
                                  epsilon_mm=self.args.epsilon, attempts=self.args.attempts))
        self.lift()
        self.confirm("carry", dict(S=self.target, lift_mm=self.z))
        print("Удержание S активно. Ходьбой управляет оператор. Ctrl+C блокирует цели.",
              flush=True)
        while True:
            self.regulate()
