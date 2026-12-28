"""Две плоскости в pelvis и контроль подъёма по RGB-D."""

from dataclasses import dataclass

import cv2
import numpy as np

from supportframe.records import Frame
from .controller import Stop


def cloud(frame: Frame, pose: tuple) -> np.ndarray:
    """
    Вход: frame (Frame) — RGB-D, pose (tuple) — R и t камеры в мм.
    Выход: ndarray — H×W×3 в pelvis, пропуски обозначены NaN.
    Описание функции: восстанавливает точки с использованием CameraInfo.
    """
    frame.validate()
    z = frame.depth_mm
    y, x = np.indices(z.shape, dtype=np.float32)
    k = frame.k
    xyz = np.stack(((x-k[0, 2])*z/k[0, 0], (y-k[1, 2])*z/k[1, 1], z), axis=2)
    xyz[~((z > 120) & (z < 2000))] = np.nan
    r, t = pose
    return xyz @ r.T + t


def plane(points: np.ndarray, up: np.ndarray, vertical: bool) -> tuple:
    """
    Вход: points (ndarray) — N×3 мм, up (ndarray) — ориентир вверх,
    vertical (bool) — искать стенку вместо стола.
    Выход: tuple — единичная нормаль и смещение d для n·p=d.
    Описание функции: RANSAC с ограничением наклона и уточнением по SVD.
    """
    if len(points) < 250:
        raise Stop("few_depth_points")
    rng = np.random.default_rng(42)
    p = points[rng.choice(len(points), min(3000, len(points)), replace=False)]
    a, b, c = p[rng.integers(len(p), size=(3, 320))]
    normals = np.cross(b-a, c-a)
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-9)
    dot = abs(normals @ up)
    ok = (lengths > 100) & ((dot < 0.17) if vertical else (dot > 0.965))
    if not ok.any():
        raise Stop("no_wall" if vertical else "no_table")
    n = normals[ok]
    d = (n * a[ok]).sum(axis=1)
    good = abs(p @ n.T - d) < 6
    counts = good.sum(axis=0)
    minimum = max(150, .12 * len(p), .90 * counts.max())
    reason = "weak_plane"
    # После SVD наклон может выйти за допуск. Проверяем близкие по поддержке варианты.
    for index in np.argsort(-counts, kind="stable"):
        if counts[index] < minimum:
            break
        support = p[good[:, index]]
        center = support.mean(axis=0)
        _, values, axes = np.linalg.svd(support - center, full_matrices=False)
        if values[1] < 12 * np.sqrt(len(support)):
            reason = "narrow_plane"
            continue
        normal = axes[-1]
        if normal @ up < 0:
            normal = -normal
        cosine = float(normal @ up)
        if (vertical and cosine > .18) or (not vertical and cosine < .965):
            reason = "bad_normal"
            continue
        return normal, float(normal @ center)
    raise Stop(reason)


def basis(up: np.ndarray, wall: np.ndarray) -> tuple:
    """
    Вход: up, wall (ndarray) — нормали стола и произвольной вертикальной грани.
    Выход: tuple — передняя и боковая нормали в pelvis.
    Описание функции: выбирает направление против оси +X робота.
    """
    x = np.cross(up, wall)
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    front = min((x, -x, y, -y), key=lambda n: n[0])
    return front, np.cross(up, front)


@dataclass
class Scene:
    frame: Frame
    pose: tuple
    xyz: np.ndarray
    mask: np.ndarray
    table: np.ndarray
    face: np.ndarray
    up: np.ndarray
    level: float
    front: np.ndarray
    side: np.ndarray
    wall: np.ndarray
    score: float
    obstacle_mask: np.ndarray | None = None

    @property
    def wall_low_mm(self) -> float:
        """
        Вход: self (Scene) — точки видимой стенки и плоскость опоры.
        Выход: float — нижний третий процентиль высоты точек в мм.
        Описание функции: оценивает видимость нижней части без вывода о контакте.
        """
        heights = self.xyz[self.face] @ self.up - self.level
        return float(np.percentile(heights, 3))

    def report(self) -> dict:
        """
        Вход: self (Scene) — результат зрения.
        Выход: dict — параметры плоскостей и направления в pelvis.
        Описание функции: сохраняет наблюдения даже при неполной видимости.
        """
        return dict(time_s=self.frame.time_s, confidence=self.score,
                    table_n=self.up.tolist(), table_d_mm=self.level,
                    wall_n=self.wall.tolist(), wall_low_mm=self.wall_low_mm,
                    wall_d_mm=float(np.median(self.xyz[self.face] @ self.wall)),
                    front=self.front.tolist(), side=self.side.tolist(),
                    camera_mm=self.pose[1].tolist(), camera_R=self.pose[0].tolist(),
                    table_points=int(self.table.sum()), wall_points=int(self.face.sum()))


def observe(frame: Frame, pose: tuple, mask: np.ndarray, score: float) -> Scene:
    """
    Вход: frame (Frame), pose (tuple) — кадр и поза, mask (ndarray) и score (float) — YOLO.
    Выход: Scene — опора, стенка и оси.
    Описание функции: исключает края маски и отбрасывает пол далеко под коробкой.
    """
    xyz = cloud(frame, pose)
    valid = np.isfinite(xyz[:, :, 2])
    inner = cv2.erode(mask.astype('uint8'), np.ones((5, 5), 'uint8')) > 0
    outside = cv2.dilate(mask.astype('uint8'), np.ones((15, 15), 'uint8')) == 0
    if (inner & valid).sum() < 250:
        raise Stop("no_box_depth")
    low = np.percentile(xyz[inner & valid, 2], 3)
    region = valid & outside & (abs(xyz[:, :, 2] - low) < 100)
    up, level = plane(xyz[region], np.array([0., 0., 1.]), False)
    height = xyz @ up - level
    table = outside & (abs(height) < 7)
    inside = valid & inner & (height > 8)
    wall, d = plane(xyz[inside], up, True)
    face = inside & (abs(xyz @ wall - d) < 7)
    if face.sum() < 250:
        raise Stop("few_wall_points")
    if wall @ pose[1] < d:
        wall = -wall
    front, side = basis(up, wall)
    return Scene(frame, pose, xyz, mask, table, face, up, level, front, side, wall, score)


class Tracker:
    def __init__(self, scene: Scene, frame: Frame, pose: tuple):
        """
        Вход: scene (Scene) — найденная стенка, frame (Frame) и pose (tuple) — начало пробы.
        Выход: None.
        Описание функции: выбирает текстуру внутри грани и фиксирует начальные высоты.
        """
        self.scene = scene
        self.gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        xyz = cloud(frame, pose)
        d = np.median(scene.xyz[scene.face] @ scene.wall)
        region = scene.face & (abs(xyz @ scene.wall - d) < 10)
        corners = cv2.goodFeaturesToTrack(self.gray, 120, .01, 6, mask=region.astype('uint8'))
        if corners is None or len(corners) < 8:
            raise Stop("few_wall_features")
        self.xy = corners.reshape(-1, 2)
        self.base = self.heights(xyz, self.xy)
        self.stamp = frame.time_s

    def heights(self, xyz: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """
        Вход: xyz (ndarray) — облако, xy (ndarray) — пиксели.
        Выход: ndarray — высоты точек над текущей плоскостью в мм.
        Описание функции: повторно оценивает опору на видимых участках стола.
        """
        s = self.scene
        roi = s.table & (abs(xyz @ s.up - s.level) < 18)
        up, level = plane(xyz[roi], s.up, False)
        if up @ s.up < .999 or abs(level - s.level) > 12:
            raise Stop("table_moved")
        x, y = np.rint(xy).astype(int).T
        return xyz[y, x] @ up - level

    def track(self, frame: Frame, pose: tuple) -> float:
        """
        Вход: frame (Frame) и pose (tuple) — следующий кадр и положение камеры.
        Выход: float — медиана парных смещений в мм.
        Описание функции: проверяет прямой и обратный Lucas–Kanade и разброс глубины.
        """
        if not 0 < frame.time_s - self.stamp < .4:
            raise Stop("tracking_gap")
        gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        opts = dict(winSize=(21, 21), maxLevel=3)
        xy, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.xy, None, **opts)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, xy, None, **opts)
        valid = (ok.ravel() == 1) & (rev.ravel() == 1)
        valid &= np.linalg.norm(back - self.xy, axis=1) < 1.
        valid &= ((xy >= 1) & (xy < np.array(gray.shape[::-1])-1)).all(axis=1)
        if valid.sum() < 8:
            raise Stop("lost_features")
        self.xy, self.base = xy[valid], self.base[valid]
        self.gray, self.stamp = gray, frame.time_s
        delta = self.heights(cloud(frame, pose), self.xy) - self.base
        delta = delta[np.isfinite(delta)]
        if len(delta) < 8 or np.median(abs(delta - np.median(delta))) > 4:
            raise Stop("uncertain_lift")
        return float(np.median(delta))
