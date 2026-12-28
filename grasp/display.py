"""Диагностика на G1. Только локальный HTTP, доступ через туннель SSH."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import cv2
import numpy as np

from .sensing import Scene


def draw(scene: Scene) -> np.ndarray:
    """
    Вход: scene (Scene) — маска, облако и оси в pelvis.
    Выход: ndarray — панель BGR для JPEG.
    Описание функции: показывает сегментацию, поддержку плоскостей и вид сверху.
    """
    image = scene.frame.bgr
    canvas = np.full((682, 1320, 3), (31, 24, 18), np.uint8)
    white, muted = (252, 244, 234), (193, 174, 150)
    mint, gold, sky = (167, 222, 46), (70, 186, 255), (255, 172, 88)

    def label(text, x, y, color=white, scale=.57):
        """
        Вход: text (str), x, y (int) — подпись и позиция, color (tuple), scale (float).
        Выход: None.
        Описание функции: рисует текст с антиалиасингом.
        """
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    label("G1    /    BOX PERCEPTION", 24, 36, mint, .75)
    label("PELVIS    +X forward    +Y left    +Z up", 845, 35, muted)
    tiles = [(image.copy(), "01   RGB", 20, 62),
             (image.copy(), f"02   YOLOE    {scene.score:.1%}", 454, 62),
             (image.copy(), "03   RANSAC", 888, 62)]
    for mask, color, index in [(scene.mask, gold, 1), (scene.table, sky, 2), (scene.face, mint, 2)]:
        tile = tiles[index][0]
        tile[mask] = tile[mask]*.36 + np.asarray(color)*.64
    for tile, title, x, y in tiles:
        label(title, x, y+17)
        canvas[y+32:y+344, x:x+416] = cv2.resize(tile, (416, 312))
    label("Table", 888, 434, sky)
    label("Vertical face", 1020, 434, mint)
    label("04   TOP VIEW   /   mm", 24, 450)
    origin = np.array([310, 642])
    for mask, color in [(scene.table, sky), (scene.face, mint)]:
        xy = scene.xyz[mask][::5, :2]
        points = (origin - xy[:, ::-1]*.28).astype(int)
        points = points[(points[:, 1] > 460) & (points[:, 1] < 670) &
                        (points[:, 0] > 20) & (points[:, 0] < 620)]
        canvas[points[:, 1], points[:, 0]] = color
    center = origin - np.median(scene.xyz[scene.face], axis=0)[1::-1]*.28
    for start, axis, name, color in [(origin, np.array([1, 0]), "G1", white),
                                      (center, scene.front, "front", gold),
                                      (center, scene.side, "side", mint)]:
        end = (start-axis[1::-1]*55).astype(int)
        cv2.arrowedLine(canvas, tuple(start.astype(int)), tuple(end), color, 2, cv2.LINE_AA)
        label(name, end[0]+5, end[1], color)
    label("05   UNIT NORMALS    /    X             Y             Z", 686, 476)
    for i, (name, v, color) in enumerate([("table", scene.up, sky), ("wall", scene.wall, mint),
                                          ("front", scene.front, gold), ("side", scene.side, mint)]):
        label(name, 686, 518+i*37, color)
        for j, value in enumerate(v):
            label(f"{value:+.3f}", 870+126*j, 518+i*37)
    return canvas


class Viewer(BaseHTTPRequestHandler):
    jpeg = b""

    def do_GET(self):
        """
        Вход: self (Viewer) — запрос браузера.
        Выход: None.
        Описание функции: отдаёт последнюю панель без доступа к диску и командам.
        """
        if self.path.partition("?")[0] == "/view.jpg":
            data, mime = Viewer.jpeg, "image/jpeg"
        else:
            data = """<!doctype html><meta charset="utf-8">
<body style="background:#12181f;color:white;font:18px sans-serif">
<div id="status">Ожидаю первый кадр YOLO…</div>
<img id="frame" style="max-width:100%" hidden>
<script>
const frame = document.getElementById("frame");
const info = document.getElementById("status");
function refresh() {
    const next = new Image();
    next.onload = () => {
        frame.src = next.src;
        frame.hidden = false;
        info.textContent = "";
        setTimeout(refresh, 1000);
    };
    next.onerror = () => {
        info.textContent = "Нет нового изображения. Повтор через секунду…";
        setTimeout(refresh, 1000);
    };
    next.src = "/view.jpg?t=" + Date.now();
}
refresh();
</script>""".encode()
            mime = "text/html"
        self.send_response(200 if data else 503)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        """
        Вход: fmt (str), args (tuple) — строка HTTP-журнала.
        Выход: None.
        Описание функции: выводит только ошибки запросов.
        """
        if fmt.startswith("code"):
            super().log_message(fmt, *args)


def serve(port: int):
    """
    Вход: port (int) — порт на loopback G1.
    Выход: ThreadingHTTPServer — сервер просмотра.
    Описание функции: запускает просмотр без графического окружения на роботе.
    """
    server = ThreadingHTTPServer(("127.0.0.1", port), Viewer)
    Thread(target=server.serve_forever, daemon=True).start()
    return server


def save_masks(folder, frame, detector, reason: str = "") -> np.ndarray:
    """
    Вход: folder (Path), frame (Frame), detector (Segmenter), reason (str) — причина отказа.
    Выход: ndarray — панель BGR со всеми исходными масками и оценками.
    Описание функции: сохраняет сегментацию до фильтрации, включая неудачные кадры.
    """
    image = frame.bgr.copy()
    colors = [(203, 212, 38), (36, 165, 255), (218, 98, 238), (80, 220, 130)]
    if detector.masks is not None:
        for i, (mask, score) in enumerate(zip(detector.masks, detector.scores)):
            if not mask.any():
                continue
            color = colors[i % len(colors)]
            image[mask] = image[mask] * .6 + np.array(color) * .4
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, color, 2)
            x, y, _, _ = cv2.boundingRect(max(contours, key=cv2.contourArea))
            pos = (min(x + 4, image.shape[1] - 100), max(20, y + 19))
            text = f"#{i+1} {score:.2f}"
            cv2.putText(image, text, pos, 0, .56, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(image, text, pos, 0, .56, color, 1, cv2.LINE_AA)
    image = cv2.copyMakeBorder(image, 0, 40, 0, 0, cv2.BORDER_CONSTANT, value=(30, 24, 18))
    line = f"YOLO  {len(detector.scores)}   /   {detector.decision}   {reason}"
    cv2.putText(image, line, (10, len(image)-13), 0, .56, (240, 240, 240), 1, cv2.LINE_AA)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{frame.time_s:.6f}.jpg"
    if not cv2.imwrite(str(path), image):
        raise OSError(path)
    return image
