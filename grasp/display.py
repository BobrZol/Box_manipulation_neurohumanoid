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
        if self.path == "/view.jpg":
            data, mime = Viewer.jpeg, "image/jpeg"
        else:
            data = (b'<body style="background:#12181f"><img width="100%" src="/view.jpg">'
                    b'<script>setInterval(()=>document.images[0].src="/view.jpg",1000)</script>')
            mime = "text/html"
        self.send_response(200)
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
