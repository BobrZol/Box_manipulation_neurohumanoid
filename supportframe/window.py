"""Просмотр кадров через Tk без зависимости от графической сборки OpenCV."""

import numpy as np


class Window:
    def __init__(self):
        """
        Вход: нет параметров.
        Выход: None.
        Описание функции: создаёт окно и подключает управление с клавиатуры.
        """
        hint = "Для записи используйте --out без --show и --play."
        try:
            import tkinter as tk
        except ImportError as error:
            raise SystemExit(f"Для просмотра нужен python3-tk. {hint}") from error

        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            raise SystemExit(f"Окно Tk недоступно ({error}). {hint}") from error

        self.root.title("SupportFrame")
        self.label = tk.Label(self.root, borderwidth=0)
        self.label.pack()
        self.key = tk.StringVar(master=self.root)
        self.root.bind("<KeyPress>", self.on_key)
        self.root.protocol("WM_DELETE_WINDOW", self.close_request)
        self.root.focus_set()

    def close_request(self) -> None:
        """
        Вход: self (Window) — окно просмотра.
        Выход: None.
        Описание функции: завершает ожидание при нажатии крестика.
        """
        self.key.set("q")

    def on_key(self, event) -> None:
        """
        Вход: event (tkinter.Event) — событие клавиатуры.
        Выход: None.
        Описание функции: передаёт команду просмотра в цикл воспроизведения.
        """
        key = event.keysym.lower()
        if key in {"a", "d", "space", "escape", "q", "return", "kp_enter"}:
            self.key.set(key)

    def show(self, image: np.ndarray, paused: bool) -> str:
        """
        Вход: image (ndarray) — кадр BGR uint8, paused (bool) — ожидать команду.
        Выход: str — клавиша или пустая строка для автоматической смены кадра.
        Описание функции: передаёт изображение в Tk в формате PPM без временных файлов.
        """
        import tkinter as tk

        height, width = image.shape[:2]
        header = f"P6\n{width} {height}\n255\n".encode("ascii")
        data = header + image[:, :, ::-1].tobytes()
        self.photo = tk.PhotoImage(master=self.root, data=data, format="PPM")
        self.label.configure(image=self.photo)
        timer = None if paused else self.root.after(5, self.key.set, "")
        self.root.wait_variable(self.key)
        if timer is not None:
            self.root.after_cancel(timer)
        return self.key.get()
