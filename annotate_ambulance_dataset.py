from __future__ import annotations

import base64
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import tkinter as tk
from tkinter import messagebox

from prepare_yolo_dataset import (
    IMAGE_EXTENSIONS,
    LABEL_DIR,
    SOURCE_DIR,
    load_positive_label,
    parse_yolo_label_text,
)


CANVAS_WIDTH = 1000
CANVAS_HEIGHT = 650
Box = Tuple[float, float, float, float]


class AmbulanceAnnotator:
    def __init__(self) -> None:
        self.images = sorted(
            path
            for path in SOURCE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.images:
            raise FileNotFoundError("No ambulance images found in {}".format(SOURCE_DIR))

        self.root = tk.Tk()
        self.root.title("Ambulance bounding-box annotator")
        self.root.geometry("1080x770")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.index = 0
        self.image_width = 0
        self.image_height = 0
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.boxes: List[Box] = []
        self.dirty = False
        self.drag_start: Optional[Tuple[float, float]] = None
        self.drag_rectangle: Optional[int] = None
        self.photo: Optional[tk.PhotoImage] = None

        self.info = tk.Label(self.root, anchor="w", justify="left")
        self.info.pack(fill="x", padx=12, pady=(10, 4))

        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            background="#252525",
            highlightthickness=0,
        )
        self.canvas.pack(padx=12, pady=4)
        self.canvas.bind("<ButtonPress-1>", self.start_box)
        self.canvas.bind("<B1-Motion>", self.update_box)
        self.canvas.bind("<ButtonRelease-1>", self.finish_box)
        self.canvas.bind("<Button-3>", self.undo)

        controls = tk.Frame(self.root)
        controls.pack(fill="x", padx=12, pady=8)
        tk.Button(controls, text="Previous", command=lambda: self.navigate(-1)).pack(
            side="left", padx=3
        )
        tk.Button(controls, text="Undo box", command=self.remove_last_box).pack(
            side="left", padx=3
        )
        tk.Button(controls, text="Clear boxes", command=self.clear_boxes).pack(
            side="left", padx=3
        )
        tk.Button(
            controls,
            text="Mark background",
            command=self.mark_background,
        ).pack(side="left", padx=3)
        tk.Button(controls, text="Save", command=self.save_current).pack(
            side="right", padx=3
        )
        tk.Button(
            controls,
            text="Save and next",
            command=self.save_and_next,
        ).pack(side="right", padx=3)
        tk.Button(controls, text="Next", command=lambda: self.navigate(1)).pack(
            side="right", padx=3
        )

        tk.Label(
            self.root,
            text=(
                "Drag around each ambulance. Right-click or Undo box removes the "
                "last box. Use Mark background if there is no ambulance. Labels "
                "are saved in ambulance_dataset/labels/."
            ),
            anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 10))

        self.load_current()

    def label_path(self) -> Path:
        return LABEL_DIR / (self.images[self.index].stem + ".txt")

    def load_current(self) -> None:
        image_path = self.images[self.index]
        image = cv2.imread(str(image_path))
        if image is None:
            messagebox.showerror(
                "Image error", "Could not read image: {}".format(image_path)
            )
            self.root.destroy()
            return

        self.image_height, self.image_width = image.shape[:2]
        self.scale = min(
            CANVAS_WIDTH / self.image_width,
            CANVAS_HEIGHT / self.image_height,
            1.0,
        )
        display_width = max(1, round(self.image_width * self.scale))
        display_height = max(1, round(self.image_height * self.scale))
        self.offset_x = (CANVAS_WIDTH - display_width) // 2
        self.offset_y = (CANVAS_HEIGHT - display_height) // 2

        resized = cv2.resize(image, (display_width, display_height))
        success, encoded = cv2.imencode(".png", resized)
        if not success:
            raise ValueError("Could not display image: {}".format(image_path))
        image_data = base64.b64encode(encoded.tobytes()).decode("ascii")
        self.photo = tk.PhotoImage(data=image_data)

        self.canvas.delete("all")
        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            anchor="nw",
            image=self.photo,
        )
        self.boxes = []
        label_path = self.label_path()
        if label_path.is_file():
            self.boxes = parse_yolo_label_text(
                label_path.read_text(encoding="utf-8"), label_path
            )
        self.dirty = False
        self.draw_boxes()
        self.update_info()

    def canvas_to_image(self, x: float, y: float) -> Optional[Tuple[float, float]]:
        image_x = (x - self.offset_x) / self.scale
        image_y = (y - self.offset_y) / self.scale
        if (
            not 0 <= image_x <= self.image_width
            or not 0 <= image_y <= self.image_height
        ):
            return None
        return image_x, image_y

    def start_box(self, event) -> None:
        point = self.canvas_to_image(event.x, event.y)
        if point is None:
            return
        self.drag_start = point
        self.drag_rectangle = self.canvas.create_rectangle(
            event.x,
            event.y,
            event.x,
            event.y,
            outline="#00ff66",
            width=2,
            dash=(4, 2),
        )

    def update_box(self, event) -> None:
        if self.drag_start is None or self.drag_rectangle is None:
            return
        point = self.canvas_to_image(event.x, event.y)
        if point is None:
            point = (
                min(max((event.x - self.offset_x) / self.scale, 0), self.image_width),
                min(max((event.y - self.offset_y) / self.scale, 0), self.image_height),
            )
        x1 = self.offset_x + self.drag_start[0] * self.scale
        y1 = self.offset_y + self.drag_start[1] * self.scale
        x2 = self.offset_x + point[0] * self.scale
        y2 = self.offset_y + point[1] * self.scale
        self.canvas.coords(self.drag_rectangle, x1, y1, x2, y2)

    def finish_box(self, event) -> None:
        if self.drag_start is None:
            return
        point = self.canvas_to_image(event.x, event.y)
        self.canvas.delete(self.drag_rectangle)
        self.drag_rectangle = None
        start = self.drag_start
        self.drag_start = None
        if point is None:
            point = (
                min(max((event.x - self.offset_x) / self.scale, 0), self.image_width),
                min(max((event.y - self.offset_y) / self.scale, 0), self.image_height),
            )

        left, right = sorted((start[0], point[0]))
        top, bottom = sorted((start[1], point[1]))
        if (right - left) * self.scale < 4 or (bottom - top) * self.scale < 4:
            return

        self.boxes.append(
            (
                ((left + right) / 2) / self.image_width,
                ((top + bottom) / 2) / self.image_height,
                (right - left) / self.image_width,
                (bottom - top) / self.image_height,
            )
        )
        self.dirty = True
        self.draw_boxes()
        self.update_info()

    def draw_boxes(self) -> None:
        self.canvas.delete("annotation")
        for index, (x_center, y_center, width, height) in enumerate(self.boxes, start=1):
            x1 = self.offset_x + (x_center - width / 2) * self.image_width * self.scale
            y1 = self.offset_y + (y_center - height / 2) * self.image_height * self.scale
            x2 = self.offset_x + (x_center + width / 2) * self.image_width * self.scale
            y2 = self.offset_y + (y_center + height / 2) * self.image_height * self.scale
            self.canvas.create_rectangle(
                x1, y1, x2, y2, outline="#00ff66", width=2, tags="annotation"
            )
            self.canvas.create_text(
                x1 + 4,
                y1 + 4,
                anchor="nw",
                text="Ambulance {}".format(index),
                fill="#00ff66",
                tags="annotation",
            )

    def update_info(self) -> None:
        labeled = sum(
            (LABEL_DIR / (image.stem + ".txt")).is_file()
            for image in self.images
        )
        if self.dirty:
            state = "unsaved changes"
        elif self.label_path().is_file() and not self.boxes:
            state = "background"
        elif self.label_path().is_file():
            state = "labeled"
        else:
            state = "not labeled"
        self.info.config(
            text="Image {} of {}: {} ({}) | boxes: {} | saved: {}/{}".format(
                self.index + 1,
                len(self.images),
                self.images[self.index].name,
                state,
                len(self.boxes),
                labeled,
                len(self.images),
            )
        )

    def save_current(self) -> bool:
        if not self.boxes:
            messagebox.showerror(
                "No boxes",
                "Draw at least one tight box or mark this image as background.",
            )
            return False
        LABEL_DIR.mkdir(parents=True, exist_ok=True)
        text = "".join(
            "0 {:.6f} {:.6f} {:.6f} {:.6f}\n".format(*box)
            for box in self.boxes
        )
        parse_yolo_label_text(text, self.label_path())
        self.label_path().write_text(text, encoding="utf-8")
        self.dirty = False
        self.update_info()
        return True

    def mark_background(self) -> None:
        if self.dirty and not messagebox.askyesno(
            "Mark as background",
            "Discard unsaved boxes and mark this image as containing no ambulance?",
        ):
            return
        if self.boxes and not self.dirty and not messagebox.askyesno(
            "Mark as background",
            "Remove the saved boxes and mark this image as containing no ambulance?",
        ):
            return
        LABEL_DIR.mkdir(parents=True, exist_ok=True)
        self.label_path().write_text("", encoding="utf-8")
        self.boxes = []
        self.dirty = False
        self.draw_boxes()
        self.update_info()

    def confirm_navigation(self) -> bool:
        if not self.dirty:
            return True
        answer = messagebox.askyesnocancel(
            "Unsaved boxes",
            "Save your box changes before changing images?",
        )
        if answer is None:
            return False
        if answer:
            return self.save_current()
        return True

    def navigate(self, offset: int) -> None:
        if not self.confirm_navigation():
            return
        self.index = (self.index + offset) % len(self.images)
        self.load_current()

    def save_and_next(self) -> None:
        if self.save_current():
            self.navigate(1)

    def remove_last_box(self, event=None) -> None:
        if self.boxes:
            self.boxes.pop()
            self.dirty = True
            self.draw_boxes()
            self.update_info()

    def undo(self, event) -> None:
        self.remove_last_box()

    def clear_boxes(self) -> None:
        if self.boxes:
            self.boxes = []
            self.dirty = True
            self.draw_boxes()
            self.update_info()

    def close(self) -> None:
        if self.confirm_navigation():
            self.root.destroy()


def main() -> None:
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    annotator = AmbulanceAnnotator()
    annotator.root.mainloop()


if __name__ == "__main__":
    main()
