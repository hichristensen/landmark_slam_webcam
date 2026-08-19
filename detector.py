"""YOLO indoor-object detector."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

INDOOR_CLASSES = frozenset(
    {
        "chair",
        "couch",
        "bed",
        "dining table",
        "potted plant",
        "tv",
        "laptop",
        "keyboard",
        "mouse",
        "remote",
        "microwave",
        "oven",
        "toaster",
        "sink",
        "refrigerator",
        "toilet",
        "bottle",
        "wine glass",
        "cup",
        "bowl",
        "book",
        "clock",
        "vase",
    }
)


def class_color_bgr(name: str) -> tuple[int, int, int]:
    digest = hashlib.md5(name.encode()).digest()
    return (64 + digest[0] % 192, 64 + digest[1] % 192, 64 + digest[2] % 192)


def class_color_rgb(name: str) -> tuple[float, float, float]:
    b, g, r = class_color_bgr(name)
    return (r / 255.0, g / 255.0, b / 255.0)


@dataclass
class Detection:
    class_name: str
    conf: float
    bbox: tuple[float, float, float, float]
    uv: tuple[float, float]


class IndoorDetector:
    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.4):
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.conf = conf
        self.device = _select_device()

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.predict(
            frame,
            conf=self.conf,
            verbose=False,
            device=self.device,
        )[0]
        detections: list[Detection] = []
        if result.boxes is None:
            return detections
        names = result.names
        for box in result.boxes:
            class_name = names[int(box.cls[0])]
            if class_name not in INDOOR_CLASSES:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            detections.append(
                Detection(
                    class_name=class_name,
                    conf=float(box.conf[0]),
                    bbox=(x1, y1, x2, y2),
                    uv=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                )
            )
        return detections


def _select_device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
