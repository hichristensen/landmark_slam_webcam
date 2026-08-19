"""Webcam / video capture and camera intrinsics."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


def _load_calib(path: Path) -> dict[str, float]:
    data: dict[str, float] = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = float(value.strip())
    return data


def default_intrinsics(width: int, height: int, hfov_deg: float = 60.0) -> Intrinsics:
    hfov = np.deg2rad(hfov_deg)
    fx = width / (2.0 * np.tan(hfov / 2.0))
    fy = fx
    return Intrinsics(fx=fx, fy=fy, cx=width / 2.0, cy=height / 2.0, width=width, height=height)


def load_intrinsics(path: str | Path, width: int, height: int) -> Intrinsics:
    data = _load_calib(Path(path))
    return Intrinsics(
        fx=data["fx"],
        fy=data["fy"],
        cx=data.get("cx", width / 2.0),
        cy=data.get("cy", height / 2.0),
        width=width,
        height=height,
    )


class FrameSource:
    def __init__(self, camera: int | None = 0, video: str | None = None):
        if video:
            self.cap = cv2.VideoCapture(video)
            self.label = video
        else:
            index = 0 if camera is None else camera
            backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(index, backend)
            self.label = f"camera {index}"
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open {self.label}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    @property
    def size(self) -> tuple[int, int]:
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        return width, height

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.cap.read()

    def release(self) -> None:
        self.cap.release()
