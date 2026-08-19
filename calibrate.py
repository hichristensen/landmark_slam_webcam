#!/usr/bin/env python3
"""Estimate webcam intrinsics from a chessboard and write a YAML file."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from camera import FrameSource


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate webcam intrinsics")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--cols", type=int, default=9, help="Inner corners along width")
    parser.add_argument("--rows", type=int, default=6, help="Inner corners along height")
    parser.add_argument("--square", type=float, default=0.025, help="Square size in meters")
    parser.add_argument("--out", type=str, default="intrinsics.yaml")
    parser.add_argument("--frames", type=int, default=20, help="Number of samples to collect")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = FrameSource(camera=args.camera)
    pattern = (args.cols, args.rows)
    objp = np.zeros((args.rows * args.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0 : args.cols, 0 : args.rows].T.reshape(-1, 2) * args.square

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    print("Show the chessboard to the camera. Press SPACE to capture, q to finish.")
    try:
        while True:
            ok, frame = source.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, pattern)
            vis = frame.copy()
            if found:
                cv2.drawChessboardCorners(vis, pattern, corners, found)
            cv2.putText(
                vis,
                f"samples {len(obj_points)}/{args.frames}   SPACE capture   q finish",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 180),
                2,
            )
            cv2.imshow("Calibrate", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and found:
                refined = cv2.cornerSubPix(
                    gray,
                    corners,
                    (11, 11),
                    (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
                )
                obj_points.append(objp)
                img_points.append(refined)
                image_size = (gray.shape[1], gray.shape[0])
                print(f"Captured {len(obj_points)}")
                if len(obj_points) >= args.frames:
                    break
    finally:
        source.release()
        cv2.destroyAllWindows()

    if len(obj_points) < 5 or image_size is None:
        raise SystemExit("Need at least 5 chessboard samples.")

    ok, k, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, image_size, None, None)
    if not ok:
        raise SystemExit("Calibration failed.")
    out = Path(args.out)
    out.write_text(
        "\n".join(
            [
                f"fx: {k[0, 0]:.6f}",
                f"fy: {k[1, 1]:.6f}",
                f"cx: {k[0, 2]:.6f}",
                f"cy: {k[1, 2]:.6f}",
                f"k1: {dist[0, 0]:.8f}",
                f"k2: {dist[0, 1]:.8f}",
                f"p1: {dist[0, 2]:.8f}",
                f"p2: {dist[0, 3]:.8f}",
                f"k3: {dist[0, 4]:.8f}",
                "",
            ]
        )
    )
    print(f"Wrote {out.resolve()}")
    print(f"fx={k[0, 0]:.1f} fy={k[1, 1]:.1f} cx={k[0, 2]:.1f} cy={k[1, 2]:.1f}")


if __name__ == "__main__":
    main()
