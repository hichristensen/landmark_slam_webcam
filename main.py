#!/usr/bin/env python3
"""Live landmark SLAM from a Mac webcam (GTSAM + YOLO)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from camera import FrameSource, default_intrinsics, load_intrinsics
from detector import IndoorDetector
from gui import Map3D, draw_camera, draw_map2d, save_screenshots
from slam import LandmarkSLAM
from tracker import LandmarkTracker
from vo import VisualOdometry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Landmark-based SLAM (GTSAM + YOLO)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=None, help="Webcam index (default: 0)")
    source.add_argument("--video", type=str, default=None, help="Optional video file for debugging")
    parser.add_argument("--calib", type=str, default=None, help="Intrinsics YAML from calibrate.py")
    parser.add_argument("--conf", type=float, default=0.4, help="YOLO confidence threshold")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Ultralytics YOLO weights")
    args = parser.parse_args()
    if args.camera is None and args.video is None:
        args.camera = 0
    return args


def main() -> None:
    args = parse_args()
    source = FrameSource(camera=args.camera, video=args.video)
    width, height = source.size
    if args.calib:
        intrinsics = load_intrinsics(args.calib, width, height)
    else:
        intrinsics = default_intrinsics(width, height)
    k = intrinsics.matrix()

    print("Loading YOLO...")
    detector = IndoorDetector(args.model, args.conf)
    tracker = LandmarkTracker()
    vo = VisualOdometry(k)
    slam = LandmarkSLAM(k, (width, height))
    map3d = Map3D()
    if not map3d.enabled:
        print("Open3D 3D map unavailable; continuing with camera + 2D map.")

    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
    cv2.namedWindow("2D Map", cv2.WINDOW_NORMAL)

    fps = 0.0
    last_t = time.time()
    screenshots = Path(__file__).resolve().parent / "screenshots"

    try:
        while True:
            ok, frame = source.read()
            if not ok or frame is None:
                print("End of stream.")
                break

            detections = detector.detect(frame)
            tracks = tracker.update(detections)
            vo_result = vo.update(frame)
            state = slam.process(tracks, vo_result)
            tracker.associate_projections(slam.project_landmarks())

            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

            camera_view = draw_camera(frame, tracks, state, fps)
            map_view = draw_map2d(state)
            cv2.imshow("Camera", camera_view)
            cv2.imshow("2D Map", map_view)
            map3d.update(state)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                save_screenshots(camera_view, map_view, screenshots)
                print(f"Saved screenshots to {screenshots}")
            if key == ord("r"):
                tracker.reset()
                vo.reset()
                slam = LandmarkSLAM(k, (width, height))
                map3d.reset_view()
                print("Map reset.")
    finally:
        map3d.close()
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
