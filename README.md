# Landmark SLAM (GTSAM + YOLO)

Online monocular SLAM for a Mac webcam. YOLO detects standard indoor objects,
GTSAM iSAM2 estimates camera poses and 3D landmarks, and the GUI shows the
camera feed plus live 2D (top-down) and 3D maps.

This is **not** a recorded-video-only demo. The default source is the live camera.

## Mac setup

```bash
cd landmark_slam
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --camera 0
```

The first run downloads `yolov8n.pt`. macOS will prompt for **Camera** permission
for Terminal, iTerm, or Cursor — allow it, then rerun.

If `pip install gtsam` has no wheel for your Python:

```bash
conda install -c conda-forge gtsam
```

GTSAM's current Mac wheels need NumPy 1.x; `requirements.txt` already pins `numpy<2`.

Ultralytics uses Apple MPS when available, otherwise CPU.

### Optional camera calibration

A rough FOV-based `K` is used by default. For better triangulation, print a
9×6 chessboard and run:

```bash
python calibrate.py --camera 0 --out intrinsics.yaml
python main.py --camera 0 --calib intrinsics.yaml
```

## Controls

OpenCV windows (`Camera`, `2D Map`):

| Key | Action |
| --- | --- |
| `q` | Quit |
| `r` | Reset the map |
| `s` | Save screenshots |

The Open3D `3D Map` window uses mouse rotate / zoom / pan. If Open3D fails to
import, the app still runs with camera + 2D map only.

## Usage

```bash
python main.py --camera 0
python main.py --video clip.mp4          # debug only
python main.py --camera 0 --calib intrinsics.yaml
python main.py --camera 0 --conf 0.45 --model yolov8n.pt
```

Walk around a room so chairs, tables, monitors, bottles, and similar static
objects are visible from more than one viewpoint. People and other moving
classes are ignored and never enter the map.

Scale is monocular (first keyframe translation is unit length).

## Indoor landmarks

Mapped COCO classes: chair, couch, bed, dining table, potted plant, tv, laptop,
keyboard, mouse, remote, microwave, oven, toaster, sink, refrigerator, toilet,
bottle, wine glass, cup, bowl, book, clock, vase.

Everything else (including `person`) is dropped.
