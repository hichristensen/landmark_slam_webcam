"""OpenCV camera / 2D map views and optional Open3D 3D map."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from detector import class_color_bgr, class_color_rgb
from slam import SlamState
from tracker import Track

MAP_SIZE = 720


def draw_camera(frame: np.ndarray, tracks: list[Track], state: SlamState, fps: float) -> np.ndarray:
    vis = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.bbox)
        color = class_color_bgr(track.class_name)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        if track.landmark_id is not None:
            label = f"{track.class_name}-{track.landmark_id}"
        else:
            label = f"{track.class_name} t{track.track_id}"
        cv2.putText(vis, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        u, v = int(track.uv[0]), int(track.uv[1])
        cv2.circle(vis, (u, v), 3, color, -1)

    hud = [
        f"fps {fps:.1f}",
        f"kf {state.n_keyframes}  lm {state.n_landmarks}",
        f"VO inliers {state.vo_inliers}  flow {state.vo_flow:.1f}px",
        state.status,
        "q quit   r reset   s screenshot",
    ]
    y = 22
    for line in hud:
        cv2.putText(vis, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        y += 22
    return vis


def draw_map2d(state: SlamState) -> np.ndarray:
    canvas = np.full((MAP_SIZE, MAP_SIZE, 3), 18, dtype=np.uint8)
    for i in range(0, MAP_SIZE, 48):
        cv2.line(canvas, (i, 0), (i, MAP_SIZE - 1), (32, 32, 32), 1)
        cv2.line(canvas, (0, i), (MAP_SIZE - 1, i), (32, 32, 32), 1)

    points: list[np.ndarray] = []
    if state.pose_xyz:
        points.extend(state.pose_xyz)
    points.extend(lm.xyz for lm in state.landmarks)
    if not points:
        cv2.putText(
            canvas,
            "Move the camera to initialize the map",
            (40, MAP_SIZE // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        return canvas

    xs = np.array([p[0] for p in points], dtype=np.float64)
    zs = np.array([p[2] for p in points], dtype=np.float64)
    span = max(float(xs.max() - xs.min()), float(zs.max() - zs.min()), 1.0)
    margin = 0.2 * span
    minx, maxx = float(xs.min()) - margin, float(xs.max()) + margin
    minz, maxz = float(zs.min()) - margin, float(zs.max()) + margin
    span_x = max(maxx - minx, 1e-6)
    span_z = max(maxz - minz, 1e-6)

    def to_px(x: float, z: float) -> tuple[int, int]:
        u = int((x - minx) / span_x * (MAP_SIZE - 1))
        v = int((1.0 - (z - minz) / span_z) * (MAP_SIZE - 1))
        return int(np.clip(u, 0, MAP_SIZE - 1)), int(np.clip(v, 0, MAP_SIZE - 1))

    origin = to_px(0.0, 0.0)
    cv2.drawMarker(canvas, origin, (80, 80, 200), cv2.MARKER_CROSS, 14, 2)

    path = [to_px(float(p[0]), float(p[2])) for p in state.pose_xyz]
    if len(path) >= 2:
        cv2.polylines(canvas, [np.array(path, dtype=np.int32)], False, (80, 200, 255), 2)
    for pt in path:
        cv2.circle(canvas, pt, 3, (80, 200, 255), -1)

    if state.current_mat is not None:
        t = state.current_mat[:3, 3]
        fwd = state.current_mat[:3, 2]
        p0 = to_px(float(t[0]), float(t[2]))
        p1 = to_px(float(t[0] + 0.4 * fwd[0]), float(t[2] + 0.4 * fwd[2]))
        cv2.arrowedLine(canvas, p0, p1, (0, 255, 180), 2, tipLength=0.35)
        cv2.circle(canvas, p0, 5, (0, 255, 180), -1)

    for lm in state.landmarks:
        px = to_px(float(lm.xyz[0]), float(lm.xyz[2]))
        color = class_color_bgr(lm.class_name)
        cv2.circle(canvas, px, 7, color, -1)
        cv2.putText(
            canvas,
            f"{lm.class_name}-{lm.landmark_id}",
            (px[0] + 8, px[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(canvas, "2D map  X right, Z forward", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    return canvas


class Map3D:
    def __init__(self) -> None:
        self.enabled = False
        self._first = True
        try:
            import open3d as o3d

            self.o3d = o3d
            self.vis = o3d.visualization.Visualizer()
            if not self.vis.create_window("3D Map", 960, 720, visible=True):
                return
            opt = self.vis.get_render_option()
            opt.background_color = np.array([0.07, 0.07, 0.09])
            opt.point_size = 14.0
            opt.line_width = 2.0
            self.frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.4)
            self.traj = o3d.geometry.LineSet()
            self.cloud = o3d.geometry.PointCloud()
            self.frustum = o3d.geometry.LineSet()
            self.vis.add_geometry(self.frame)
            self.vis.add_geometry(self.traj)
            self.vis.add_geometry(self.cloud)
            self.vis.add_geometry(self.frustum)
            self.enabled = True
        except Exception:
            self.enabled = False

    def update(self, state: SlamState) -> None:
        if not self.enabled:
            return
        o3d = self.o3d
        pts = [p.reshape(3) for p in state.pose_xyz]
        if len(pts) >= 2:
            self.traj.points = o3d.utility.Vector3dVector(np.vstack(pts))
            self.traj.lines = o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(pts) - 1)])
            self.traj.colors = o3d.utility.Vector3dVector([[0.3, 0.75, 1.0]] * (len(pts) - 1))
        else:
            self.traj.points = o3d.utility.Vector3dVector(np.zeros((0, 3)))
            self.traj.lines = o3d.utility.Vector2iVector(np.zeros((0, 2)))

        if state.landmarks:
            xyz = np.vstack([lm.xyz.reshape(3) for lm in state.landmarks])
            colors = np.array([class_color_rgb(lm.class_name) for lm in state.landmarks], dtype=np.float64)
            self.cloud.points = o3d.utility.Vector3dVector(xyz)
            self.cloud.colors = o3d.utility.Vector3dVector(colors)
        else:
            self.cloud.points = o3d.utility.Vector3dVector(np.zeros((0, 3)))
            self.cloud.colors = o3d.utility.Vector3dVector(np.zeros((0, 3)))

        if state.current_mat is not None:
            f_pts, f_lines = _frustum(state.current_mat)
            self.frustum.points = o3d.utility.Vector3dVector(f_pts)
            self.frustum.lines = o3d.utility.Vector2iVector(f_lines)
            self.frustum.colors = o3d.utility.Vector3dVector([[0.2, 1.0, 0.5]] * len(f_lines))
        else:
            self.frustum.points = o3d.utility.Vector3dVector(np.zeros((0, 3)))
            self.frustum.lines = o3d.utility.Vector2iVector(np.zeros((0, 2)))

        self.vis.update_geometry(self.traj)
        self.vis.update_geometry(self.cloud)
        self.vis.update_geometry(self.frustum)
        if self._first and (len(pts) > 0 or state.landmarks):
            self.vis.reset_view_point(True)
            self._first = False
        self.vis.poll_events()
        self.vis.update_renderer()

    def reset_view(self) -> None:
        self._first = True

    def close(self) -> None:
        if self.enabled:
            self.vis.destroy_window()
            self.enabled = False


def _frustum(t_wc: np.ndarray, scale: float = 0.35) -> tuple[np.ndarray, list[list[int]]]:
    width, height = 0.22 * scale / 0.35, 0.16 * scale / 0.35
    corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [width, height, scale],
            [width, -height, scale],
            [-width, -height, scale],
            [-width, height, scale],
        ],
        dtype=np.float64,
    )
    rot, trans = t_wc[:3, :3], t_wc[:3, 3]
    world = (rot @ corners.T).T + trans
    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    return world, lines


def save_screenshots(camera: np.ndarray, map2d: np.ndarray, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "camera.png"), camera)
    cv2.imwrite(str(folder / "map2d.png"), map2d)
