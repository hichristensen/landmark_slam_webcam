"""Incremental landmark SLAM backend using GTSAM iSAM2."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import gtsam
import numpy as np
from gtsam import symbol_shorthand

from tracker import Track

X = symbol_shorthand.X
L = symbol_shorthand.L

MIN_TRACK_HITS = 3
MIN_PARALLAX_DEG = 2.0
REPROJ_RADIUS = 50.0


@dataclass
class LandmarkEstimate:
    landmark_id: int
    class_name: str
    xyz: np.ndarray


@dataclass
class SlamState:
    pose_xyz: list[np.ndarray] = field(default_factory=list)
    pose_mats: list[np.ndarray] = field(default_factory=list)
    landmarks: list[LandmarkEstimate] = field(default_factory=list)
    current_mat: np.ndarray | None = None
    n_keyframes: int = 0
    n_landmarks: int = 0
    vo_inliers: int = 0
    vo_flow: float = 0.0
    status: str = "waiting for motion"


def _between_from_opencv(rot: np.ndarray, trans: np.ndarray) -> gtsam.Pose3:
    trans = trans.reshape(3)
    rot_12 = rot.T
    trans_12 = -rot.T @ trans
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot_12
    mat[:3, 3] = trans_12
    return gtsam.Pose3(mat)


def _world_to_cam(pose: gtsam.Pose3) -> tuple[np.ndarray, np.ndarray]:
    cam_from_world = pose.inverse()
    rot = np.asarray(cam_from_world.rotation().matrix(), dtype=np.float64)
    trans = np.asarray(cam_from_world.translation(), dtype=np.float64).reshape(3)
    return rot, trans


def _project(pose: gtsam.Pose3, k: np.ndarray, xyz: np.ndarray) -> tuple[float, float] | None:
    rot, trans = _world_to_cam(pose)
    cam = rot @ xyz.reshape(3) + trans
    if cam[2] <= 0.15:
        return None
    uv = k @ cam
    return float(uv[0] / uv[2]), float(uv[1] / uv[2])


def _in_front(pose: gtsam.Pose3, xyz: np.ndarray) -> bool:
    rot, trans = _world_to_cam(pose)
    return float((rot @ xyz.reshape(3) + trans)[2]) > 0.15


def _triangulate(
    k: np.ndarray,
    pose_a: gtsam.Pose3,
    pose_b: gtsam.Pose3,
    uv_a: tuple[float, float],
    uv_b: tuple[float, float],
) -> np.ndarray | None:
    rot_a, trans_a = _world_to_cam(pose_a)
    rot_b, trans_b = _world_to_cam(pose_b)
    proj_a = k @ np.hstack([rot_a, trans_a.reshape(3, 1)])
    proj_b = k @ np.hstack([rot_b, trans_b.reshape(3, 1)])
    homog = cv2.triangulatePoints(
        proj_a,
        proj_b,
        np.array(uv_a, dtype=np.float64).reshape(2, 1),
        np.array(uv_b, dtype=np.float64).reshape(2, 1),
    )
    if abs(float(homog[3, 0])) < 1e-9:
        return None
    xyz = (homog[:3, 0] / homog[3, 0]).reshape(3)
    if not np.all(np.isfinite(xyz)):
        return None
    if not _in_front(pose_a, xyz) or not _in_front(pose_b, xyz):
        return None
    return xyz


def _parallax_deg(
    pose_a: gtsam.Pose3,
    pose_b: gtsam.Pose3,
    uv_a: tuple[float, float],
    uv_b: tuple[float, float],
    k_inv: np.ndarray,
) -> float:
    def bearing(pose: gtsam.Pose3, uv: tuple[float, float]) -> np.ndarray:
        ray = k_inv @ np.array([uv[0], uv[1], 1.0], dtype=np.float64)
        ray = ray / (np.linalg.norm(ray) + 1e-9)
        rot_wc = np.asarray(pose.rotation().matrix(), dtype=np.float64)
        vec = rot_wc @ ray
        return vec / (np.linalg.norm(vec) + 1e-9)

    dot = float(np.clip(np.dot(bearing(pose_a, uv_a), bearing(pose_b, uv_b)), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


class LandmarkSLAM:
    def __init__(self, k: np.ndarray, image_size: tuple[int, int]):
        self.k = k.astype(np.float64)
        self.k_inv = np.linalg.inv(self.k)
        self.width, self.height = image_size
        self.cal3 = gtsam.Cal3_S2(float(k[0, 0]), float(k[1, 1]), 0.0, float(k[0, 2]), float(k[1, 2]))

        params = gtsam.ISAM2Params()
        params.setRelinearizeThreshold(0.01)
        params.relinearizeSkip = 1
        self.isam = gtsam.ISAM2(params)
        self.result = gtsam.Values()

        self.pose_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.08, 0.08, 0.08, 0.15, 0.15, 0.15]))
        self.odom_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.12, 0.12, 0.12, 0.35, 0.35, 0.35]))
        self.meas_noise = gtsam.noiseModel.Isotropic.Sigma(2, 4.0)

        self.next_pose_idx = 0
        self.next_landmark_id = 0
        self.bootstrapped = False
        self.last_pose = gtsam.Pose3()
        self.pose_indices: list[int] = []
        self.pending_obs: dict[int, list[tuple[int, float, float]]] = {}
        self.lm_class: dict[int, str] = {}
        self.initialized: set[int] = set()
        self.status = "waiting for motion"
        self.vo_inliers = 0
        self.vo_flow = 0.0
        self._pending_idx: int | None = None
        self._pending_pose = gtsam.Pose3()

    def process(self, tracks: list[Track], vo) -> SlamState:
        if vo is not None:
            self.vo_inliers = vo.n_inliers
            self.vo_flow = vo.median_flow
            if vo.is_keyframe:
                self._add_keyframe(tracks, vo)
        self._associate_tracks(tracks)
        return self.state()

    def project_landmarks(self) -> list[tuple[int, str, float, float]]:
        if not self.bootstrapped:
            return []
        out: list[tuple[int, str, float, float]] = []
        for lm_id in self.initialized:
            key = L(lm_id)
            if not self.result.exists(key):
                continue
            xyz = np.asarray(self.result.atPoint3(key), dtype=np.float64).reshape(3)
            uv = _project(self.last_pose, self.k, xyz)
            if uv is None:
                continue
            u, v = uv
            if 0 <= u < self.width and 0 <= v < self.height:
                out.append((lm_id, self.lm_class[lm_id], u, v))
        return out

    def state(self) -> SlamState:
        pose_xyz: list[np.ndarray] = []
        pose_mats: list[np.ndarray] = []
        for idx in self.pose_indices:
            key = X(idx)
            if not self.result.exists(key):
                continue
            pose = self.result.atPose3(key)
            pose_xyz.append(np.asarray(pose.translation(), dtype=np.float64).reshape(3))
            pose_mats.append(np.asarray(pose.matrix(), dtype=np.float64))
        landmarks = []
        for lm_id in sorted(self.initialized):
            key = L(lm_id)
            if not self.result.exists(key):
                continue
            xyz = np.asarray(self.result.atPoint3(key), dtype=np.float64).reshape(3)
            landmarks.append(LandmarkEstimate(lm_id, self.lm_class[lm_id], xyz))
        current = np.asarray(self.last_pose.matrix(), dtype=np.float64) if self.bootstrapped else None
        return SlamState(
            pose_xyz=pose_xyz,
            pose_mats=pose_mats,
            landmarks=landmarks,
            current_mat=current,
            n_keyframes=len(self.pose_indices),
            n_landmarks=len(landmarks),
            vo_inliers=self.vo_inliers,
            vo_flow=self.vo_flow,
            status=self.status,
        )

    def _add_keyframe(self, tracks: list[Track], vo) -> None:
        graph = gtsam.NonlinearFactorGraph()
        initial = gtsam.Values()

        if not self.bootstrapped:
            pose_idx = 0
            origin = gtsam.Pose3()
            graph.add(gtsam.PriorFactorPose3(X(0), origin, self.pose_noise))
            initial.insert(X(0), origin)
            pose_est = origin
        else:
            pose_idx = self.next_pose_idx
            odom = _between_from_opencv(vo.R_c2_c1, vo.t_c2_c1)
            pose_est = self.last_pose.compose(odom)
            graph.add(gtsam.BetweenFactorPose3(X(pose_idx - 1), X(pose_idx), odom, self.odom_noise))
            initial.insert(X(pose_idx), pose_est)

        self._pending_idx = pose_idx
        self._pending_pose = pose_est
        self._add_observations(graph, initial, tracks, pose_idx, pose_est)

        try:
            self.isam.update(graph, initial)
            self.result = self.isam.calculateEstimate()
            if self.result.exists(X(pose_idx)):
                self.last_pose = self.result.atPose3(X(pose_idx))
            else:
                self.last_pose = pose_est
            self.next_pose_idx = pose_idx + 1
            self.pose_indices.append(pose_idx)
            self.bootstrapped = True
            self.status = f"keyframes={len(self.pose_indices)} landmarks={len(self.initialized)}"
            self._pending_idx = None
        except Exception as exc:
            self.status = f"iSAM2 skip: {exc}"
            self._pending_idx = None

    def _add_observations(
        self,
        graph: gtsam.NonlinearFactorGraph,
        initial: gtsam.Values,
        tracks: list[Track],
        pose_idx: int,
        pose_est: gtsam.Pose3,
    ) -> None:
        for track in tracks:
            if track.hits < MIN_TRACK_HITS:
                continue
            u, v = track.uv
            if track.landmark_id is not None and track.landmark_id in self.initialized:
                lm_id = track.landmark_id
                if self.result.exists(L(lm_id)):
                    xyz = np.asarray(self.result.atPoint3(L(lm_id)), dtype=np.float64).reshape(3)
                    if not _in_front(pose_est, xyz):
                        continue
                graph.add(self._proj_factor(u, v, pose_idx, lm_id))
                continue

            obs = self.pending_obs.setdefault(track.track_id, [])
            obs.append((pose_idx, u, v))
            if track.landmark_id is None:
                created = self._try_init_landmark(graph, initial, track, obs)
                if created is None:
                    continue
                track.landmark_id = created
            elif track.landmark_id not in self.initialized:
                self._try_init_landmark(graph, initial, track, obs)

    def _try_init_landmark(
        self,
        graph: gtsam.NonlinearFactorGraph,
        initial: gtsam.Values,
        track: Track,
        obs: list[tuple[int, float, float]],
    ) -> int | None:
        if len(obs) < 2:
            return None
        pose_b_idx, ub, vb = obs[-1]
        for pose_a_idx, ua, va in reversed(obs[:-1]):
            pose_a = self._pose_lookup(pose_a_idx)
            pose_b = self._pose_lookup(pose_b_idx)
            if pose_a is None or pose_b is None:
                continue
            if _parallax_deg(pose_a, pose_b, (ua, va), (ub, vb), self.k_inv) < MIN_PARALLAX_DEG:
                continue
            xyz = _triangulate(self.k, pose_a, pose_b, (ua, va), (ub, vb))
            if xyz is None:
                continue
            lm_id = self.next_landmark_id
            self.next_landmark_id += 1
            initial.insert(L(lm_id), gtsam.Point3(float(xyz[0]), float(xyz[1]), float(xyz[2])))
            for pidx, ou, ov in obs:
                graph.add(self._proj_factor(ou, ov, pidx, lm_id))
            self.lm_class[lm_id] = track.class_name
            self.initialized.add(lm_id)
            self.pending_obs.pop(track.track_id, None)
            return lm_id
        return None

    def _pose_lookup(self, idx: int) -> gtsam.Pose3 | None:
        if getattr(self, "_pending_idx", None) == idx:
            return self._pending_pose
        key = X(idx)
        if self.result.exists(key):
            return self.result.atPose3(key)
        return None

    def _proj_factor(self, u: float, v: float, pose_idx: int, lm_id: int):
        return gtsam.GenericProjectionFactorCal3_S2(
            gtsam.Point2(float(u), float(v)),
            self.meas_noise,
            X(pose_idx),
            L(lm_id),
            self.cal3,
        )

    def _associate_tracks(self, tracks: list[Track]) -> None:
        projections = self.project_landmarks()
        used = {t.landmark_id for t in tracks if t.landmark_id is not None}
        for track in tracks:
            if track.landmark_id is not None or track.hits < MIN_TRACK_HITS:
                continue
            best_id = None
            best_dist = REPROJ_RADIUS
            for lm_id, class_name, u, v in projections:
                if class_name != track.class_name or lm_id in used:
                    continue
                dist = float(np.hypot(track.uv[0] - u, track.uv[1] - v))
                if dist < best_dist:
                    best_dist = dist
                    best_id = lm_id
            if best_id is not None:
                track.landmark_id = best_id
                used.add(best_id)
