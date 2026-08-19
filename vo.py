"""Sparse optical-flow visual odometry for keyframe relative poses."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VOResult:
    is_keyframe: bool
    is_first: bool
    R_c2_c1: np.ndarray
    t_c2_c1: np.ndarray
    n_inliers: int
    median_flow: float


class VisualOdometry:
    def __init__(self, k: np.ndarray, min_flow_px: float = 12.0, min_inliers: int = 40):
        self.k = k.astype(np.float64)
        self.min_flow_px = min_flow_px
        self.min_inliers = min_inliers
        self.kf_gray: np.ndarray | None = None
        self.kf_pts: np.ndarray | None = None
        self.frames_since_kf = 0
        self.min_kf_gap = 8

    def update(self, frame_bgr: np.ndarray) -> VOResult | None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.kf_gray is None:
            self._set_keyframe(gray)
            return VOResult(
                is_keyframe=True,
                is_first=True,
                R_c2_c1=np.eye(3),
                t_c2_c1=np.zeros(3),
                n_inliers=0,
                median_flow=0.0,
            )

        self.frames_since_kf += 1
        if self.kf_pts is None or len(self.kf_pts) < 8:
            self._set_keyframe(gray)
            return None

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.kf_gray,
            gray,
            self.kf_pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if next_pts is None or status is None:
            return None
        good_kf = self.kf_pts[status.ravel() == 1]
        good_cur = next_pts[status.ravel() == 1]
        if len(good_kf) < 8:
            return None

        flow = np.linalg.norm(good_cur - good_kf, axis=1)
        median_flow = float(np.median(flow))

        essential, mask = cv2.findEssentialMat(
            good_kf,
            good_cur,
            self.k,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0,
        )
        if essential is None:
            return None
        _, rot, trans, pose_mask = cv2.recoverPose(essential, good_kf, good_cur, self.k, mask=mask)
        n_inliers = int(pose_mask.sum()) if pose_mask is not None else 0
        trans = trans.reshape(3)
        angle = float(np.degrees(np.arccos(np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0))))

        enough_motion = median_flow >= self.min_flow_px or angle >= 8.0
        if (
            self.frames_since_kf >= self.min_kf_gap
            and n_inliers >= self.min_inliers
            and enough_motion
        ):
            self._set_keyframe(gray)
            return VOResult(
                is_keyframe=True,
                is_first=False,
                R_c2_c1=rot,
                t_c2_c1=trans,
                n_inliers=n_inliers,
                median_flow=median_flow,
            )
        return VOResult(
            is_keyframe=False,
            is_first=False,
            R_c2_c1=rot,
            t_c2_c1=trans,
            n_inliers=n_inliers,
            median_flow=median_flow,
        )

    def reset(self) -> None:
        self.kf_gray = None
        self.kf_pts = None
        self.frames_since_kf = 0

    def _set_keyframe(self, gray: np.ndarray) -> None:
        self.kf_gray = gray
        self.frames_since_kf = 0
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=800,
            qualityLevel=0.01,
            minDistance=8,
            blockSize=7,
        )
        self.kf_pts = pts
