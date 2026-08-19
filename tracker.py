"""Greedy IoU + class tracking and map-landmark re-association."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from detector import Detection


@dataclass
class Track:
    track_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    uv: tuple[float, float]
    conf: float
    hits: int = 1
    age: int = 0
    time_since_update: int = 0
    landmark_id: int | None = None
    missed: bool = False


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class LandmarkTracker:
    def __init__(self, iou_thresh: float = 0.3, max_age: int = 20, max_center_dist: float = 120.0):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.max_center_dist = max_center_dist
        self.next_id = 1
        self.tracks: dict[int, Track] = {}

    def update(self, detections: list[Detection]) -> list[Track]:
        track_ids = list(self.tracks)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        def _apply(tid: int, det: Detection) -> None:
            track = self.tracks[tid]
            track.bbox = det.bbox
            track.uv = det.uv
            track.conf = det.conf
            track.hits += 1
            track.age += 1
            track.time_since_update = 0
            track.missed = False
            matched_tracks.add(tid)

        iou_pairs: list[tuple[float, int, int]] = []
        for ti, tid in enumerate(track_ids):
            track = self.tracks[tid]
            for di, det in enumerate(detections):
                if det.class_name != track.class_name:
                    continue
                score = _iou(track.bbox, det.bbox)
                if score >= self.iou_thresh:
                    iou_pairs.append((score, ti, di))
        iou_pairs.sort(reverse=True)
        for _, ti, di in iou_pairs:
            tid = track_ids[ti]
            if tid in matched_tracks or di in matched_dets:
                continue
            _apply(tid, detections[di])
            matched_dets.add(di)

        dist_pairs: list[tuple[float, int, int]] = []
        for ti, tid in enumerate(track_ids):
            if tid in matched_tracks:
                continue
            track = self.tracks[tid]
            for di, det in enumerate(detections):
                if di in matched_dets or det.class_name != track.class_name:
                    continue
                dist = float(np.hypot(track.uv[0] - det.uv[0], track.uv[1] - det.uv[1]))
                if dist <= self.max_center_dist:
                    dist_pairs.append((dist, ti, di))
        dist_pairs.sort()
        for _, ti, di in dist_pairs:
            tid = track_ids[ti]
            if tid in matched_tracks or di in matched_dets:
                continue
            _apply(tid, detections[di])
            matched_dets.add(di)

        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = Track(
                track_id=tid,
                class_name=det.class_name,
                bbox=det.bbox,
                uv=det.uv,
                conf=det.conf,
            )
            matched_tracks.add(tid)

        stale: list[int] = []
        for tid, track in self.tracks.items():
            if tid in matched_tracks:
                continue
            track.age += 1
            track.time_since_update += 1
            track.missed = True
            if track.time_since_update > self.max_age:
                stale.append(tid)
        for tid in stale:
            del self.tracks[tid]

        return [t for t in self.tracks.values() if not t.missed]

    def associate_projections(
        self,
        projections: list[tuple[int, str, float, float]],
        pixel_thresh: float = 50.0,
    ) -> None:
        """Bind unmatched tracks to nearby projected map landmarks of the same class."""
        used_lms: set[int] = set()
        for track in self.tracks.values():
            if track.missed or track.landmark_id is not None:
                continue
            best_id = None
            best_dist = pixel_thresh
            for lm_id, class_name, u, v in projections:
                if class_name != track.class_name or lm_id in used_lms:
                    continue
                dist = float(np.hypot(track.uv[0] - u, track.uv[1] - v))
                if dist < best_dist:
                    best_dist = dist
                    best_id = lm_id
            if best_id is not None:
                track.landmark_id = best_id
                used_lms.add(best_id)

    def reset(self) -> None:
        self.next_id = 1
        self.tracks.clear()
