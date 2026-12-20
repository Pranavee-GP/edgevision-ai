"""ByteTrack multi-object tracker with Kalman Filter and two-stage IoU association.

Implements the core ByteTrack algorithm (Zhang et al., ECCV 2022):
  1. Predict next state of active & lost tracks with an 8D constant-velocity Kalman Filter.
  2. Partition detections into high-confidence (score >= track_high_thresh) and
     low-confidence (track_low_thresh <= score < track_high_thresh).
  3. First association: match active/lost tracks with high-confidence detections via
     Hungarian algorithm on IoU cost matrix.
  4. Second association: recover occluded tracks by matching remaining active tracks
     with low-confidence detections.
  5. Initialize new tracks for unmatched high-confidence detections (>= new_track_thresh).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from edgevision.evaluation.evaluator import compute_iou_matrix


def xyxy_to_xyah(bbox: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, aspect_ratio, height]."""
    w = max(1.0, float(bbox[2] - bbox[0]))
    h = max(1.0, float(bbox[3] - bbox[1]))
    cx = float(bbox[0]) + w * 0.5
    cy = float(bbox[1]) + h * 0.5
    return np.array([cx, cy, w / h, h], dtype=np.float32)


def xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, aspect_ratio, height] to [x1, y1, x2, y2]."""
    cx, cy, a, h = float(xyah[0]), float(xyah[1]), max(0.05, float(xyah[2])), max(1.0, float(xyah[3]))
    w = a * h
    return np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32)


class KalmanBoxFilter:
    """8-state Kalman filter tracking (cx, cy, a, h, vx, vy, va, vh)."""

    def __init__(self) -> None:
        ndim = 4
        dt = 1.0
        self._motion_mat = np.eye(2 * ndim, dtype=np.float32)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float32)
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean = np.concatenate([measurement, np.zeros(4, dtype=np.float32)])
        h = max(10.0, float(measurement[3]))
        std = [
            2 * self._std_weight_position * h,
            2 * self._std_weight_position * h,
            1e-2,
            2 * self._std_weight_position * h,
            10 * self._std_weight_velocity * h,
            10 * self._std_weight_velocity * h,
            1e-5,
            10 * self._std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std)).astype(np.float32)
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = max(10.0, float(mean[3]))
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel])).astype(np.float32)
        new_mean = self._motion_mat @ mean
        new_cov = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return new_mean, new_cov

    def update(
        self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        h = max(10.0, float(mean[3]))
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        innovation_cov = np.diag(np.square(std)).astype(np.float32)
        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov

        kalman_gain = covariance @ self._update_mat.T @ np.linalg.inv(projected_cov)
        innovation = measurement - projected_mean
        new_mean = mean + kalman_gain @ innovation
        new_cov = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean.astype(np.float32), new_cov.astype(np.float32)


@dataclass
class Track:
    track_id: int
    class_id: int
    class_name: str
    score: float
    bbox: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    frame_id: int
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    is_activated: bool = True
    trajectory: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=45))

    @property
    def center(self) -> Tuple[float, float]:
        return (float((self.bbox[0] + self.bbox[2]) * 0.5), float((self.bbox[1] + self.bbox[3]) * 0.5))

    @property
    def velocity_px_per_frame(self) -> Tuple[float, float]:
        return (float(self.mean[4]), float(self.mean[5]))


class ByteTracker:
    """Real-time multi-object tracker using ByteTrack two-stage association."""

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.12,
        new_track_thresh: float = 0.50,
        match_thresh: float = 0.80,
        track_buffer: int = 30,
        max_trajectory_len: int = 45,
    ) -> None:
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self.max_trajectory_len = max_trajectory_len

        self.kf = KalmanBoxFilter()
        self.frame_id = 0
        self._next_id = 1
        self.tracked_tracks: List[Track] = []
        self.lost_tracks: List[Track] = []

    def reset(self) -> None:
        self.frame_id = 0
        self._next_id = 1
        self.tracked_tracks.clear()
        self.lost_tracks.clear()

    @staticmethod
    def _associate(
        tracks: List[Track],
        det_boxes: np.ndarray,
        det_classes: np.ndarray,
        cost_threshold: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not tracks or len(det_boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(det_boxes)))

        track_boxes = np.array([t.bbox for t in tracks], dtype=np.float32)
        iou_mat = compute_iou_matrix(track_boxes, det_boxes)
        cost_mat = 1.0 - iou_mat

        # Penalize cross-class matches so forklifts cannot steal worker IDs
        for ti, t in enumerate(tracks):
            for di in range(len(det_classes)):
                if int(det_classes[di]) != t.class_id:
                    cost_mat[ti, di] = 1.0

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        matches: List[Tuple[int, int]] = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(det_boxes)))

        for r, c in zip(row_ind, col_ind):
            if cost_mat[r, c] <= cost_threshold:
                matches.append((int(r), int(c)))
                unmatched_tracks.discard(int(r))
                unmatched_dets.discard(int(c))

        return matches, sorted(unmatched_tracks), sorted(unmatched_dets)

    def update(
        self,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        class_names_map: dict[int, str],
    ) -> List[Track]:
        """Update tracker state with current frame detections and return active tracks."""
        self.frame_id += 1

        if len(boxes_xyxy) == 0:
            boxes_xyxy = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            class_ids = np.zeros((0,), dtype=np.int64)

        # Predict new locations for all active & lost tracks
        for t in self.tracked_tracks + self.lost_tracks:
            t.mean, t.covariance = self.kf.predict(t.mean, t.covariance)
            t.bbox = xyah_to_xyxy(t.mean[:4])
            t.age += 1
            t.time_since_update += 1

        # Partition detections into high- and low-confidence tiers
        high_mask = scores >= self.track_high_thresh
        low_mask = (scores >= self.track_low_thresh) & (~high_mask)

        high_boxes, high_scores, high_cls = boxes_xyxy[high_mask], scores[high_mask], class_ids[high_mask]
        low_boxes, low_scores, low_cls = boxes_xyxy[low_mask], scores[low_mask], class_ids[low_mask]

        # Stage 1: Match active + lost pool against high-confidence detections
        pool = self.tracked_tracks + self.lost_tracks
        matches_1, u_pool_idx, u_high_idx = self._associate(
            pool, high_boxes, high_cls, cost_threshold=self.match_thresh
        )

        new_tracked: List[Track] = []
        for ti, di in matches_1:
            t = pool[ti]
            meas = xyxy_to_xyah(high_boxes[di])
            t.mean, t.covariance = self.kf.update(t.mean, t.covariance, meas)
            t.bbox = high_boxes[di].astype(np.float32)
            t.score = float(high_scores[di])
            t.frame_id = self.frame_id
            t.hits += 1
            t.time_since_update = 0
            t.is_activated = True
            t.trajectory.append(t.center)
            new_tracked.append(t)

        # Stage 2: Match remaining recently-active tracks against low-confidence detections
        rem_active = [pool[i] for i in u_pool_idx if pool[i] in self.tracked_tracks]
        rem_lost = [pool[i] for i in u_pool_idx if pool[i] in self.lost_tracks]

        matches_2, u_rem_active_idx, _ = self._associate(
            rem_active, low_boxes, low_cls, cost_threshold=0.55
        )
        for ti, di in matches_2:
            t = rem_active[ti]
            meas = xyxy_to_xyah(low_boxes[di])
            t.mean, t.covariance = self.kf.update(t.mean, t.covariance, meas)
            t.bbox = low_boxes[di].astype(np.float32)
            t.score = float(low_scores[di])
            t.frame_id = self.frame_id
            t.hits += 1
            t.time_since_update = 0
            t.is_activated = True
            t.trajectory.append(t.center)
            new_tracked.append(t)

        # Transition unmatched active tracks to lost
        new_lost: List[Track] = []
        for idx in u_rem_active_idx:
            t = rem_active[idx]
            if t.time_since_update <= self.track_buffer:
                new_lost.append(t)
        for t in rem_lost:
            if t.time_since_update <= self.track_buffer:
                new_lost.append(t)

        # Initialize brand-new tracks for unmatched high-confidence detections
        for di in u_high_idx:
            if float(high_scores[di]) < self.new_track_thresh:
                continue
            bbox = high_boxes[di].astype(np.float32)
            meas = xyxy_to_xyah(bbox)
            mean, cov = self.kf.initiate(meas)
            cid = int(high_cls[di])
            track = Track(
                track_id=self._next_id,
                class_id=cid,
                class_name=class_names_map.get(cid, str(cid)),
                score=float(high_scores[di]),
                bbox=bbox,
                mean=mean,
                covariance=cov,
                frame_id=self.frame_id,
                trajectory=deque(maxlen=self.max_trajectory_len),
            )
            track.trajectory.append(track.center)
            self._next_id += 1
            new_tracked.append(track)

        self.tracked_tracks = new_tracked
        self.lost_tracks = new_lost
        return list(self.tracked_tracks)
