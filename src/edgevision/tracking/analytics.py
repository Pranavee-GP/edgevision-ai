"""Real-time industrial movement analysis, PPE compliance, and safety alert engine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from edgevision.config import AnalyticsConfig
from edgevision.tracking.bytetrack import Track


@dataclass
class SafetyAlert:
    alert_type: str       # PROXIMITY_HAZARD | RESTRICTED_ZONE | PPE_VIOLATION
    severity: str         # CRITICAL | WARNING
    message: str
    track_ids: List[int] = field(default_factory=list)


@dataclass
class TrackTelemetry:
    track_id: int
    class_name: str
    confidence: float
    bbox: List[float]
    speed_mps: float
    in_restricted_zone: bool
    ppe_compliant: bool | None = None


@dataclass
class FrameAnalytics:
    frame_index: int
    active_counts: Dict[str, int]
    total_unique_ids: int
    tracks: List[TrackTelemetry]
    alerts: List[SafetyAlert]
    inference_ms: float
    fps: float


class MovementAnalyticsEngine:
    """Analyzes tracked objects for speed, zone intrusion, proximity hazards, and PPE."""

    def __init__(self, config: AnalyticsConfig | None = None) -> None:
        self.config = config or AnalyticsConfig()
        self.seen_track_ids: set[int] = set()
        self.total_alerts_by_type: Dict[str, int] = {
            "PROXIMITY_HAZARD": 0,
            "RESTRICTED_ZONE": 0,
            "PPE_VIOLATION": 0,
        }

    def reset(self) -> None:
        self.seen_track_ids.clear()
        for k in self.total_alerts_by_type:
            self.total_alerts_by_type[k] = 0

    def get_restricted_polygon(self, frame_w: int, frame_h: int) -> np.ndarray:
        pts = [
            [int(pt[0] * frame_w), int(pt[1] * frame_h)]
            for pt in self.config.restricted_zone_norm
        ]
        return np.array(pts, dtype=np.int32)

    @staticmethod
    def _box_overlap_ratio(inner: np.ndarray, outer: np.ndarray) -> float:
        ix1 = max(float(inner[0]), float(outer[0]))
        iy1 = max(float(inner[1]), float(outer[1]))
        ix2 = min(float(inner[2]), float(outer[2]))
        iy2 = min(float(inner[3]), float(outer[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_inner = max(1.0, (float(inner[2]) - float(inner[0])) * (float(inner[3]) - float(inner[1])))
        return inter / area_inner

    def analyze_frame(
        self,
        frame_index: int,
        frame_shape: Tuple[int, int],
        tracks: Sequence[Track],
        all_detections: Sequence,
        inference_ms: float,
    ) -> FrameAnalytics:
        frame_h, frame_w = frame_shape
        poly = self.get_restricted_polygon(frame_w, frame_h)

        active_counts: Dict[str, int] = {}
        alerts: List[SafetyAlert] = []
        telemetries: List[TrackTelemetry] = []

        # Collect hardhat & safety_vest detections for worker PPE verification
        hardhat_boxes = [d.bbox for d in all_detections if d.class_name == "hardhat"]
        vest_boxes = [d.bbox for d in all_detections if d.class_name == "safety_vest"]

        workers: List[Track] = []
        forklifts: List[Track] = []

        for t in tracks:
            self.seen_track_ids.add(t.track_id)
            active_counts[t.class_name] = active_counts.get(t.class_name, 0) + 1

            # Speed estimation from recent trajectory displacement
            speed_px_frame = 0.0
            if len(t.trajectory) >= 2:
                window = min(5, len(t.trajectory) - 1)
                p1 = t.trajectory[-1 - window]
                p2 = t.trajectory[-1]
                speed_px_frame = math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / float(window)
            speed_mps = (speed_px_frame * self.config.fps_reference) / max(1.0, self.config.pixels_per_meter)

            cx, cy = t.center
            in_zone = cv2.pointPolygonTest(poly, (cx, cy), False) >= 0

            ppe_ok: bool | None = None
            if t.class_name == "worker":
                workers.append(t)
                # Expand worker box slightly upward for hardhat overlap
                wb = t.bbox.copy()
                wb[1] = max(0.0, wb[1] - 0.12 * (wb[3] - wb[1]))
                has_hh = any(self._box_overlap_ratio(hb, wb) >= 0.35 for hb in hardhat_boxes)
                has_sv = any(self._box_overlap_ratio(vb, wb) >= 0.35 for vb in vest_boxes)
                ppe_ok = has_hh and has_sv
                if not ppe_ok:
                    missing = []
                    if not has_hh:
                        missing.append("hardhat")
                    if not has_sv:
                        missing.append("safety_vest")
                    alerts.append(
                        SafetyAlert(
                            alert_type="PPE_VIOLATION",
                            severity="WARNING",
                            message=f"Worker #{t.track_id} missing {', '.join(missing)}",
                            track_ids=[t.track_id],
                        )
                    )
                    self.total_alerts_by_type["PPE_VIOLATION"] += 1

                if in_zone:
                    alerts.append(
                        SafetyAlert(
                            alert_type="RESTRICTED_ZONE",
                            severity="CRITICAL",
                            message=f"Worker #{t.track_id} entered RESTRICTED ZONE",
                            track_ids=[t.track_id],
                        )
                    )
                    self.total_alerts_by_type["RESTRICTED_ZONE"] += 1

            elif t.class_name == "forklift":
                forklifts.append(t)

            telemetries.append(
                TrackTelemetry(
                    track_id=t.track_id,
                    class_name=t.class_name,
                    confidence=round(float(t.score), 3),
                    bbox=[round(float(v), 1) for v in t.bbox.tolist()],
                    speed_mps=round(float(speed_mps), 2),
                    in_restricted_zone=in_zone,
                    ppe_compliant=ppe_ok,
                )
            )

        # Forklift-Worker proximity hazard check
        min_dist = self.config.forklift_worker_min_distance_px
        for fl in forklifts:
            fx, fy = fl.center
            for wk in workers:
                wx, wy = wk.center
                dist = math.hypot(fx - wx, fy - wy)
                if dist < min_dist:
                    dist_m = dist / max(1.0, self.config.pixels_per_meter)
                    alerts.append(
                        SafetyAlert(
                            alert_type="PROXIMITY_HAZARD",
                            severity="CRITICAL",
                            message=f"Forklift #{fl.track_id} within {dist_m:.1f}m of Worker #{wk.track_id}",
                            track_ids=[fl.track_id, wk.track_id],
                        )
                    )
                    self.total_alerts_by_type["PROXIMITY_HAZARD"] += 1

        fps = 1000.0 / max(1e-3, inference_ms)
        return FrameAnalytics(
            frame_index=frame_index,
            active_counts=active_counts,
            total_unique_ids=len(self.seen_track_ids),
            tracks=telemetries,
            alerts=alerts,
            inference_ms=round(inference_ms, 2),
            fps=round(fps, 1),
        )
