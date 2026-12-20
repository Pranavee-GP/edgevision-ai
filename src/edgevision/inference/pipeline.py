"""End-to-end real-time CCTV object detection, ByteTrack tracking, and HUD rendering pipeline."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from edgevision.config import CLASS_COLORS_BGR, CLASS_NAMES, PipelineConfig, load_pipeline_config, resolve_path
from edgevision.inference.detector import BaseDetector, Detection, create_detector
from edgevision.tracking.analytics import FrameAnalytics, MovementAnalyticsEngine
from edgevision.tracking.bytetrack import ByteTracker, Track


class EdgeVisionPipeline:
    """Combines YOLOv8 detection, ByteTrack multi-object tracking, and safety analytics."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        detector: BaseDetector | None = None,
    ) -> None:
        self.config = config or load_pipeline_config()
        if detector is not None:
            self.detector = detector
        else:
            self.detector = create_detector(
                backend=self.config.model.backend,
                pytorch_weights=resolve_path(self.config.model.pytorch_weights),
                onnx_weights=resolve_path(self.config.model.onnx_weights),
                tensorrt_engine=resolve_path(self.config.model.tensorrt_engine),
                img_size=self.config.model.img_size,
                conf_threshold=self.config.model.conf_threshold,
                iou_threshold=self.config.model.iou_threshold,
            )

        self.tracker = ByteTracker(
            track_high_thresh=self.config.tracker.track_high_thresh,
            track_low_thresh=self.config.tracker.track_low_thresh,
            new_track_thresh=self.config.tracker.new_track_thresh,
            match_thresh=self.config.tracker.match_thresh,
            track_buffer=self.config.tracker.track_buffer,
            max_trajectory_len=self.config.tracker.max_trajectory_len,
        )
        self.analytics = MovementAnalyticsEngine(self.config.analytics)
        self._frame_counter = 0

    def reset(self) -> None:
        self.tracker.reset()
        self.analytics.reset()
        self._frame_counter = 0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        draw_overlay: bool = True,
    ) -> Tuple[np.ndarray, FrameAnalytics, List[Detection], List[Track]]:
        """Run detection + ByteTrack + movement analytics on a single BGR frame."""
        t0 = time.perf_counter()
        detections = self.detector.detect(frame_bgr)

        # Feed primary trackable objects (workers, forklifts, pallets, crates) into ByteTrack
        trackable = [d for d in detections if d.class_name in {"worker", "forklift", "pallet", "crate"}]
        if trackable:
            boxes = np.array([d.bbox for d in trackable], dtype=np.float32)
            scores = np.array([d.confidence for d in trackable], dtype=np.float32)
            class_ids = np.array([d.class_id for d in trackable], dtype=np.int64)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            class_ids = np.zeros((0,), dtype=np.int64)

        tracks = self.tracker.update(boxes, scores, class_ids, CLASS_NAMES)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        self._frame_counter += 1
        frame_analytics = self.analytics.analyze_frame(
            frame_index=self._frame_counter,
            frame_shape=frame_bgr.shape[:2],
            tracks=tracks,
            all_detections=detections,
            inference_ms=inference_ms,
        )

        rendered = (
            self.render_hud(frame_bgr, detections, tracks, frame_analytics)
            if draw_overlay
            else frame_bgr.copy()
        )
        return rendered, frame_analytics, detections, tracks

    def render_hud(
        self,
        frame_bgr: np.ndarray,
        detections: List[Detection],
        tracks: List[Track],
        analytics: FrameAnalytics,
    ) -> np.ndarray:
        """Render rich industrial analytics overlay (boxes, track IDs, trails, alerts, telemetry)."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # 1. Restricted zone polygon highlight (turns crimson when breached)
        poly = self.analytics.get_restricted_polygon(w, h)
        zone_breached = any(a.alert_type == "RESTRICTED_ZONE" for a in analytics.alerts)
        zone_color = (50, 50, 255) if zone_breached else (0, 200, 255)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly], (30, 30, 200) if zone_breached else (40, 140, 180))
        cv2.addWeighted(overlay, 0.24 if zone_breached else 0.10, canvas, 0.76 if zone_breached else 0.90, 0, canvas)
        cv2.polylines(canvas, [poly], True, zone_color, 3 if zone_breached else 2)

        # 2. Draw subtle PPE detections (hardhat & safety_vest)
        for det in detections:
            if det.class_name in {"hardhat", "safety_vest"}:
                x1, y1, x2, y2 = map(int, det.bbox)
                col = CLASS_COLORS_BGR.get(det.class_name, (0, 255, 255))
                cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 1)

        # Lookup telemetry by track ID
        tel_map = {t.track_id: t for t in analytics.tracks}

        # 3. Draw motion trajectories and tracked bounding boxes
        for tr in tracks:
            col = CLASS_COLORS_BGR.get(tr.class_name, (0, 255, 0))
            pts = list(tr.trajectory)
            if len(pts) >= 2 and tr.class_name in {"worker", "forklift"}:
                for i in range(1, len(pts)):
                    alpha = i / len(pts)
                    thickness = max(1, int(3 * alpha))
                    p_prev = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                    p_curr = (int(pts[i][0]), int(pts[i][1]))
                    cv2.line(canvas, p_prev, p_curr, col, thickness, cv2.LINE_AA)

            x1, y1, x2, y2 = map(int, tr.bbox)
            tel = tel_map.get(tr.track_id)
            box_color = col
            if tel and tel.in_restricted_zone and tr.class_name == "worker":
                box_color = (40, 40, 255)

            # Corner-accented bounding box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
            corner = min(14, max(6, (x2 - x1) // 5))
            for cx, cy, dx, dy in [
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ]:
                cv2.line(canvas, (cx, cy), (cx + dx * corner, cy), (255, 255, 255), 2)
                cv2.line(canvas, (cx, cy), (cx, cy + dy * corner), (255, 255, 255), 2)

            # Label pill
            speed_str = f" {tel.speed_mps:.1f}m/s" if (tel and tr.class_name in {"worker", "forklift"}) else ""
            ppe_tag = ""
            if tel and tr.class_name == "worker":
                ppe_tag = " [PPE OK]" if tel.ppe_compliant else " [NO PPE!]"
            label = f"#{tr.track_id} {tr.class_name.upper()} {tr.score:.2f}{speed_str}{ppe_tag}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ly = max(th + 8, y1 - 4)
            pill_bg = (30, 30, 200) if "NO PPE" in ppe_tag or box_color == (40, 40, 255) else (22, 28, 38)
            cv2.rectangle(canvas, (x1, ly - th - 6), (x1 + tw + 10, ly + 2), pill_bg, -1)
            cv2.rectangle(canvas, (x1, ly - th - 6), (x1 + tw + 10, ly + 2), box_color, 1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, ly - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (245, 248, 252),
                1,
                cv2.LINE_AA,
            )

        # 4. Draw forklift-worker proximity warning line
        track_by_id = {t.track_id: t for t in tracks}
        for alert in analytics.alerts:
            if alert.alert_type == "PROXIMITY_HAZARD" and len(alert.track_ids) == 2:
                t1 = track_by_id.get(alert.track_ids[0])
                t2 = track_by_id.get(alert.track_ids[1])
                if t1 and t2:
                    p1 = (int(t1.center[0]), int(t1.center[1]))
                    p2 = (int(t2.center[0]), int(t2.center[1]))
                    cv2.line(canvas, p1, p2, (40, 40, 255), 3, cv2.LINE_AA)
                    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                    cv2.putText(
                        canvas,
                        "PROXIMITY ALERT",
                        (mid[0] - 58, mid[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (70, 70, 255),
                        2,
                        cv2.LINE_AA,
                    )

        # 5. Translucent Telemetry HUD Panel (top-right)
        panel_w = 278
        panel_h = 198 + min(3, len(analytics.alerts)) * 24
        px1, py1 = w - panel_w - 14, 42
        px2, py2 = w - 14, min(h - 14, py1 + panel_h)
        hud = canvas.copy()
        cv2.rectangle(hud, (px1, py1), (px2, py2), (14, 20, 32), -1)
        cv2.addWeighted(hud, 0.80, canvas, 0.20, 0, canvas)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), (56, 189, 248), 1)

        y_cur = py1 + 22
        cv2.putText(
            canvas,
            "EDGEVISION AI TELEMETRY",
            (px1 + 12, y_cur),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (248, 189, 56),
            1,
            cv2.LINE_AA,
        )
        y_cur += 22
        cv2.putText(
            canvas,
            f"Backend: {self.detector.backend_name.upper()} | {analytics.fps:.1f} FPS ({analytics.inference_ms:.1f}ms)",
            (px1 + 12, y_cur),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (215, 228, 240),
            1,
            cv2.LINE_AA,
        )
        y_cur += 20
        cv2.putText(
            canvas,
            f"Active Tracks: {len(tracks)} | Unique IDs: {analytics.total_unique_ids}",
            (px1 + 12, y_cur),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (180, 235, 195),
            1,
            cv2.LINE_AA,
        )
        y_cur += 12
        cv2.line(canvas, (px1 + 10, y_cur), (px2 - 10, y_cur), (55, 70, 92), 1)
        y_cur += 18

        for cls_name in ("worker", "forklift", "pallet", "crate"):
            cnt = analytics.active_counts.get(cls_name, 0)
            col = CLASS_COLORS_BGR[cls_name]
            cv2.circle(canvas, (px1 + 18, y_cur - 4), 4, col, -1)
            cv2.putText(
                canvas,
                f"{cls_name.capitalize():10s}: {cnt}",
                (px1 + 30, y_cur),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (235, 240, 248),
                1,
                cv2.LINE_AA,
            )
            y_cur += 19

        y_cur += 6
        if analytics.alerts:
            cv2.putText(
                canvas,
                f"ACTIVE ALERTS ({len(analytics.alerts)})",
                (px1 + 12, y_cur),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (85, 85, 255),
                1,
                cv2.LINE_AA,
            )
            y_cur += 20
            for alert in analytics.alerts[:3]:
                acol = (70, 70, 255) if alert.severity == "CRITICAL" else (40, 190, 255)
                cv2.putText(
                    canvas,
                    f"! {alert.message[:33]}",
                    (px1 + 12, y_cur),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.39,
                    acol,
                    1,
                    cv2.LINE_AA,
                )
                y_cur += 20
        else:
            cv2.putText(
                canvas,
                "STATUS: ALL SAFETY ZONES CLEAR",
                (px1 + 12, y_cur),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (110, 225, 130),
                1,
                cv2.LINE_AA,
            )

        return canvas

    def process_video(
        self,
        input_video: Path,
        output_video: Path,
        max_frames: int | None = None,
    ) -> Dict[str, Any]:
        """Run full detection + ByteTrack analytics across a video file."""
        self.reset()
        cap = cv2.VideoCapture(str(input_video))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {input_video}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_video = Path(output_video)
        output_video.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video), fourcc, fps, (w, h))

        frame_count = 0
        latencies: List[float] = []
        alert_events: List[Dict[str, Any]] = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rendered, fa, _, _ = self.process_frame(frame, draw_overlay=True)
            writer.write(rendered)
            latencies.append(fa.inference_ms)
            if fa.alerts:
                alert_events.append(
                    {
                        "frame": fa.frame_index,
                        "alerts": [asdict(a) for a in fa.alerts],
                    }
                )
            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                break

        cap.release()
        writer.release()

        mean_ms = float(np.mean(latencies)) if latencies else 0.0
        return {
            "frames_processed": frame_count,
            "backend": self.detector.backend_name,
            "mean_inference_ms": round(mean_ms, 2),
            "mean_fps": round(1000.0 / max(1e-3, mean_ms), 1) if mean_ms else 0.0,
            "total_unique_track_ids": len(self.analytics.seen_track_ids),
            "alert_totals": dict(self.analytics.total_alerts_by_type),
            "sample_alert_events": alert_events[:15],
            "output_video": str(output_video),
        }
