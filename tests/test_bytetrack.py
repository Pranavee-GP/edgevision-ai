"""Unit tests for ByteTrack multi-object tracking and movement analytics."""

import numpy as np

from edgevision.config import CLASS_NAMES
from edgevision.inference.detector import Detection
from edgevision.tracking.analytics import MovementAnalyticsEngine
from edgevision.tracking.bytetrack import ByteTracker


def test_bytetrack_maintains_persistent_ids_across_motion_and_low_conf():
    tracker = ByteTracker(track_high_thresh=0.5, track_low_thresh=0.15, new_track_thresh=0.55)

    # Frame 1: two objects (worker and forklift)
    boxes1 = np.array([[100, 100, 150, 200], [400, 300, 560, 390]], dtype=np.float32)
    scores1 = np.array([0.88, 0.92], dtype=np.float32)
    cls1 = np.array([0, 3], dtype=np.int64)
    tracks1 = tracker.update(boxes1, scores1, cls1, CLASS_NAMES)
    assert len(tracks1) == 2
    ids1 = {t.class_name: t.track_id for t in tracks1}

    # Frame 2: slight motion + worker temporarily drops to low confidence (0.22)
    # ByteTrack second-stage association must keep the same ID!
    boxes2 = np.array([[108, 102, 158, 202], [412, 300, 572, 390]], dtype=np.float32)
    scores2 = np.array([0.22, 0.90], dtype=np.float32)
    cls2 = np.array([0, 3], dtype=np.int64)
    tracks2 = tracker.update(boxes2, scores2, cls2, CLASS_NAMES)
    assert len(tracks2) == 2
    ids2 = {t.class_name: t.track_id for t in tracks2}
    assert ids1 == ids2


def test_analytics_triggers_proximity_zone_and_ppe_alerts():
    tracker = ByteTracker()
    engine = MovementAnalyticsEngine()

    # Worker inside top-left restricted zone (1280x720 -> zone ~[25..345, 100..360]) without PPE,
    # and a forklift right next to them.
    boxes = np.array([[120, 180, 170, 280], [200, 200, 360, 295]], dtype=np.float32)
    scores = np.array([0.91, 0.93], dtype=np.float32)
    clss = np.array([0, 3], dtype=np.int64)
    tracks = tracker.update(boxes, scores, clss, CLASS_NAMES)

    dets = [
        Detection(bbox=boxes[0], confidence=0.91, class_id=0, class_name="worker"),
        Detection(bbox=boxes[1], confidence=0.93, class_id=3, class_name="forklift"),
    ]
    fa = engine.analyze_frame(1, (720, 1280), tracks, dets, inference_ms=25.0)
    alert_types = {a.alert_type for a in fa.alerts}
    assert "RESTRICTED_ZONE" in alert_types
    assert "PROXIMITY_HAZARD" in alert_types
    assert "PPE_VIOLATION" in alert_types
