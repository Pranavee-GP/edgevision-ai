"""Unit tests for Precision, Recall, mAP@50, mAP@50-95, and error analysis."""

import numpy as np

from edgevision.evaluation.evaluator import DetectionSample, evaluate_predictions


def test_perfect_predictions_yield_map_one():
    gt = np.array([[10, 10, 60, 90], [200, 200, 360, 290]], dtype=np.float32)
    cls = np.array([0, 3], dtype=np.int64)
    sample = DetectionSample(
        image_id="img_0",
        gt_boxes=gt,
        gt_classes=cls,
        pred_boxes=gt.copy(),
        pred_scores=np.array([0.95, 0.92], dtype=np.float32),
        pred_classes=cls.copy(),
    )
    report = evaluate_predictions([sample], class_names={0: "worker", 3: "forklift"})
    assert report.precision == 1.0
    assert report.recall == 1.0
    assert report.map50 == 1.0
    assert report.map50_95 == 1.0
    assert report.error_analysis.true_positives == 2
    assert report.error_analysis.false_negatives_missed == 0


def test_error_analysis_identifies_missed_and_fp():
    gt = np.array([[10, 10, 60, 90]], dtype=np.float32)
    pred = np.array([[400, 400, 450, 460]], dtype=np.float32)
    sample = DetectionSample(
        image_id="img_1",
        gt_boxes=gt,
        gt_classes=np.array([0], dtype=np.int64),
        pred_boxes=pred,
        pred_scores=np.array([0.80], dtype=np.float32),
        pred_classes=np.array([0], dtype=np.int64),
    )
    report = evaluate_predictions([sample], class_names={0: "worker"})
    assert report.map50 == 0.0
    assert report.error_analysis.false_positives_background == 1
    assert report.error_analysis.false_negatives_missed == 1
