"""Object detection evaluation: Precision, Recall, mAP@50, mAP@50-95, and error analysis."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from edgevision.config import CLASS_NAMES
from edgevision.data.preprocessing import parse_yolo_label_file


@dataclass
class DetectionSample:
    """Single image ground-truth and predicted boxes."""
    image_id: str
    gt_boxes: np.ndarray      # (M, 4) xyxy
    gt_classes: np.ndarray    # (M,)
    pred_boxes: np.ndarray    # (N, 4) xyxy
    pred_scores: np.ndarray   # (N,)
    pred_classes: np.ndarray  # (N,)


@dataclass
class ErrorAnalysis:
    true_positives: int
    false_positives_background: int
    false_positives_localization: int
    false_positives_class_confusion: int
    false_negatives_missed: int
    confusion_matrix: List[List[int]]


@dataclass
class EvaluationReport:
    precision: float
    recall: float
    f1_score: float
    map50: float
    map50_95: float
    per_class_ap50: Dict[str, float]
    per_class_ap50_95: Dict[str, float]
    error_analysis: ErrorAnalysis
    num_images: int
    num_ground_truth: int
    num_predictions: int


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized IoU matrix between (N, 4) and (M, 4) xyxy box arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute COCO-style 101-point interpolated Average Precision."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.01]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    x = np.linspace(0.0, 1.0, 101)
    ap = float(np.mean(np.interp(x, mrec, mpre)))
    return ap


def _evaluate_class_at_iou(
    samples: Sequence[DetectionSample],
    class_id: int,
    iou_thresh: float,
) -> Tuple[float, float, float]:
    """Compute (AP, precision, recall) for a single class at a specific IoU threshold."""
    records: List[Tuple[float, int, np.ndarray]] = []
    gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    total_gt = 0

    for img_idx, s in enumerate(samples):
        gt_mask = s.gt_classes == class_id
        gt_b = s.gt_boxes[gt_mask]
        gt_by_img[img_idx] = (gt_b, np.zeros(len(gt_b), dtype=bool))
        total_gt += len(gt_b)

        pred_mask = s.pred_classes == class_id
        for b, sc in zip(s.pred_boxes[pred_mask], s.pred_scores[pred_mask]):
            records.append((float(sc), img_idx, b))

    if total_gt == 0:
        return (1.0 if len(records) == 0 else 0.0), (1.0 if len(records) == 0 else 0.0), 1.0
    if len(records) == 0:
        return 0.0, 0.0, 0.0

    records.sort(key=lambda r: r[0], reverse=True)
    tp = np.zeros(len(records), dtype=np.float32)
    fp = np.zeros(len(records), dtype=np.float32)

    for idx, (_score, img_idx, pbox) in enumerate(records):
        gt_b, matched = gt_by_img[img_idx]
        if len(gt_b) == 0:
            fp[idx] = 1.0
            continue
        ious = compute_iou_matrix(pbox[None, :], gt_b)[0]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_thresh and not matched[best_j]:
            tp[idx] = 1.0
            matched[best_j] = True
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    ap = compute_ap(recalls, precisions)
    return ap, float(precisions[-1]), float(recalls[-1])


def analyze_detection_errors(
    samples: Sequence[DetectionSample],
    class_ids: Sequence[int] | None = None,
    iou_tp: float = 0.50,
    iou_loc: float = 0.15,
) -> ErrorAnalysis:
    """Categorize errors into localization, class confusion, background FP, and missed FN."""
    ordered_ids = list(class_ids) if class_ids is not None else sorted(CLASS_NAMES.keys())
    id_to_idx = {cid: idx for idx, cid in enumerate(ordered_ids)}
    bg_idx = len(ordered_ids)

    tp_total = 0
    fp_bg = 0
    fp_loc = 0
    fp_cls = 0
    fn_total = 0
    cm = np.zeros((bg_idx + 1, bg_idx + 1), dtype=int)  # last idx = background

    for s in samples:
        gt_matched = np.zeros(len(s.gt_boxes), dtype=bool)
        order = np.argsort(-s.pred_scores) if len(s.pred_scores) else np.array([], dtype=int)
        ious = compute_iou_matrix(s.pred_boxes, s.gt_boxes)

        for pi in order:
            p_cls = int(s.pred_classes[pi])
            p_idx = id_to_idx.get(p_cls, bg_idx)
            if len(s.gt_boxes) == 0:
                fp_bg += 1
                cm[bg_idx, p_idx] += 1
                continue

            row_ious = ious[pi]
            # Check same-class matches first
            same_cls_idx = np.where((s.gt_classes == p_cls) & (~gt_matched))[0]
            if len(same_cls_idx) > 0:
                best_local = same_cls_idx[int(np.argmax(row_ious[same_cls_idx]))]
                best_iou = float(row_ious[best_local])
                if best_iou >= iou_tp:
                    tp_total += 1
                    gt_matched[best_local] = True
                    cm[p_idx, p_idx] += 1
                    continue
                elif best_iou >= iou_loc:
                    fp_loc += 1
                    cm[bg_idx, p_idx] += 1
                    continue

            # Check cross-class confusion
            best_any = int(np.argmax(row_ious))
            if float(row_ious[best_any]) >= iou_tp:
                gt_cls = int(s.gt_classes[best_any])
                g_idx = id_to_idx.get(gt_cls, bg_idx)
                fp_cls += 1
                cm[g_idx, p_idx] += 1
            else:
                fp_bg += 1
                cm[bg_idx, p_idx] += 1

        for gi, is_m in enumerate(gt_matched):
            if not is_m:
                fn_total += 1
                g_idx = id_to_idx.get(int(s.gt_classes[gi]), bg_idx)
                cm[g_idx, bg_idx] += 1

    return ErrorAnalysis(
        true_positives=tp_total,
        false_positives_background=fp_bg,
        false_positives_localization=fp_loc,
        false_positives_class_confusion=fp_cls,
        false_negatives_missed=fn_total,
        confusion_matrix=cm.tolist(),
    )


def evaluate_predictions(
    samples: Sequence[DetectionSample],
    class_names: Dict[int, str] = CLASS_NAMES,
) -> EvaluationReport:
    """Compute Precision, Recall, F1, mAP@50, mAP@50-95, per-class APs, and error breakdown."""
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    per_class_ap50: Dict[str, float] = {}
    per_class_ap50_95: Dict[str, float] = {}
    precisions_50: List[float] = []
    recalls_50: List[float] = []

    for cid, cname in class_names.items():
        ap50, prec, rec = _evaluate_class_at_iou(samples, cid, 0.50)
        per_class_ap50[cname] = round(ap50, 4)
        precisions_50.append(prec)
        recalls_50.append(rec)

        aps = [ap50] + [_evaluate_class_at_iou(samples, cid, float(t))[0] for t in iou_thresholds[1:]]
        per_class_ap50_95[cname] = round(float(np.mean(aps)), 4)

    mean_p = float(np.mean(precisions_50)) if precisions_50 else 0.0
    mean_r = float(np.mean(recalls_50)) if recalls_50 else 0.0
    f1 = (2 * mean_p * mean_r / (mean_p + mean_r)) if (mean_p + mean_r) > 0 else 0.0
    map50 = float(np.mean(list(per_class_ap50.values()))) if per_class_ap50 else 0.0
    map50_95 = float(np.mean(list(per_class_ap50_95.values()))) if per_class_ap50_95 else 0.0

    err = analyze_detection_errors(samples, class_ids=list(class_names.keys()))

    return EvaluationReport(
        precision=round(mean_p, 4),
        recall=round(mean_r, 4),
        f1_score=round(f1, 4),
        map50=round(map50, 4),
        map50_95=round(map50_95, 4),
        per_class_ap50=per_class_ap50,
        per_class_ap50_95=per_class_ap50_95,
        error_analysis=err,
        num_images=len(samples),
        num_ground_truth=int(sum(len(s.gt_boxes) for s in samples)),
        num_predictions=int(sum(len(s.pred_boxes) for s in samples)),
    )


def evaluate_detector_on_split(
    detector,
    dataset_root: Path,
    split: str = "test",
    output_dir: Path | None = None,
) -> EvaluationReport:
    """Run a detector over a YOLO dataset split and generate metrics + visualizations."""
    dataset_root = Path(dataset_root)
    img_dir = dataset_root / "images" / split
    lbl_dir = dataset_root / "labels" / split
    img_paths = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))

    samples: List[DetectionSample] = []
    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_parsed = parse_yolo_label_file(lbl_dir / f"{img_path.stem}.txt", w, h)
        if gt_parsed:
            gt_cls = np.array([g[0] for g in gt_parsed], dtype=np.int64)
            gt_boxes = np.array([[g[1], g[2], g[3], g[4]] for g in gt_parsed], dtype=np.float32)
        else:
            gt_cls = np.zeros((0,), dtype=np.int64)
            gt_boxes = np.zeros((0, 4), dtype=np.float32)

        dets = detector.detect(img)
        if dets:
            pred_boxes = np.array([d.bbox for d in dets], dtype=np.float32)
            pred_scores = np.array([d.confidence for d in dets], dtype=np.float32)
            pred_cls = np.array([d.class_id for d in dets], dtype=np.int64)
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_scores = np.zeros((0,), dtype=np.float32)
            pred_cls = np.zeros((0,), dtype=np.int64)

        samples.append(
            DetectionSample(
                image_id=img_path.stem,
                gt_boxes=gt_boxes,
                gt_classes=gt_cls,
                pred_boxes=pred_boxes,
                pred_scores=pred_scores,
                pred_classes=pred_cls,
            )
        )

    report = evaluate_predictions(samples)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
            json.dump(asdict(report), f, indent=2)
        plot_evaluation_dashboard(report, output_dir / "evaluation_dashboard.png")

    return report


def plot_evaluation_dashboard(report: EvaluationReport, out_path: Path) -> None:
    """Render a dark-themed publication-quality evaluation chart."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#334155",
            "text.color": "#f8fafc",
            "axes.labelcolor": "#cbd5e1",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    fig.suptitle(
        "EdgeVision AI — Model Evaluation & Error Analysis (Test Split)",
        fontsize=14,
        fontweight="bold",
        color="#f8fafc",
        y=0.98,
    )

    # Panel 1: Overall Metrics
    metric_names = ["Precision", "Recall", "F1-Score", "mAP@50", "mAP@50-95"]
    metric_vals = [
        report.precision * 100,
        report.recall * 100,
        report.f1_score * 100,
        report.map50 * 100,
        report.map50_95 * 100,
    ]
    colors = ["#38bdf8", "#34d399", "#a78bfa", "#f59e0b", "#fb7185"]
    bars = axes[0].bar(metric_names, metric_vals, color=colors, width=0.58)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Overall Detection Metrics", fontsize=11, pad=10)
    axes[0].grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
    axes[0].tick_params(axis="x", rotation=18, labelsize=9)
    for bar, val in zip(bars, metric_vals):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel 2: Per-Class AP@50 vs AP@50-95
    classes = list(report.per_class_ap50.keys())
    ap50_vals = [report.per_class_ap50[c] * 100 for c in classes]
    ap95_vals = [report.per_class_ap50_95[c] * 100 for c in classes]
    x = np.arange(len(classes))
    w = 0.36
    axes[1].bar(x - w / 2, ap50_vals, width=w, label="AP@50", color="#38bdf8")
    axes[1].bar(x + w / 2, ap95_vals, width=w, label="AP@50-95", color="#818cf8")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(classes, rotation=22, fontsize=9)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("AP (%)")
    axes[1].set_title("Per-Class Average Precision", fontsize=11, pad=10)
    axes[1].grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
    axes[1].legend(frameon=False, fontsize=8.5)

    # Panel 3: Error Breakdown
    ea = report.error_analysis
    err_labels = ["True Pos", "Loc Err", "Cls Conf", "Bg FP", "Missed FN"]
    err_counts = [
        ea.true_positives,
        ea.false_positives_localization,
        ea.false_positives_class_confusion,
        ea.false_positives_background,
        ea.false_negatives_missed,
    ]
    err_colors = ["#22c55e", "#facc15", "#f97316", "#ef4444", "#94a3b8"]
    bars3 = axes[2].bar(err_labels, err_counts, color=err_colors, width=0.58)
    axes[2].set_title("Detection Outcome & Error Breakdown", fontsize=11, pad=10)
    axes[2].set_ylabel("Instance Count")
    axes[2].grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
    axes[2].tick_params(axis="x", rotation=18, labelsize=9)
    max_c = max(err_counts) if err_counts else 1
    axes[2].set_ylim(0, max(10, int(max_c * 1.18)))
    for bar, val in zip(bars3, err_counts):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            val + max(0.5, max_c * 0.02),
            str(val),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(str(out_path), facecolor=fig.get_facecolor())
    plt.close(fig)
