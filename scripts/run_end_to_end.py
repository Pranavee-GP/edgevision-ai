#!/usr/bin/env python3
"""Run the complete EdgeVision AI end-to-end pipeline.

Steps:
  1. Generate annotated industrial CCTV dataset (train/val/test) + offline augmentations
  2. Audit dataset integrity & visualize sample annotations
  3. Generate HD 1280x720 industrial CCTV test video
  4. Fine-tune YOLOv8n PyTorch model on the industrial dataset
  5. Export trained weights to ONNX and benchmark PyTorch vs ONNX Runtime (+ TensorRT check)
  6. Evaluate model performance (Precision, Recall, mAP@50, mAP@50-95, error analysis)
  7. Run real-time ONNX + ByteTrack + Safety Analytics on the HD CCTV video
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edgevision.config import CLASS_COLORS_BGR, CLASS_NAMES, PROJECT_ROOT, load_pipeline_config
from edgevision.data.augmentation import build_augmented_dataset_copy
from edgevision.data.generator import generate_dataset, generate_demo_cctv_video
from edgevision.data.preprocessing import audit_yolo_dataset, parse_yolo_label_file
from edgevision.evaluation.evaluator import evaluate_detector_on_split
from edgevision.inference.detector import ONNXYOLODetector
from edgevision.inference.export import benchmark_backends, export_to_onnx
from edgevision.inference.pipeline import EdgeVisionPipeline
from edgevision.training.train import fine_tune_yolo


def save_dataset_sample_grid(dataset_root: Path, out_path: Path) -> None:
    """Save a 2x3 visual collage of annotated training & augmented CCTV frames."""
    img_dir = dataset_root / "images" / "train"
    lbl_dir = dataset_root / "labels" / "train"
    orig_imgs = sorted([p for p in img_dir.glob("*.jpg") if "_aug" not in p.stem])[:3]
    aug_imgs = sorted([p for p in img_dir.glob("*_aug*.jpg")])[:3]
    selected = orig_imgs + aug_imgs

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), dpi=140, facecolor="#0f172a")
    fig.suptitle(
        "EdgeVision AI — Annotated Industrial CCTV Dataset (Top: Original, Bottom: Augmented)",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
    )

    for ax, img_path in zip(axes.flat, selected):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        for cid, x1, y1, x2, y2 in parse_yolo_label_file(lbl_dir / f"{img_path.stem}.txt", w, h):
            cname = CLASS_NAMES[cid]
            col = CLASS_COLORS_BGR[cname]
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(img, cname, (int(x1), max(12, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(img_path.stem, color="#cbd5e1", fontsize=9)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), facecolor=fig.get_facecolor())
    plt.close(fig)


def transcode_h264(input_mp4: Path, output_mp4: Path) -> None:
    """Transcode OpenCV mp4v output to universally playable H.264 MP4."""
    tmp = output_mp4.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_mp4),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-crf",
        "22",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp.replace(output_mp4)


def main() -> None:
    parser = argparse.ArgumentParser(description="EdgeVision AI End-to-End Pipeline Runner")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=416)
    parser.add_argument("--train-count", type=int, default=140)
    parser.add_argument("--val-count", type=int, default=36)
    parser.add_argument("--test-count", type=int, default=32)
    parser.add_argument("--video-frames", type=int, default=420)
    args = parser.parse_args()

    dataset_root = PROJECT_ROOT / "data" / "industrial_cctv"
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    media_dir = PROJECT_ROOT / "media"
    for d in (models_dir, reports_dir, media_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[1/7] Generating annotated industrial CCTV dataset...")
    dataset_yaml = generate_dataset(
        output_dir=dataset_root,
        train_count=args.train_count,
        val_count=args.val_count,
        test_count=args.test_count,
        width=640,
        height=416,
    )
    aug_created = build_augmented_dataset_copy(dataset_root, copies_per_image=1, seed=2026)
    print(f"      Generated dataset at {dataset_root} (+{aug_created} offline augmented training images)")

    print("[2/7] Auditing dataset quality & saving visual samples...")
    audit = audit_yolo_dataset(dataset_root)
    assert audit.is_valid, f"Dataset audit failed: {audit}"
    with open(reports_dir / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(asdict(audit), f, indent=2)
    save_dataset_sample_grid(dataset_root, reports_dir / "dataset_samples.png")
    print(f"      Audit PASSED: {audit.total_images} images, {audit.total_annotations} annotations")

    print("[3/7] Generating HD 1280x720 industrial CCTV video stream...")
    raw_video = media_dir / "raw_industrial_cctv.mp4"
    generate_demo_cctv_video(raw_video, num_frames=args.video_frames, fps=30, width=1280, height=720)
    transcode_h264(raw_video, raw_video)
    print(f"      Saved raw HD CCTV video: {raw_video}")

    print(f"[4/7] Fine-tuning YOLOv8n (PyTorch) for {args.epochs} epochs @ {args.img_size}px...")
    pt_weights = models_dir / "edgevision_yolov8n.pt"
    train_summary = fine_tune_yolo(
        dataset_yaml=dataset_yaml,
        output_weights=pt_weights,
        epochs=args.epochs,
        img_size=args.img_size,
        batch_size=16,
    )
    print(f"      Saved trained PyTorch weights: {pt_weights}")

    print("[5/7] Exporting to ONNX & benchmarking PyTorch vs ONNX Runtime (+ TensorRT check)...")
    onnx_weights = models_dir / "edgevision_yolov8n.onnx"
    export_to_onnx(pt_weights, onnx_weights, img_size=args.img_size, opset=12, simplify=True)

    cap = cv2.VideoCapture(str(raw_video))
    ret, sample_frame = cap.read()
    cap.release()
    assert ret and sample_frame is not None

    bench = benchmark_backends(
        pytorch_weights=pt_weights,
        onnx_weights=onnx_weights,
        sample_image=sample_frame,
        img_size=args.img_size,
        warmup_runs=4,
        bench_runs=25,
        output_dir=reports_dir,
    )
    print(
        f"      Benchmark: PyTorch {bench.pytorch_mean_ms:.1f}ms ({bench.pytorch_fps:.1f} FPS) "
        f"vs ONNX {bench.onnx_mean_ms:.1f}ms ({bench.onnx_fps:.1f} FPS) -> {bench.speedup_factor:.2f}x speedup"
    )

    print("[6/7] Evaluating fine-tuned ONNX model on held-out test split...")
    onnx_detector = ONNXYOLODetector(onnx_weights, img_size=args.img_size, conf_threshold=0.30, iou_threshold=0.45)
    eval_report = evaluate_detector_on_split(
        detector=onnx_detector,
        dataset_root=dataset_root,
        split="test",
        output_dir=reports_dir,
    )
    print(
        f"      Test Metrics: Precision={eval_report.precision:.4f} | Recall={eval_report.recall:.4f} | "
        f"mAP@50={eval_report.map50:.4f} | mAP@50-95={eval_report.map50_95:.4f}"
    )

    print("[7/7] Running ONNX + ByteTrack + Safety Analytics on HD CCTV video...")
    cfg = load_pipeline_config()
    cfg.model.backend = "onnx"
    pipeline = EdgeVisionPipeline(config=cfg, detector=onnx_detector)
    tracked_video = media_dir / "tracked_industrial_cctv.mp4"
    video_summary = pipeline.process_video(raw_video, tracked_video)
    transcode_h264(tracked_video, tracked_video)
    with open(reports_dir / "video_tracking_summary.json", "w", encoding="utf-8") as f:
        json.dump(video_summary, f, indent=2)

    # Save a keyframe snapshot (around frame 210 where alerts & trails are rich)
    cap_tr = cv2.VideoCapture(str(tracked_video))
    cap_tr.set(cv2.CAP_PROP_POS_FRAMES, min(210, args.video_frames - 1))
    ok_snap, snap_frame = cap_tr.read()
    cap_tr.release()
    if ok_snap and snap_frame is not None:
        cv2.imwrite(str(reports_dir / "tracked_frame_sample.jpg"), snap_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    print("      Video Analytics Summary:", json.dumps({k: v for k, v in video_summary.items() if k != "sample_alert_events"}, indent=2))
    print("\nEdgeVision AI End-to-End Pipeline COMPLETED successfully!")


if __name__ == "__main__":
    main()
