"""YOLOv8 PyTorch fine-tuning pipeline for EdgeVision AI."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import torch
from ultralytics import YOLO

from edgevision.config import PROJECT_ROOT


@dataclass
class TrainingSummary:
    base_model: str
    device: str
    epochs: int
    img_size: int
    batch_size: int
    best_weights: str
    results_csv: str | None
    metrics: Dict[str, float]


def fine_tune_yolo(
    dataset_yaml: Path,
    output_weights: Path = PROJECT_ROOT / "models" / "edgevision_yolov8n.pt",
    base_model: str = "yolov8n.pt",
    epochs: int = 18,
    img_size: int = 416,
    batch_size: int = 16,
    workers: int = 2,
    project_dir: Path = PROJECT_ROOT / "runs" / "train",
    run_name: str = "edgevision_industrial",
    lr0: float = 0.01,
) -> TrainingSummary:
    """Fine-tune a pretrained YOLOv8 model on the industrial CCTV dataset."""
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(base_model)

    train_results = model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        workers=workers,
        device=device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=lr0,
        lrf=0.05,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.35,
        degrees=3.0,
        translate=0.08,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.6,
        close_mosaic=4,
        patience=12,
        plots=True,
        verbose=True,
        seed=42,
    )

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    output_weights = Path(output_weights)
    output_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, output_weights)

    metrics_dict: Dict[str, float] = {}
    if hasattr(train_results, "results_dict") and train_results.results_dict:
        for k, v in train_results.results_dict.items():
            try:
                metrics_dict[str(k)] = round(float(v), 5)
            except (TypeError, ValueError):
                pass

    results_csv = save_dir / "results.csv"
    summary = TrainingSummary(
        base_model=base_model,
        device=device,
        epochs=epochs,
        img_size=img_size,
        batch_size=batch_size,
        best_weights=str(output_weights),
        results_csv=str(results_csv) if results_csv.exists() else None,
        metrics=metrics_dict,
    )

    report_path = PROJECT_ROOT / "reports" / "training_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, indent=2)

    return summary
