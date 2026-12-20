"""Dataset validation, preprocessing, and letterbox utilities for YOLO inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from edgevision.config import CLASS_NAMES


@dataclass
class LetterboxResult:
    image: np.ndarray
    ratio: float
    pad_x: float
    pad_y: float


@dataclass
class DatasetAuditReport:
    total_images: int = 0
    total_annotations: int = 0
    missing_label_files: int = 0
    corrupt_images: int = 0
    invalid_boxes: int = 0
    class_distribution: Dict[str, int] = field(default_factory=dict)
    split_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return self.corrupt_images == 0 and self.invalid_boxes == 0 and self.total_images > 0


def letterbox(
    image: np.ndarray,
    new_shape: int | Tuple[int, int] = 416,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> LetterboxResult:
    """Resize and pad image while preserving aspect ratio (standard YOLO preprocessing)."""
    h, w = image.shape[:2]
    target_h, target_w = (new_shape, new_shape) if isinstance(new_shape, int) else new_shape

    ratio = min(target_w / w, target_h / h)
    unpad_w = int(round(w * ratio))
    unpad_h = int(round(h * ratio))

    dw = (target_w - unpad_w) / 2.0
    dh = (target_h - unpad_h) / 2.0

    if (w, h) != (unpad_w, unpad_h):
        resized = cv2.resize(image, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image.copy()

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return LetterboxResult(image=padded, ratio=ratio, pad_x=left, pad_y=top)


def preprocess_for_onnx(
    image_bgr: np.ndarray, img_size: int = 416
) -> Tuple[np.ndarray, LetterboxResult]:
    """Convert BGR frame to normalized NCHW float32 tensor suitable for ONNX/TensorRT."""
    lb = letterbox(image_bgr, new_shape=img_size)
    rgb = cv2.cvtColor(lb.image, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    return np.ascontiguousarray(tensor), lb


def scale_boxes_from_letterbox(
    boxes_xyxy: np.ndarray,
    lb: LetterboxResult,
    orig_shape: Tuple[int, int],
) -> np.ndarray:
    """Map xyxy boxes from letterboxed model coordinates back to original image pixels."""
    if boxes_xyxy.size == 0:
        return boxes_xyxy
    out = boxes_xyxy.copy().astype(np.float32)
    out[:, [0, 2]] = (out[:, [0, 2]] - lb.pad_x) / lb.ratio
    out[:, [1, 3]] = (out[:, [1, 3]] - lb.pad_y) / lb.ratio
    orig_h, orig_w = orig_shape
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, orig_w)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, orig_h)
    return out


def parse_yolo_label_file(
    label_path: Path, img_w: int, img_h: int
) -> List[Tuple[int, float, float, float, float]]:
    """Parse YOLO normalized label file into pixel-space (class_id, x1, y1, x2, y2)."""
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return boxes
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = (cx - bw / 2.0) * img_w
            y1 = (cy - bh / 2.0) * img_h
            x2 = (cx + bw / 2.0) * img_w
            y2 = (cy + bh / 2.0) * img_h
            boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def audit_yolo_dataset(dataset_root: Path) -> DatasetAuditReport:
    """Validate dataset splits, image readability, and YOLO bounding box bounds."""
    dataset_root = Path(dataset_root)
    report = DatasetAuditReport(class_distribution={name: 0 for name in CLASS_NAMES.values()})

    for split in ("train", "val", "test"):
        img_dir = dataset_root / "images" / split
        lbl_dir = dataset_root / "labels" / split
        if not img_dir.exists():
            continue
        imgs = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
        report.split_counts[split] = len(imgs)

        for img_path in imgs:
            report.total_images += 1
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                report.corrupt_images += 1
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                report.missing_label_files += 1
                continue

            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        report.invalid_boxes += 1
                        continue
                    try:
                        cls_id = int(parts[0])
                        cx, cy, bw, bh = map(float, parts[1:])
                    except ValueError:
                        report.invalid_boxes += 1
                        continue
                    if (
                        cls_id not in CLASS_NAMES
                        or not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0)
                        or not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0)
                    ):
                        report.invalid_boxes += 1
                        continue
                    report.total_annotations += 1
                    report.class_distribution[CLASS_NAMES[cls_id]] += 1

    return report
