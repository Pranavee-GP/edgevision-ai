"""Industrial CCTV data augmentation pipeline for object detection training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class AugmentedSample:
    image: np.ndarray
    boxes_xyxy: np.ndarray  # shape (N, 4)
    class_ids: np.ndarray   # shape (N,)


class IndustrialCCTVAugmentor:
    """Domain-specific augmentations tailored to factory & warehouse CCTV cameras.

    Applies bounding-box-preserving geometric transforms (horizontal flip)
    and photometric/sensor degradations (lighting shift, motion blur, sensor
    noise, partial occlusion cutout).
    """

    def __init__(
        self,
        hflip_prob: float = 0.5,
        brightness_contrast_prob: float = 0.7,
        blur_prob: float = 0.25,
        noise_prob: float = 0.4,
        cutout_prob: float = 0.25,
        seed: int | None = None,
    ) -> None:
        self.hflip_prob = hflip_prob
        self.brightness_contrast_prob = brightness_contrast_prob
        self.blur_prob = blur_prob
        self.noise_prob = noise_prob
        self.cutout_prob = cutout_prob
        self.rng = np.random.default_rng(seed)

    def __call__(
        self,
        image: np.ndarray,
        boxes_xyxy: np.ndarray,
        class_ids: np.ndarray,
    ) -> AugmentedSample:
        img = image.copy()
        boxes = boxes_xyxy.copy().astype(np.float32) if len(boxes_xyxy) else np.zeros((0, 4), dtype=np.float32)
        labels = class_ids.copy().astype(np.int64) if len(class_ids) else np.zeros((0,), dtype=np.int64)
        h, w = img.shape[:2]

        # 1. Horizontal flip with exact bounding box mirror
        if self.rng.random() < self.hflip_prob:
            img = cv2.flip(img, 1)
            if len(boxes):
                old_x1 = boxes[:, 0].copy()
                old_x2 = boxes[:, 2].copy()
                boxes[:, 0] = w - old_x2
                boxes[:, 2] = w - old_x1

        # 2. Industrial lighting & exposure shift (shift changes, flickering LEDs)
        if self.rng.random() < self.brightness_contrast_prob:
            alpha = float(self.rng.uniform(0.78, 1.22))
            beta = float(self.rng.uniform(-18.0, 18.0))
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # 3. Mild motion / lens defocus blur
        if self.rng.random() < self.blur_prob:
            k = int(self.rng.choice([3, 5]))
            img = cv2.GaussianBlur(img, (k, k), 0)

        # 4. Low-light CCTV sensor noise
        if self.rng.random() < self.noise_prob:
            std = float(self.rng.uniform(2.0, 8.0))
            noise = self.rng.normal(0.0, std, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # 5. Random occlusion cutout (simulating pillars/beams partially blocking view)
        if self.rng.random() < self.cutout_prob:
            cw = int(self.rng.uniform(0.04, 0.10) * w)
            ch = int(self.rng.uniform(0.04, 0.12) * h)
            cx = int(self.rng.integers(0, max(1, w - cw)))
            cy = int(self.rng.integers(0, max(1, h - ch)))
            img[cy : cy + ch, cx : cx + cw] = (48, 52, 56)

        if len(boxes):
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)

        return AugmentedSample(image=img, boxes_xyxy=boxes, class_ids=labels)


def build_augmented_dataset_copy(
    dataset_root: str | Path,
    copies_per_image: int = 1,
    seed: int = 123,
) -> int:
    """Offline augmentation pass on the training split to expand dataset diversity."""
    from pathlib import Path
    from edgevision.data.preprocessing import parse_yolo_label_file

    root = Path(dataset_root)
    img_dir = root / "images" / "train"
    lbl_dir = root / "labels" / "train"
    augmentor = IndustrialCCTVAugmentor(seed=seed)

    base_images = sorted([p for p in img_dir.glob("*.jpg") if "_aug" not in p.stem])
    created = 0

    for img_path in base_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        parsed = parse_yolo_label_file(lbl_dir / f"{img_path.stem}.txt", w, h)
        if parsed:
            cls_ids = np.array([p[0] for p in parsed], dtype=np.int64)
            boxes = np.array([[p[1], p[2], p[3], p[4]] for p in parsed], dtype=np.float32)
        else:
            cls_ids = np.zeros((0,), dtype=np.int64)
            boxes = np.zeros((0, 4), dtype=np.float32)

        for k in range(copies_per_image):
            sample = augmentor(img, boxes, cls_ids)
            out_stem = f"{img_path.stem}_aug{k}"
            cv2.imwrite(str(img_dir / f"{out_stem}.jpg"), sample.image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            with open(lbl_dir / f"{out_stem}.txt", "w", encoding="utf-8") as f:
                for cid, b in zip(sample.class_ids, sample.boxes_xyxy):
                    cx = np.clip(((b[0] + b[2]) * 0.5) / w, 0.0, 1.0)
                    cy = np.clip(((b[1] + b[3]) * 0.5) / h, 0.0, 1.0)
                    bw = np.clip((b[2] - b[0]) / w, 1e-4, 1.0)
                    bh = np.clip((b[3] - b[1]) / h, 1e-4, 1.0)
                    f.write(f"{int(cid)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            created += 1

    return created
