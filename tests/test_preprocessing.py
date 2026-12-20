"""Unit tests for dataset generation, preprocessing, and CCTV augmentations."""

from pathlib import Path

import numpy as np

from edgevision.data.augmentation import IndustrialCCTVAugmentor
from edgevision.data.generator import generate_annotated_frame, generate_dataset
from edgevision.data.preprocessing import audit_yolo_dataset, letterbox, preprocess_for_onnx, scale_boxes_from_letterbox


def test_letterbox_and_scale_roundtrip():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    lb = letterbox(img, new_shape=416)
    assert lb.image.shape == (416, 416, 3)

    # Convert box from original space to letterbox space and back
    orig_box = np.array([[100.0, 120.0, 420.0, 500.0]], dtype=np.float32)
    lb_box = orig_box.copy()
    lb_box[:, [0, 2]] = lb_box[:, [0, 2]] * lb.ratio + lb.pad_x
    lb_box[:, [1, 3]] = lb_box[:, [1, 3]] * lb.ratio + lb.pad_y

    recovered = scale_boxes_from_letterbox(lb_box, lb, (720, 1280))
    assert np.allclose(recovered, orig_box, atol=1.5)


def test_preprocess_for_onnx_shape_and_range():
    img = np.full((480, 640, 3), 255, dtype=np.uint8)
    tensor, _ = preprocess_for_onnx(img, img_size=416)
    assert tensor.shape == (1, 3, 416, 416)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0


def test_augmentor_preserves_box_validity():
    img, anns = generate_annotated_frame(width=640, height=416, seed=7)
    boxes = np.array([[a.x1, a.y1, a.x2, a.y2] for a in anns], dtype=np.float32)
    cls_ids = np.array([a.class_id for a in anns], dtype=np.int64)

    aug = IndustrialCCTVAugmentor(hflip_prob=1.0, seed=42)
    out = aug(img, boxes, cls_ids)
    assert out.image.shape == img.shape
    assert len(out.boxes_xyxy) == len(boxes)
    assert np.all(out.boxes_xyxy[:, 2] >= out.boxes_xyxy[:, 0])
    assert np.all(out.boxes_xyxy[:, 3] >= out.boxes_xyxy[:, 1])


def test_dataset_generation_and_audit(tmp_path: Path):
    ds_dir = tmp_path / "mini_ds"
    yaml_path = generate_dataset(ds_dir, train_count=4, val_count=2, test_count=2, width=320, height=240)
    assert yaml_path.exists()
    report = audit_yolo_dataset(ds_dir)
    assert report.is_valid
    assert report.total_images == 8
    assert report.total_annotations > 0
