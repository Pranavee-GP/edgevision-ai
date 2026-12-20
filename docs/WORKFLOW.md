# EdgeVision AI — Complete End-to-End Workflow Guide

This document explains every stage of the **EdgeVision AI** pipeline—from raw industrial CCTV footage and annotated dataset preparation through PyTorch YOLOv8 fine-tuning, evaluation, ByteTrack multi-object tracking, ONNX/TensorRT optimization, and Dockerized FastAPI deployment.

---

## End-to-End Architecture Overview

```mermaid
flowchart TD
    S1["Stage 1: Data Generation & Preprocessing<br/>6-class CCTV dataset · YOLO Audit · Letterbox"] --> S2["Stage 2: CCTV Augmentation<br/>Flip · Lighting · Motion Blur · Noise · Cutout"]
    S2 --> S3["Stage 3: YOLOv8 Fine-Tuning (PyTorch)<br/>Transfer Learning · AdamW · 15 Epochs @ 416px"]
    S3 --> S4["Stage 4: Model Evaluation & Error Taxonomy<br/>Precision · Recall · mAP@50 · mAP@50-95 · Confusion Matrix"]
    S4 --> S5["Stage 5: Model Export & Optimization<br/>ONNX Opset 12 + onnxslim · Parity Check · TensorRT FP16"]
    S5 --> S6["Stage 6: Real-Time Tracking & Analytics<br/>ByteTrack (Kalman + 2-Stage IoU) · Speed · PPE · Zone · Proximity"]
    S6 --> S7["Stage 7: FastAPI Service & Docker Deployment<br/>REST · MJPEG Stream · WebSocket · Prometheus · CPU & GPU Containers"]
```

---

## Stage 1 — Industrial CCTV Dataset & Preprocessing

**Files:** `src/edgevision/data/generator.py`, `src/edgevision/data/preprocessing.py`

1. **Industrial Class Taxonomy (6 classes):**
   - `0: worker` — Warehouse personnel walking aisles and staging bays
   - `1: hardhat` — Bright yellow protective helmets
   - `2: safety_vest` — High-visibility reflective orange vests
   - `3: forklift` — Counterbalance forklifts with masts, forks, cabs, and beacons
   - `4: pallet` — Slatted wooden Euro-pallets
   - `5: crate` — Reinforced industrial shipping crates
2. **YOLO Annotation Format:** Every object bounding box is stored in normalized `(class_id, cx, cy, w, h)` coordinates across `train`, `val`, and `test` splits (`data/industrial_cctv/`).
3. **Automated Dataset Auditor (`audit_yolo_dataset`):** Scans every image and label file before training to guarantee zero corrupt images, zero missing labels, valid normalized bounds (`[0, 1]`), and balanced class distributions.
4. **Aspect-Preserving Letterbox Preprocessing (`letterbox`, `preprocess_for_onnx`):** Resizes arbitrary CCTV frames (e.g., 1280×720) to `416×416` with gray padding `(114, 114, 114)` to prevent object distortion, converts BGR→RGB, normalizes to `[0.0, 1.0]`, and transposes to `NCHW float32`.

---

## Stage 2 — Industrial CCTV Data Augmentation

**Files:** `src/edgevision/data/augmentation.py`

Real factory cameras experience harsh LED lighting changes, sensor grain, motion blur, and partial beam occlusions. `IndustrialCCTVAugmentor` applies domain-specific transforms while preserving exact bounding-box geometry:
- **Horizontal Flip (`hflip_prob=0.5`):** Mirrors images and remaps `[x1, x2] -> [W - x2, W - x1]`.
- **Brightness & Contrast Shifts:** Simulates warehouse lighting transitions across shifts.
- **Gaussian Motion Blur & Sensor Noise:** Mimics moving forklifts and low-light IP camera noise.
- **Random Occlusion Cutouts:** Trains the detector to stay robust when pillars or shelving partially block a worker or pallet.

Combined with Ultralytics' online HSV, translation, scaling, and mosaic augmentations (`close_mosaic=4`), this doubles training diversity (280 training images from 140 base scenes) and eliminates overfitting.

---

## Stage 3 — YOLOv8 PyTorch Fine-Tuning

**Files:** `src/edgevision/training/train.py`

- **Model:** Pretrained `yolov8n.pt` (73 fused layers, 3.13M parameters, 8.6 GFLOPs).
- **Optimization:** `AdamW` (`lr0=0.01`, cosine final factor `lrf=0.05`), 15 epochs at `416×416`, batch size `16`.
- **Loss Functions:**
  - `box_loss` (CIoU regression loss for tight localization)
  - `cls_loss` (Binary Cross-Entropy for multi-class industrial classification)
  - `dfl_loss` (Distribution Focal Loss for refined box boundaries)
- **Checkpointing:** The best validation checkpoint is stripped of optimizer state and exported to `models/edgevision_yolov8n.pt` (6.2 MB).

---

## Stage 4 — Evaluation Metrics & Error Analysis

**Files:** `src/edgevision/evaluation/evaluator.py`

On the held-out `test` split (32 unseen scenes, 414 ground-truth objects), `evaluate_detector_on_split` computes:
- **Precision (`96.35%`):** Share of predicted detections that are true industrial objects (`TP / (TP + FP)`).
- **Recall (`98.39%`):** Share of real objects successfully detected (`TP / (TP + FN)`).
- **mAP@50 (`98.26%`):** Mean 101-point COCO-interpolated Average Precision across all 6 classes at IoU ≥ 0.50.
- **mAP@50-95 (`82.34%`):** Strict localization metric averaged across 10 IoU thresholds (`0.50, 0.55, ..., 0.95`).
- **Error Taxonomy (`analyze_detection_errors`):** Categorizes every non-TP prediction into:
  - **Localization Error (`1`):** Correct class, IoU in `[0.15, 0.50)`
  - **Class Confusion (`0`):** High IoU (`≥ 0.50`) with wrong class label
  - **Background False Positive (`20`):** Spurious box on background
  - **Missed Ground Truth (`7`):** False negatives not detected

---

## Stage 5 — ONNX Export, Parity Check & TensorRT Path

**Files:** `src/edgevision/inference/export.py`, `src/edgevision/inference/detector.py`

1. **ONNX Export:** `export_to_onnx` converts `edgevision_yolov8n.pt` to static-shape `edgevision_yolov8n.onnx` (`opset=12`, graph-simplified with `onnxslim`), then validates the computational graph via `onnx.checker.check_model`.
2. **Custom Pure-NumPy/OpenCV Post-Processing:** `ONNXYOLODetector` runs `ORT_ENABLE_ALL` graph optimizations, decodes `(1, 4+C, N)` raw predictions, runs class-aware `cv2.dnn.NMSBoxes`, and scales boxes back to original CCTV pixels—achieving **0 detection count difference** vs. PyTorch.
3. **Measured CPU Benchmark:**
   - PyTorch: `32.29 ms` (`31.0 FPS`)
   - ONNX Runtime: `26.75 ms` (`37.4 FPS`) → **1.21× faster**
4. **TensorRT FP16 GPU Deployment:** `export_to_tensorrt` compiles the ONNX model into a serialized `.engine` via `trtexec` or the TensorRT Python Builder (`FP16` enabled), executed at runtime by `TensorRTYOLODetector` inside `Dockerfile.gpu`.

---

## Stage 6 — ByteTrack Multi-Object Tracking & Industrial Safety Analytics

**Files:** `src/edgevision/tracking/bytetrack.py`, `src/edgevision/tracking/analytics.py`, `src/edgevision/inference/pipeline.py`

1. **8-State Kalman Filter (`KalmanBoxFilter`):** Models each tracked object's state as `(cx, cy, aspect_ratio, height, vx, vy, va, vh)` to smoothly predict motion frame-to-frame.
2. **Two-Stage ByteTrack Association (`ByteTracker`):**
   - **Stage 1:** Matches active & recently-lost tracks against high-confidence detections (`score ≥ 0.45`) using Hungarian assignment (`scipy.optimize.linear_sum_assignment`) on class-gated IoU cost (`1 - IoU`).
   - **Stage 2:** Recovers occluded/blurred objects by matching remaining active tracks against low-confidence detections (`0.12 ≤ score < 0.45`), preventing ID switches.
   - **Track Lifecycle:** Retains lost tracks for `track_buffer=30` frames so objects reappearing behind forklifts or crates retain their original Track ID.
3. **Real-Time Safety & Movement Engine (`MovementAnalyticsEngine`):**
   - **Speed Estimation:** Computes rolling displacement over trajectory history converted to meters/second via camera calibration (`pixels_per_meter`).
   - **PPE Compliance:** Verifies each tracked `worker` overlaps both a `hardhat` and `safety_vest` detection (`[PPE OK]` vs `[NO PPE!]`).
   - **Restricted Zone Breach:** Runs `cv2.pointPolygonTest` against the configured high-voltage zone polygon.
   - **Forklift–Worker Proximity:** Measures Euclidean center distance between every active forklift and worker, firing a `CRITICAL` alert and drawing a live warning vector whenever distance falls below threshold.

---

## Stage 7 — FastAPI Inference Service & Docker Deployment

**Files:** `src/edgevision/api/main.py`, `src/edgevision/api/static/index.html`, `Dockerfile`, `Dockerfile.gpu`, `docker-compose.yml`

- **REST API:** Single-frame detection (`POST /api/v1/detect/image`), batch video tracking (`POST /api/v1/track/video`), model metadata (`GET /api/v1/model/info`), and health probes (`GET /health`).
- **Live Streaming:** Real-time MJPEG annotated CCTV stream (`GET /api/v1/stream/demo`) and WebSocket JSON telemetry (`WS /ws/analytics`).
- **Observability:** Prometheus counters & inference latency histograms (`GET /metrics`).
- **Containerization:** Verified CPU/ONNX image (`Dockerfile`) and NVIDIA CUDA/TensorRT image (`Dockerfile.gpu`) orchestrated via `docker-compose.yml`.
