# EdgeVision AI — Real-Time Industrial Object Detection & Tracking Platform

[![Tests](https://img.shields.io/badge/Tests-11%20Passed-22c55e?logo=pytest&logoColor=white)](tests/)
[![Docker](https://img.shields.io/badge/Docker-Verified%20Live-2496ED?logo=docker&logoColor=white)](reports/docker_verification.json)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-YOLOv8-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![TensorRT](https://img.shields.io/badge/NVIDIA-TensorRT-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![FastAPI](https://img.shields.io/badge/FastAPI-Service-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

**EdgeVision AI** is an end-to-end real-time industrial computer vision platform built with **PyTorch, YOLOv8, OpenCV, ByteTrack, ONNX Runtime, TensorRT, FastAPI, and Docker**. It detects and tracks industrial assets and personnel across warehouse/factory CCTV streams, performs real-time movement & safety compliance analytics, and deploys as a scalable containerized inference service.

<p align="center">
  <img src="media/edgevision_preview.gif" alt="EdgeVision AI Live CCTV Detection & ByteTrack Demo" width="88%" />
</p>

> **Full Narrated Explainer Video (HD 1280×720, Neural Voiceover + Subtitles):** Watch the complete **10-chapter narrated walkthrough** explaining **what real-world industrial problem EdgeVision AI solves**, the **full 3-plane system architecture**, and every stage of the pipeline—data engineering, CCTV augmentation, YOLOv8 fine-tuning curves, evaluation & error diagnostics, ByteTrack Kalman tracking & safety rules, live split-screen/full-screen CCTV demo, ONNX/TensorRT optimization, and verified Dockerized FastAPI deployment—in [`media/edgevision_ai_showcase.mp4`](media/edgevision_ai_showcase.mp4).
>
> **Written Technical Walkthrough:** Read the full problem statement, architecture breakdown, and 7-stage engineering guide in [`docs/WORKFLOW.md`](docs/WORKFLOW.md).

---

## Key Capabilities

- **Industrial Object Detection (YOLOv8 + PyTorch):** Fine-tuned multi-class detector identifying 6 industrial CCTV classes: `worker`, `hardhat`, `safety_vest`, `forklift`, `pallet`, and `crate`.
- **Dataset Preprocessing & CCTV Augmentation Pipeline:** Automated YOLO dataset auditor, aspect-preserving letterbox preprocessing, and domain-specific CCTV augmentations (lighting shifts, motion blur, sensor noise, horizontal flip with exact box mirroring, and occlusion cutouts).
- **Multi-Object Tracking (ByteTrack + OpenCV):** Full Kalman Filter (8-state constant velocity) + two-stage Hungarian IoU association maintaining persistent track IDs through partial occlusions, with real-time trajectory trails and speed estimation (m/s).
- **Automated Industrial Safety Analytics:**
  - **Forklift–Worker Proximity Hazards** with live distance vectors
  - **Restricted Zone Intrusion Detection** using polygon boundary monitoring
  - **PPE Compliance Verification** checking each tracked worker for `hardhat` and `safety_vest`
- **Comprehensive Evaluation & Error Diagnostics:** Computes Precision, Recall, F1, mAP@50, COCO-style mAP@50-95 (`0.50:0.05:0.95`), per-class AP, confusion matrix, and error taxonomy (localization, class confusion, background FP, missed FN).
- **Production Model Optimization (ONNX & TensorRT):** Validated static-shape ONNX export (`opset=12`, `onnxslim`), automated PyTorch vs. ONNX Runtime parity verification and latency benchmarking, plus NVIDIA TensorRT FP16 engine builder (`Dockerfile.gpu`).
- **Scalable FastAPI Service & Docker Deployment:** Production REST, live MJPEG streaming, WebSocket telemetry, Prometheus `/metrics`, built-in Web Dashboard, and CPU/GPU Docker images.

---

## System Architecture

<p align="center">
  <img src="reports/architecture_diagram.png" alt="EdgeVision AI Complete 3-Plane System Architecture" width="96%" />
</p>

```mermaid
flowchart LR
    A["CCTV Video Stream<br/>(1280x720 RTSP/MP4)"] --> B["OpenCV Preprocessing<br/>(Letterbox + Normalize)"]
    B --> C["YOLOv8 Inference<br/>(ONNX / TensorRT / PyTorch)"]
    C --> D["ByteTrack Tracker<br/>(Kalman Filter + 2-Stage IoU)"]
    D --> E["Movement & Safety Engine<br/>(Speed, PPE, Zone, Proximity)"]
    E --> F["FastAPI Service<br/>(REST, MJPEG, WebSocket, UI)"]
    E --> G["Prometheus Telemetry<br/>(/metrics)"]
```

---

## Measured Model Performance (Held-Out Test Split)

Evaluated using the exported ONNX Runtime model (`models/edgevision_yolov8n.onnx`, `416×416`) across 32 held-out test scenes (414 ground-truth industrial instances):

| Metric | Score |
| :--- | :---: |
| **Precision** | **96.35%** |
| **Recall** | **98.39%** |
| **F1-Score** | **97.36%** |
| **mAP@50** | **98.26%** |
| **mAP@50-95** | **82.34%** |
| **Class Confusion Errors** | **0** |

### Per-Class Average Precision

| Class | AP@50 | AP@50-95 |
| :--- | :---: | :---: |
| `worker` | 100.0% | 89.4% |
| `forklift` | 100.0% | 92.3% |
| `pallet` | 100.0% | 90.3% |
| `crate` | 99.1% | 89.5% |
| `hardhat` | 98.6% | 67.9% |
| `safety_vest` | 91.9% | 64.7% |

<p align="center">
  <img src="reports/evaluation_dashboard.png" alt="EdgeVision AI Model Evaluation & Error Analysis" width="95%" />
</p>

---

## ONNX Optimization & Inference Benchmarks

| Backend | Mean Latency (CPU) | Throughput | Speedup | Parity Diff |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch (YOLOv8n)** | 32.29 ms | 31.0 FPS | 1.00× | Baseline |
| **ONNX Runtime (Graph Opt, Opset 12)** | **26.75 ms** | **37.4 FPS** | **1.21×** | **0** (Exact match) |
| **Full HD Video Pipeline (ONNX + ByteTrack + Analytics)** | **25.12 ms** | **39.8 FPS** | Real-Time | 14 persistent IDs |
| **NVIDIA TensorRT (FP16)** | GPU Accelerated | Edge/Server GPU | `Dockerfile.gpu` | `export_to_tensorrt()` |

<p align="center">
  <img src="reports/benchmark_comparison.png" alt="PyTorch vs ONNX Runtime Inference Benchmark" width="82%" />
</p>

---

## Training Progression, Live Tracking & Dataset Visuals

<p align="center">
  <img src="reports/training_curves.png" alt="YOLOv8n PyTorch 15-Epoch Training Curves" width="94%" />
</p>

| Real-Time Tracked CCTV Frame (ONNX + ByteTrack + Alerts) | Annotated & Augmented Training Dataset Samples |
| :---: | :---: |
| ![Tracked CCTV Sample](reports/tracked_frame_sample.jpg) | ![Dataset Samples](reports/dataset_samples.png) |

---

## Project Structure

```text
edgevision-ai/
├── configs/
│   ├── classes.yaml                # 6 industrial classes, colors, safety thresholds
│   └── pipeline.yaml               # Inference backend, ByteTrack, analytics & API config
├── src/edgevision/
│   ├── config.py                   # Pydantic settings & YAML loader
│   ├── data/
│   │   ├── generator.py            # Industrial warehouse CCTV dataset & HD video generator
│   │   ├── preprocessing.py        # Letterbox resize, ONNX tensor prep, dataset auditor
│   │   └── augmentation.py         # CCTV photometric, blur, noise, flip & cutout pipeline
│   ├── training/
│   │   └── train.py                # PyTorch YOLOv8 fine-tuning workflow
│   ├── evaluation/
│   │   └── evaluator.py            # Precision, Recall, mAP@50, mAP@50-95, error analysis & charts
│   ├── tracking/
│   │   ├── bytetrack.py            # Kalman Filter + 2-stage Hungarian IoU ByteTrack tracker
│   │   └── analytics.py            # Speed estimation, PPE compliance, zone & proximity alerts
│   ├── inference/
│   │   ├── detector.py             # PyTorch, ONNX Runtime & TensorRT detector backends
│   │   ├── export.py               # ONNX export, TensorRT builder, parity & benchmarking
│   │   └── pipeline.py             # End-to-end video analytics & OpenCV HUD renderer
│   └── api/
│       ├── main.py                 # FastAPI service (REST, MJPEG, WebSocket, Prometheus)
│       ├── schemas.py              # Pydantic API contracts
│       └── static/index.html       # Interactive CCTV analytics web dashboard
├── scripts/
│   ├── run_end_to_end.py           # Reproducible E2E training, eval, export & tracking runner
│   └── generate_showcase_video.py  # HD showcase video & README preview GIF generator
├── tests/                          # Unit & live ONNX/FastAPI integration test suite
├── models/                         # Fine-tuned PyTorch (.pt) & validated ONNX (.onnx) weights
├── reports/                        # Evaluation JSON, benchmark JSON, and matplotlib dashboards
├── media/                          # HD showcase video, tracked CCTV clip, and preview GIF
├── Dockerfile                      # Production CPU / ONNX Runtime container
├── Dockerfile.gpu                  # NVIDIA CUDA + TensorRT FP16 container
└── docker-compose.yml              # One-command containerized deployment
```

---

## Quick Start

### 1. Local Installation

```bash
git clone https://github.com/Pranavee-GP/edgevision-ai.git
cd edgevision-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

### 2. Launch the FastAPI Service & Live Dashboard

```bash
uvicorn edgevision.api.main:app --host 0.0.0.0 --port 8000
```

Open:
- **Live Analytics Dashboard:** `http://localhost:8000/`
- **Interactive Swagger API Docs:** `http://localhost:8000/docs`
- **Prometheus Metrics:** `http://localhost:8000/metrics`

### 3. Dockerized Deployment

```bash
# CPU / ONNX Runtime (default)
docker compose up --build

# NVIDIA GPU + TensorRT FP16
docker build -f Dockerfile.gpu -t edgevision-ai:gpu .
docker run --gpus all -p 8000:8000 edgevision-ai:gpu
```

### 4. Re-Run the Full End-to-End Pipeline & Showcase Video

```bash
# Generate dataset -> fine-tune YOLOv8 -> export ONNX -> benchmark -> evaluate -> track video
python3 scripts/run_end_to_end.py --epochs 15 --img-size 416

# Generate HD showcase video + animated preview GIF
python3 scripts/generate_showcase_video.py

# Run full unit & integration test suite
pytest -v
```

---

## FastAPI Inference Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Live industrial CCTV web dashboard |
| `GET` | `/health` | Health probe & loaded backend metadata |
| `GET` | `/api/v1/model/info` | Model config, class map, evaluation & benchmark reports |
| `POST` | `/api/v1/detect/image` | Single-frame object detection (JSON + optional base64 overlay) |
| `POST` | `/api/v1/track/video` | Full video upload -> YOLOv8 + ByteTrack + safety alerts summary |
| `GET` | `/api/v1/stream/demo` | Live MJPEG annotated CCTV stream |
| `WS` | `/ws/analytics` | Real-time JSON tracking & alert telemetry stream |
| `GET` | `/metrics` | Prometheus request count & latency histogram |

---

## License

Released under the [MIT License](LICENSE).
