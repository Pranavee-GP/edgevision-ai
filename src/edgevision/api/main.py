"""Production FastAPI inference & video analytics service for EdgeVision AI."""

from __future__ import annotations

import asyncio
import base64
import json
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Generator

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from prometheus_client import Counter, Histogram, generate_latest

from edgevision import __version__
from edgevision.api.schemas import (
    DetectionItem,
    HealthResponse,
    ImageDetectionResponse,
    ModelInfoResponse,
    VideoTrackResponse,
)
from edgevision.config import CLASS_COLORS_BGR, CLASS_NAMES, PROJECT_ROOT, load_pipeline_config, resolve_path
from edgevision.inference.pipeline import EdgeVisionPipeline

REQUEST_COUNTER = Counter("edgevision_requests_total", "Total inference API requests", ["endpoint"])
INFERENCE_LATENCY = Histogram(
    "edgevision_inference_latency_ms",
    "Inference latency in milliseconds",
    buckets=(5, 10, 20, 35, 50, 75, 100, 150, 250, 500),
)

_STATE: Dict[str, object] = {"pipeline": None, "config": None}


def get_pipeline() -> EdgeVisionPipeline:
    pipeline = _STATE.get("pipeline")
    if pipeline is None:
        cfg = load_pipeline_config()
        _STATE["config"] = cfg
        pipeline = EdgeVisionPipeline(config=cfg)
        _STATE["pipeline"] = pipeline
    return pipeline  # type: ignore[return-value]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        get_pipeline()
    except FileNotFoundError:
        # Allow service startup even before weights exist (e.g. during unit tests with DI)
        pass
    yield


app = FastAPI(
    title="EdgeVision AI — Industrial Object Detection & Tracking API",
    description="Real-time CCTV object detection, ByteTrack tracking, movement & PPE safety analytics powered by YOLOv8, ONNX Runtime, and TensorRT.",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_upload_image(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")
    return img


def _load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    html_path = Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    pipeline = _STATE.get("pipeline")
    cfg = _STATE.get("config") or load_pipeline_config()
    return HealthResponse(
        status="healthy",
        version=__version__,
        backend=pipeline.detector.backend_name if pipeline else cfg.model.backend,  # type: ignore[union-attr]
        model_loaded=pipeline is not None,
        classes=CLASS_NAMES,
    )


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest().decode("utf-8"))


@app.get("/api/v1/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    cfg = _STATE.get("config") or load_pipeline_config()
    pipeline = _STATE.get("pipeline")
    return ModelInfoResponse(
        backend=pipeline.detector.backend_name if pipeline else cfg.model.backend,  # type: ignore[union-attr]
        img_size=cfg.model.img_size,
        conf_threshold=cfg.model.conf_threshold,
        iou_threshold=cfg.model.iou_threshold,
        classes=CLASS_NAMES,
        evaluation_metrics=_load_json_if_exists(PROJECT_ROOT / "reports" / "evaluation_metrics.json"),
        benchmark_report=_load_json_if_exists(PROJECT_ROOT / "reports" / "benchmark_report.json"),
    )


@app.post("/api/v1/detect/image", response_model=ImageDetectionResponse)
async def detect_image(
    file: UploadFile = File(...),
    conf: float | None = Query(default=None, ge=0.05, le=0.99),
    include_annotated: bool = Query(default=False),
) -> ImageDetectionResponse:
    REQUEST_COUNTER.labels(endpoint="detect_image").inc()
    pipeline = get_pipeline()
    img = _decode_upload_image(await file.read())
    h, w = img.shape[:2]

    orig_conf = pipeline.detector.conf_threshold
    if conf is not None:
        pipeline.detector.conf_threshold = conf

    t0 = time.perf_counter()
    try:
        detections = pipeline.detector.detect(img)
    finally:
        pipeline.detector.conf_threshold = orig_conf

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    INFERENCE_LATENCY.observe(elapsed_ms)

    counts: Dict[str, int] = {}
    items = []
    for d in detections:
        counts[d.class_name] = counts.get(d.class_name, 0) + 1
        items.append(
            DetectionItem(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=round(d.confidence, 4),
                bbox=[round(float(v), 1) for v in d.bbox.tolist()],
            )
        )

    annotated_b64 = None
    if include_annotated:
        vis = img.copy()
        for d in detections:
            x1, y1, x2, y2 = map(int, d.bbox)
            col = CLASS_COLORS_BGR.get(d.class_name, (0, 255, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(
                vis,
                f"{d.class_name} {d.confidence:.2f}",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                col,
                2,
                cv2.LINE_AA,
            )
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            annotated_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    return ImageDetectionResponse(
        backend=pipeline.detector.backend_name,
        image_width=w,
        image_height=h,
        inference_ms=round(elapsed_ms, 2),
        num_detections=len(items),
        class_counts=counts,
        detections=items,
        annotated_image_b64=annotated_b64,
    )


@app.post("/api/v1/track/video", response_model=VideoTrackResponse)
async def track_video(
    file: UploadFile = File(...),
    max_frames: int = Query(default=120, ge=1, le=900),
) -> VideoTrackResponse:
    REQUEST_COUNTER.labels(endpoint="track_video").inc()
    pipeline = get_pipeline()

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / (file.filename or "input.mp4")
        out_path = Path(tmpdir) / "tracked.mp4"
        in_path.write_bytes(await file.read())
        summary = pipeline.process_video(in_path, out_path, max_frames=max_frames)

    return VideoTrackResponse(
        frames_processed=summary["frames_processed"],
        backend=summary["backend"],
        mean_inference_ms=summary["mean_inference_ms"],
        mean_fps=summary["mean_fps"],
        total_unique_track_ids=summary["total_unique_track_ids"],
        alert_totals=summary["alert_totals"],
        sample_alert_events=summary["sample_alert_events"],
    )


def _mjpeg_stream_generator(video_path: Path) -> Generator[bytes, None, None]:
    pipeline = get_pipeline()
    pipeline.reset()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Demo CCTV video not found at {video_path}")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                pipeline.reset()
                continue
            rendered, _, _, _ = pipeline.process_frame(frame, draw_overlay=True)
            ok, jpg = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            )
    finally:
        cap.release()


@app.get("/api/v1/stream/demo")
def stream_demo_cctv() -> StreamingResponse:
    """Stream real-time annotated industrial CCTV video over MJPEG."""
    REQUEST_COUNTER.labels(endpoint="stream_demo").inc()
    cfg = _STATE.get("config") or load_pipeline_config()
    video_path = resolve_path(cfg.api.demo_video)
    if not video_path.exists():
        raise HTTPException(status_code=404, detail=f"Demo video not available: {video_path}")
    return StreamingResponse(
        _mjpeg_stream_generator(video_path),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/analytics")
async def websocket_analytics(ws: WebSocket) -> None:
    """Stream live JSON telemetry frames over WebSocket for real-time dashboards."""
    await ws.accept()
    pipeline = get_pipeline()
    cfg = _STATE.get("config") or load_pipeline_config()
    video_path = resolve_path(cfg.api.demo_video)
    cap = cv2.VideoCapture(str(video_path))
    pipeline.reset()
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                pipeline.reset()
                continue
            _, fa, _, _ = pipeline.process_frame(frame, draw_overlay=False)
            await ws.send_json(asdict(fa))
            await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        pass
    finally:
        cap.release()
