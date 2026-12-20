"""Pydantic schemas for EdgeVision AI FastAPI endpoints."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: List[float] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2]")


class ImageDetectionResponse(BaseModel):
    backend: str
    image_width: int
    image_height: int
    inference_ms: float
    num_detections: int
    class_counts: Dict[str, int]
    detections: List[DetectionItem]
    annotated_image_b64: Optional[str] = None


class VideoTrackResponse(BaseModel):
    frames_processed: int
    backend: str
    mean_inference_ms: float
    mean_fps: float
    total_unique_track_ids: int
    alert_totals: Dict[str, int]
    sample_alert_events: List[dict]


class HealthResponse(BaseModel):
    status: str
    version: str
    backend: str
    model_loaded: bool
    classes: Dict[int, str]


class ModelInfoResponse(BaseModel):
    backend: str
    img_size: int
    conf_threshold: float
    iou_threshold: float
    classes: Dict[int, str]
    evaluation_metrics: Optional[dict] = None
    benchmark_report: Optional[dict] = None
