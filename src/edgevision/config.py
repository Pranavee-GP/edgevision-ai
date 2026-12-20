"""Configuration management for EdgeVision AI."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLASS_NAMES: Dict[int, str] = {
    0: "worker",
    1: "hardhat",
    2: "safety_vest",
    3: "forklift",
    4: "pallet",
    5: "crate",
}

CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "worker": (255, 191, 0),
    "hardhat": (0, 230, 255),
    "safety_vest": (0, 140, 255),
    "forklift": (60, 76, 231),
    "pallet": (113, 204, 46),
    "crate": (182, 89, 155),
}


class ModelConfig(BaseModel):
    backend: str = "onnx"
    pytorch_weights: str = "models/edgevision_yolov8n.pt"
    onnx_weights: str = "models/edgevision_yolov8n.onnx"
    tensorrt_engine: str = "models/edgevision_yolov8n.engine"
    img_size: int = 416
    conf_threshold: float = 0.30
    iou_threshold: float = 0.45


class TrackerConfig(BaseModel):
    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.12
    new_track_thresh: float = 0.50
    match_thresh: float = 0.80
    track_buffer: int = 30
    max_trajectory_len: int = 45


class AnalyticsConfig(BaseModel):
    fps_reference: float = 30.0
    pixels_per_meter: float = 42.0
    forklift_worker_min_distance_px: float = 150.0
    restricted_zone_norm: List[List[float]] = Field(
        default_factory=lambda: [
            [0.02, 0.14],
            [0.27, 0.14],
            [0.27, 0.50],
            [0.02, 0.50],
        ]
    )


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    demo_video: str = "media/raw_industrial_cctv.mp4"


class PipelineConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    api: APIConfig = Field(default_factory=APIConfig)


class EnvSettings(BaseSettings):
    edgevision_backend: str | None = None
    edgevision_config: str = str(PROJECT_ROOT / "configs" / "pipeline.yaml")
    edgevision_conf: float | None = None

    model_config = {"env_prefix": "", "extra": "ignore"}


def resolve_path(path_str: str | Path) -> Path:
    """Resolve a path relative to the repository root if not absolute."""
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_pipeline_config(config_path: str | Path | None = None) -> PipelineConfig:
    """Load pipeline configuration from YAML with environment variable overrides."""
    env = EnvSettings()
    path = Path(config_path) if config_path else Path(env.edgevision_config)
    data = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    cfg = PipelineConfig(**data)
    if env.edgevision_backend:
        cfg.model.backend = env.edgevision_backend.lower()
    if env.edgevision_conf is not None:
        cfg.model.conf_threshold = env.edgevision_conf
    return cfg
