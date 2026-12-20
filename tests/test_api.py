"""Integration tests for FastAPI inference endpoints."""

import cv2
import numpy as np
from fastapi.testclient import TestClient

from edgevision.api import main as api_main
from edgevision.data.generator import generate_annotated_frame
from edgevision.inference.detector import BaseDetector, Detection
from edgevision.inference.pipeline import EdgeVisionPipeline


class _DummyDetector(BaseDetector):
    backend_name = "mock-onnx"

    def __init__(self) -> None:
        super().__init__(weights_path="dummy.onnx")

    def detect(self, image_bgr: np.ndarray):
        return [
            Detection(bbox=np.array([50, 60, 110, 170], dtype=np.float32), confidence=0.92, class_id=0, class_name="worker"),
            Detection(bbox=np.array([200, 150, 360, 240], dtype=np.float32), confidence=0.89, class_id=3, class_name="forklift"),
        ]


def test_health_model_info_and_image_detection():
    api_main._STATE["pipeline"] = EdgeVisionPipeline(detector=_DummyDetector())
    client = TestClient(api_main.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    r_info = client.get("/api/v1/model/info")
    assert r_info.status_code == 200
    assert "classes" in r_info.json()

    img, _ = generate_annotated_frame(width=640, height=416, seed=11)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    r_det = client.post(
        "/api/v1/detect/image?include_annotated=true",
        files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")},
    )
    assert r_det.status_code == 200
    body = r_det.json()
    assert body["num_detections"] == 2
    assert body["class_counts"]["worker"] == 1
    assert body["class_counts"]["forklift"] == 1
    assert body["annotated_image_b64"] is not None
