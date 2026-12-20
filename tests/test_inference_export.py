"""Integration tests verifying exported ONNX model, PyTorch parity, and live FastAPI endpoints."""

from pathlib import Path

import cv2
import onnx
import pytest
from fastapi.testclient import TestClient

from edgevision.api import main as api_main
from edgevision.config import PROJECT_ROOT
from edgevision.data.generator import generate_annotated_frame
from edgevision.inference.detector import ONNXYOLODetector, PyTorchYOLODetector
from edgevision.inference.pipeline import EdgeVisionPipeline

PT_WEIGHTS = PROJECT_ROOT / "models" / "edgevision_yolov8n.pt"
ONNX_WEIGHTS = PROJECT_ROOT / "models" / "edgevision_yolov8n.onnx"


@pytest.mark.skipif(not (PT_WEIGHTS.exists() and ONNX_WEIGHTS.exists()), reason="Trained models not present")
def test_onnx_graph_valid_and_matches_pytorch_detections():
    model = onnx.load(str(ONNX_WEIGHTS))
    onnx.checker.check_model(model)

    img, _ = generate_annotated_frame(width=640, height=416, seed=99)
    pt_det = PyTorchYOLODetector(PT_WEIGHTS, img_size=416, conf_threshold=0.35)
    onnx_det = ONNXYOLODetector(ONNX_WEIGHTS, img_size=416, conf_threshold=0.35)

    pt_res = pt_det.detect(img)
    onnx_res = onnx_det.detect(img)
    assert len(pt_res) > 0
    assert len(onnx_res) > 0
    assert abs(len(pt_res) - len(onnx_res)) <= 2


@pytest.mark.skipif(not ONNX_WEIGHTS.exists(), reason="ONNX model not present")
def test_fastapi_live_onnx_image_and_video_endpoints():
    api_main._STATE["pipeline"] = EdgeVisionPipeline()
    client = TestClient(api_main.app)

    # Dashboard & Prometheus metrics
    assert client.get("/").status_code == 200
    assert client.get("/metrics").status_code == 200

    # Real image inference
    img, _ = generate_annotated_frame(width=640, height=416, seed=101)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    res = client.post(
        "/api/v1/detect/image?include_annotated=true",
        files={"file": ("cctv.jpg", buf.tobytes(), "image/jpeg")},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["backend"] == "onnx"
    assert payload["num_detections"] > 0

    # Real video tracking endpoint (if raw demo video exists)
    demo_video = PROJECT_ROOT / "media" / "raw_industrial_cctv.mp4"
    if demo_video.exists():
        with open(demo_video, "rb") as vf:
            vres = client.post(
                "/api/v1/track/video?max_frames=15",
                files={"file": ("raw_industrial_cctv.mp4", vf.read(), "video/mp4")},
            )
        assert vres.status_code == 200
        vdata = vres.json()
        assert vdata["frames_processed"] == 15
        assert vdata["total_unique_track_ids"] > 0
