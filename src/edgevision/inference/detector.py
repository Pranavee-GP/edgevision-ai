"""Multi-backend object detectors: PyTorch (Ultralytics), ONNX Runtime, and TensorRT."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from edgevision.config import CLASS_NAMES
from edgevision.data.preprocessing import preprocess_for_onnx, scale_boxes_from_letterbox


@dataclass
class Detection:
    bbox: np.ndarray        # [x1, y1, x2, y2] in original pixel coordinates
    confidence: float
    class_id: int
    class_name: str


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] * 0.5
    out[:, 1] = boxes[:, 1] - boxes[:, 3] * 0.5
    out[:, 2] = boxes[:, 0] + boxes[:, 2] * 0.5
    out[:, 3] = boxes[:, 1] + boxes[:, 3] * 0.5
    return out


def _nms_per_class(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
) -> List[int]:
    """Class-aware Non-Maximum Suppression using OpenCV DNN NMSBoxes."""
    keep_indices: List[int] = []
    for cid in np.unique(class_ids):
        cls_mask = np.where(class_ids == cid)[0]
        cls_boxes = boxes_xyxy[cls_mask]
        cls_scores = scores[cls_mask]
        # Convert xyxy -> xywh for cv2.dnn.NMSBoxes
        xywh = [
            [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
            for b in cls_boxes
        ]
        idxs = cv2.dnn.NMSBoxes(xywh, cls_scores.tolist(), 0.0, iou_threshold)
        if len(idxs) > 0:
            for i in np.array(idxs).reshape(-1):
                keep_indices.append(int(cls_mask[int(i)]))
    keep_indices.sort(key=lambda idx: float(scores[idx]), reverse=True)
    return keep_indices


def decode_yolov8_output(
    raw_output: np.ndarray,
    lb,
    orig_shape: Tuple[int, int],
    conf_threshold: float,
    iou_threshold: float,
    class_names: Dict[int, str],
) -> List[Detection]:
    """Decode YOLOv8 ONNX/TensorRT output tensor (1, 4+C, N) into Detection objects."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
        preds = preds.T  # (N, 4+C)

    boxes_xywh = preds[:, :4]
    cls_scores_all = preds[:, 4:]
    class_ids = np.argmax(cls_scores_all, axis=1)
    scores = cls_scores_all[np.arange(len(preds)), class_ids]

    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xyxy = _xywh_to_xyxy(boxes_xywh[mask])
    scores = scores[mask]
    class_ids = class_ids[mask]

    keep = _nms_per_class(boxes_xyxy, scores, class_ids, iou_threshold)
    if not keep:
        return []

    final_boxes = scale_boxes_from_letterbox(boxes_xyxy[keep], lb, orig_shape)
    detections: List[Detection] = []
    for b, sc, cid in zip(final_boxes, scores[keep], class_ids[keep]):
        cid_int = int(cid)
        detections.append(
            Detection(
                bbox=b.astype(np.float32),
                confidence=float(sc),
                class_id=cid_int,
                class_name=class_names.get(cid_int, str(cid_int)),
            )
        )
    return detections


class BaseDetector(ABC):
    backend_name: str = "base"

    def __init__(
        self,
        weights_path: str | Path,
        img_size: int = 416,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        class_names: Dict[int, str] = CLASS_NAMES,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.img_size = img_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.class_names = class_names

    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> List[Detection]:
        """Run object detection on a BGR frame."""


class PyTorchYOLODetector(BaseDetector):
    backend_name = "pytorch"

    def __init__(self, weights_path: str | Path, **kwargs) -> None:
        super().__init__(weights_path, **kwargs)
        from ultralytics import YOLO

        if not self.weights_path.exists():
            raise FileNotFoundError(f"PyTorch model weights not found: {self.weights_path}")
        self.model = YOLO(str(self.weights_path))

    def detect(self, image_bgr: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            source=image_bgr,
            imgsz=self.img_size,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for b, sc, cid in zip(xyxy, confs, clss):
            detections.append(
                Detection(
                    bbox=b.astype(np.float32),
                    confidence=float(sc),
                    class_id=int(cid),
                    class_name=self.class_names.get(int(cid), str(cid)),
                )
            )
        return detections


class ONNXYOLODetector(BaseDetector):
    backend_name = "onnx"

    def __init__(self, weights_path: str | Path, providers: List[str] | None = None, **kwargs) -> None:
        super().__init__(weights_path, **kwargs)
        import onnxruntime as ort

        if not self.weights_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.weights_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = 4

        available = ort.get_available_providers()
        if providers is None:
            preferred = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            providers = [p for p in preferred if p in available] or ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(self.weights_path), sess_options=sess_opts, providers=providers)
        self.active_providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def detect(self, image_bgr: np.ndarray) -> List[Detection]:
        tensor, lb = preprocess_for_onnx(image_bgr, img_size=self.img_size)
        raw_out = self.session.run([self.output_name], {self.input_name: tensor})[0]
        return decode_yolov8_output(
            raw_output=raw_out,
            lb=lb,
            orig_shape=image_bgr.shape[:2],
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            class_names=self.class_names,
        )


class TensorRTYOLODetector(BaseDetector):
    """NVIDIA TensorRT engine detector for edge & datacenter GPU deployment."""

    backend_name = "tensorrt"

    def __init__(self, weights_path: str | Path, **kwargs) -> None:
        super().__init__(weights_path, **kwargs)
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "TensorRT runtime requires NVIDIA GPU with `tensorrt` and `pycuda` installed. "
                "Use `onnx` or `pytorch` backend on CPU environments, or deploy via Dockerfile.gpu."
            ) from exc

        if not self.weights_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found: {self.weights_path}")

        self.trt = trt
        self.cuda = cuda
        logger = trt.Logger(trt.Logger.WARNING)
        with open(self.weights_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

    def detect(self, image_bgr: np.ndarray) -> List[Detection]:
        tensor, lb = preprocess_for_onnx(image_bgr, img_size=self.img_size)
        in_name = self.engine.get_tensor_name(0)
        out_name = self.engine.get_tensor_name(1)
        out_shape = tuple(self.engine.get_tensor_shape(out_name))

        d_input = self.cuda.mem_alloc(tensor.nbytes)
        host_output = np.empty(out_shape, dtype=np.float32)
        d_output = self.cuda.mem_alloc(host_output.nbytes)
        stream = self.cuda.Stream()

        self.cuda.memcpy_htod_async(d_input, tensor, stream)
        self.context.set_tensor_address(in_name, int(d_input))
        self.context.set_tensor_address(out_name, int(d_output))
        self.context.execute_async_v3(stream_handle=stream.handle)
        self.cuda.memcpy_dtoh_async(host_output, d_output, stream)
        stream.synchronize()

        return decode_yolov8_output(
            raw_output=host_output,
            lb=lb,
            orig_shape=image_bgr.shape[:2],
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            class_names=self.class_names,
        )


def create_detector(
    backend: str,
    pytorch_weights: str | Path,
    onnx_weights: str | Path,
    tensorrt_engine: str | Path | None = None,
    img_size: int = 416,
    conf_threshold: float = 0.30,
    iou_threshold: float = 0.45,
) -> BaseDetector:
    """Factory creating the requested inference backend with clean fallback support."""
    b = backend.lower()
    if b == "tensorrt":
        return TensorRTYOLODetector(
            weights_path=tensorrt_engine or "models/edgevision_yolov8n.engine",
            img_size=img_size,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
    if b == "onnx":
        return ONNXYOLODetector(
            weights_path=onnx_weights,
            img_size=img_size,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
    if b == "pytorch":
        return PyTorchYOLODetector(
            weights_path=pytorch_weights,
            img_size=img_size,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
    raise ValueError(f"Unsupported backend: {backend}. Choose from 'pytorch', 'onnx', or 'tensorrt'.")
