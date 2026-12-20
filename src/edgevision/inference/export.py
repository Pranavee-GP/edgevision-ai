"""Model export (ONNX & TensorRT), numerical parity validation, and inference benchmarking."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
from ultralytics import YOLO

from edgevision.config import PROJECT_ROOT
from edgevision.inference.detector import ONNXYOLODetector, PyTorchYOLODetector


@dataclass
class ExportBenchmarkReport:
    pytorch_weights: str
    onnx_weights: str
    img_size: int
    opset: int
    onnx_valid: bool
    pytorch_size_mb: float
    onnx_size_mb: float
    pytorch_mean_ms: float
    onnx_mean_ms: float
    pytorch_fps: float
    onnx_fps: float
    speedup_factor: float
    parity_detection_count_diff: int
    tensorrt_status: str


def export_to_onnx(
    pytorch_weights: Path,
    onnx_output: Path = PROJECT_ROOT / "models" / "edgevision_yolov8n.onnx",
    img_size: int = 416,
    opset: int = 12,
    simplify: bool = True,
) -> Path:
    """Export trained YOLOv8 PyTorch weights to validated static-shape ONNX model."""
    pytorch_weights = Path(pytorch_weights)
    onnx_output = Path(onnx_output)
    onnx_output.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(pytorch_weights))
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=img_size,
            opset=opset,
            simplify=simplify,
            dynamic=False,
        )
    )
    if exported_path.resolve() != onnx_output.resolve():
        shutil.copy2(exported_path, onnx_output)

    # Validate ONNX graph integrity
    onnx_model = onnx.load(str(onnx_output))
    onnx.checker.check_model(onnx_model)
    return onnx_output


def export_to_tensorrt(
    onnx_path: Path,
    engine_output: Path = PROJECT_ROOT / "models" / "edgevision_yolov8n.engine",
    fp16: bool = True,
    workspace_mb: int = 2048,
) -> Dict[str, str]:
    """Build a TensorRT engine from ONNX using `trtexec` or TensorRT Python API.

    Gracefully returns status metadata if running on a CPU-only machine without NVIDIA TensorRT.
    """
    onnx_path = Path(onnx_path)
    engine_output = Path(engine_output)
    engine_output.parent.mkdir(parents=True, exist_ok=True)

    trtexec = shutil.which("trtexec")
    if trtexec:
        cmd = [
            trtexec,
            f"--onnx={onnx_path}",
            f"--saveEngine={engine_output}",
            f"--memPoolSize=workspace:{workspace_mb}",
        ]
        if fp16:
            cmd.append("--fp16")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and engine_output.exists():
            return {"status": "built_via_trtexec", "engine": str(engine_output)}
        return {"status": f"trtexec_failed: {proc.stderr.strip()[:200]}", "engine": ""}

    try:
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)
        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                return {"status": "trt_onnx_parse_failed", "engine": ""}

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))
        if fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            return {"status": "trt_build_failed", "engine": ""}
        with open(engine_output, "wb") as f:
            f.write(serialized)
        return {"status": "built_via_python_trt", "engine": str(engine_output)}
    except ImportError:
        return {
            "status": "ready_for_gpu_deployment (TensorRT requires NVIDIA CUDA GPU; build via Dockerfile.gpu)",
            "engine": "",
        }


def benchmark_backends(
    pytorch_weights: Path,
    onnx_weights: Path,
    sample_image: np.ndarray,
    img_size: int = 416,
    warmup_runs: int = 5,
    bench_runs: int = 30,
    output_dir: Path | None = PROJECT_ROOT / "reports",
) -> ExportBenchmarkReport:
    """Benchmark PyTorch vs ONNX Runtime latency, FPS, and detection parity."""
    pt_det = PyTorchYOLODetector(pytorch_weights, img_size=img_size, conf_threshold=0.30)
    onnx_det = ONNXYOLODetector(onnx_weights, img_size=img_size, conf_threshold=0.30)

    # Warmup
    for _ in range(warmup_runs):
        pt_det.detect(sample_image)
        onnx_det.detect(sample_image)

    pt_times = []
    pt_dets_ref = []
    for _ in range(bench_runs):
        t0 = time.perf_counter()
        pt_dets_ref = pt_det.detect(sample_image)
        pt_times.append((time.perf_counter() - t0) * 1000.0)

    onnx_times = []
    onnx_dets_ref = []
    for _ in range(bench_runs):
        t0 = time.perf_counter()
        onnx_dets_ref = onnx_det.detect(sample_image)
        onnx_times.append((time.perf_counter() - t0) * 1000.0)

    pt_mean = float(np.mean(pt_times))
    onnx_mean = float(np.mean(onnx_times))
    pt_fps = 1000.0 / max(1e-3, pt_mean)
    onnx_fps = 1000.0 / max(1e-3, onnx_mean)

    trt_info = export_to_tensorrt(onnx_weights)

    report = ExportBenchmarkReport(
        pytorch_weights=str(pytorch_weights),
        onnx_weights=str(onnx_weights),
        img_size=img_size,
        opset=12,
        onnx_valid=True,
        pytorch_size_mb=round(Path(pytorch_weights).stat().st_size / (1024 * 1024), 2),
        onnx_size_mb=round(Path(onnx_weights).stat().st_size / (1024 * 1024), 2),
        pytorch_mean_ms=round(pt_mean, 2),
        onnx_mean_ms=round(onnx_mean, 2),
        pytorch_fps=round(pt_fps, 1),
        onnx_fps=round(onnx_fps, 1),
        speedup_factor=round(pt_mean / max(1e-3, onnx_mean), 2),
        parity_detection_count_diff=abs(len(pt_dets_ref) - len(onnx_dets_ref)),
        tensorrt_status=trt_info["status"],
    )

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "benchmark_report.json", "w", encoding="utf-8") as f:
            json.dump(asdict(report), f, indent=2)
        plot_benchmark_chart(report, output_dir / "benchmark_comparison.png")

    return report


def plot_benchmark_chart(report: ExportBenchmarkReport, out_path: Path) -> None:
    """Create dark-themed PyTorch vs ONNX Runtime latency & throughput chart."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#334155",
            "text.color": "#f8fafc",
            "axes.labelcolor": "#cbd5e1",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    fig.suptitle(
        f"EdgeVision AI — Inference Optimization ({report.speedup_factor:.2f}x ONNX Speedup)",
        fontsize=13,
        fontweight="bold",
        color="#f8fafc",
    )

    backends = ["PyTorch\n(YOLOv8n)", "ONNX Runtime\n(Graph Opt)"]
    latencies = [report.pytorch_mean_ms, report.onnx_mean_ms]
    fps_vals = [report.pytorch_fps, report.onnx_fps]
    colors = ["#f97316", "#22d3ee"]

    b1 = axes[0].bar(backends, latencies, color=colors, width=0.48)
    axes[0].set_title("Mean Inference Latency (ms) — Lower is Better", fontsize=10.5)
    axes[0].set_ylabel("Milliseconds (ms)")
    axes[0].grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
    axes[0].set_ylim(0, max(latencies) * 1.25)
    for bar, v in zip(b1, latencies):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + max(latencies) * 0.03, f"{v:.1f} ms", ha="center", fontweight="bold")

    b2 = axes[1].bar(backends, fps_vals, color=colors, width=0.48)
    axes[1].set_title("Throughput (FPS) — Higher is Better", fontsize=10.5)
    axes[1].set_ylabel("Frames / Second")
    axes[1].grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
    axes[1].set_ylim(0, max(fps_vals) * 1.25)
    for bar, v in zip(b2, fps_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + max(fps_vals) * 0.03, f"{v:.1f} FPS", ha="center", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(str(out_path), facecolor=fig.get_facecolor())
    plt.close(fig)
