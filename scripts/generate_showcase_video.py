#!/usr/bin/env python3
"""Generate an HD (1280x720, 30fps) project showcase video and README preview GIF for EdgeVision AI."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from edgevision.config import PROJECT_ROOT

W, H, FPS = 1280, 720, 30


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_HERO = _load_font(66, bold=True)
FONT_H1 = _load_font(40, bold=True)
FONT_H2 = _load_font(28, bold=True)
FONT_H3 = _load_font(21, bold=True)
FONT_BODY = _load_font(19, bold=False)
FONT_SMALL = _load_font(15, bold=True)
FONT_MONO = _load_font(16, bold=False)


def _dark_tech_bg(t: float = 0.0) -> Image.Image:
    """Create a deep slate-navy background with subtle grid & cyan glow."""
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    # Vertical gradient from #070d1c to #0f1b33
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    arr[:, :, 0] = (7 + yy * 10).astype(np.uint8)
    arr[:, :, 1] = (13 + yy * 16).astype(np.uint8)
    arr[:, :, 2] = (28 + yy * 24).astype(np.uint8)

    # Subtle radial cyan glow that gently breathes
    yg, xg = np.mgrid[0:H, 0:W].astype(np.float32)
    gx = W * (0.5 + 0.08 * math.sin(t * 0.7))
    gy = H * 0.25
    glow = np.exp(-(((xg - gx) / 480.0) ** 2 + ((yg - gy) / 310.0) ** 2))
    arr[:, :, 0] = np.clip(arr[:, :, 0] + glow * 16, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(arr[:, :, 1] + glow * 44, 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(arr[:, :, 2] + glow * 64, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    grid_col = (24, 38, 62)
    for x in range(0, W, 64):
        draw.line([(x, 0), (x, H)], fill=grid_col, width=1)
    for y in range(0, H, 64):
        draw.line([(0, y), (W, y)], fill=grid_col, width=1)
    return img


def _draw_rounded_box(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int] | None = None,
    radius: int = 14,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _fit_image_into_box(
    canvas: Image.Image,
    img_path: Path,
    box: Tuple[int, int, int, int],
    border_color: Tuple[int, int, int] = (56, 189, 248),
) -> None:
    if not img_path.exists():
        return
    src = Image.open(img_path).convert("RGB")
    bx1, by1, bx2, by2 = box
    bw, bh = bx2 - bx1, by2 - by1
    ratio = min(bw / src.width, bh / src.height)
    nw, nh = int(src.width * ratio), int(src.height * ratio)
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    px = bx1 + (bw - nw) // 2
    py = by1 + (bh - nh) // 2
    draw = ImageDraw.Draw(canvas)
    _draw_rounded_box(draw, (px - 4, py - 4, px + nw + 4, py + nh + 4), fill=(15, 23, 42), outline=border_color, radius=10, width=2)
    canvas.paste(resized, (px, py))


def _header_bar(draw: ImageDraw.ImageDraw, tag: str, title: str) -> None:
    _draw_rounded_box(draw, (48, 30, 326, 62), fill=(14, 42, 68), outline=(56, 189, 248), radius=16, width=1)
    draw.text((66, 37), tag, font=FONT_SMALL, fill=(56, 189, 248))
    draw.text((48, 74), title, font=FONT_H1, fill=(248, 250, 252))
    draw.line([(48, 128), (W - 48, 128)], fill=(40, 58, 86), width=2)


def build_title_scene(duration_s: float = 5.5) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    n = int(duration_s * FPS)
    techs = ["PyTorch", "YOLOv8", "OpenCV", "ByteTrack", "ONNX", "TensorRT", "FastAPI", "Docker"]

    for i in range(n):
        t = i / FPS
        img = _dark_tech_bg(t)
        draw = ImageDraw.Draw(img)

        # Animated top accent line
        line_w = int(min(1.0, t / 0.8) * 320)
        draw.rectangle([W // 2 - line_w // 2, 165, W // 2 + line_w // 2, 170], fill=(56, 189, 248))

        # Brand badge
        _draw_rounded_box(draw, (W // 2 - 195, 112, W // 2 + 195, 148), fill=(15, 36, 62), outline=(56, 189, 248), radius=18, width=1)
        draw.text((W // 2, 130), "INDUSTRIAL COMPUTER VISION PLATFORM", font=FONT_SMALL, fill=(125, 211, 252), anchor="mm")

        # Hero Title
        draw.text((W // 2, 238), "EdgeVision AI", font=FONT_HERO, fill=(248, 250, 252), anchor="mm")
        draw.text(
            (W // 2, 306),
            "Real-Time Industrial Object Detection, Multi-Object Tracking & Safety Analytics",
            font=FONT_H3,
            fill=(148, 163, 184),
            anchor="mm",
        )

        # Animated Tech Stack Pills (staggered entrance)
        pill_w, pill_h, gap = 128, 42, 14
        row1 = techs[:4]
        row2 = techs[4:]
        for row_idx, row in enumerate((row1, row2)):
            total_w = len(row) * pill_w + (len(row) - 1) * gap
            start_x = (W - total_w) // 2
            y = 385 + row_idx * 58
            for j, label in enumerate(row):
                idx = row_idx * 4 + j
                if t >= 0.35 + idx * 0.14:
                    x1 = start_x + j * (pill_w + gap)
                    _draw_rounded_box(draw, (x1, y, x1 + pill_w, y + pill_h), fill=(22, 34, 56), outline=(56, 189, 248), radius=20, width=2)
                    draw.text((x1 + pill_w // 2, y + pill_h // 2), label, font=FONT_SMALL, fill=(226, 232, 240), anchor="mm")

        # Footer tagline
        draw.text(
            (W // 2, 620),
            "End-to-End Pipeline: Dataset -> YOLOv8 Fine-Tuning -> ByteTrack -> ONNX/TensorRT -> FastAPI & Docker",
            font=FONT_BODY,
            fill=(100, 116, 139),
            anchor="mm",
        )
        frames.append(_pil_to_bgr(img))
    return frames


def build_architecture_scene(duration_s: float = 8.0) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    n = int(duration_s * FPS)
    stages = [
        ("1. CCTV Stream", "1280x720 Video\n6 Industrial Classes", (56, 189, 248)),
        ("2. Preprocessing", "Letterbox + Audit\nCCTV Augmentations", (52, 211, 153)),
        ("3. YOLOv8 PyTorch", "Fine-Tuned Detector\nmAP@50 & Error Audit", (251, 191, 36)),
        ("4. ByteTrack + CV", "Kalman 2-Stage ID\nSpeed, Zone & PPE", (167, 139, 250)),
        ("5. ONNX / TensorRT", "Graph Optimization\nFP16 GPU Engine", (244, 114, 182)),
        ("6. FastAPI + Docker", "REST, MJPEG, WS\nPrometheus Ready", (34, 211, 238)),
    ]

    highlights = [
        "• Detects Workers, Hardhats, Safety Vests, Forklifts, Pallets, and Shipping Crates in real time",
        "• ByteTrack Kalman Filter + Two-Stage Hungarian IoU keeps persistent IDs under temporary occlusion",
        "• Automated Safety Engine flags Forklift-Worker Proximity, Restricted Zone Intrusions, and Missing PPE",
        "• Production-ready FastAPI microservice with live MJPEG stream, WebSocket telemetry, and Dockerfiles",
    ]

    for i in range(n):
        t = i / FPS
        img = _dark_tech_bg(t)
        draw = ImageDraw.Draw(img)
        _header_bar(draw, "SYSTEM ARCHITECTURE", "End-to-End Computer Vision & Deployment Pipeline")

        active_idx = min(len(stages) - 1, int(t / (duration_s / len(stages))))
        card_w, card_h, gap = 180, 148, 22
        total_w = len(stages) * card_w + (len(stages) - 1) * gap
        sx = (W - total_w) // 2
        sy = 195

        for idx, (st_title, st_desc, col) in enumerate(stages):
            x1 = sx + idx * (card_w + gap)
            is_lit = idx <= active_idx
            fill = (24, 38, 62) if is_lit else (15, 23, 42)
            outline = col if is_lit else (51, 65, 85)
            _draw_rounded_box(draw, (x1, sy, x1 + card_w, sy + card_h), fill=fill, outline=outline, radius=14, width=3 if idx == active_idx else 1)
            draw.rectangle([x1 + 16, sy + 14, x1 + card_w - 16, sy + 19], fill=col if is_lit else (51, 65, 85))
            draw.text((x1 + card_w // 2, sy + 52), st_title, font=FONT_SMALL, fill=(248, 250, 252) if is_lit else (100, 116, 139), anchor="mm")
            draw.multiline_text((x1 + card_w // 2, sy + 104), st_desc, font=FONT_MONO, fill=(203, 213, 225) if is_lit else (71, 85, 105), anchor="mm", align="center")

            if idx < len(stages) - 1:
                ax = x1 + card_w + 4
                ay = sy + card_h // 2
                draw.line([(ax, ay), (ax + gap - 8, ay)], fill=col if is_lit else (51, 65, 85), width=3)

        # Capabilities card
        _draw_rounded_box(draw, (64, 392, W - 64, 646), fill=(17, 26, 46), outline=(51, 65, 85), radius=16, width=2)
        draw.text((92, 416), "KEY ENGINEERING CAPABILITIES", font=FONT_SMALL, fill=(56, 189, 248))
        for hi, line in enumerate(highlights):
            if t >= 0.6 + hi * 0.7:
                draw.text((92, 456 + hi * 44), line, font=FONT_BODY, fill=(226, 232, 240))

        frames.append(_pil_to_bgr(img))
    return frames


def build_training_eval_scene(eval_metrics: dict, duration_s: float = 9.0) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    n = int(duration_s * FPS)
    split_frame = int(n * 0.42)

    ds_img = PROJECT_ROOT / "reports" / "dataset_samples.png"
    ev_img = PROJECT_ROOT / "reports" / "evaluation_dashboard.png"

    kpis = [
        ("Precision", f"{eval_metrics.get('precision', 0) * 100:.1f}%", (56, 189, 248)),
        ("Recall", f"{eval_metrics.get('recall', 0) * 100:.1f}%", (52, 211, 153)),
        ("mAP@50", f"{eval_metrics.get('map50', 0) * 100:.1f}%", (245, 158, 11)),
        ("mAP@50-95", f"{eval_metrics.get('map50_95', 0) * 100:.1f}%", (251, 113, 133)),
    ]

    for i in range(n):
        t = i / FPS
        img = _dark_tech_bg(t)
        draw = ImageDraw.Draw(img)

        if i < split_frame:
            _header_bar(draw, "DATASET & AUGMENTATION", "Annotated Industrial CCTV Training & Augmentation Workflow")
            _fit_image_into_box(img, ds_img, (54, 150, W - 54, 668), border_color=(52, 211, 153))
        else:
            _header_bar(draw, "MODEL EVALUATION", "Held-Out Test Evaluation: Precision, Recall, mAP50 & mAP50-95")
            # Top KPI Strip
            kw = 268
            gap = 24
            sx = (W - (4 * kw + 3 * gap)) // 2
            for ki, (kname, kval, kcol) in enumerate(kpis):
                kx1 = sx + ki * (kw + gap)
                _draw_rounded_box(draw, (kx1, 146, kx1 + kw, 224), fill=(22, 34, 56), outline=kcol, radius=12, width=2)
                draw.text((kx1 + kw // 2, 168), kname.upper(), font=FONT_SMALL, fill=(148, 163, 184), anchor="mm")
                draw.text((kx1 + kw // 2, 200), kval, font=FONT_H2, fill=kcol, anchor="mm")

            _fit_image_into_box(img, ev_img, (44, 242, W - 44, 684), border_color=(56, 189, 248))

        frames.append(_pil_to_bgr(img))
    return frames


def build_live_demo_scene(
    raw_video: Path,
    tracked_video: Path,
    split_seconds: float = 5.0,
    full_seconds: float = 13.0,
) -> List[np.ndarray]:
    """Combine raw vs tracked split-screen wipe + full-screen tracked HD CCTV demo."""
    frames: List[np.ndarray] = []
    cap_raw = cv2.VideoCapture(str(raw_video))
    cap_tr = cv2.VideoCapture(str(tracked_video))

    n_split = int(split_seconds * FPS)
    n_full = int(full_seconds * FPS)

    # Start slightly into the video (frame 35) so trajectories are already lively
    cap_raw.set(cv2.CAP_PROP_POS_FRAMES, 35)
    cap_tr.set(cv2.CAP_PROP_POS_FRAMES, 35)

    for i in range(n_split):
        ok1, f_raw = cap_raw.read()
        ok2, f_tr = cap_tr.read()
        if not ok1 or not ok2:
            break
        if f_raw.shape[:2] != (H, W):
            f_raw = cv2.resize(f_raw, (W, H))
        if f_tr.shape[:2] != (H, W):
            f_tr = cv2.resize(f_tr, (W, H))

        # Smooth oscillating split wipe
        u = 0.50 + 0.24 * math.sin((i / max(1, n_split - 1)) * math.pi * 2.0 - math.pi * 0.5)
        split_x = int(W * u)

        composed = f_tr.copy()
        composed[:, :split_x] = f_raw[:, :split_x]
        cv2.line(composed, (split_x, 0), (split_x, H), (248, 189, 56), 4)

        # Corner badges (positioned to avoid overlapping top-right telemetry panel)
        cv2.rectangle(composed, (18, H - 84), (255, H - 50), (15, 23, 42), -1)
        cv2.rectangle(composed, (18, H - 84), (255, H - 50), (148, 163, 184), 1)
        cv2.putText(composed, "RAW CCTV INPUT STREAM", (28, H - 61), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1, cv2.LINE_AA)

        bx1 = max(split_x + 12, W - 322)
        cv2.rectangle(composed, (bx1, H - 84), (W - 18, H - 50), (15, 36, 62), -1)
        cv2.rectangle(composed, (bx1, H - 84), (W - 18, H - 50), (248, 189, 56), 1)
        cv2.putText(composed, "EDGEVISION AI (YOLO + BYTETRACK)", (bx1 + 10, H - 61), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 220, 120), 1, cv2.LINE_AA)

        # Bottom banner
        cv2.rectangle(composed, (0, H - 40), (W, H), (11, 17, 32), -1)
        cv2.putText(
            composed,
            "LIVE COMPARISON: Raw Industrial CCTV vs Real-Time YOLOv8 ONNX Detection + ByteTrack Tracking + Safety Alerts",
            (28, H - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        frames.append(composed)

    for _ in range(n_full):
        ok, f_tr = cap_tr.read()
        if not ok:
            cap_tr.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f_tr = cap_tr.read()
            if not ok:
                break
        if f_tr.shape[:2] != (H, W):
            f_tr = cv2.resize(f_tr, (W, H))

        cv2.rectangle(f_tr, (0, H - 40), (W, H), (11, 17, 32), -1)
        cv2.putText(
            f_tr,
            "LIVE DEMO | YOLOv8 ONNX + ByteTrack Persistent IDs + Trajectories + PPE Compliance + Proximity & Zone Alerts",
            (28, H - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (186, 230, 253),
            1,
            cv2.LINE_AA,
        )
        frames.append(f_tr)

    cap_raw.release()
    cap_tr.release()
    return frames


def build_deployment_scene(bench: dict, duration_s: float = 8.5) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    n = int(duration_s * FPS)
    bench_img = PROJECT_ROOT / "reports" / "benchmark_comparison.png"

    endpoints = [
        ("GET  /health", "Service & model health probe"),
        ("GET  /api/v1/model/info", "Active backend, classes & metrics"),
        ("POST /api/v1/detect/image", "Real-time frame detection + overlay"),
        ("POST /api/v1/track/video", "Full ByteTrack video analytics"),
        ("GET  /api/v1/stream/demo", "Live MJPEG annotated CCTV stream"),
        ("WS   /ws/analytics", "Streaming JSON telemetry feed"),
        ("GET  /metrics", "Prometheus latency & throughput"),
    ]

    for i in range(n):
        t = i / FPS
        img = _dark_tech_bg(t)
        draw = ImageDraw.Draw(img)
        _header_bar(draw, "PRODUCTION DEPLOYMENT", "ONNX Optimization, TensorRT Path, FastAPI & Docker")

        # Left side: real benchmark chart
        _fit_image_into_box(img, bench_img, (44, 152, 710, 488), border_color=(34, 211, 238))

        # Bottom-left summary pill
        _draw_rounded_box(draw, (44, 512, 710, 668), fill=(17, 26, 46), outline=(56, 189, 248), radius=14, width=2)
        draw.text((66, 532), "INFERENCE OPTIMIZATION HIGHLIGHTS", font=FONT_SMALL, fill=(56, 189, 248))
        draw.text(
            (66, 566),
            f"• ONNX Runtime Speedup: {bench.get('speedup_factor', 0):.2f}x faster ({bench.get('onnx_fps', 0):.1f} FPS vs {bench.get('pytorch_fps', 0):.1f} FPS)",
            font=FONT_BODY,
            fill=(248, 250, 252),
        )
        draw.text(
            (66, 600),
            f"• Latency reduced from {bench.get('pytorch_mean_ms', 0):.1f} ms -> {bench.get('onnx_mean_ms', 0):.1f} ms (Opset {bench.get('opset', 12)} validated)",
            font=FONT_BODY,
            fill=(203, 213, 225),
        )
        draw.text(
            (66, 634),
            "• TensorRT FP16 GPU Engine Builder included via Dockerfile.gpu",
            font=FONT_BODY,
            fill=(52, 211, 153),
        )

        # Right side: FastAPI + Docker stack card
        _draw_rounded_box(draw, (740, 152, W - 44, 668), fill=(17, 26, 46), outline=(129, 140, 248), radius=14, width=2)
        draw.text((766, 174), "FASTAPI MICROSERVICE & DOCKER", font=FONT_SMALL, fill=(167, 139, 250))

        y_ep = 214
        for idx, (ep, desc) in enumerate(endpoints):
            if t >= 0.25 + idx * 0.28:
                _draw_rounded_box(draw, (764, y_ep, W - 68, y_ep + 46), fill=(26, 38, 62), outline=(51, 65, 85), radius=8, width=1)
                draw.text((778, y_ep + 8), ep, font=FONT_SMALL, fill=(56, 189, 248))
                draw.text((778, y_ep + 26), desc, font=FONT_MONO, fill=(148, 163, 184))
            y_ep += 56

        _draw_rounded_box(draw, (764, 610, W - 68, 650), fill=(16, 44, 38), outline=(52, 211, 153), radius=8, width=1)
        draw.text((W - 68 - (W - 68 - 764) // 2, 630), "docker compose up --build  |  CI Tested", font=FONT_SMALL, fill=(52, 211, 153), anchor="mm")

        frames.append(_pil_to_bgr(img))
    return frames


def build_outro_scene(eval_metrics: dict, bench: dict, video_stats: dict, duration_s: float = 5.5) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    n = int(duration_s * FPS)

    cards = [
        ("mAP@50", f"{eval_metrics.get('map50', 0) * 100:.1f}%", "Held-out Test Split", (245, 158, 11)),
        ("ONNX Throughput", f"{bench.get('onnx_fps', 0):.1f} FPS", f"{bench.get('speedup_factor', 0):.2f}x vs PyTorch", (34, 211, 238)),
        ("ByteTrack IDs", str(video_stats.get("total_unique_track_ids", 0)), "Persistent Multi-Object", (167, 139, 250)),
        ("Deployment", "FastAPI + Docker", "ONNX + TensorRT Ready", (52, 211, 153)),
    ]

    for i in range(n):
        t = i / FPS
        img = _dark_tech_bg(t)
        draw = ImageDraw.Draw(img)

        draw.text((W // 2, 135), "EdgeVision AI", font=FONT_HERO, fill=(248, 250, 252), anchor="mm")
        draw.text((W // 2, 196), "Production-Ready Industrial Computer Vision Platform", font=FONT_H3, fill=(148, 163, 184), anchor="mm")

        cw, ch, gap = 258, 150, 24
        sx = (W - (4 * cw + 3 * gap)) // 2
        for ci, (ctitle, cval, csub, ccol) in enumerate(cards):
            x1 = sx + ci * (cw + gap)
            _draw_rounded_box(draw, (x1, 268, x1 + cw, 268 + ch), fill=(20, 32, 54), outline=ccol, radius=14, width=2)
            draw.text((x1 + cw // 2, 300), ctitle.upper(), font=FONT_SMALL, fill=(148, 163, 184), anchor="mm")
            draw.text((x1 + cw // 2, 346), cval, font=FONT_H2, fill=ccol, anchor="mm")
            draw.text((x1 + cw // 2, 388), csub, font=FONT_MONO, fill=(203, 213, 225), anchor="mm")

        _draw_rounded_box(draw, (W // 2 - 330, 488, W // 2 + 330, 560), fill=(15, 36, 62), outline=(56, 189, 248), radius=16, width=2)
        draw.text((W // 2, 524), "github.com/Pranavee-GP/edgevision-ai", font=FONT_H2, fill=(125, 211, 252), anchor="mm")

        draw.text((W // 2, 628), "Built with Python · PyTorch · YOLOv8 · OpenCV · ByteTrack · ONNX · TensorRT · FastAPI · Docker", font=FONT_SMALL, fill=(100, 116, 139), anchor="mm")
        frames.append(_pil_to_bgr(img))
    return frames


def concat_with_crossfades(scenes: List[List[np.ndarray]], fade_frames: int = 12) -> List[np.ndarray]:
    """Concatenate scenes with smooth alpha cross-dissolves."""
    if not scenes:
        return []
    out = list(scenes[0])
    for nxt in scenes[1:]:
        if not nxt:
            continue
        f = min(fade_frames, len(out), len(nxt))
        if f > 0:
            tail = out[-f:]
            out = out[:-f]
            for k in range(f):
                alpha = (k + 1) / float(f + 1)
                blended = cv2.addWeighted(tail[k], 1.0 - alpha, nxt[k], alpha, 0.0)
                out.append(blended)
            out.extend(nxt[f:])
        else:
            out.extend(nxt)
    return out


def synthesize_ambient_audio(duration_s: float, wav_path: Path, sample_rate: int = 44100) -> None:
    """Synthesize a clean, subtle ambient tech soundtrack so the showcase video feels polished."""
    n_samples = int(duration_s * sample_rate)
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False, dtype=np.float32)

    # Warm ambient chord progression (Am9 -> Fmaj7 -> Cmaj7 -> G6)
    chords = [
        [220.0, 261.63, 329.63, 392.0],
        [174.61, 220.0, 261.63, 329.63],
        [130.81, 196.0, 246.94, 329.63],
        [196.0, 246.94, 293.66, 329.63],
    ]
    seg_len = 6.5
    signal = np.zeros(n_samples, dtype=np.float32)
    for idx in range(int(math.ceil(duration_s / seg_len))):
        start = int(idx * seg_len * sample_rate)
        end = min(n_samples, int((idx + 1) * seg_len * sample_rate))
        seg_t = t[start:end] - idx * seg_len
        chord = chords[idx % len(chords)]
        env = np.minimum(1.0, seg_t / 0.8) * np.minimum(1.0, np.maximum(0.0, (seg_len - seg_t) / 0.8))
        pad = sum(np.sin(2.0 * np.pi * freq * seg_t) for freq in chord) / len(chord)
        pulse = 0.25 * np.sin(2.0 * np.pi * (chord[0] * 0.5) * seg_t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 1.2 * seg_t))
        signal[start:end] = (0.14 * pad + 0.08 * pulse) * env

    # Fade in & out
    fade = int(1.5 * sample_rate)
    if fade < n_samples // 2:
        signal[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        signal[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    pcm = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def generate_readme_preview_gif(tracked_video: Path, gif_out: Path) -> None:
    """Create a lightweight animated GIF preview for the GitHub README."""
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        "2",
        "-t",
        "6",
        "-i",
        str(tracked_video),
        "-vf",
        "fps=10,scale=760:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer",
        str(gif_out),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    reports_dir = PROJECT_ROOT / "reports"
    media_dir = PROJECT_ROOT / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    eval_metrics = json.loads((reports_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
    bench = json.loads((reports_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    video_stats = json.loads((reports_dir / "video_tracking_summary.json").read_text(encoding="utf-8"))

    raw_video = media_dir / "raw_industrial_cctv.mp4"
    tracked_video = media_dir / "tracked_industrial_cctv.mp4"

    print("Building showcase video scenes...")
    scenes = [
        build_title_scene(duration_s=5.0),
        build_architecture_scene(duration_s=7.5),
        build_training_eval_scene(eval_metrics, duration_s=8.5),
        build_live_demo_scene(raw_video, tracked_video, split_seconds=5.0, full_seconds=12.5),
        build_deployment_scene(bench, duration_s=8.0),
        build_outro_scene(eval_metrics, bench, video_stats, duration_s=5.0),
    ]
    all_frames = concat_with_crossfades(scenes, fade_frames=12)
    duration_s = len(all_frames) / float(FPS)
    print(f"Total frames: {len(all_frames)} ({duration_s:.1f}s @ {FPS}fps)")

    showcase_out = media_dir / "edgevision_ai_showcase.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        raw_mp4 = Path(tmp) / "video_only.mp4"
        wav_path = Path(tmp) / "audio.wav"

        writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for frame in all_frames:
            writer.write(frame)
        writer.release()

        synthesize_ambient_audio(duration_s, wav_path)

        # Mux H.264 video + AAC audio for universal playback
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_mp4),
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "medium",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(showcase_out),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    gif_out = media_dir / "edgevision_preview.gif"
    generate_readme_preview_gif(tracked_video, gif_out)

    print(f"Created HD Showcase Video: {showcase_out} ({showcase_out.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Created README Preview GIF: {gif_out} ({gif_out.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
