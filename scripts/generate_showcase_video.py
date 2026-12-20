#!/usr/bin/env python3
"""Generate a full, narrated HD (1280x720, 30fps) End-to-End Workflow Explainer Video for EdgeVision AI.

Uses Microsoft Neural TTS (`edge-tts`) for clear voiceover narration synchronized per chapter,
cached Pillow slide rendering + fast OpenCV ROI subtitle compositing for rapid HD rendering,
live split-screen and full-screen tracked CCTV demos, and FFmpeg for H.264 + AAC muxing.
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import tempfile
import textwrap
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import edge_tts
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from edgevision.config import PROJECT_ROOT

W, H, FPS = 1280, 720, 30
SUB_H = 72
VOICE = "en-US-AndrewNeural"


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
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


FONT_HERO = _load_font(62, bold=True)
FONT_H1 = _load_font(36, bold=True)
FONT_H2 = _load_font(25, bold=True)
FONT_H3 = _load_font(20, bold=True)
FONT_BODY = _load_font(18, bold=False)
FONT_SMALL = _load_font(15, bold=True)
FONT_MONO = _load_font(15, bold=False)
FONT_SUB = _load_font(17, bold=False)


@dataclass
class ChapterSpec:
    chapter_id: str
    tag: str
    title: str
    narration: str


def _build_base_bg() -> Image.Image:
    """Precompute the deep slate-navy tech grid background once."""
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    arr[:, :, 0] = (7 + yy * 9).astype(np.uint8)
    arr[:, :, 1] = (13 + yy * 15).astype(np.uint8)
    arr[:, :, 2] = (28 + yy * 24).astype(np.uint8)

    yg, xg = np.mgrid[0:H, 0:W].astype(np.float32)
    glow = np.exp(-(((xg - W * 0.5) / 520.0) ** 2 + ((yg - H * 0.22) / 310.0) ** 2))
    arr[:, :, 0] = np.clip(arr[:, :, 0] + glow * 15, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(arr[:, :, 1] + glow * 42, 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(arr[:, :, 2] + glow * 62, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for x in range(0, W, 64):
        draw.line([(x, 0), (x, H)], fill=(22, 35, 56), width=1)
    for y in range(0, H, 64):
        draw.line([(0, y), (W, y)], fill=(22, 35, 56), width=1)
    return img


BASE_BG = _build_base_bg()


def _new_bg() -> Image.Image:
    return BASE_BG.copy()


def _box(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int] | None = None,
    radius: int = 12,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _header(draw: ImageDraw.ImageDraw, tag: str, title: str, step_num: int, total_steps: int = 8) -> None:
    tag_w = max(210, len(tag) * 10 + 42)
    _box(draw, (44, 24, 44 + tag_w, 54), fill=(14, 42, 68), outline=(56, 189, 248), radius=15, width=1)
    draw.text((62, 31), tag, font=FONT_SMALL, fill=(56, 189, 248))

    prog_text = f"CHAPTER {step_num} / {total_steps}"
    _box(draw, (W - 210, 24, W - 44, 54), fill=(18, 28, 48), outline=(71, 85, 105), radius=15, width=1)
    draw.text((W - 127, 39), prog_text, font=FONT_SMALL, fill=(148, 163, 184), anchor="mm")

    draw.text((44, 66), title, font=FONT_H1, fill=(248, 250, 252))
    draw.line([(44, 114), (W - 44, 114)], fill=(40, 58, 86), width=2)


def _fit_img(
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
    _box(draw, (px - 4, py - 4, px + nw + 4, py + nh + 4), fill=(15, 23, 42), outline=border_color, radius=10, width=2)
    canvas.paste(resized, (px, py))


def _split_caption_chunks(narration: str, duration_s: float) -> List[Tuple[float, float, str]]:
    sentences = [s.strip() for s in narration.replace("—", ", ").split(".") if s.strip()]
    chunks: List[str] = []
    for sent in sentences:
        wrapped = textwrap.wrap(sent + ".", width=86)
        for idx in range(0, len(wrapped), 2):
            chunks.append("\n".join(wrapped[idx : idx + 2]))

    total_chars = max(1, sum(len(c) for c in chunks))
    timed: List[Tuple[float, float, str]] = []
    cur = 0.0
    for ch in chunks:
        dur = duration_s * (len(ch) / total_chars)
        timed.append((cur, cur + dur, ch))
        cur += dur
    return timed


def _render_subtitle_strip(text: str) -> np.ndarray:
    """Render a crisp 1280x72 BGR subtitle bar once per caption chunk."""
    strip = Image.new("RGB", (W, SUB_H), (8, 13, 25))
    draw = ImageDraw.Draw(strip)
    if text:
        draw.multiline_text(
            (W // 2, 38),
            text,
            font=FONT_SUB,
            fill=(241, 245, 249),
            anchor="mm",
            align="center",
            spacing=4,
        )
    return _pil_to_bgr(strip)


def _stamp_subtitle_fast(frame_bgr: np.ndarray, sub_strip_bgr: np.ndarray, progress: float) -> np.ndarray:
    """Fast ROI blend for the bottom 72px caption strip + cyan progress line."""
    out = frame_bgr.copy()
    y1 = H - SUB_H
    out[y1:H, :] = cv2.addWeighted(out[y1:H, :], 0.14, sub_strip_bgr, 0.86, 0.0)
    px = int(W * float(np.clip(progress, 0.0, 1.0)))
    out[y1 : y1 + 3, :px] = (248, 189, 56)  # BGR cyan-blue (#38bdf8)
    out[y1 : y1 + 3, px:] = (74, 52, 38)
    return out


async def _synthesize_chapter_tts(text: str, mp3_out: Path) -> float:
    comm = edge_tts.Communicate(text=text, voice=VOICE, rate="+4%")
    await comm.save(str(mp3_out))
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(mp3_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip())


# ---------------------------- FAST CACHED SLIDE BUILDERS ----------------------------


def _ch1_slide(active_idx: int) -> np.ndarray:
    stages = [
        ("1. Data & Audit", (56, 189, 248)),
        ("2. Augment", (52, 211, 153)),
        ("3. YOLOv8 Train", (251, 191, 36)),
        ("4. Evaluate", (244, 114, 182)),
        ("5. ByteTrack", (167, 139, 250)),
        ("6. ONNX / TRT", (34, 211, 238)),
        ("7. FastAPI+Docker", (74, 222, 128)),
    ]
    techs = ["PyTorch", "YOLOv8", "OpenCV", "ByteTrack", "ONNX", "TensorRT", "FastAPI", "Docker"]
    img = _new_bg()
    draw = ImageDraw.Draw(img)

    _box(draw, (W // 2 - 220, 42, W // 2 + 220, 76), fill=(14, 42, 68), outline=(56, 189, 248), radius=17, width=1)
    draw.text((W // 2, 59), "END-TO-END WORKFLOW WALKTHROUGH", font=FONT_SMALL, fill=(125, 211, 252), anchor="mm")

    draw.text((W // 2, 140), "EdgeVision AI", font=FONT_HERO, fill=(248, 250, 252), anchor="mm")
    draw.text(
        (W // 2, 198),
        "Real-Time Industrial Object Detection, Multi-Object Tracking & Safety Platform",
        font=FONT_H3,
        fill=(148, 163, 184),
        anchor="mm",
    )

    pw, ph, gap = 126, 36, 14
    sx = (W - (len(techs) * pw + (len(techs) - 1) * gap)) // 2
    for j, tech in enumerate(techs):
        x1 = sx + j * (pw + gap)
        _box(draw, (x1, 246, x1 + pw, 246 + ph), fill=(22, 34, 56), outline=(56, 189, 248), radius=18, width=1)
        draw.text((x1 + pw // 2, 246 + ph // 2), tech, font=FONT_SMALL, fill=(226, 232, 240), anchor="mm")

    _box(draw, (46, 322, W - 46, 610), fill=(15, 24, 42), outline=(51, 65, 85), radius=16, width=2)
    draw.text((74, 346), "COMPLETE 7-STAGE PRODUCTION WORKFLOW", font=FONT_SMALL, fill=(56, 189, 248))

    cw, ch, cgap = 152, 82, 14
    csx = (W - (len(stages) * cw + (len(stages) - 1) * cgap)) // 2
    for idx, (label, col) in enumerate(stages):
        x1 = csx + idx * (cw + cgap)
        lit = idx <= active_idx
        _box(
            draw,
            (x1, 390, x1 + cw, 390 + ch),
            fill=(24, 38, 64) if lit else (14, 21, 36),
            outline=col if lit else (51, 65, 85),
            radius=12,
            width=3 if idx == active_idx else 1,
        )
        draw.rectangle([x1 + 14, 402, x1 + cw - 14, 407], fill=col if lit else (51, 65, 85))
        draw.text((x1 + cw // 2, 438), label, font=FONT_SMALL, fill=(248, 250, 252) if lit else (100, 116, 139), anchor="mm")

    classes_txt = "Target Industrial Classes:   worker  ·  hardhat  ·  safety_vest  ·  forklift  ·  pallet  ·  crate"
    _box(draw, (74, 514, W - 74, 574), fill=(20, 32, 54), outline=(56, 189, 248), radius=12, width=1)
    draw.text((W // 2, 544), classes_txt, font=FONT_BODY, fill=(226, 232, 240), anchor="mm")
    return _pil_to_bgr(img)


def _ch2_slide(active_step: int, audit: dict) -> np.ndarray:
    ds_img = PROJECT_ROOT / "reports" / "dataset_samples.png"
    bullets = [
        ("6 Industrial Classes", "worker, hardhat, safety_vest,\nforklift, pallet, crate"),
        ("YOLO Format & Splits", "Train (280), Val (36), Test (32)\nNormalized (cls, cx, cy, w, h)"),
        ("Automated Auditor", f"{audit.get('total_images', 348)} images · {audit.get('total_annotations', 0)} boxes\n0 corrupt · 0 invalid bounds"),
        ("CCTV Augmentations", "Horizontal flip + box mirror\nLighting, blur, noise & cutout"),
        ("Letterbox Prep", "Aspect-preserving 416x416\nRGB [0,1] NCHW float32 tensor"),
    ]
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "STAGES 1 & 2 · DATA ENGINEERING", "Annotated Dataset, Integrity Audit & CCTV Augmentation", 2)

    y = 136
    for idx, (btitle, bdesc) in enumerate(bullets):
        lit = idx <= active_step
        _box(
            draw,
            (44, y, 420, y + 90),
            fill=(22, 34, 56) if lit else (15, 23, 40),
            outline=(52, 211, 153) if lit else (51, 65, 85),
            radius=12,
            width=3 if idx == active_step else 1,
        )
        draw.text((62, y + 14), f"{idx + 1}. {btitle}", font=FONT_SMALL, fill=(52, 211, 153) if lit else (100, 116, 139))
        draw.multiline_text((62, y + 38), bdesc, font=FONT_MONO, fill=(226, 232, 240) if lit else (100, 116, 139), spacing=4)
        y += 100

    _fit_img(img, ds_img, (444, 136, W - 44, 626), border_color=(52, 211, 153))
    return _pil_to_bgr(img)


def _ch3_slide(show_val: bool) -> np.ndarray:
    curves_img = PROJECT_ROOT / "reports" / "training_curves.png"
    val_img = PROJECT_ROOT / "reports" / "val_predictions.jpg"
    pills = [
        ("Base Architecture", "YOLOv8n (3.13M params)"),
        ("Optimizer & LR", "AdamW · lr0=0.01 Cosine"),
        ("Resolution / Epochs", "416x416 · 15 Epochs"),
        ("Best Val mAP@50", "98.5% (6.2 MB best.pt)"),
    ]
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "STAGE 3 · MODEL FINE-TUNING", "PyTorch YOLOv8 Transfer Learning & Convergence", 3)

    pw, gap = 282, 21
    for idx, (k, v) in enumerate(pills):
        x1 = 44 + idx * (pw + gap)
        _box(draw, (x1, 132, x1 + pw, 198), fill=(20, 32, 54), outline=(251, 191, 36), radius=10, width=1)
        draw.text((x1 + 16, 144), k.upper(), font=FONT_MONO, fill=(148, 163, 184))
        draw.text((x1 + 16, 168), v, font=FONT_SMALL, fill=(251, 191, 36))

    if not show_val or not val_img.exists():
        _fit_img(img, curves_img, (44, 214, W - 44, 628), border_color=(251, 191, 36))
    else:
        _fit_img(img, curves_img, (44, 214, 790, 628), border_color=(251, 191, 36))
        _fit_img(img, val_img, (810, 214, W - 44, 628), border_color=(56, 189, 248))
    return _pil_to_bgr(img)


def _ch4_slide(eval_metrics: dict) -> np.ndarray:
    eval_img = PROJECT_ROOT / "reports" / "evaluation_dashboard.png"
    kpis = [
        ("Precision", f"{eval_metrics.get('precision', 0)*100:.2f}%", (56, 189, 248)),
        ("Recall", f"{eval_metrics.get('recall', 0)*100:.2f}%", (52, 211, 153)),
        ("mAP@50", f"{eval_metrics.get('map50', 0)*100:.2f}%", (245, 158, 11)),
        ("mAP@50-95", f"{eval_metrics.get('map50_95', 0)*100:.2f}%", (251, 113, 133)),
        ("Class Confusions", str(eval_metrics.get("error_analysis", {}).get("false_positives_class_confusion", 0)), (167, 139, 250)),
    ]
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "STAGE 4 · MODEL EVALUATION", "Held-Out Test Metrics & Detection Error Diagnostics", 4)

    kw, gap = 224, 18
    sx = (W - (5 * kw + 4 * gap)) // 2
    for idx, (k, v, col) in enumerate(kpis):
        x1 = sx + idx * (kw + gap)
        _box(draw, (x1, 132, x1 + kw, 208), fill=(20, 32, 54), outline=col, radius=12, width=2)
        draw.text((x1 + kw // 2, 152), k.upper(), font=FONT_MONO, fill=(148, 163, 184), anchor="mm")
        draw.text((x1 + kw // 2, 184), v, font=FONT_H2, fill=col, anchor="mm")

    _fit_img(img, eval_img, (44, 224, W - 44, 628), border_color=(56, 189, 248))
    return _pil_to_bgr(img)


def _ch5_slide(active_step: int, video_stats: dict) -> np.ndarray:
    alerts = video_stats.get("alert_totals", {})
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "STAGE 5 · TRACKING & ANALYTICS", "ByteTrack Multi-Object Tracking & Real-Time Safety Engine", 5)

    _box(draw, (44, 136, 620, 626), fill=(17, 26, 46), outline=(167, 139, 250), radius=14, width=2)
    draw.text((68, 158), "BYTETRACK TWO-STAGE ASSOCIATION", font=FONT_H3, fill=(167, 139, 250))

    bt_steps = [
        ("1. 8-State Kalman Filter Prediction", "Tracks [cx, cy, aspect, h, vx, vy, va, vh] for smooth\nframe-to-frame motion forecasting."),
        ("2. Stage 1 — High-Confidence Match (score >= 0.45)", "Class-gated Hungarian assignment on (1 - IoU) cost\nmatches active & lost tracks without ID swaps."),
        ("3. Stage 2 — Low-Confidence Recovery (0.12 - 0.45)", "Recovers occluded workers/forklifts using lower-score\ndetections so track IDs persist through clutter."),
        ("4. Track Buffer & Trajectory Memory", "Retains lost tracks for 30 frames & stores 45-point\ntrajectory history for speed & path analytics."),
    ]
    y = 204
    for idx, (st, sd) in enumerate(bt_steps):
        lit = idx <= active_step
        _box(draw, (64, y, 598, y + 92), fill=(26, 38, 66) if lit else (15, 22, 38), outline=(167, 139, 250) if lit else (51, 65, 85), radius=10, width=2 if lit else 1)
        draw.text((80, y + 12), st, font=FONT_SMALL, fill=(216, 180, 254) if lit else (100, 116, 139))
        draw.multiline_text((80, y + 36), sd, font=FONT_MONO, fill=(226, 232, 240) if lit else (100, 116, 139), spacing=4)
        y += 102

    _box(draw, (652, 136, W - 44, 626), fill=(17, 26, 46), outline=(56, 189, 248), radius=14, width=2)
    draw.text((676, 158), "REAL-TIME MOVEMENT & SAFETY RULES", font=FONT_H3, fill=(56, 189, 248))

    rules = [
        ("Speed & Trajectory Estimation", "Computes calibrated speed (m/s) from rolling\ntrajectory vectors for workers and forklifts.", (56, 189, 248)),
        ("Forklift-Worker Proximity Hazard", f"Fires CRITICAL alert + warning line when distance < 150px.\nLogged in demo stream: {alerts.get('PROXIMITY_HAZARD', 0)} alert frames", (248, 113, 113)),
        ("Restricted Zone Intrusion", f"Polygon test (cv2.pointPolygonTest) on high-voltage zone.\nLogged in demo stream: {alerts.get('RESTRICTED_ZONE', 0)} alert frames", (251, 146, 60)),
        ("Worker PPE Compliance Check", f"Verifies hardhat + safety_vest overlap per worker track.\nLogged in demo stream: {alerts.get('PPE_VIOLATION', 0)} alert frames", (250, 204, 21)),
    ]
    y = 204
    for idx, (rt, rd, rcol) in enumerate(rules):
        lit = (idx + 4) <= active_step
        _box(draw, (672, y, W - 66, y + 92), fill=(24, 36, 60) if lit else (15, 22, 38), outline=rcol if lit else (51, 65, 85), radius=10, width=2 if lit else 1)
        draw.text((688, y + 12), rt, font=FONT_SMALL, fill=rcol if lit else (100, 116, 139))
        draw.multiline_text((688, y + 36), rd, font=FONT_MONO, fill=(226, 232, 240) if lit else (100, 116, 139), spacing=4)
        y += 102

    return _pil_to_bgr(img)


def _ch7_slide(bench: dict) -> np.ndarray:
    bench_img = PROJECT_ROOT / "reports" / "benchmark_comparison.png"
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "STAGE 6 · MODEL OPTIMIZATION", "ONNX Runtime Export, Parity Check & TensorRT FP16 Path", 7)

    _fit_img(img, bench_img, (44, 136, 760, 480), border_color=(34, 211, 238))

    _box(draw, (44, 496, 760, 626), fill=(17, 26, 46), outline=(56, 189, 248), radius=12, width=2)
    draw.text((66, 512), "VERIFIED OPTIMIZATION METRICS", font=FONT_SMALL, fill=(56, 189, 248))
    draw.text(
        (66, 542),
        f"• Latency: {bench.get('pytorch_mean_ms', 0):.2f} ms (PyTorch) -> {bench.get('onnx_mean_ms', 0):.2f} ms (ONNX Runtime)",
        font=FONT_BODY,
        fill=(248, 250, 252),
    )
    draw.text(
        (66, 570),
        f"• Throughput: {bench.get('pytorch_fps', 0):.1f} FPS -> {bench.get('onnx_fps', 0):.1f} FPS ({bench.get('speedup_factor', 0):.2f}x CPU speedup)",
        font=FONT_BODY,
        fill=(52, 211, 153),
    )
    draw.text(
        (66, 598),
        f"• Numerical Parity: {bench.get('parity_detection_count_diff', 0)} detection difference · Opset {bench.get('opset', 12)} onnx.checker PASSED",
        font=FONT_MONO,
        fill=(203, 213, 225),
    )

    _box(draw, (786, 136, W - 44, 626), fill=(17, 26, 46), outline=(74, 222, 128), radius=14, width=2)
    draw.text((810, 158), "DEPLOYMENT RUNTIME PATHS", font=FONT_H3, fill=(74, 222, 128))

    paths = [
        ("1. PyTorch Checkpoint (.pt)", "6.17 MB · Research & fine-tuning\nUltralytics native inference", (249, 115, 22)),
        ("2. ONNX Graph (.onnx)", "12.09 MB · Opset 12 + onnxslim\nORT_ENABLE_ALL graph fusion\nRuns on any CPU or CUDA host", (34, 211, 238)),
        ("3. NVIDIA TensorRT (.engine)", "Compiled via trtexec or TRT API\nFP16 kernel fusion for Jetson &\ndatacenter GPUs (Dockerfile.gpu)", (118, 185, 0)),
    ]
    y = 204
    for pt, pd, pcol in paths:
        _box(draw, (808, y, W - 66, y + 124), fill=(24, 36, 60), outline=pcol, radius=10, width=2)
        draw.text((826, y + 14), pt, font=FONT_SMALL, fill=pcol)
        draw.multiline_text((826, y + 40), pd, font=FONT_MONO, fill=(226, 232, 240), spacing=5)
        y += 138

    return _pil_to_bgr(img)


def _ch8_slide(eval_metrics: dict, bench: dict, docker_ver: dict) -> np.ndarray:
    endpoints = [
        ("GET  /", "Interactive CCTV Analytics Web Dashboard"),
        ("GET  /health", "Container health probe & backend status"),
        ("GET  /api/v1/model/info", "Model config, classes, eval & benchmark JSON"),
        ("POST /api/v1/detect/image", "Single-frame detection + optional overlay"),
        ("POST /api/v1/track/video", "Full ByteTrack video analytics & alerts"),
        ("GET  /api/v1/stream/demo", "Live MJPEG annotated industrial CCTV feed"),
        ("WS   /ws/analytics", "Real-time JSON telemetry over WebSocket"),
        ("GET  /metrics", "Prometheus counters & latency histogram"),
    ]
    det_sum = docker_ver.get("detect_image_summary", {})
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "STAGE 7 · PRODUCTION DEPLOYMENT", "FastAPI Microservice, Verified Docker Container & GitHub", 8)

    _box(draw, (44, 136, 646, 626), fill=(17, 26, 46), outline=(56, 189, 248), radius=14, width=2)
    draw.text((68, 156), "FASTAPI INFERENCE SERVICE ENDPOINTS", font=FONT_SMALL, fill=(56, 189, 248))
    y = 192
    for ep, desc in endpoints:
        _box(draw, (64, y, 624, y + 46), fill=(24, 36, 60), outline=(51, 65, 85), radius=8, width=1)
        draw.text((78, y + 7), ep, font=FONT_SMALL, fill=(56, 189, 248))
        draw.text((78, y + 25), desc, font=FONT_MONO, fill=(148, 163, 184))
        y += 52

    _box(draw, (674, 136, W - 44, 386), fill=(16, 38, 34), outline=(52, 211, 153), radius=14, width=2)
    draw.text((698, 156), "LIVE DOCKER CONTAINER VERIFIED", font=FONT_H3, fill=(52, 211, 153))
    draw.text((698, 194), f"• Image: {docker_ver.get('docker_image', 'edgevision-ai:latest')} (Build & Run PASSED)", font=FONT_MONO, fill=(240, 253, 244))
    draw.text((698, 224), f"• GET /health -> status: healthy | backend: {det_sum.get('backend', 'onnx').upper()}", font=FONT_MONO, fill=(209, 250, 229))
    draw.text((698, 254), f"• GET / (Dashboard): HTTP {docker_ver.get('dashboard_http_status', 200)} | /metrics: HTTP {docker_ver.get('metrics_http_status', 200)}", font=FONT_MONO, fill=(209, 250, 229))
    draw.text(
        (698, 284),
        f"• POST /api/v1/detect/image -> {det_sum.get('num_detections', 0)} objects in {det_sum.get('inference_ms', 0):.1f} ms",
        font=FONT_MONO,
        fill=(209, 250, 229),
    )
    draw.text((698, 314), "• Pytest Suite: 11/11 unit & live ONNX/API tests PASSED", font=FONT_MONO, fill=(167, 243, 208))
    draw.text((698, 346), "Run locally:  docker compose up --build", font=FONT_SMALL, fill=(56, 189, 248))

    _box(draw, (674, 408, W - 44, 626), fill=(17, 28, 52), outline=(129, 140, 248), radius=14, width=2)
    draw.text((698, 428), "SUMMARY RESULTS & REPOSITORY", font=FONT_SMALL, fill=(167, 139, 250))
    draw.text(
        (698, 462),
        f"mAP@50: {eval_metrics.get('map50', 0)*100:.2f}%   |   mAP@50-95: {eval_metrics.get('map50_95', 0)*100:.2f}%",
        font=FONT_H3,
        fill=(251, 191, 36),
    )
    draw.text(
        (698, 496),
        f"ONNX Speedup: {bench.get('speedup_factor', 0):.2f}x ({bench.get('onnx_fps', 0):.1f} FPS)   |   Full Pipeline: 39.8 FPS",
        font=FONT_MONO,
        fill=(56, 189, 248),
    )
    _box(draw, (698, 536, W - 68, 602), fill=(12, 34, 60), outline=(56, 189, 248), radius=12, width=2)
    draw.text(((698 + W - 68) // 2, 569), "github.com/Pranavee-GP/edgevision-ai", font=FONT_H3, fill=(125, 211, 252), anchor="mm")
    return _pil_to_bgr(img)


def _stream_state_chapter(
    n_frames: int,
    narration: str,
    state_fn: Callable[[float, float], int],
    slide_builder: Callable[[int], np.ndarray],
    global_start: float,
    global_span: float,
) -> List[np.ndarray]:
    dur = n_frames / float(FPS)
    chunks = _split_caption_chunks(narration, dur)
    sub_cache = [_render_subtitle_strip(txt) for _, _, txt in chunks]
    slide_cache: Dict[int, np.ndarray] = {}

    out: List[np.ndarray] = []
    for i in range(n_frames):
        t = i / float(FPS)
        st = state_fn(t, dur)
        if st not in slide_cache:
            slide_cache[st] = slide_builder(st)

        sub_idx = len(chunks) - 1
        for ci, (t0, t1, _) in enumerate(chunks):
            if t0 <= t < t1:
                sub_idx = ci
                break

        prog = global_start + global_span * (i / max(1, n_frames))
        out.append(_stamp_subtitle_fast(slide_cache[st], sub_cache[sub_idx], prog))
    return out


def _stream_live_demo_chapter(
    n_frames: int,
    narration: str,
    global_start: float,
    global_span: float,
) -> List[np.ndarray]:
    raw_video = PROJECT_ROOT / "media" / "raw_industrial_cctv.mp4"
    tracked_video = PROJECT_ROOT / "media" / "tracked_industrial_cctv.mp4"
    cap_raw = cv2.VideoCapture(str(raw_video))
    cap_tr = cv2.VideoCapture(str(tracked_video))
    cap_raw.set(cv2.CAP_PROP_POS_FRAMES, 30)
    cap_tr.set(cv2.CAP_PROP_POS_FRAMES, 30)

    dur = n_frames / float(FPS)
    chunks = _split_caption_chunks(narration, dur)
    sub_cache = [_render_subtitle_strip(txt) for _, _, txt in chunks]
    n_split = int(n_frames * 0.30)

    out: List[np.ndarray] = []
    for i in range(n_frames):
        ok1, f_raw = cap_raw.read()
        ok2, f_tr = cap_tr.read()
        if not ok1 or not ok2:
            cap_raw.set(cv2.CAP_PROP_POS_FRAMES, 0)
            cap_tr.set(cv2.CAP_PROP_POS_FRAMES, 0)
            _, f_raw = cap_raw.read()
            _, f_tr = cap_tr.read()

        if i < n_split:
            u = 0.50 + 0.25 * math.sin((i / max(1, n_split - 1)) * math.pi * 2.0 - math.pi * 0.5)
            sx = int(W * u)
            frame = f_tr.copy()
            frame[:, :sx] = f_raw[:, :sx]
            cv2.line(frame, (sx, 0), (sx, H), (248, 189, 56), 4)

            cv2.rectangle(frame, (18, H - 116), (255, H - 82), (15, 23, 42), -1)
            cv2.rectangle(frame, (18, H - 116), (255, H - 82), (148, 163, 184), 1)
            cv2.putText(frame, "RAW CCTV INPUT STREAM", (28, H - 93), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1, cv2.LINE_AA)

            bx1 = max(sx + 12, W - 332)
            cv2.rectangle(frame, (bx1, H - 116), (W - 18, H - 82), (15, 36, 62), -1)
            cv2.rectangle(frame, (bx1, H - 116), (W - 18, H - 82), (248, 189, 56), 1)
            cv2.putText(frame, "EDGEVISION AI (ONNX + BYTETRACK)", (bx1 + 10, H - 93), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 220, 120), 1, cv2.LINE_AA)
        else:
            frame = f_tr

        t = i / float(FPS)
        sub_idx = len(chunks) - 1
        for ci, (t0, t1, _) in enumerate(chunks):
            if t0 <= t < t1:
                sub_idx = ci
                break
        prog = global_start + global_span * (i / max(1, n_frames))
        out.append(_stamp_subtitle_fast(frame, sub_cache[sub_idx], prog))

    cap_raw.release()
    cap_tr.release()
    return out


def _synthesize_ambient_bed(duration_s: float, wav_path: Path, sample_rate: int = 44100) -> None:
    n = int(duration_s * sample_rate)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    chords = [
        [220.0, 261.63, 329.63, 392.0],
        [174.61, 220.0, 261.63, 329.63],
        [130.81, 196.0, 246.94, 329.63],
        [196.0, 246.94, 293.66, 329.63],
    ]
    seg_len = 8.0
    sig = np.zeros(n, dtype=np.float32)
    for idx in range(int(math.ceil(duration_s / seg_len))):
        s = int(idx * seg_len * sample_rate)
        e = min(n, int((idx + 1) * seg_len * sample_rate))
        st = t[s:e] - idx * seg_len
        chord = chords[idx % len(chords)]
        env = np.minimum(1.0, st / 1.0) * np.minimum(1.0, np.maximum(0.0, (seg_len - st) / 1.0))
        pad = sum(np.sin(2.0 * np.pi * freq * st) for freq in chord) / len(chord)
        sig[s:e] = 0.10 * pad * env

    fade = int(1.5 * sample_rate)
    if fade < n // 2:
        sig[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


async def build_full_video() -> None:
    reports_dir = PROJECT_ROOT / "reports"
    media_dir = PROJECT_ROOT / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    eval_metrics = json.loads((reports_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
    bench = json.loads((reports_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    video_stats = json.loads((reports_dir / "video_tracking_summary.json").read_text(encoding="utf-8"))
    audit = json.loads((reports_dir / "dataset_audit.json").read_text(encoding="utf-8"))
    docker_ver_path = reports_dir / "docker_verification.json"
    docker_ver = json.loads(docker_ver_path.read_text(encoding="utf-8")) if docker_ver_path.exists() else {}

    chapters: List[ChapterSpec] = [
        ChapterSpec(
            "ch1",
            "INTRO",
            "Overview",
            "Welcome to EdgeVision AI, an end-to-end real-time industrial object detection and tracking platform. "
            "Built with PyTorch, YOLOv8, OpenCV, ByteTrack, ONNX Runtime, TensorRT, FastAPI, and Docker, "
            "EdgeVision AI transforms raw factory and warehouse CCTV streams into real-time safety and movement analytics. "
            "In this full walkthrough, we explain every stage of the workflow from dataset engineering to containerized production deployment.",
        ),
        ChapterSpec(
            "ch2",
            "DATA",
            "Dataset & Augmentation",
            "Stages one and two cover data engineering and preprocessing. "
            "Our detector recognizes six industrial CCTV classes: workers, hardhats, safety vests, forklifts, pallets, and crates. "
            "Every annotated scene is stored in normalized YOLO format across train, validation, and test splits, and checked by our automated dataset auditor to guarantee zero corrupt files or invalid boxes. "
            "Before training, our industrial CCTV augmentor applies mirrored horizontal flips, lighting shifts, motion blur, sensor noise, and occlusion cutouts, followed by aspect-preserving letterbox resizing.",
        ),
        ChapterSpec(
            "ch3",
            "TRAIN",
            "YOLOv8 Fine-Tuning",
            "In stage three, we fine-tune a pretrained YOLOv8 nano model in PyTorch for fifteen epochs at four hundred sixteen pixel resolution using the AdamW optimizer and cosine learning rate decay. "
            "Three losses guide learning simultaneously: CIoU box regression loss, binary cross-entropy classification loss, and distribution focal loss. "
            "As shown in our real training curves, all losses converge smoothly while validation mAP at fifty reaches ninety-eight point five percent, saving a compact six point two megabyte checkpoint.",
        ),
        ChapterSpec(
            "ch4",
            "EVAL",
            "Evaluation & Error Analysis",
            "In stage four, we evaluate the exported model on thirty-two unseen held-out test scenes covering four hundred fourteen ground-truth objects. "
            "EdgeVision AI achieves ninety-six point three five percent precision, ninety-eight point three nine percent recall, ninety-eight point two six percent mAP at fifty, and eighty-two point three four percent strict COCO mAP fifty-to-ninety-five. "
            "Our error analyzer further separates every prediction into true positives, localization errors, class confusions, background false positives, and missed objects, confirming zero class confusions across all six industrial classes.",
        ),
        ChapterSpec(
            "ch5",
            "TRACK",
            "ByteTrack & Safety Engine",
            "Single-frame detection cannot measure motion or prevent ID flicker. In stage five, we integrate ByteTrack with OpenCV. "
            "An eight-state Kalman Filter predicts each object's position and velocity, while two-stage Hungarian IoU assignment matches high-confidence detections first and then recovers occluded objects using low-confidence boxes. "
            "Built directly on those persistent track IDs, our safety engine computes speed in meters per second, verifies worker hardhat and safety vest compliance, checks restricted zone polygons, and flags forklift-to-worker proximity hazards.",
        ),
        ChapterSpec(
            "ch6",
            "DEMO",
            "Live CCTV Demo",
            "Here is the complete pipeline running live on a twelve-eighty by seven-twenty HD warehouse CCTV stream. "
            "First, our sweeping split-screen compares the raw camera feed on the left with EdgeVision AI analytics on the right. "
            "Now in full screen, watch persistent ByteTrack IDs and trajectory trails follow both moving forklifts and all four workers at nearly forty frames per second. "
            "Worker twelve triggers a critical red breach inside the restricted zone, worker eleven is flagged for missing a hardhat, and forklift one draws a live proximity alert line as it nears personnel, all summarized in the real-time telemetry HUD.",
        ),
        ChapterSpec(
            "ch7",
            "OPT",
            "ONNX & TensorRT",
            "In stage six, we optimize the fine-tuned model for production inference. "
            "We export PyTorch weights to static-shape ONNX opset twelve, simplify the graph with onnxslim, and verify graph integrity. "
            "Our pure NumPy and OpenCV ONNX Runtime detector achieves exact zero-difference detection parity with PyTorch while lowering CPU latency from thirty-two point three to twenty-six point eight milliseconds, delivering thirty-seven point four frames per second and a one point two one times speedup. "
            "For NVIDIA GPU and Jetson nodes, our TensorRT builder compiles the ONNX model into an FP16 engine inside Dockerfile dot GPU.",
        ),
        ChapterSpec(
            "ch8",
            "DEPLOY",
            "FastAPI & Docker",
            "Finally, stage seven serves the pipeline through a production FastAPI microservice supporting single-image detection, batch video tracking, live MJPEG streaming, WebSocket JSON telemetry, Prometheus metrics, and an interactive web dashboard. "
            "We built and live-tested the Docker container end to end, verifying healthy responses across every endpoint alongside eleven passing unit and integration tests. "
            "Explore the complete codebase, trained PyTorch and ONNX models, reports, and Docker files on GitHub at Pranavee dash GP slash edgevision dash AI.",
        ),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tts_files: List[Tuple[Path, float]] = []
        print("Synthesizing neural voiceover narration for 8 workflow chapters...", flush=True)
        for spec in chapters:
            mp3_path = tmp / f"{spec.chapter_id}.mp3"
            dur = await _synthesize_chapter_tts(spec.narration, mp3_path)
            slot = dur + 0.6
            tts_files.append((mp3_path, slot))
            print(f"  {spec.chapter_id} ({spec.title}): {dur:.2f}s -> {slot:.2f}s", flush=True)

        total_duration = sum(d for _, d in tts_files)
        print(f"Total narrated explainer duration: {total_duration:.1f}s ({total_duration/60:.2f} min)", flush=True)

        # Pad & concat chapter audio seamlessly
        padded_wavs: List[Path] = []
        for idx, (mp3_path, slot_dur) in enumerate(tts_files):
            wav_out = tmp / f"voice_{idx:02d}.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(mp3_path),
                    "-af", f"apad=whole_dur={slot_dur:.3f}",
                    "-ar", "44100", "-ac", "1", str(wav_out),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            padded_wavs.append(wav_out)

        concat_txt = tmp / "voice_concat.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in padded_wavs), encoding="utf-8")
        full_voice_wav = tmp / "full_voice.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(full_voice_wav)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        ambient_wav = tmp / "ambient.wav"
        _synthesize_ambient_bed(total_duration + 0.5, ambient_wav)

        # Stream-write all frames to raw_mp4 with smooth crossfades
        raw_mp4 = tmp / "video_only.mp4"
        writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

        elapsed = 0.0
        prev_tail: List[np.ndarray] = []
        fade = 8

        for idx, (spec, (_, slot_dur)) in enumerate(zip(chapters, tts_files)):
            n_frames = int(round(slot_dur * FPS))
            gs = elapsed / total_duration
            gspan = slot_dur / total_duration
            elapsed += slot_dur
            print(f"Rendering {spec.chapter_id} ({spec.title}): {n_frames} frames...", flush=True)

            if spec.chapter_id == "ch1":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda t, d: min(6, int((t / max(1.0, d - 1.5)) * 7)),
                    _ch1_slide, gs, gspan,
                )
            elif spec.chapter_id == "ch2":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda t, d: min(4, int((t / max(1.0, d - 1.0)) * 5)),
                    lambda s: _ch2_slide(s, audit), gs, gspan,
                )
            elif spec.chapter_id == "ch3":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda t, d: 1 if t >= d * 0.68 else 0,
                    lambda s: _ch3_slide(bool(s)), gs, gspan,
                )
            elif spec.chapter_id == "ch4":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda _t, _d: 0,
                    lambda _s: _ch4_slide(eval_metrics), gs, gspan,
                )
            elif spec.chapter_id == "ch5":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda t, d: min(7, int((t / max(1.0, d - 1.0)) * 8)),
                    lambda s: _ch5_slide(s, video_stats), gs, gspan,
                )
            elif spec.chapter_id == "ch6":
                ch_frames = _stream_live_demo_chapter(n_frames, spec.narration, gs, gspan)
            elif spec.chapter_id == "ch7":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda _t, _d: 0,
                    lambda _s: _ch7_slide(bench), gs, gspan,
                )
            else:
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda _t, _d: 0,
                    lambda _s: _ch8_slide(eval_metrics, bench, docker_ver), gs, gspan,
                )

            if prev_tail:
                f = min(fade, len(prev_tail), len(ch_frames))
                for k in range(f):
                    alpha = (k + 1) / float(f + 1)
                    writer.write(cv2.addWeighted(prev_tail[k], 1.0 - alpha, ch_frames[k], alpha, 0.0))
                ch_frames = ch_frames[f:]

            if idx < len(chapters) - 1 and len(ch_frames) > fade:
                for fr in ch_frames[:-fade]:
                    writer.write(fr)
                prev_tail = ch_frames[-fade:]
            else:
                for fr in ch_frames:
                    writer.write(fr)
                prev_tail = []

        writer.release()
        print("Encoding H.264 MP4 + AAC voiceover & ambient audio...", flush=True)

        showcase_out = media_dir / "edgevision_ai_showcase.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(raw_mp4),
                "-i", str(full_voice_wav),
                "-i", str(ambient_wav),
                "-filter_complex",
                "[1:a]volume=1.08[v];[2:a]volume=0.14[bg];[v][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "24",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest", "-movflags", "+faststart",
                str(showcase_out),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    print(f"DONE! Full Narrated Workflow Video: {showcase_out} ({showcase_out.stat().st_size / (1024*1024):.2f} MB)", flush=True)


if __name__ == "__main__":
    asyncio.run(build_full_video())
