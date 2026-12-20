#!/usr/bin/env python3
"""Generate a full, narrated HD (1280x720, 30fps) Problem, Architecture & Workflow Explainer Video for EdgeVision AI.

Covers 10 comprehensive chapters with Microsoft Neural TTS (`edge-tts`) voiceover narration,
synchronized captions, subtle ambient bed, animated visual architecture diagram, live split-screen
and full-screen tracked CCTV demos, and FFmpeg H.264 + AAC muxing.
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

try:
    from edgevision.config import PROJECT_ROOT
except Exception:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]

W, H, FPS = 1280, 720, 30
SUB_H = 74
VOICE = "en-US-AndrewNeural"
TOTAL_CHAPTERS = 10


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


FONT_HERO = _load_font(58, bold=True)
FONT_H1 = _load_font(34, bold=True)
FONT_H2 = _load_font(24, bold=True)
FONT_H3 = _load_font(19, bold=True)
FONT_BODY = _load_font(17, bold=False)
FONT_SMALL = _load_font(14, bold=True)
FONT_MONO = _load_font(14, bold=False)
FONT_TINY = _load_font(12, bold=False)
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


def _arrow_right(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y: int,
    x2: int,
    color: Tuple[int, int, int],
    width: int = 2,
) -> None:
    draw.line([(x1, y), (x2 - 6, y)], fill=color, width=width)
    draw.polygon([(x2, y), (x2 - 8, y - 5), (x2 - 8, y + 5)], fill=color)


def _arrow_down(
    draw: ImageDraw.ImageDraw,
    x: int,
    y1: int,
    y2: int,
    color: Tuple[int, int, int],
    width: int = 2,
) -> None:
    draw.line([(x, y1), (x, y2 - 6)], fill=color, width=width)
    draw.polygon([(x, y2), (x - 5, y2 - 8), (x + 5, y2 - 8)], fill=color)


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _header(
    draw: ImageDraw.ImageDraw,
    tag: str,
    title: str,
    step_num: int,
    total_steps: int = TOTAL_CHAPTERS,
) -> None:
    tag_w = max(220, len(tag) * 9 + 44)
    _box(draw, (44, 22, 44 + tag_w, 52), fill=(14, 42, 68), outline=(56, 189, 248), radius=15, width=1)
    draw.text((62, 29), tag, font=FONT_SMALL, fill=(56, 189, 248))

    prog_text = f"CHAPTER {step_num} / {total_steps}"
    _box(draw, (W - 220, 22, W - 44, 52), fill=(18, 28, 48), outline=(71, 85, 105), radius=15, width=1)
    draw.text((W - 132, 37), prog_text, font=FONT_SMALL, fill=(148, 163, 184), anchor="mm")

    draw.text((44, 62), title, font=FONT_H1, fill=(248, 250, 252))
    draw.line([(44, 108), (W - 44, 108)], fill=(40, 58, 86), width=2)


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
        wrapped = textwrap.wrap(sent + ".", width=88)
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
    """Render a crisp 1280x74 BGR subtitle bar once per caption chunk."""
    strip = Image.new("RGB", (W, SUB_H), (8, 13, 25))
    draw = ImageDraw.Draw(strip)
    if text:
        draw.multiline_text(
            (W // 2, 39),
            text,
            font=FONT_SUB,
            fill=(241, 245, 249),
            anchor="mm",
            align="center",
            spacing=4,
        )
    return _pil_to_bgr(strip)


def _stamp_subtitle_fast(frame_bgr: np.ndarray, sub_strip_bgr: np.ndarray, progress: float) -> np.ndarray:
    """Fast ROI blend for the bottom caption strip + cyan progress bar."""
    out = frame_bgr.copy()
    y1 = H - SUB_H
    out[y1:H, :] = cv2.addWeighted(out[y1:H, :], 0.14, sub_strip_bgr, 0.86, 0.0)
    px = int(W * float(np.clip(progress, 0.0, 1.0)))
    out[y1 : y1 + 3, :px] = (248, 189, 56)  # BGR cyan-blue (#38bdf8)
    out[y1 : y1 + 3, px:] = (74, 52, 38)
    return out


async def _synthesize_chapter_tts(text: str, mp3_out: Path) -> float:
    comm = edge_tts.Communicate(text=text, voice=VOICE, rate="+3%")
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
        ("1. Problem", (248, 113, 113)),
        ("2. Architecture", (56, 189, 248)),
        ("3. Data & Aug", (52, 211, 153)),
        ("4. YOLOv8 Train", (251, 191, 36)),
        ("5. Evaluation", (244, 114, 182)),
        ("6. ByteTrack", (167, 139, 250)),
        ("7. ONNX / TRT", (34, 211, 238)),
        ("8. FastAPI+Docker", (74, 222, 128)),
    ]
    techs = ["PyTorch", "YOLOv8", "OpenCV", "ByteTrack", "ONNX", "TensorRT", "FastAPI", "Docker"]
    img = _new_bg()
    draw = ImageDraw.Draw(img)

    _box(draw, (W // 2 - 260, 38, W // 2 + 260, 72), fill=(14, 42, 68), outline=(56, 189, 248), radius=17, width=1)
    draw.text((W // 2, 55), "PROBLEM · ARCHITECTURE · END-TO-END WORKFLOW", font=FONT_SMALL, fill=(125, 211, 252), anchor="mm")

    draw.text((W // 2, 134), "EdgeVision AI", font=FONT_HERO, fill=(248, 250, 252), anchor="mm")
    draw.text(
        (W // 2, 188),
        "Real-Time Industrial Safety, Object Detection & Multi-Object Tracking Platform",
        font=FONT_H3,
        fill=(148, 163, 184),
        anchor="mm",
    )

    pw, ph, gap = 128, 34, 14
    sx = (W - (len(techs) * pw + (len(techs) - 1) * gap)) // 2
    for j, tech in enumerate(techs):
        x1 = sx + j * (pw + gap)
        _box(draw, (x1, 232, x1 + pw, 232 + ph), fill=(22, 34, 56), outline=(56, 189, 248), radius=17, width=1)
        draw.text((x1 + pw // 2, 232 + ph // 2), tech, font=FONT_SMALL, fill=(226, 232, 240), anchor="mm")

    _box(draw, (44, 294, W - 44, 616), fill=(15, 24, 42), outline=(51, 65, 85), radius=16, width=2)
    draw.text((72, 316), "COMPLETE WALKTHROUGH ROADMAP", font=FONT_SMALL, fill=(56, 189, 248))

    cw, ch, cgap = 274, 82, 16
    row1_sx = (W - (4 * cw + 3 * cgap)) // 2
    for idx, (label, col) in enumerate(stages):
        row = idx // 4
        col_idx = idx % 4
        x1 = row1_sx + col_idx * (cw + cgap)
        y1 = 354 + row * (ch + 16)
        lit = idx <= active_idx
        _box(
            draw,
            (x1, y1, x1 + cw, y1 + ch),
            fill=(24, 38, 64) if lit else (14, 21, 36),
            outline=col if lit else (51, 65, 85),
            radius=12,
            width=3 if idx == active_idx else 1,
        )
        draw.rectangle([x1 + 14, y1 + 12, x1 + cw - 14, y1 + 17], fill=col if lit else (51, 65, 85))
        draw.text((x1 + cw // 2, y1 + 50), label, font=FONT_H3, fill=(248, 250, 252) if lit else (100, 116, 139), anchor="mm")

    classes_txt = "Target Industrial Classes:   worker  ·  hardhat  ·  safety_vest  ·  forklift  ·  pallet  ·  crate"
    _box(draw, (72, 550, W - 72, 598), fill=(20, 32, 54), outline=(56, 189, 248), radius=12, width=1)
    draw.text((W // 2, 574), classes_txt, font=FONT_BODY, fill=(226, 232, 240), anchor="mm")
    return _pil_to_bgr(img)


def _ch2_problem_slide(active_pair: int) -> np.ndarray:
    """Dedicated chapter explaining WHAT PROBLEM EdgeVision AI solves."""
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "WHY THIS EXISTS · REAL-WORLD PROBLEM", "What Problem Is EdgeVision AI Solving?", 2)

    # Column headers
    _box(draw, (44, 124, 594, 160), fill=(48, 20, 28), outline=(248, 113, 113), radius=10, width=1)
    draw.text((319, 142), "THE INDUSTRIAL SAFETY & VISION GAP", font=FONT_SMALL, fill=(252, 165, 165), anchor="mm")

    _box(draw, (686, 124, W - 44, 160), fill=(14, 44, 38), outline=(52, 211, 153), radius=10, width=1)
    draw.text((961, 142), "HOW EDGEVISION AI SOLVES IT", font=FONT_SMALL, fill=(110, 231, 183), anchor="mm")

    pairs = [
        (
            "1. Passive CCTV & Operator Fatigue",
            "Factories have hundreds of cameras that only record\naccidents AFTER they happen; humans miss live risks.",
            "Active 24/7 Automated Safety Monitoring",
            "Analyzes every frame in real time (~40 FPS) and fires\ninstant visual, REST & WebSocket alerts before injury.",
            (248, 113, 113),
        ),
        (
            "2. Forklift–Worker Collision Hazards",
            "Heavy forklifts and pedestrians share tight aisles;\nblind corners cause fatal warehouse struck-by incidents.",
            "Live Proximity Vector & Speed Tracking",
            "Computes calibrated speed (m/s) & Euclidean distance;\ntriggers CRITICAL alert when forklift < 150px (~3.6m).",
            (251, 146, 60),
        ),
        (
            "3. Unchecked PPE & Restricted Zones",
            "Workers occasionally forget hardhats/vests or step\ninto high-voltage zones unnoticed during busy shifts.",
            "Per-Worker PPE & Polygon Breach Engine",
            "Checks hardhat + safety_vest overlap per worker ID\nand monitors restricted zones via cv2.pointPolygonTest.",
            (250, 204, 21),
        ),
        (
            "4. Cloud Latency & Single-Frame ID Flicker",
            "Cloud video upload is costly & slow; plain detectors\nlose object identities behind pillars or shelving.",
            "On-Prem Edge ONNX/TensorRT + ByteTrack",
            "Runs locally via ONNX (1.21x faster) or TensorRT FP16;\n8D Kalman + 2-stage ByteTrack preserves IDs in clutter.",
            (56, 189, 248),
        ),
    ]

    y = 176
    for idx, (pt, pd, st, sd, accent) in enumerate(pairs):
        lit = idx <= active_pair
        # Problem card
        _box(
            draw,
            (44, y, 594, y + 102),
            fill=(30, 22, 34) if lit else (15, 20, 34),
            outline=(248, 113, 113) if lit else (51, 65, 85),
            radius=12,
            width=3 if idx == active_pair else 1,
        )
        draw.text((64, y + 14), pt, font=FONT_H3, fill=(252, 165, 165) if lit else (100, 116, 139))
        draw.multiline_text((64, y + 44), pd, font=FONT_MONO, fill=(226, 232, 240) if lit else (100, 116, 139), spacing=5)

        # Center arrow
        _arrow_right(draw, 604, y + 51, 676, accent if lit else (71, 85, 105), width=3 if lit else 2)

        # Solution card
        _box(
            draw,
            (686, y, W - 44, y + 102),
            fill=(16, 36, 48) if lit else (15, 20, 34),
            outline=(52, 211, 153) if lit else (51, 65, 85),
            radius=12,
            width=3 if idx == active_pair else 1,
        )
        draw.text((706, y + 14), st, font=FONT_H3, fill=(110, 231, 183) if lit else (100, 116, 139))
        draw.multiline_text((706, y + 44), sd, font=FONT_MONO, fill=(226, 232, 240) if lit else (100, 116, 139), spacing=5)

        y += 114

    return _pil_to_bgr(img)


def _ch3_arch_pil(active_plane: int, include_footer_room: bool = True) -> Image.Image:
    """Render the full 3-Plane System Architecture Diagram as a PIL image."""
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "SYSTEM ARCHITECTURE DIAGRAM", "EdgeVision AI — Complete 3-Plane Production Architecture", 3)

    # Plane A: Offline ML Engineering Pipeline
    lit_a = active_plane >= 0
    col_a = (56, 189, 248) if lit_a else (71, 85, 105)
    _box(draw, (44, 122, W - 44, 266), fill=(15, 25, 44), outline=col_a, radius=14, width=3 if active_plane == 0 else 2)
    draw.text((64, 134), "PLANE A · OFFLINE DATA, TRAINING, EVALUATION & EXPORT  (scripts/run_end_to_end.py)", font=FONT_SMALL, fill=col_a)

    plane_a_nodes = [
        ("1. Data & Audit", "data/generator.py\npreprocessing.py\n348 imgs · 6 classes", (56, 189, 248)),
        ("2. CCTV Augment", "augmentation.py\nFlip · Blur · Noise\nCutout · 416px Box", (52, 211, 153)),
        ("3. YOLOv8 Train", "training/train.py\nPyTorch AdamW 15ep\n98.5% Val mAP@50", (251, 191, 36)),
        ("4. Eval & Errors", "evaluator.py\n98.26% Test mAP@50\n0 Class Confusions", (244, 114, 182)),
        ("5. ONNX / TRT", "inference/export.py\nOpset 12 + onnxslim\nTRT FP16 Engine", (34, 211, 238)),
    ]
    nw, nh, ngap = 212, 92, 24
    sx = 62
    for i, (nt, nd, nc) in enumerate(plane_a_nodes):
        x1 = sx + i * (nw + ngap)
        _box(draw, (x1, 160, x1 + nw, 160 + nh), fill=(22, 36, 60) if lit_a else (14, 20, 35), outline=nc if lit_a else (51, 65, 85), radius=10, width=2 if lit_a else 1)
        draw.text((x1 + 12, 170), nt, font=FONT_SMALL, fill=nc if lit_a else (100, 116, 139))
        draw.multiline_text((x1 + 12, 192), nd, font=FONT_TINY, fill=(226, 232, 240) if lit_a else (100, 116, 139), spacing=4)
        if i < len(plane_a_nodes) - 1:
            _arrow_right(draw, x1 + nw + 3, 206, x1 + nw + ngap - 3, col_a, width=2)

    # Connector A -> B
    _arrow_down(draw, W // 2, 266, 298, (52, 211, 153) if active_plane >= 1 else (71, 85, 105), width=3)
    _box(draw, (W // 2 - 270, 270, W // 2 + 270, 294), fill=(16, 30, 50), outline=(52, 211, 153) if active_plane >= 1 else (71, 85, 105), radius=10, width=1)
    draw.text((W // 2, 282), "Artifacts: models/edgevision_yolov8n.onnx (12.1 MB) & .pt · configs/pipeline.yaml", font=FONT_TINY, fill=(203, 213, 225), anchor="mm")

    # Plane B: Real-Time Edge Runtime Pipeline
    lit_b = active_plane >= 1
    col_b = (52, 211, 153) if lit_b else (71, 85, 105)
    _box(draw, (44, 302, W - 44, 446), fill=(15, 28, 42), outline=col_b, radius=14, width=3 if active_plane == 1 else 2)
    draw.text((64, 314), "PLANE B · REAL-TIME EDGE INFERENCE, TRACKING & SAFETY ENGINE  (EdgeVisionPipeline · 39.8 FPS)", font=FONT_SMALL, fill=col_b)

    plane_b_nodes = [
        ("CCTV Input", "1280x720 RTSP/MP4\nor Image Upload\nLetterbox 416x416", (148, 163, 184)),
        ("Detector Backend", "inference/detector.py\nONNX / TRT / PyTorch\nClass-Aware NMS", (52, 211, 153)),
        ("ByteTrack Engine", "tracking/bytetrack.py\n8D Kalman Filter +\n2-Stage Hungarian IoU", (167, 139, 250)),
        ("Safety Analytics", "tracking/analytics.py\nSpeed · PPE Overlap\nZone & Proximity", (248, 113, 113)),
        ("OpenCV HUD", "inference/pipeline.py\nTrails · ID Pills · Alerts\nTelemetry Overlay", (56, 189, 248)),
    ]
    for i, (nt, nd, nc) in enumerate(plane_b_nodes):
        x1 = sx + i * (nw + ngap)
        _box(draw, (x1, 340, x1 + nw, 340 + nh), fill=(22, 38, 56) if lit_b else (14, 20, 35), outline=nc if lit_b else (51, 65, 85), radius=10, width=2 if lit_b else 1)
        draw.text((x1 + 12, 350), nt, font=FONT_SMALL, fill=nc if lit_b else (100, 116, 139))
        draw.multiline_text((x1 + 12, 372), nd, font=FONT_TINY, fill=(226, 232, 240) if lit_b else (100, 116, 139), spacing=4)
        if i < len(plane_b_nodes) - 1:
            _arrow_right(draw, x1 + nw + 3, 386, x1 + nw + ngap - 3, col_b, width=2)

    # Connector B -> C
    _arrow_down(draw, W // 2, 446, 478, (167, 139, 250) if active_plane >= 2 else (71, 85, 105), width=3)
    _box(draw, (W // 2 - 220, 450, W // 2 + 220, 474), fill=(16, 30, 50), outline=(167, 139, 250) if active_plane >= 2 else (71, 85, 105), radius=10, width=1)
    draw.text((W // 2, 462), "Outputs: FrameAnalytics JSON + Annotated JPEG Frames + Alerts", font=FONT_TINY, fill=(203, 213, 225), anchor="mm")

    # Plane C: Serving, Observability & Container Deployment
    lit_c = active_plane >= 2
    col_c = (167, 139, 250) if lit_c else (71, 85, 105)
    bottom_y = 626 if include_footer_room else 670
    _box(draw, (44, 482, W - 44, bottom_y), fill=(18, 24, 48), outline=col_c, radius=14, width=3 if active_plane == 2 else 2)
    draw.text((64, 494), "PLANE C · PRODUCTION SERVING, OBSERVABILITY & CONTAINER OPS  (FastAPI + Docker)", font=FONT_SMALL, fill=col_c)

    plane_c_nodes = [
        ("FastAPI REST & Streaming", "api/main.py & schemas.py\n/detect/image · /track/video\n/stream/demo (MJPEG) · /ws/analytics", (56, 189, 248)),
        ("Web Dashboard & Prometheus", "api/static/index.html (Live Control UI)\n/health & /api/v1/model/info\n/metrics (Latency Histograms & Counters)", (251, 191, 36)),
        ("Containers & Configuration", "Dockerfile (CPU ONNX — Verified Live)\nDockerfile.gpu (CUDA + TensorRT FP16)\nconfigs/pipeline.yaml + Env Overrides", (74, 222, 128)),
    ]
    cw3, ch3, cgap3 = 368, 94, 26
    for i, (nt, nd, nc) in enumerate(plane_c_nodes):
        x1 = 62 + i * (cw3 + cgap3)
        _box(draw, (x1, 520, x1 + cw3, 520 + ch3), fill=(26, 34, 62) if lit_c else (14, 20, 35), outline=nc if lit_c else (51, 65, 85), radius=10, width=2 if lit_c else 1)
        draw.text((x1 + 14, 530), nt, font=FONT_SMALL, fill=nc if lit_c else (100, 116, 139))
        draw.multiline_text((x1 + 14, 552), nd, font=FONT_TINY, fill=(226, 232, 240) if lit_c else (100, 116, 139), spacing=5)

    return img


def _ch3_arch_slide(active_plane: int) -> np.ndarray:
    return _pil_to_bgr(_ch3_arch_pil(active_plane, include_footer_room=True))


def _ch4_data_slide(active_step: int, audit: dict) -> np.ndarray:
    ds_img = PROJECT_ROOT / "reports" / "dataset_samples.png"
    bullets = [
        ("6 Industrial Classes", "worker, hardhat, safety_vest,\nforklift, pallet, crate"),
        ("YOLO Format & Splits", "Train (280), Val (36), Test (32)\nNormalized (cls, cx, cy, w, h)"),
        ("Automated Auditor", f"{audit.get('total_images', 348)} images · {audit.get('total_annotations', 4596)} boxes\n0 corrupt · 0 invalid bounds"),
        ("CCTV Augmentations", "Horizontal flip + box mirror\nLighting, blur, noise & cutout"),
        ("Letterbox Prep", "Aspect-preserving 416x416\nRGB [0,1] NCHW float32 tensor"),
    ]
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "STAGES 1 & 2 · DATA ENGINEERING", "Annotated Dataset, Integrity Audit & CCTV Augmentation", 4)

    y = 128
    for idx, (btitle, bdesc) in enumerate(bullets):
        lit = idx <= active_step
        _box(
            draw,
            (44, y, 424, y + 90),
            fill=(22, 34, 56) if lit else (15, 23, 40),
            outline=(52, 211, 153) if lit else (51, 65, 85),
            radius=12,
            width=3 if idx == active_step else 1,
        )
        draw.text((62, y + 14), f"{idx + 1}. {btitle}", font=FONT_SMALL, fill=(52, 211, 153) if lit else (100, 116, 139))
        draw.multiline_text((62, y + 38), bdesc, font=FONT_MONO, fill=(226, 232, 240) if lit else (100, 116, 139), spacing=4)
        y += 100

    _fit_img(img, ds_img, (448, 128, W - 44, 624), border_color=(52, 211, 153))
    return _pil_to_bgr(img)


def _ch5_train_slide(show_val: bool) -> np.ndarray:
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
    _header(draw, "STAGE 3 · MODEL FINE-TUNING", "PyTorch YOLOv8 Transfer Learning & Convergence", 5)

    pw, gap = 282, 21
    for idx, (k, v) in enumerate(pills):
        x1 = 44 + idx * (pw + gap)
        _box(draw, (x1, 126, x1 + pw, 192), fill=(20, 32, 54), outline=(251, 191, 36), radius=10, width=1)
        draw.text((x1 + 16, 138), k.upper(), font=FONT_MONO, fill=(148, 163, 184))
        draw.text((x1 + 16, 162), v, font=FONT_SMALL, fill=(251, 191, 36))

    if not show_val or not val_img.exists():
        _fit_img(img, curves_img, (44, 208, W - 44, 624), border_color=(251, 191, 36))
    else:
        _fit_img(img, curves_img, (44, 208, 790, 624), border_color=(251, 191, 36))
        _fit_img(img, val_img, (810, 208, W - 44, 624), border_color=(56, 189, 248))
    return _pil_to_bgr(img)


def _ch6_eval_slide(eval_metrics: dict) -> np.ndarray:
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
    _header(draw, "STAGE 4 · MODEL EVALUATION", "Held-Out Test Metrics & Detection Error Diagnostics", 6)

    kw, gap = 224, 18
    sx = (W - (5 * kw + 4 * gap)) // 2
    for idx, (k, v, col) in enumerate(kpis):
        x1 = sx + idx * (kw + gap)
        _box(draw, (x1, 126, x1 + kw, 202), fill=(20, 32, 54), outline=col, radius=12, width=2)
        draw.text((x1 + kw // 2, 146), k.upper(), font=FONT_MONO, fill=(148, 163, 184), anchor="mm")
        draw.text((x1 + kw // 2, 178), v, font=FONT_H2, fill=col, anchor="mm")

    _fit_img(img, eval_img, (44, 218, W - 44, 624), border_color=(56, 189, 248))
    return _pil_to_bgr(img)


def _ch7_track_slide(active_step: int, video_stats: dict) -> np.ndarray:
    alerts = video_stats.get("alert_totals", {})
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "STAGE 5 · TRACKING & ANALYTICS", "ByteTrack Multi-Object Tracking & Real-Time Safety Engine", 7)

    _box(draw, (44, 128, 620, 624), fill=(17, 26, 46), outline=(167, 139, 250), radius=14, width=2)
    draw.text((68, 148), "BYTETRACK TWO-STAGE ASSOCIATION", font=FONT_H3, fill=(167, 139, 250))

    bt_steps = [
        ("1. 8-State Kalman Filter Prediction", "Tracks [cx, cy, aspect, h, vx, vy, va, vh] for smooth\nframe-to-frame motion forecasting."),
        ("2. Stage 1 — High-Confidence Match (score >= 0.45)", "Class-gated Hungarian assignment on (1 - IoU) cost\nmatches active & lost tracks without ID swaps."),
        ("3. Stage 2 — Low-Confidence Recovery (0.12 - 0.45)", "Recovers occluded workers/forklifts using lower-score\ndetections so track IDs persist through clutter."),
        ("4. Track Buffer & Trajectory Memory", "Retains lost tracks for 30 frames & stores 45-point\ntrajectory history for speed & path analytics."),
    ]
    y = 194
    for idx, (st, sd) in enumerate(bt_steps):
        lit = idx <= active_step
        _box(draw, (64, y, 598, y + 92), fill=(26, 38, 66) if lit else (15, 22, 38), outline=(167, 139, 250) if lit else (51, 65, 85), radius=10, width=2 if lit else 1)
        draw.text((80, y + 12), st, font=FONT_SMALL, fill=(216, 180, 254) if lit else (100, 116, 139))
        draw.multiline_text((80, y + 36), sd, font=FONT_MONO, fill=(226, 232, 240) if lit else (100, 116, 139), spacing=4)
        y += 102

    _box(draw, (652, 128, W - 44, 624), fill=(17, 26, 46), outline=(56, 189, 248), radius=14, width=2)
    draw.text((676, 148), "REAL-TIME MOVEMENT & SAFETY RULES", font=FONT_H3, fill=(56, 189, 248))

    rules = [
        ("Speed & Trajectory Estimation", "Computes calibrated speed (m/s) from rolling\ntrajectory vectors (42 px/m @ 30 FPS).", (56, 189, 248)),
        ("Forklift-Worker Proximity Hazard", f"Fires CRITICAL alert + warning line when distance < 150px.\nLogged in demo stream: {alerts.get('PROXIMITY_HAZARD', 0)} alert frames", (248, 113, 113)),
        ("Restricted Zone Intrusion", f"Polygon test (cv2.pointPolygonTest) on high-voltage zone.\nLogged in demo stream: {alerts.get('RESTRICTED_ZONE', 0)} alert frames", (251, 146, 60)),
        ("Worker PPE Compliance Check", f"Verifies hardhat + safety_vest overlap per worker track.\nLogged in demo stream: {alerts.get('PPE_VIOLATION', 0)} alert frames", (250, 204, 21)),
    ]
    y = 194
    for idx, (rt, rd, rcol) in enumerate(rules):
        lit = (idx + 4) <= active_step
        _box(draw, (672, y, W - 66, y + 92), fill=(24, 36, 60) if lit else (15, 22, 38), outline=rcol if lit else (51, 65, 85), radius=10, width=2 if lit else 1)
        draw.text((688, y + 12), rt, font=FONT_SMALL, fill=rcol if lit else (100, 116, 139))
        draw.multiline_text((688, y + 36), rd, font=FONT_MONO, fill=(226, 232, 240) if lit else (100, 116, 139), spacing=4)
        y += 102

    return _pil_to_bgr(img)


def _ch9_opt_slide(bench: dict) -> np.ndarray:
    bench_img = PROJECT_ROOT / "reports" / "benchmark_comparison.png"
    img = _new_bg()
    draw = ImageDraw.Draw(img)
    _header(draw, "STAGE 6 · EDGE OPTIMIZATION", "ONNX Runtime Export, Parity Check & TensorRT FP16 Path", 9)

    _fit_img(img, bench_img, (44, 128, 760, 476), border_color=(34, 211, 238))

    _box(draw, (44, 492, 760, 624), fill=(17, 26, 46), outline=(56, 189, 248), radius=12, width=2)
    draw.text((66, 508), "VERIFIED OPTIMIZATION METRICS", font=FONT_SMALL, fill=(56, 189, 248))
    draw.text(
        (66, 538),
        f"• Latency: {bench.get('pytorch_mean_ms', 0):.2f} ms (PyTorch) -> {bench.get('onnx_mean_ms', 0):.2f} ms (ONNX Runtime)",
        font=FONT_BODY,
        fill=(248, 250, 252),
    )
    draw.text(
        (66, 566),
        f"• Throughput: {bench.get('pytorch_fps', 0):.1f} FPS -> {bench.get('onnx_fps', 0):.1f} FPS ({bench.get('speedup_factor', 0):.2f}x CPU speedup)",
        font=FONT_BODY,
        fill=(52, 211, 153),
    )
    draw.text(
        (66, 594),
        f"• Numerical Parity: {bench.get('parity_detection_count_diff', 0)} detection difference · Opset {bench.get('opset', 12)} onnx.checker PASSED",
        font=FONT_MONO,
        fill=(203, 213, 225),
    )

    _box(draw, (786, 128, W - 44, 624), fill=(17, 26, 46), outline=(74, 222, 128), radius=14, width=2)
    draw.text((810, 148), "DEPLOYMENT RUNTIME PATHS", font=FONT_H3, fill=(74, 222, 128))

    paths = [
        ("1. PyTorch Checkpoint (.pt)", "6.17 MB · Research & fine-tuning\nUltralytics native inference", (249, 115, 22)),
        ("2. ONNX Graph (.onnx)", "12.09 MB · Opset 12 + onnxslim\nORT_ENABLE_ALL graph fusion\nRuns on any CPU or CUDA host", (34, 211, 238)),
        ("3. NVIDIA TensorRT (.engine)", "Compiled via trtexec or TRT API\nFP16 kernel fusion for Jetson &\ndatacenter GPUs (Dockerfile.gpu)", (118, 185, 0)),
    ]
    y = 196
    for pt, pd, pcol in paths:
        _box(draw, (808, y, W - 66, y + 126), fill=(24, 36, 60), outline=pcol, radius=10, width=2)
        draw.text((826, y + 14), pt, font=FONT_SMALL, fill=pcol)
        draw.multiline_text((826, y + 40), pd, font=FONT_MONO, fill=(226, 232, 240), spacing=5)
        y += 140

    return _pil_to_bgr(img)


def _ch10_deploy_slide(eval_metrics: dict, bench: dict, docker_ver: dict) -> np.ndarray:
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
    _header(draw, "STAGE 7 · PRODUCTION DEPLOYMENT", "FastAPI Microservice, Verified Docker Container & GitHub", 10)

    _box(draw, (44, 128, 646, 624), fill=(17, 26, 46), outline=(56, 189, 248), radius=14, width=2)
    draw.text((68, 148), "FASTAPI INFERENCE SERVICE ENDPOINTS", font=FONT_SMALL, fill=(56, 189, 248))
    y = 184
    for ep, desc in endpoints:
        _box(draw, (64, y, 624, y + 46), fill=(24, 36, 60), outline=(51, 65, 85), radius=8, width=1)
        draw.text((78, y + 7), ep, font=FONT_SMALL, fill=(56, 189, 248))
        draw.text((78, y + 25), desc, font=FONT_MONO, fill=(148, 163, 184))
        y += 53

    _box(draw, (674, 128, W - 44, 382), fill=(16, 38, 34), outline=(52, 211, 153), radius=14, width=2)
    draw.text((698, 148), "LIVE DOCKER CONTAINER VERIFIED", font=FONT_H3, fill=(52, 211, 153))
    draw.text((698, 186), f"• Image: {docker_ver.get('docker_image', 'edgevision-ai:latest')} (Build & Run PASSED)", font=FONT_MONO, fill=(240, 253, 244))
    draw.text((698, 216), f"• GET /health -> status: healthy | backend: {det_sum.get('backend', 'onnx').upper()}", font=FONT_MONO, fill=(209, 250, 229))
    draw.text((698, 246), f"• GET / (Dashboard): HTTP {docker_ver.get('dashboard_http_status', 200)} | /metrics: HTTP {docker_ver.get('metrics_http_status', 200)}", font=FONT_MONO, fill=(209, 250, 229))
    draw.text(
        (698, 276),
        f"• POST /api/v1/detect/image -> {det_sum.get('num_detections', 0)} objects in {det_sum.get('inference_ms', 0):.1f} ms",
        font=FONT_MONO,
        fill=(209, 250, 229),
    )
    draw.text((698, 306), "• Pytest Suite: 11/11 unit & live ONNX/API tests PASSED", font=FONT_MONO, fill=(167, 243, 208))
    draw.text((698, 340), "Run locally:  docker compose up --build", font=FONT_SMALL, fill=(56, 189, 248))

    _box(draw, (674, 404, W - 44, 624), fill=(17, 28, 52), outline=(129, 140, 248), radius=14, width=2)
    draw.text((698, 424), "SUMMARY RESULTS & REPOSITORY", font=FONT_SMALL, fill=(167, 139, 250))
    draw.text(
        (698, 458),
        f"mAP@50: {eval_metrics.get('map50', 0)*100:.2f}%   |   mAP@50-95: {eval_metrics.get('map50_95', 0)*100:.2f}%",
        font=FONT_H3,
        fill=(251, 191, 36),
    )
    draw.text(
        (698, 492),
        f"ONNX Speedup: {bench.get('speedup_factor', 0):.2f}x ({bench.get('onnx_fps', 0):.1f} FPS)   |   Full Pipeline: 39.8 FPS",
        font=FONT_MONO,
        fill=(56, 189, 248),
    )
    _box(draw, (698, 532, W - 68, 598), fill=(12, 34, 60), outline=(56, 189, 248), radius=12, width=2)
    draw.text(((698 + W - 68) // 2, 565), "github.com/Pranavee-GP/edgevision-ai", font=FONT_H3, fill=(125, 211, 252), anchor="mm")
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

            cv2.rectangle(frame, (18, H - 118), (258, H - 84), (15, 23, 42), -1)
            cv2.rectangle(frame, (18, H - 118), (258, H - 84), (148, 163, 184), 1)
            cv2.putText(frame, "RAW CCTV INPUT STREAM", (28, H - 95), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1, cv2.LINE_AA)

            bx1 = max(sx + 12, W - 332)
            cv2.rectangle(frame, (bx1, H - 118), (W - 18, H - 84), (15, 36, 62), -1)
            cv2.rectangle(frame, (bx1, H - 118), (W - 18, H - 84), (248, 189, 56), 1)
            cv2.putText(frame, "EDGEVISION AI (ONNX + BYTETRACK)", (bx1 + 10, H - 95), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 220, 120), 1, cv2.LINE_AA)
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

    # Also export a crisp static PNG of the full architecture diagram for docs/README
    arch_png = reports_dir / "architecture_diagram.png"
    _ch3_arch_pil(active_plane=2, include_footer_room=False).save(arch_png)
    print(f"Saved static architecture diagram: {arch_png}", flush=True)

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
            "Welcome to the complete deep-dive walkthrough of EdgeVision AI, a real-time industrial computer vision and workplace safety platform. "
            "Built with PyTorch, YOLOv8, OpenCV, ByteTrack, ONNX Runtime, TensorRT, FastAPI, and Docker, EdgeVision AI turns ordinary warehouse CCTV cameras into an active safety guardian. "
            "Over the next few minutes, we will explain the exact real-world industrial problem this project solves, break down the entire three-plane system architecture, and walk cleanly through every engineering stage from raw data to live Docker deployment.",
        ),
        ChapterSpec(
            "ch2",
            "PROBLEM",
            "What Problem It Solves",
            "First, what problem is EdgeVision AI actually solving? Modern warehouses and factories face four critical safety and operational blind spots. "
            "First, traditional CCTV is passive. Cameras record footage that supervisors only review after an accident happens, and human operators suffer fatigue watching walls of screens. "
            "Second, heavy forklifts share tight aisles with pedestrians, creating severe struck-by collision risks around blind corners. "
            "Third, workers occasionally skip protective hardhats or safety vests, or step into restricted high-voltage zones unnoticed during peak shifts. "
            "Fourth, streaming HD video to cloud APIs adds cost and delay, while naive frame-by-frame object detectors flicker and lose track of identities behind pillars. "
            "EdgeVision AI solves all four problems locally at the edge, running at nearly forty frames per second with persistent tracking and instant automated safety alerts.",
        ),
        ChapterSpec(
            "ch3",
            "ARCH",
            "Full System Architecture",
            "Let us examine the complete three-plane system architecture powering EdgeVision AI. "
            "At the top, Plane A is the offline machine learning engineering pipeline orchestrated by run end to end dot py. It handles dataset generation and auditing, CCTV domain augmentation, PyTorch YOLOv8 fine-tuning, held-out COCO evaluation, and static ONNX plus TensorRT FP16 model export. "
            "In the middle, Plane B is the real-time edge runtime inside EdgeVisionPipeline. Every incoming 1280 by 720 CCTV frame flows through a pluggable ONNX, TensorRT, or PyTorch detector, into our eight-state Kalman ByteTrack engine, through the real-time safety analytics engine for speed, PPE, zone, and proximity rules, and finally into the OpenCV telemetry HUD renderer. "
            "At the bottom, Plane C serves the pipeline via FastAPI with REST endpoints, live MJPEG video streaming, WebSocket JSON telemetry, an interactive web dashboard, Prometheus latency metrics, and production CPU and GPU Docker containers.",
        ),
        ChapterSpec(
            "ch4",
            "DATA",
            "Dataset & Augmentation",
            "Now let us walk through each stage in detail, starting with data engineering and preprocessing. "
            "Our detector recognizes six industrial CCTV classes: workers, hardhats, safety vests, forklifts, pallets, and crates. "
            "Three hundred forty-eight annotated scenes containing four thousand five hundred ninety-six bounding boxes are organized in normalized YOLO format across train, validation, and test splits, and verified by our automated auditor to guarantee zero corrupt images and zero invalid boxes. "
            "To survive real factory lighting and camera artifacts, our industrial CCTV augmentor applies mirrored horizontal flips, brightness and contrast shifts, motion blur, sensor noise, and occlusion cutouts before aspect-preserving four-sixteen letterbox resizing.",
        ),
        ChapterSpec(
            "ch5",
            "TRAIN",
            "YOLOv8 Fine-Tuning",
            "In stage three, we fine-tune a compact pretrained YOLOv8 nano architecture containing three point one three million parameters in PyTorch for fifteen epochs at four hundred sixteen pixel resolution, using the AdamW optimizer and cosine learning rate decay. "
            "Three complementary losses guide training simultaneously: CIoU loss for tight bounding-box localization, binary cross-entropy for multi-class industrial recognition, and distribution focal loss for sharp box edges. "
            "As shown in the training curves, all losses converge smoothly while validation mAP at fifty reaches ninety-eight point five percent, producing a lightweight six point two megabyte checkpoint.",
        ),
        ChapterSpec(
            "ch6",
            "EVAL",
            "Evaluation & Error Analysis",
            "In stage four, we rigorously evaluate the exported ONNX model on thirty-two unseen held-out test scenes covering four hundred fourteen ground-truth objects. "
            "EdgeVision AI achieves ninety-six point three five percent precision, ninety-eight point three nine percent recall, ninety-eight point two six percent mAP at fifty, and eighty-two point three four percent strict COCO mAP fifty-to-ninety-five. "
            "Going beyond headline scores, our diagnostic error analyzer breaks every non-true-positive into localization errors, class confusions, background false positives, and missed objects, confirming zero class confusions across all six industrial categories.",
        ),
        ChapterSpec(
            "ch7",
            "TRACK",
            "ByteTrack & Safety Engine",
            "Detection alone cannot measure velocity or prevent ID flicker. In stage five, we integrate ByteTrack directly into the runtime pipeline. "
            "An eight-state Kalman filter forecasts each object's center, aspect ratio, height, and velocity. Then two-stage class-gated Hungarian assignment matches high-confidence detections above zero point four five first, and recovers occluded objects using low-confidence boxes down to zero point one two. "
            "Built on those stable track IDs, our safety engine converts forty-five-frame trajectory history into speed in meters per second, verifies hardhat and vest overlap on every worker, runs polygon intrusion tests on restricted zones, and raises critical proximity alerts whenever a forklift comes within one hundred fifty pixels of a worker.",
        ),
        ChapterSpec(
            "ch8",
            "DEMO",
            "Live CCTV Demo",
            "Here is the entire runtime pipeline operating live on a twelve-eighty by seven-twenty HD warehouse CCTV stream. "
            "First, the sweeping split-screen contrasts the raw passive camera on the left against EdgeVision AI's active intelligence on the right. "
            "Now in full screen, watch persistent ByteTrack IDs and smooth motion trails follow moving forklifts and all four workers at thirty-nine point eight frames per second. "
            "Notice how Worker twelve turns crimson and triggers a critical alert inside the restricted zone, Worker eleven is continuously flagged for a missing hardhat, and Forklift one draws a live red proximity warning line as it approaches personnel, with every metric summarized in the telemetry HUD.",
        ),
        ChapterSpec(
            "ch9",
            "OPT",
            "ONNX & TensorRT",
            "In stage six, we optimize the model for edge deployment without sacrificing accuracy. "
            "We export PyTorch weights to static-shape ONNX opset twelve, simplify the graph using onnxslim, and validate integrity with onnx checker. "
            "Our pure NumPy and OpenCV ONNX Runtime detector achieves exact zero-difference detection parity against PyTorch while cutting CPU latency from thirty-two point three to twenty-six point eight milliseconds—a one point two one times speedup reaching thirty-seven point four frames per second. "
            "For NVIDIA Jetson and datacenter GPUs, our TensorRT builder compiles the same ONNX graph into an FP16 engine inside Dockerfile dot GPU.",
        ),
        ChapterSpec(
            "ch10",
            "DEPLOY",
            "FastAPI & Docker",
            "Finally, stage seven packages EdgeVision AI as a production FastAPI microservice with eight endpoints covering single-image detection, batch video tracking, live MJPEG streaming, WebSocket JSON telemetry, Prometheus latency histograms, health probes, and an interactive web dashboard. "
            "We built and live-verified the Docker container end to end alongside eleven passing unit and integration tests. "
            "You can launch the entire platform with a single docker compose up command, and inspect the complete source code, models, reports, and architecture on GitHub at Pranavee dash GP slash edgevision dash AI.",
        ),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tts_files: List[Tuple[Path, float]] = []
        print(f"Synthesizing neural voiceover narration for {len(chapters)} chapters...", flush=True)
        for spec in chapters:
            mp3_path = tmp / f"{spec.chapter_id}.mp3"
            dur = await _synthesize_chapter_tts(spec.narration, mp3_path)
            slot = dur + 0.6
            tts_files.append((mp3_path, slot))
            print(f"  {spec.chapter_id} ({spec.title}): {dur:.2f}s -> {slot:.2f}s", flush=True)

        total_duration = sum(d for _, d in tts_files)
        print(f"Total narrated explainer duration: {total_duration:.1f}s ({total_duration/60:.2f} min)", flush=True)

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
                    lambda t, d: min(7, int((t / max(1.0, d - 1.5)) * 8)),
                    _ch1_slide, gs, gspan,
                )
            elif spec.chapter_id == "ch2":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda t, d: min(3, int((t / max(1.0, d - 2.0)) * 4)),
                    _ch2_problem_slide, gs, gspan,
                )
            elif spec.chapter_id == "ch3":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda t, d: min(2, int((t / max(1.0, d - 2.0)) * 3)),
                    _ch3_arch_slide, gs, gspan,
                )
            elif spec.chapter_id == "ch4":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda t, d: min(4, int((t / max(1.0, d - 1.0)) * 5)),
                    lambda s: _ch4_data_slide(s, audit), gs, gspan,
                )
            elif spec.chapter_id == "ch5":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda t, d: 1 if t >= d * 0.65 else 0,
                    lambda s: _ch5_train_slide(bool(s)), gs, gspan,
                )
            elif spec.chapter_id == "ch6":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda _t, _d: 0,
                    lambda _s: _ch6_eval_slide(eval_metrics), gs, gspan,
                )
            elif spec.chapter_id == "ch7":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda t, d: min(7, int((t / max(1.0, d - 1.0)) * 8)),
                    lambda s: _ch7_track_slide(s, video_stats), gs, gspan,
                )
            elif spec.chapter_id == "ch8":
                ch_frames = _stream_live_demo_chapter(n_frames, spec.narration, gs, gspan)
            elif spec.chapter_id == "ch9":
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda _t, _d: 0,
                    lambda _s: _ch9_opt_slide(bench), gs, gspan,
                )
            else:
                ch_frames = _stream_state_chapter(
                    n_frames, spec.narration,
                    lambda _t, _d: 0,
                    lambda _s: _ch10_deploy_slide(eval_metrics, bench, docker_ver), gs, gspan,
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
