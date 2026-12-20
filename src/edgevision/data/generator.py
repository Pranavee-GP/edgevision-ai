"""Synthetic industrial warehouse CCTV dataset & video generator.

Generates realistic multi-class annotated industrial CCTV scenes (YOLO format)
and continuous HD CCTV video streams featuring:
  0: worker
  1: hardhat
  2: safety_vest
  3: forklift
  4: pallet
  5: crate
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import yaml

from edgevision.config import CLASS_NAMES


@dataclass
class Annotation:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    def to_yolo(self, width: int, height: int) -> str:
        cx = np.clip(((self.x1 + self.x2) * 0.5) / width, 0.0, 1.0)
        cy = np.clip(((self.y1 + self.y2) * 0.5) / height, 0.0, 1.0)
        bw = np.clip((self.x2 - self.x1) / width, 1e-4, 1.0)
        bh = np.clip((self.y2 - self.y1) / height, 1e-4, 1.0)
        return f"{self.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def draw_warehouse_background(
    width: int = 1280,
    height: int = 720,
    lighting_shift: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Render an overhead-angled industrial warehouse floor with safety markings."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), (62, 66, 70), dtype=np.uint8)

    # Subtle concrete floor texture
    noise = rng.normal(0, 4.5, (height, width, 1)).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Overhead industrial lighting gradient (brighter in center aisles)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    light = (
        1.0
        + 0.16 * np.exp(-(((xx - width * 0.5) / (width * 0.42)) ** 2 + ((yy - height * 0.55) / (height * 0.45)) ** 2))
        + lighting_shift
    )
    img = np.clip(img.astype(np.float32) * light[..., None], 0, 255).astype(np.uint8)

    # Floor expansion joints / concrete slabs
    slab_color = (50, 53, 57)
    for x in range(80, width, 160):
        cv2.line(img, (x, int(height * 0.12)), (x, height), slab_color, 1)
    for y in range(int(height * 0.15), height, 110):
        cv2.line(img, (0, y), (width, y), slab_color, 1)

    # Top warehouse wall & loading bay racks
    wall_h = int(height * 0.12)
    cv2.rectangle(img, (0, 0), (width, wall_h), (42, 46, 52), -1)
    cv2.line(img, (0, wall_h), (width, wall_h), (85, 92, 100), 3)

    # Industrial storage bays along top wall
    for bay_x in range(360, width - 80, 220):
        cv2.rectangle(img, (bay_x, 12), (bay_x + 170, wall_h - 6), (54, 62, 72), -1)
        cv2.rectangle(img, (bay_x, 12), (bay_x + 170, wall_h - 6), (95, 108, 122), 2)
        for rack_x in range(bay_x + 25, bay_x + 165, 35):
            cv2.line(img, (rack_x, 14), (rack_x, wall_h - 8), (74, 82, 92), 2)

    # Yellow painted forklift traffic lane lines
    lane_y1 = int(height * 0.52)
    lane_y2 = int(height * 0.80)
    cv2.line(img, (0, lane_y1), (width, lane_y1), (45, 195, 235), 4)
    cv2.line(img, (0, lane_y2), (width, lane_y2), (45, 195, 235), 4)
    # Dashed center aisle line
    center_y = (lane_y1 + lane_y2) // 2
    for x in range(20, width, 70):
        cv2.line(img, (x, center_y), (min(x + 36, width), center_y), (55, 180, 215), 2)

    # Pedestrian crosswalk on the right side
    cross_x1 = int(width * 0.66)
    cross_x2 = int(width * 0.74)
    for y in range(lane_y1 + 14, lane_y2 - 10, 24):
        cv2.rectangle(img, (cross_x1, y), (cross_x2, y + 12), (175, 182, 188), -1)

    # Restricted High-Voltage / Robotic Zone (top-left floor area)
    rz_x1, rz_y1 = int(width * 0.02), int(height * 0.14)
    rz_x2, rz_y2 = int(width * 0.27), int(height * 0.50)
    overlay = img.copy()
    cv2.rectangle(overlay, (rz_x1, rz_y1), (rz_x2, rz_y2), (35, 35, 120), -1)
    cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
    # Hazard diagonal hatching along border
    cv2.rectangle(img, (rz_x1, rz_y1), (rz_x2, rz_y2), (40, 195, 245), 3)
    cv2.putText(
        img,
        "RESTRICTED ZONE",
        (rz_x1 + 12, rz_y1 + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (70, 210, 250),
        2,
        cv2.LINE_AA,
    )

    # Storage staging grid (top-center/right)
    st_x1, st_y1 = int(width * 0.34), int(height * 0.16)
    st_x2, st_y2 = int(width * 0.96), int(height * 0.46)
    cv2.rectangle(img, (st_x1, st_y1), (st_x2, st_y2), (90, 120, 95), 2)
    cv2.putText(
        img,
        "STAGING BAY B",
        (st_x1 + 12, st_y1 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (135, 165, 140),
        1,
        cv2.LINE_AA,
    )

    return img


def draw_pallet(
    img: np.ndarray, cx: float, cy: float, scale: float = 1.0
) -> List[Annotation]:
    """Draw a wooden Euro-pallet and return its bounding box annotation."""
    w = int(92 * scale)
    h = int(60 * scale)
    x1, y1 = int(cx - w / 2), int(cy - h / 2)
    x2, y2 = x1 + w, y1 + h

    # Floor shadow
    cv2.rectangle(img, (x1 + 5, y1 + 6), (x2 + 5, y2 + 6), (34, 37, 40), -1)
    # Pallet base frame
    cv2.rectangle(img, (x1, y1), (x2, y2), (58, 102, 146), -1)
    # Horizontal timber slats
    slat_count = 5
    for i in range(slat_count):
        sy1 = y1 + int(i * (h / slat_count)) + 2
        sy2 = y1 + int((i + 1) * (h / slat_count)) - 2
        cv2.rectangle(img, (x1 + 2, sy1), (x2 - 2, sy2), (82, 134, 184), -1)
        cv2.rectangle(img, (x1 + 2, sy1), (x2 - 2, sy2), (50, 88, 126), 1)
    # Corner support blocks & nails
    for bx in (x1 + 4, int(cx - 5), x2 - 12):
        for by in (y1 + 4, y2 - 10):
            cv2.rectangle(img, (bx, by), (bx + 8, by + 6), (48, 82, 118), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (42, 72, 104), 2)

    return [Annotation(class_id=4, x1=x1, y1=y1, x2=x2, y2=y2)]


def draw_crate(
    img: np.ndarray, cx: float, cy: float, scale: float = 1.0, tint: int = 0
) -> List[Annotation]:
    """Draw an industrial shipping crate with reinforced edges and label."""
    w = int(68 * scale)
    h = int(58 * scale)
    x1, y1 = int(cx - w / 2), int(cy - h / 2)
    x2, y2 = x1 + w, y1 + h

    # Shadow
    cv2.rectangle(img, (x1 + 6, y1 + 6), (x2 + 6, y2 + 6), (32, 35, 38), -1)
    # Main crate body (cardboard/wood crate tone)
    base = (min(255, 108 + tint), min(255, 148 + tint), min(255, 186 + tint))
    border = (70, 98, 130)
    cv2.rectangle(img, (x1, y1), (x2, y2), base, -1)
    # Inner bevel and diagonal wood bracing
    pad = max(4, int(6 * scale))
    cv2.rectangle(img, (x1 + pad, y1 + pad), (x2 - pad, y2 - pad), (92, 130, 168), -1)
    cv2.line(img, (x1 + pad, y1 + pad), (x2 - pad, y2 - pad), border, max(1, int(2 * scale)))
    cv2.line(img, (x1 + pad, y2 - pad), (x2 - pad, y1 + pad), border, max(1, int(2 * scale)))
    # Shipping barcode label
    lx1, ly1 = x1 + pad + 4, y1 + pad + 4
    lx2, ly2 = lx1 + int(22 * scale), ly1 + int(12 * scale)
    cv2.rectangle(img, (lx1, ly1), (lx2, ly2), (235, 238, 240), -1)
    cv2.line(img, (lx1 + 3, ly1 + 5), (lx2 - 3, ly1 + 5), (40, 40, 40), 1)
    cv2.line(img, (lx1 + 3, ly1 + 8), (lx2 - 6, ly1 + 8), (40, 40, 40), 1)
    cv2.rectangle(img, (x1, y1), (x2, y2), border, 2)

    return [Annotation(class_id=5, x1=x1, y1=y1, x2=x2, y2=y2)]


def draw_forklift(
    img: np.ndarray,
    cx: float,
    cy: float,
    facing: int = 1,
    scale: float = 1.0,
    beacon_on: bool = True,
) -> List[Annotation]:
    """Draw a distinctive industrial forklift facing right (+1) or left (-1)."""
    total_w = int(170 * scale)
    total_h = int(98 * scale)
    x1 = int(cx - total_w / 2)
    y1 = int(cy - total_h / 2)
    x2 = x1 + total_w
    y2 = y1 + total_h

    # Ground shadow
    cv2.ellipse(
        img,
        (int(cx + 4), int(y2 - 2)),
        (int(total_w * 0.44), int(12 * scale)),
        0,
        0,
        360,
        (28, 30, 34),
        -1,
    )

    body_w = int(total_w * 0.64)
    fork_w = int(total_w * 0.34)
    if facing >= 0:
        bx1, bx2 = x1, x1 + body_w
        mast_x = bx2
        fx1, fx2 = mast_x, x2
    else:
        bx1, bx2 = x2 - body_w, x2
        mast_x = bx1
        fx1, fx2 = x1, mast_x

    # Heavy steel forks (two prongs)
    fork_y1 = y2 - int(22 * scale)
    fork_y2 = y2 - int(11 * scale)
    cv2.rectangle(img, (fx1, fork_y1), (fx2, fork_y1 + int(5 * scale)), (65, 70, 76), -1)
    cv2.rectangle(img, (fx1, fork_y2), (fx2, fork_y2 + int(5 * scale)), (45, 50, 56), -1)

    # Vertical hydraulic mast
    mast_half = max(3, int(5 * scale))
    cv2.rectangle(img, (mast_x - mast_half, y1 + int(6 * scale)), (mast_x + mast_half, y2 - int(6 * scale)), (40, 44, 50), -1)
    cv2.rectangle(img, (mast_x - mast_half, y1 + int(6 * scale)), (mast_x + mast_half, y2 - int(6 * scale)), (110, 118, 126), 1)

    # Main counterweight chassis (industrial safety yellow-orange + red stripe)
    chassis_y1 = y1 + int(total_h * 0.44)
    chassis_y2 = y2 - int(14 * scale)
    cv2.rectangle(img, (bx1, chassis_y1), (bx2, chassis_y2), (25, 168, 245), -1)
    cv2.rectangle(img, (bx1, chassis_y1), (bx2, chassis_y2), (18, 110, 175), 2)
    # Red counterweight accent stripe
    cv2.rectangle(
        img,
        (bx1 + 3, chassis_y1 + int(10 * scale)),
        (bx2 - 3, chassis_y1 + int(20 * scale)),
        (36, 48, 215),
        -1,
    )

    # Overhead ROPS roll-cage & operator cab
    cab_x1 = bx1 + int(body_w * 0.18)
    cab_x2 = bx2 - int(body_w * 0.14)
    cab_y1 = y1 + int(8 * scale)
    cv2.rectangle(img, (cab_x1, cab_y1), (cab_x2, chassis_y1), (42, 46, 52), 3)
    # Cab interior seat + operator silhouette
    cv2.rectangle(
        img,
        (cab_x1 + int(8 * scale), cab_y1 + int(10 * scale)),
        (cab_x2 - int(8 * scale), chassis_y1 - 2),
        (58, 62, 68),
        -1,
    )
    # Flashing amber safety beacon on roof
    beacon_x = (cab_x1 + cab_x2) // 2
    beacon_color = (20, 215, 255) if beacon_on else (35, 110, 145)
    cv2.circle(img, (beacon_x, cab_y1 - int(3 * scale)), max(3, int(5 * scale)), beacon_color, -1)

    # Heavy rubber tires
    tire_r = max(7, int(13 * scale))
    tire_y = y2 - tire_r
    for tx in (bx1 + int(body_w * 0.22), bx2 - int(body_w * 0.20)):
        cv2.circle(img, (tx, tire_y), tire_r, (26, 28, 30), -1)
        cv2.circle(img, (tx, tire_y), max(3, int(tire_r * 0.45)), (135, 142, 150), -1)

    return [Annotation(class_id=3, x1=x1, y1=y1, x2=x2, y2=y2)]


def draw_worker(
    img: np.ndarray,
    cx: float,
    cy: float,
    scale: float = 1.0,
    has_hardhat: bool = True,
    has_vest: bool = True,
    stride_phase: float = 0.0,
) -> List[Annotation]:
    """Draw an industrial worker with optional hardhat and high-vis safety vest."""
    anns: List[Annotation] = []
    w = int(48 * scale)
    h = int(104 * scale)
    x1 = int(cx - w / 2)
    y1 = int(cy - h / 2)
    x2 = x1 + w
    y2 = y1 + h

    # Ground shadow
    cv2.ellipse(
        img,
        (int(cx + 2), y2),
        (int(w * 0.42), int(8 * scale)),
        0,
        0,
        360,
        (30, 32, 36),
        -1,
    )

    # Animated walking legs (dark navy work pants)
    leg_offset = int(math.sin(stride_phase) * 6 * scale)
    hip_y = y1 + int(h * 0.60)
    leg_w = max(5, int(10 * scale))
    cv2.rectangle(
        img,
        (int(cx - leg_w - 2), hip_y),
        (int(cx - 2), y2 - 2 + leg_offset // 2),
        (68, 52, 42),
        -1,
    )
    cv2.rectangle(
        img,
        (int(cx + 2), hip_y),
        (int(cx + leg_w + 2), y2 - 2 - leg_offset // 2),
        (60, 46, 38),
        -1,
    )
    # Work boots
    cv2.rectangle(img, (int(cx - leg_w - 3), y2 - int(7 * scale)), (int(cx - 1), y2), (30, 32, 35), -1)
    cv2.rectangle(img, (int(cx + 1), y2 - int(7 * scale)), (int(cx + leg_w + 3), y2), (30, 32, 35), -1)

    # Torso & arms
    torso_x1 = int(cx - w * 0.36)
    torso_x2 = int(cx + w * 0.36)
    torso_y1 = y1 + int(h * 0.25)
    torso_y2 = hip_y + int(4 * scale)
    # Base work shirt / arms
    cv2.rectangle(
        img,
        (x1 + int(2 * scale), torso_y1 + int(2 * scale)),
        (x2 - int(2 * scale), torso_y2 - int(4 * scale)),
        (95, 84, 72),
        -1,
    )

    if has_vest:
        # High-visibility fluorescent safety vest with reflective silver bands
        cv2.rectangle(img, (torso_x1, torso_y1), (torso_x2, torso_y2), (18, 128, 255), -1)
        # Reflective horizontal & vertical bands
        band_y1 = torso_y1 + int((torso_y2 - torso_y1) * 0.52)
        band_y2 = torso_y1 + int((torso_y2 - torso_y1) * 0.78)
        cv2.rectangle(img, (torso_x1, band_y1), (torso_x2, band_y1 + max(2, int(4 * scale))), (215, 225, 232), -1)
        cv2.rectangle(img, (torso_x1, band_y2), (torso_x2, band_y2 + max(2, int(4 * scale))), (215, 225, 232), -1)
        cv2.rectangle(img, (torso_x1, torso_y1), (torso_x2, torso_y2), (12, 85, 195), 1)
        anns.append(Annotation(class_id=2, x1=torso_x1, y1=torso_y1, x2=torso_x2, y2=torso_y2))

    # Head
    head_r = max(7, int(12 * scale))
    head_cy = y1 + int(h * 0.15)
    cv2.circle(img, (int(cx), head_cy), head_r, (148, 178, 212), -1)

    if has_hardhat:
        # Bright safety yellow hardhat dome + brim
        hh_x1 = int(cx - head_r * 1.25)
        hh_y1 = int(head_cy - head_r * 1.25)
        hh_x2 = int(cx + head_r * 1.25)
        hh_y2 = int(head_cy + head_r * 0.25)
        cv2.ellipse(
            img,
            (int(cx), head_cy - int(2 * scale)),
            (int(head_r * 1.15), int(head_r * 1.05)),
            0,
            180,
            360,
            (0, 228, 255),
            -1,
        )
        cv2.rectangle(
            img,
            (hh_x1, head_cy - int(3 * scale)),
            (hh_x2, head_cy + int(2 * scale)),
            (0, 200, 235),
            -1,
        )
        cv2.ellipse(
            img,
            (int(cx), head_cy - int(2 * scale)),
            (int(head_r * 1.15), int(head_r * 1.05)),
            0,
            180,
            360,
            (0, 155, 185),
            1,
        )
        anns.append(Annotation(class_id=1, x1=hh_x1, y1=hh_y1, x2=hh_x2, y2=hh_y2))

    # Full worker bounding box
    anns.insert(0, Annotation(class_id=0, x1=x1, y1=y1, x2=x2, y2=y2))
    return anns


def apply_cctv_camera_effects(
    img: np.ndarray,
    frame_idx: int = 0,
    add_hud: bool = False,
    noise_std: float = 3.0,
) -> np.ndarray:
    """Apply subtle industrial CCTV sensor characteristics (vignette, grain, optional HUD)."""
    out = img.astype(np.float32)
    h, w = out.shape[:2]

    # Mild sensor grain
    if noise_std > 0:
        rng = np.random.default_rng(1000 + frame_idx)
        out += rng.normal(0, noise_std, out.shape).astype(np.float32)

    # Mild radial lens vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = ((xx - w / 2) / (w * 0.72)) ** 2 + ((yy - h / 2) / (h * 0.72)) ** 2
    vignette = np.clip(1.0 - 0.14 * dist, 0.78, 1.0)
    out *= vignette[..., None]

    result = np.clip(out, 0, 255).astype(np.uint8)

    if add_hud:
        sec = frame_idx // 30
        ms = int((frame_idx % 30) * (1000 / 30))
        ts = f"2026-12-20 09:14:{sec:02d}.{ms:03d}"
        cv2.putText(
            result,
            f"CAM-04 | WAREHOUSE BAY B | {ts}",
            (18, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (215, 225, 232),
            1,
            cv2.LINE_AA,
        )
        # Blinking REC indicator
        if (frame_idx // 15) % 2 == 0:
            cv2.circle(result, (w - 86, 22), 6, (40, 40, 235), -1)
        cv2.putText(
            result,
            "REC",
            (w - 72, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (210, 215, 220),
            1,
            cv2.LINE_AA,
        )

    return result


def _is_overlapping(
    box: Tuple[float, float, float, float],
    existing: Sequence[Tuple[float, float, float, float]],
    max_iou: float = 0.18,
) -> bool:
    for ex in existing:
        ix1 = max(box[0], ex[0])
        iy1 = max(box[1], ex[1])
        ix2 = min(box[2], ex[2])
        iy2 = min(box[3], ex[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            continue
        a1 = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        a2 = max(1.0, (ex[2] - ex[0]) * (ex[3] - ex[1]))
        if inter / (a1 + a2 - inter) > max_iou:
            return True
    return False


def generate_annotated_frame(
    width: int = 640,
    height: int = 416,
    seed: int = 0,
) -> Tuple[np.ndarray, List[Annotation]]:
    """Generate a single randomized industrial CCTV image with ground-truth YOLO boxes."""
    py_rng = random.Random(seed)
    scale_base = width / 1280.0
    lighting = py_rng.uniform(-0.14, 0.14)
    img = draw_warehouse_background(width=width, height=height, lighting_shift=lighting, seed=seed)

    occupied: List[Tuple[float, float, float, float]] = []
    anns: List[Annotation] = []

    def try_place(draw_fn, w_est: float, h_est: float, y_min: float, y_max: float, **kwargs):
        for _ in range(25):
            cx = py_rng.uniform(w_est * 0.65, width - w_est * 0.65)
            cy = py_rng.uniform(y_min, y_max)
            cand = (cx - w_est / 2, cy - h_est / 2, cx + w_est / 2, cy + h_est / 2)
            if not _is_overlapping(cand, occupied):
                occupied.append(cand)
                anns.extend(draw_fn(img, cx, cy, **kwargs))
                return

    # Place pallets (1-3)
    for _ in range(py_rng.randint(1, 3)):
        sc = scale_base * py_rng.uniform(0.85, 1.25)
        try_place(draw_pallet, 96 * sc, 64 * sc, height * 0.22, height * 0.86, scale=sc)

    # Place crates (1-3)
    for _ in range(py_rng.randint(1, 3)):
        sc = scale_base * py_rng.uniform(0.85, 1.25)
        try_place(
            draw_crate,
            72 * sc,
            62 * sc,
            height * 0.22,
            height * 0.86,
            scale=sc,
            tint=py_rng.randint(-14, 14),
        )

    # Place forklifts (1-2)
    for _ in range(py_rng.randint(1, 2)):
        sc = scale_base * py_rng.uniform(0.85, 1.18)
        try_place(
            draw_forklift,
            175 * sc,
            102 * sc,
            height * 0.30,
            height * 0.84,
            facing=py_rng.choice([-1, 1]),
            scale=sc,
            beacon_on=py_rng.choice([True, False]),
        )

    # Place workers (2-4), some with full PPE and some missing hardhat/vest
    for _ in range(py_rng.randint(2, 4)):
        sc = scale_base * py_rng.uniform(0.88, 1.22)
        try_place(
            draw_worker,
            52 * sc,
            108 * sc,
            height * 0.24,
            height * 0.85,
            scale=sc,
            has_hardhat=py_rng.random() < 0.78,
            has_vest=py_rng.random() < 0.80,
            stride_phase=py_rng.uniform(0, 6.28),
        )

    img = apply_cctv_camera_effects(img, frame_idx=seed, add_hud=False, noise_std=py_rng.uniform(1.5, 4.5))
    return img, anns


def generate_dataset(
    output_dir: Path,
    train_count: int = 180,
    val_count: int = 45,
    test_count: int = 35,
    width: int = 640,
    height: int = 416,
    base_seed: int = 2026,
) -> Path:
    """Create a complete YOLO-format industrial CCTV dataset with train/val/test splits."""
    output_dir = Path(output_dir)
    splits = {"train": train_count, "val": val_count, "test": test_count}
    seed_cursor = base_seed

    for split, count in splits.items():
        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            img, anns = generate_annotated_frame(width=width, height=height, seed=seed_cursor)
            seed_cursor += 1
            stem = f"{split}_{idx:04d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            with open(lbl_dir / f"{stem}.txt", "w", encoding="utf-8") as f:
                for ann in anns:
                    f.write(ann.to_yolo(width, height) + "\n")

    dataset_yaml = output_dir / "dataset.yaml"
    yaml_content = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    with open(dataset_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_content, f, sort_keys=False)

    return dataset_yaml


def generate_demo_cctv_video(
    output_path: Path,
    num_frames: int = 450,
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Generate a continuous 1280x720 HD industrial CCTV video with dynamic events.

    Events engineered for real-time tracking & safety analytics demonstrations:
    - Forklift #1 moving left-to-right along main aisle carrying a pallet.
    - Forklift #2 moving right-to-left along lower aisle.
    - Worker #1 (full PPE) crossing pedestrian crosswalk near Forklift #1 (triggers proximity alert).
    - Worker #2 (missing hardhat) walking across staging bay (triggers PPE alert).
    - Worker #3 (full PPE) briefly entering the top-left RESTRICTED ZONE (triggers zone intrusion alert).
    - Static staged pallets and crates in Bay B.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    base_bg = draw_warehouse_background(width=width, height=height, lighting_shift=0.0, seed=777)

    # Static bay cargo
    static_pallets = [(540, 215, 0.96), (760, 220, 0.98), (1085, 235, 1.0)]
    static_crates = [(640, 215, 0.98, 6), (865, 222, 1.0, -6), (980, 225, 0.95, 10), (1160, 315, 1.0, 0)]

    for f in range(num_frames):
        frame = base_bg.copy()
        t = f / float(fps)

        # Static pallets & crates
        for px, py, sc in static_pallets:
            draw_pallet(frame, px, py, scale=sc)
        for cx, cy, sc, tint in static_crates:
            draw_crate(frame, cx, cy, scale=sc, tint=tint)

        # Forklift 1: travels left -> right -> left in upper traffic lane
        fl1_phase = (t * 0.085) % 2.0
        fl1_dir = 1 if fl1_phase < 1.0 else -1
        fl1_u = fl1_phase if fl1_phase < 1.0 else 2.0 - fl1_phase
        fl1_x = 135 + fl1_u * (width - 270)
        fl1_y = 435
        draw_forklift(frame, fl1_x, fl1_y, facing=fl1_dir, scale=1.0, beacon_on=(f // 10) % 2 == 0)

        # Forklift 2: travels right -> left -> right in lower lane
        fl2_phase = (t * 0.072 + 0.35) % 2.0
        fl2_dir = -1 if fl2_phase < 1.0 else 1
        fl2_u = 1.0 - fl2_phase if fl2_phase < 1.0 else fl2_phase - 1.0
        fl2_x = 155 + fl2_u * (width - 310)
        fl2_y = 552
        draw_forklift(frame, fl2_x, fl2_y, facing=fl2_dir, scale=1.02, beacon_on=(f // 8) % 2 == 0)

        # Worker 1 (full PPE): walks down crosswalk toward main forklift lane & back
        w1_cycle = 0.5 - 0.5 * math.cos(t * 0.55)
        w1_x = 895 + 14 * math.sin(t * 0.9)
        w1_y = 295 + w1_cycle * 310
        draw_worker(frame, w1_x, w1_y, scale=1.0, has_hardhat=True, has_vest=True, stride_phase=t * 7.5)

        # Worker 2 (missing hardhat -> triggers PPE compliance warning): inspects staging bay
        w2_u = 0.5 - 0.5 * math.cos(t * 0.42 + 0.6)
        w2_x = 460 + w2_u * 340
        w2_y = 325 + 18 * math.sin(t * 0.8)
        draw_worker(frame, w2_x, w2_y, scale=0.98, has_hardhat=False, has_vest=True, stride_phase=t * 6.2)

        # Worker 3 (full PPE): patrols left corridor & enters RESTRICTED ZONE around t=4..10s
        w3_u = 0.5 - 0.5 * math.cos(t * 0.48)
        w3_x = 390 - w3_u * 235
        w3_y = 310 - w3_u * 75
        draw_worker(frame, w3_x, w3_y, scale=0.98, has_hardhat=True, has_vest=True, stride_phase=t * 6.8)

        # Worker 4 (full PPE): patrols lower foreground aisle
        w4_u = (t * 0.065) % 2.0
        w4_x = 240 + (w4_u if w4_u < 1.0 else 2.0 - w4_u) * 760
        w4_y = 635
        draw_worker(frame, w4_x, w4_y, scale=1.05, has_hardhat=True, has_vest=True, stride_phase=t * 7.0)

        frame = apply_cctv_camera_effects(frame, frame_idx=f, add_hud=True, noise_std=2.4)
        writer.write(frame)

    writer.release()
    return output_path
