#!/usr/bin/env python3
"""Generates a crisp dark-studio iPhone 16 Pro performance progression chart for README.md."""

from __future__ import annotations
import os
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 680
BG = (15, 18, 24)
CARD = (23, 27, 36)
BORDER = (46, 54, 70)
TEXT = (238, 242, 248)
MUTED = (148, 160, 180)
GRID = (36, 42, 56)

GOLD = (228, 192, 135)
GOLD_DIM = (152, 122, 78)
TEAL = (110, 231, 216)
CORAL = (235, 118, 112)
BLUE = (116, 178, 245)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main() -> None:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(28, bold=True)
    f_sub = load_font(16)
    f_lbl = load_font(15, bold=True)
    f_val = load_font(15, bold=True)
    f_small = load_font(13)

    # Outer card
    draw.rounded_rectangle([24, 24, W - 24, H - 24], radius=18, fill=CARD, outline=BORDER, width=2)

    draw.text((54, 48), "iPhone 16 Pro (Safari WebGPU) — Optimization Progression", fill=TEXT, font=f_title)
    draw.text(
        (54, 86),
        "Per-frame inference latency (ms, lower is faster) · Cold peak vs. 60s sustained after iOS 20s CLPC clock clamp",
        fill=MUTED,
        font=f_sub,
    )

    # Legend
    lx = 54
    ly = 122
    for col, label in [
        (GOLD, "GNM HQ Cold Peak (0–20s)"),
        (GOLD_DIM, "GNM HQ Sustained (20–60s)"),
        (TEAL, "MediaPipe Turbo 60 (0–60s, zero drop)"),
    ]:
        draw.rounded_rectangle([lx, ly, lx + 16, ly + 16], radius=4, fill=col)
        draw.text((lx + 24, ly - 1), label, fill=TEXT, font=f_small)
        lx += 270 if "Turbo" not in label else 320

    # Data rows: (label, cold_ms, sustained_ms, note, is_turbo)
    rows = [
        ("1. ORT CPU WASM (FP32)", 185.0, 190.0, "~5 FPS · 128-bit SIMD floor", False),
        ("2. ORT WebGPU FP16", 31.2, 118.0, "30 -> 8 FPS · 209 ops + crash fixes", False),
        ("3. Pure WGSL v1", 22.0, 79.0, "30 -> 12 FPS · 1-pass zero-WASM", False),
        ("4. Pure WGSL v4 + WebGPU 3D", 20.6, 75.0, "30 -> 13 FPS · Zero-WebGL, MHA tuned", False),
        ("5. Pure WGSL v5 (Fused)", 15.5, 63.8, "30 -> 15 FPS · -19 MB, sigma=0.0040", False),
        ("6. MediaPipe Turbo 60", 8.17, 8.08, "50–60 FPS · 0% drop over 60s soak!", True),
    ]

    chart_x = 340
    chart_w = 520
    max_ms = 200.0
    top_y = 172
    row_h = 74

    # Vertical grid lines + 30/60 FPS reference lines
    for ms_tick in (0, 16.7, 33.3, 50, 100, 150, 200):
        gx = int(chart_x + (ms_tick / max_ms) * chart_w)
        is_ref = ms_tick in (16.7, 33.3)
        line_col = (72, 112, 108) if ms_tick == 16.7 else (105, 92, 66) if ms_tick == 33.3 else GRID
        draw.line([(gx, top_y - 10), (gx, top_y + len(rows) * row_h - 14)], fill=line_col, width=2 if is_ref else 1)
        lbl = "60fps" if ms_tick == 16.7 else "30fps" if ms_tick == 33.3 else f"{int(ms_tick)}ms"
        lbl_col = TEAL if ms_tick == 16.7 else GOLD if ms_tick == 33.3 else MUTED
        if ms_tick == 50:
            # Skip 50ms text label to avoid crowding 30fps
            continue
        draw.text((gx - 18, top_y + len(rows) * row_h - 6), lbl, fill=lbl_col, font=f_small)

    for i, (name, cold, sust, note, is_turbo) in enumerate(rows):
        ry = top_y + i * row_h
        draw.text((50, ry + 6), name, fill=TEXT, font=f_lbl)
        draw.text((50, ry + 28), note, fill=MUTED, font=f_small)

        # Bar 1: Cold
        w1 = max(6, int((min(cold, max_ms) / max_ms) * chart_w))
        c1 = TEAL if is_turbo else GOLD
        draw.rounded_rectangle([chart_x, ry + 4, chart_x + w1, ry + 24], radius=5, fill=c1)
        draw.text((chart_x + w1 + 10, ry + 5), f"{cold:.1f} ms", fill=c1, font=f_val)

        # Bar 2: Sustained
        w2 = max(6, int((min(sust, max_ms) / max_ms) * chart_w))
        c2 = BLUE if is_turbo else GOLD_DIM
        draw.rounded_rectangle([chart_x, ry + 29, chart_x + w2, ry + 47], radius=5, fill=c2)
        draw.text((chart_x + w2 + 10, ry + 29), f"{sust:.1f} ms", fill=TEXT if is_turbo else MUTED, font=f_small)

    # Right-side callout badges
    bx = 985
    draw.rounded_rectangle([bx, 178, W - 46, 348], radius=12, fill=(30, 36, 48), outline=BORDER, width=1)
    draw.text((bx + 18, 194), "GNM HQ (68+Tongue)", fill=GOLD, font=f_lbl)
    draw.text((bx + 18, 220), "9.24 GFLOPs · 448×448", fill=MUTED, font=f_small)
    draw.text((bx + 18, 246), "15.5 ms", fill=TEXT, font=load_font(26, bold=True))
    draw.text((bx + 18, 282), "Pure Metal GPU (cold)", fill=MUTED, font=f_small)
    draw.text((bx + 18, 306), "130 WGSL ops · 0 WASM", fill=GOLD, font=f_small)

    draw.rounded_rectangle([bx, 370, W - 46, 554], radius=12, fill=(22, 42, 44), outline=(58, 128, 122), width=1)
    draw.text((bx + 18, 386), "MediaPipe Turbo 60", fill=TEAL, font=f_lbl)
    draw.text((bx + 18, 412), "0.15 GFLOPs · 256×256", fill=MUTED, font=f_small)
    draw.text((bx + 18, 438), "8.1 ms", fill=TEXT, font=load_font(26, bold=True))
    draw.text((bx + 18, 474), "60s soak: 3,006 frames", fill=MUTED, font=f_small)
    draw.text((bx + 18, 498), "Zero thermal slowdown", fill=TEAL, font=f_small)
    draw.text((bx + 18, 520), "60 Hz WebGPU Avatar", fill=TEXT, font=f_small)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "images")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "iphone16pro_benchmarks.png")
    img.save(out_path, optimize=True)
    print(f"Saved chart -> {out_path}")


if __name__ == "__main__":
    main()
