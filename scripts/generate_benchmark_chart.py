#!/usr/bin/env python3
"""Generates the benchmark charts used in docs/.

    python scripts/generate_benchmark_chart.py [--out DIR]

Writes:
  - iphone16pro_benchmarks.png       (numbers from docs/web-architecture.md)
  - rtx3050_tensorrt_benchmarks.png  (numbers from docs/tensorrt-optimization.md)

This script measures nothing: it draws the values recorded in those tables. When a benchmark
changes, update the docs table and the data below together.
Requires Pillow. Drawn at 2x and downsampled for clean edges.
"""

from __future__ import annotations

import argparse
import os
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

W, H = 1360, 760
SCALE = 2

BG = "#FFFFFF"
HEADLINE = "#111827"
BODY = "#374151"
MUTED = "#6B7280"
HAIRLINE = "#E5E7EB"
AXIS = "#D1D5DB"
GUIDE = "#9CA3AF"
BASELINE = "#D1D5DB"
INTERMEDIATE = "#9CA3AF"
FOCUS = "#1D4ED8"
WARN = "#C2410C"

LEFT, RIGHT = 64, 1296
CALLOUT_X = 976

# (threshold ms, label)
FPS_GUIDES = [(1000 / 60, "60 FPS"), (1000 / 30, "30 FPS")]

FONT_FILES = {
    False: [
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    True: [
        "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
}


@lru_cache(maxsize=None)
def load_font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    for path in FONT_FILES[bold]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size * SCALE)
    raise SystemExit("No supported font found (need Arial, Liberation Sans or DejaVu Sans).")


class Canvas:
    """Thin wrapper that takes 1x coordinates and draws at SCALE."""

    def __init__(self) -> None:
        self.img = Image.new("RGB", (W * SCALE, H * SCALE), BG)
        self.draw = ImageDraw.Draw(self.img)

    def rect(self, x0, y0, x1, y1, fill, radius=0, corners=None) -> None:
        box = [round(v * SCALE) for v in (x0, y0, x1, y1)]
        box[2] -= 1
        box[3] -= 1
        self.draw.rounded_rectangle(box, radius=radius * SCALE, fill=fill, corners=corners)

    def hline(self, x0, x1, y, fill=HAIRLINE, width=1) -> None:
        self.rect(x0, y - width / 2, x1, y + width / 2, fill)

    def vline(self, x, y0, y1, fill, width=1) -> None:
        self.rect(x - width / 2, y0, x + width / 2, y1, fill)

    def dashed_vline(self, x, y0, y1, fill=GUIDE, dash=5, gap=5) -> None:
        y = y0
        while y < y1:
            self.vline(x, y, min(y + dash, y1), fill)
            y += dash + gap

    def dot(self, x, y, r, color, hollow=False) -> None:
        def circle(radius, fill):
            self.draw.ellipse([(x - radius) * SCALE, (y - radius) * SCALE,
                               (x + radius) * SCALE, (y + radius) * SCALE], fill=fill)

        circle(r + 2, BG)  # surface ring separates overlapping marks
        circle(r, color)
        if hollow:
            circle(r - 3, BG)

    def text_width(self, s, size, bold=False) -> float:
        return self.draw.textlength(s, font=load_font(size, bold)) / SCALE

    def text(self, x, y, s, size, color, bold=False, align="l", halo=False) -> float:
        """Draws text vertically centred on y. Returns the right edge."""
        width = self.text_width(s, size, bold)
        left = {"l": x, "m": x - width / 2, "r": x - width}[align]
        if halo:  # clears guide lines behind the text
            self.rect(left - 5, y - size * 0.62, left + width + 5, y + size * 0.62, BG)
        self.draw.text((left * SCALE, y * SCALE), s, font=load_font(size, bold), fill=color, anchor="lm")
        return left + width

    def frame(self, title_parts, subtitle, source) -> None:
        for x in (0, W - 1):
            self.rect(x, 0, x + 1, H, HAIRLINE)
        self.rect(0, H - 1, W, H, HAIRLINE)
        self.rect(0, 0, W, 5, FOCUS)
        x = LEFT
        for part, color in title_parts:
            x = self.text(x, 64, part, 32, color, bold=True)
        if x > RIGHT + 4:
            raise ValueError(f"Title overflows the canvas by {x - RIGHT:.0f}px")
        self.text(LEFT, 104, subtitle, 16, MUTED)
        self.hline(LEFT, RIGHT, 706)
        self.text(LEFT, 730, source, 13, MUTED)

    def callout(self, y, heading, lines, color) -> None:
        self.rect(CALLOUT_X, y, CALLOUT_X + 3, y + 34 + 26 * len(lines), color)
        x = CALLOUT_X + 18
        ends = [self.text(x, y + 12, heading, 18, color, bold=True)]
        ends += [self.text(x, y + 44 + 26 * i, line, 14, BODY) for i, line in enumerate(lines)]
        if max(ends) > RIGHT + 4:
            raise ValueError(f"Callout {heading!r} overflows the canvas")

    def save(self, path) -> None:
        self.img.resize((W, H), Image.LANCZOS).save(path, optimize=True)
        print(f"Saved chart -> {path}")


def draw_rtx3050(path: str) -> None:
    # Rows: (stage, detail, latency ms, measured warm FPS)
    sections = [
        {
            "name": "gmr_head",
            "desc": "252×252 direct 3D pose, identity and expression",
            "rows": [
                ("FP16 baseline", "897 MB engine", 26.22, 38.1),
                ("+ FlashAttention", "43 of 43 attention blocks fused", 19.49, 51.3),
                ("+ SmoothQuant INT8", "634 MB engine", 16.48, 60.7),
            ],
            "callout": ("About 60 FPS", [
                "Engine is 29% smaller (897 → 634 MB)",
                "Takes 650 MB of the 4 GB GPU memory",
                "Mean avatar error 0.0058 (FP16: 0.0004)",
            ]),
        },
        {
            "name": "glr_head_large",
            "desc": "448×448 dense 729 landmarks + 66-point tongue",
            "rows": [
                ("FP16 baseline", "759 MB engine", 99.50, 10.0),
                ("+ FlashAttention", "33 of 35 attention blocks fused", 58.97, 17.0),
                ("+ SmoothQuant INT8", "540 MB engine", 45.47, 22.0),
            ],
            "callout": ("Biggest gain, still under 30 FPS", [
                "Engine is 29% smaller (759 → 540 MB)",
                "Takes 608 MB of the 4 GB GPU memory",
                "Mean landmark error: 0.41 → 0.53 px",
            ]),
        },
    ]
    c = Canvas()
    c.frame(
        [("FlashAttention + SmoothQuant INT8 ", HEADLINE), ("cut latency 1.6–2.2×", FOCUS),
         (" on a 4 GB laptop GPU", HEADLINE)],
        "TensorRT 11.5 inference latency per frame (ms, shorter is better)  ·  NVIDIA RTX 3050 Laptop, 4 GB",
        "Source: docs/tensorrt-optimization.md. Warm GPU runs (100 after 20 warmup) with upload and download. Errors are against FP32 TFLite on 14 held-out images.",
    )

    x0, px_per_ms = 320, 3.9
    fps_col, gain_col, table_right = 846, 926, 926
    row_h, bar_h = 62, 28

    for ms, label in FPS_GUIDES:
        c.text(x0 + ms * px_per_ms, 150, label, 12, MUTED, bold=True, align="m")
    c.text(fps_col, 150, "FPS", 12, MUTED, bold=True, align="r")
    c.text(gain_col, 150, "Speedup", 12, MUTED, bold=True, align="r")

    for section, top in zip(sections, (182, 446)):
        end = c.text(LEFT, top, section["name"], 15, HEADLINE, bold=True)
        c.text(end + 12, top, section["desc"], 14, MUTED)
        c.hline(LEFT, table_right, top + 18)
        first = top + 54
        plot_top, plot_bottom = first - 24, first + 2 * row_h + 24
        for ms, _ in FPS_GUIDES:
            c.dashed_vline(x0 + ms * px_per_ms, plot_top, plot_bottom)

        base_ms = section["rows"][0][2]
        for i, (stage, detail, ms, fps) in enumerate(section["rows"]):
            y = first + i * row_h
            focus = i == len(section["rows"]) - 1
            ink = FOCUS if focus else BODY
            c.text(LEFT, y - 10, stage, 17, HEADLINE if focus else BODY, bold=focus)
            c.text(LEFT, y + 12, detail, 13, MUTED)
            bar_end = x0 + ms * px_per_ms
            c.rect(x0, y - bar_h / 2, bar_end, y + bar_h / 2, (BASELINE, INTERMEDIATE, FOCUS)[i],
                   radius=4, corners=(False, True, True, False))
            c.text(bar_end + 12, y, f"{ms:.1f} ms", 17, ink, bold=focus, halo=True)
            c.text(fps_col, y, f"{fps:.1f}", 15, ink, bold=focus, align="r")
            c.text(gain_col, y, "–" if i == 0 else f"{base_ms / ms:.1f}×", 15, ink, bold=focus, align="r")
        c.vline(x0, plot_top, plot_bottom, AXIS, width=2)
        c.callout(first - 24, *section["callout"], FOCUS)

    c.save(path)


def draw_iphone16pro(path: str) -> None:
    # Rows: (stage, detail, cold ms, sustained ms)
    gnm_rows = [
        ("ORT CPU WASM (FP32)", "First prototype", 185.0, 190.0),
        ("ORT WebGPU FP16", "209-op ONNX graph", 31.2, 118.0),
        ("Pure WGSL v1", "Single pass, no WASM", 22.0, 79.0),
        ("Pure WGSL v4", "GPU device shared with 3D", 20.6, 75.0),
        ("Pure WGSL v5 (current)", "Fused ops, 19 MB less VRAM", 15.5, 63.8),
    ]
    turbo = ("Turbo 60", "Runs on CPU (WASM SIMD)", 8.17, 8.08)

    c = Canvas()
    c.frame(
        [("GNM HQ slows 4× once iOS throttles; ", HEADLINE), ("Turbo 60 holds at 8 ms", FOCUS)],
        "Inference latency per frame (ms, further left is better)  ·  iPhone 16 Pro, Safari",
        "Source: docs/web-architecture.md. iPhone 16 Pro (A18 Pro, iOS 18.7, Safari 27.2), continuous 35–60 s runs.",
    )

    x0, px_per_ms = 330, 2.55
    slow_col, table_right = 926, 926
    row_h, first = 72, 238
    turbo_y = 640

    def px(ms: float) -> float:
        return x0 + ms * px_per_ms

    # Marker key, sitting above the plot
    key_y = 150
    c.dot(548, key_y, 6, MUTED, hollow=True)
    c.text(561, key_y, "Cold (0–20 s)", 13, BODY)
    c.dot(672, key_y, 6, MUTED)
    c.text(685, key_y, "Sustained (20–60 s)", 13, BODY)
    c.text(slow_col, key_y, "Slowdown", 12, MUTED, bold=True, align="r")
    for (ms, label), nudge in zip(FPS_GUIDES, (-7, 7)):  # keeps the two labels apart
        c.text(px(ms) + nudge, key_y, label, 12, MUTED, bold=True, align="m")

    def section(y: float, name: str, desc: str) -> None:
        end = c.text(LEFT, y, name, 15, HEADLINE, bold=True)
        c.text(end + 12, y, desc, 14, MUTED)
        c.hline(LEFT, table_right, y + 18)

    section(182, "GNM HQ", "729 landmarks + tongue, five generations of the engine")
    section(586, "MediaPipe Turbo 60", "lighter face tracker, 60× less compute per frame")

    for top, bottom in ((206, first + 4 * row_h + 26), (610, turbo_y + 26)):
        for ms, _ in FPS_GUIDES:
            c.dashed_vline(px(ms), top, bottom)
        c.vline(x0, top, bottom, AXIS, width=2)

    for i, (stage, detail, cold, sustained) in enumerate(gnm_rows):
        y = first + i * row_h
        focus = i == len(gnm_rows) - 1
        ink = WARN if focus else BODY
        mark = WARN if focus else INTERMEDIATE
        c.text(LEFT, y - 10, stage, 17, HEADLINE if focus else BODY, bold=focus)
        c.text(LEFT, y + 12, detail, 13, MUTED)
        c.rect(px(cold), y - 2, px(sustained), y + 2, mark)
        c.dot(px(sustained), y, 8, mark)
        c.dot(px(cold), y, 8, mark, hollow=True)
        if px(sustained) - px(cold) < 40:  # markers touch: one label for both
            c.text(px(cold) - 18, y, f"{cold:.0f} → {sustained:.0f} ms", 16, ink, align="r", halo=True)
        else:
            c.text(px(cold), y - 21, f"{cold:.1f}", 15, ink, bold=focus, align="m", halo=True)
            c.text(px(sustained) + 18, y, f"{sustained:.1f} ms", 16, ink, bold=focus)
        c.text(slow_col, y, f"{sustained / cold:.1f}×", 15, ink, bold=focus, align="r")

    stage, detail, cold, sustained = turbo
    c.text(LEFT, turbo_y - 10, stage, 17, HEADLINE, bold=True)
    c.text(LEFT, turbo_y + 12, detail, 13, MUTED)
    c.dot(px(sustained), turbo_y, 8, FOCUS)
    c.text(px(1000 / 30) + 14, turbo_y, f"{cold:.1f} → {sustained:.1f} ms", 16, FOCUS, bold=True)
    c.text(slow_col, turbo_y, f"{sustained / cold:.1f}×", 15, FOCUS, bold=True, align="r")

    c.callout(214, "GNM HQ: fast, then throttled", [
        "Cold latency is 12× lower than WASM",
        "iOS cuts GPU clocks 3.7× after ~20 s",
        "Settles near 15 FPS",
    ], WARN)
    c.callout(552, "Turbo 60: steady 50–60 FPS", [
        "Leaves the GPU free for 3D rendering",
        "3,006 of 3,006 frames valid over 60 s",
        "No 729-point or tongue tracking",
    ], FOCUS)

    c.save(path)


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Generate the benchmark charts used in docs/.")
    parser.add_argument("--out", default=os.path.join(root, "docs", "images"), help="output directory")
    out = parser.parse_args().out
    os.makedirs(out, exist_ok=True)
    draw_iphone16pro(os.path.join(out, "iphone16pro_benchmarks.png"))
    draw_rtx3050(os.path.join(out, "rtx3050_tensorrt_benchmarks.png"))


if __name__ == "__main__":
    main()
