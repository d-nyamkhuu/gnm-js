#!/usr/bin/env python3
"""Generates the architecture and pipeline diagrams used in docs/ as SVG files.

    python scripts/generate_diagrams.py [--out DIR]

Writes native_architecture, web_architecture, model_comparison, gnm_model_architectures,
tensorrt_conversion_pipeline and rig_mapping_pipeline (.svg). The facts come from
native/gnm_tracker, src/ and the tables in docs/, so update both together.

Requires Pillow, which measures text so that labels that would overflow raise an error.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from functools import lru_cache
from html import escape
from pathlib import Path

from PIL import ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "images" / "diagram-assets"

INK, BODY, MUTED = "#111827", "#374151", "#5B6472"
CANVAS, CARD, BORDER, LINE = "#F8FAFC", "#FFFFFF", "#D5DCE6", "#64748B"
BLUE, INDIGO, GREEN, RUST, SLATE = "#1D4ED8", "#4F46E5", "#047857", "#C2410C", "#475569"
TINT = {BLUE: "#EFF4FF", INDIGO: "#EEF0FF", GREEN: "#ECFDF5", RUST: "#FFF4ED", SLATE: "#F1F5F9"}

SANS = "'Segoe UI', Arial, Helvetica, sans-serif"
MONO = "Consolas, Menlo, 'DejaVu Sans Mono', monospace"

FONT_FILES = {
    "sans": ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
             "/System/Library/Fonts/Supplemental/Arial.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"],
    "bold": ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
             "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"],
    "mono": ["C:/Windows/Fonts/consola.ttf", "/System/Library/Fonts/Menlo.ttc",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"],
}

# 24x24 stroke icons
ICONS = {
    "camera": '<rect x="2" y="6" width="14" height="12" rx="2"/><path d="M16 10l6-3v10l-6-3z"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="M4 18l6-5 4 3 3-3 4 4"/>',
    "crop": '<path d="M7 2v15h15M2 7h15v15"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "map": '<path d="M3 6h7M3 12h7M3 18h7M14 6h7M14 12h7M14 18h7"/>',
    "cube": '<path d="M12 2l9 5v10l-9 5-9-5V7z M3 7l9 5 9-5 M12 12v10"/>',
    "screen": '<rect x="2" y="4" width="20" height="13" rx="2"/><path d="M8 21h8M12 17v4"/>',
    "code": '<path d="M8 6l-6 6 6 6M16 6l6 6-6 6"/>',
    "file": '<path d="M6 2h9l4 4v16H6z M15 2v5h4"/>',
    "fit": '<circle cx="5" cy="17" r="2"/><circle cx="12" cy="7" r="2"/><circle cx="19" cy="14" r="2"/><path d="M6 15l5-6M14 8l4 4"/>',
    "switch": '<path d="M12 3v7M12 10L5 20M12 10l7 10"/>',
}


@lru_cache(maxsize=None)
def _fonts(kind: str) -> tuple[ImageFont.FreeTypeFont, ...]:
    return tuple(ImageFont.truetype(p, 100) for p in FONT_FILES[kind] if os.path.exists(p))


def text_width(s: str, size: float, bold: bool = False, mono: bool = False) -> float:
    """Widest rendering of `s` among the installed fonts that viewers may use."""
    fonts = _fonts("mono" if mono else "bold" if bold else "sans")
    if not fonts:
        raise SystemExit("No supported font found to measure text (need Arial, Segoe UI or Liberation Sans).")
    return max(f.getlength(s) for f in fonts) * size / 100


class Diagram:
    def __init__(self, w: int, h: int, title: list[tuple[str, str]], subtitle: str, desc: str) -> None:
        self.w, self.h, self.items = w, h, []
        self.desc = desc
        self.name = "".join(t for t, _ in title)
        if text_width(self.name, 26, bold=True) > w - 80:
            raise ValueError(f"Title too long: {self.name}")
        spans = "".join(f'<tspan fill="{c}">{escape(t)}</tspan>' for t, c in title)
        self.raw(f'<text x="40" y="50" font-size="26" font-weight="700" xml:space="preserve">{spans}</text>')
        self.text(40, 78, subtitle, 15, MUTED, max_w=w - 80)

    def raw(self, s: str) -> None:
        self.items.append(s)

    def text(self, x, y, s, size=14, color=BODY, bold=False, mono=False, align="start", max_w=None) -> None:
        if max_w is not None and text_width(s, size, bold, mono) > max_w:
            raise ValueError(f"{s!r} is {text_width(s, size, bold, mono):.0f}px wide, limit {max_w:.0f}px")
        extra = (' font-weight="700"' if bold else "") + (f' font-family="{MONO}"' if mono else "")
        extra += f' text-anchor="{align}"' if align != "start" else ""
        self.raw(f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" fill="{color}"{extra}>{escape(s)}</text>')

    def rect(self, x, y, w, h, fill=CARD, stroke=BORDER, r=8, dash=None, sw=1.25, shadow=False) -> None:
        extra = (f' stroke-dasharray="{dash}"' if dash else "") + (' filter="url(#shadow)"' if shadow else "")
        self.raw(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{extra}/>')

    def boundary(self, x, y, w, h, label, color=SLATE, right=False) -> None:
        self.rect(x, y, w, h, fill=TINT[color], stroke=color, r=12, dash="6 5")
        lw = text_width(label, 14, bold=True) + 24
        lx = x + w - 14 - lw if right else x + 14
        self.rect(lx, y - 14, lw, 28, stroke=color, r=14)
        self.text(lx + 12, y + 5, label, 14, color, bold=True, max_w=w - 40)

    def card(self, x, y, w, h, name, tag, desc=(), icon=None, color=SLATE,
             external=False, frame=True) -> None:
        """Self-describing box: name, [type and technology], and what it does."""
        if external:
            self.rect(x, y, w, h, fill="#EEF1F5", stroke="#94A3B8", dash="5 4")
        elif frame:
            self.rect(x, y, w, h, stroke=color if color != SLATE else BORDER, shadow=True)
        tx = x + 14
        if icon:
            self.rect(x + 12, y + 12, 34, 34, fill="#FFFFFF" if external else TINT[color], stroke="none", r=8)
            self.raw(f'<g transform="translate({x + 19:g} {y + 19:g}) scale(0.84)" fill="none" stroke="{color}" '
                     f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[icon]}</g>')
            tx = x + 56
        room = x + w - 10 - tx
        self.text(tx, y + 27, name, 16, INK, bold=True, max_w=room)
        self.text(tx, y + 45, tag, 13, color if color != SLATE else MUTED, max_w=room)
        for i, line in enumerate(desc):
            self.text(x + 14, y + 69 + 19 * i, line, 14, BODY, max_w=w - 24)

    def path(self, points, color=LINE, arrow=True, dash=None, sw=2) -> None:
        """Orthogonal connector with rounded corners."""
        r, d = 9, f"M{points[0][0]:g} {points[0][1]:g}"
        for (px, py), (cx, cy), (nx, ny) in zip(points, points[1:], points[2:]):
            def toward(ax, ay):
                length = max(abs(ax - cx), abs(ay - cy))
                k = min(r, length / 2) / length
                return cx + (ax - cx) * k, cy + (ay - cy) * k
            (ax, ay), (bx, by) = toward(px, py), toward(nx, ny)
            d += f" L{ax:g} {ay:g} Q{cx:g} {cy:g} {bx:g} {by:g}"
        d += f" L{points[-1][0]:g} {points[-1][1]:g}"
        extra = (f' marker-end="url(#arrow-{color[1:]})"' if arrow else "") + (f' stroke-dasharray="{dash}"' if dash else "")
        self.raw(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{extra}/>')

    def pill(self, cx, cy, label, color=SLATE, solid=False, mono=False, size=13) -> None:
        w = text_width(label, size, bold=not mono, mono=mono) + 20
        self.rect(cx - w / 2, cy - 12, w, 24, fill=color if solid else CARD, stroke=color, r=12, sw=1)
        self.text(cx, cy + size * 0.35, label, size, "#FFFFFF" if solid else color, bold=not mono, mono=mono, align="middle")

    def image(self, x, y, w, h, path: Path, r=8) -> None:
        mime = "image/png" if path.suffix == ".png" else "image/jpeg"
        data = base64.b64encode(path.read_bytes()).decode()
        clip = f"clip{len(self.items)}"
        self.raw(f'<clipPath id="{clip}"><rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}"/></clipPath>'
                 f'<image x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" clip-path="url(#{clip})" '
                 f'preserveAspectRatio="xMidYMid slice" href="data:{mime};base64,{data}"/>')

    def legend(self, entries, note="") -> None:
        """Entries: (kind, color, label); kind is box, external, boundary, arrow, reject or gate."""
        y = self.h - 28
        self.raw(f'<path d="M40 {y - 26}H{self.w - 40}" stroke="{BORDER}"/>')
        self.text(40, y + 5, "Key", 14, INK, bold=True)
        x = 84
        for kind, color, label in entries:
            if kind == "arrow":
                self.path([(x, y), (x + 24, y)], color)
            elif kind == "gate":
                self.raw(f'<path d="M{x + 12} {y - 10}l10 10-10 10-10-10z" fill="{CARD}" stroke="{color}" stroke-width="2"/>')
            else:
                fill, dash = {"box": (CARD, None), "fill": (color, None), "external": ("#EEF1F5", "4 3"),
                              "boundary": (TINT.get(color, CARD), "4 3")}[kind]
                self.rect(x, y - 8, 24, 16, fill=fill, stroke=color, r=4, dash=dash)
            self.text(x + 32, y + 5, label, 14, BODY)
            x += 32 + text_width(label, 14) + 26
        if x + (text_width(note, 13) if note else 0) > self.w - 30:
            raise ValueError("Legend overflows")
        if note:
            self.text(self.w - 40, y + 5, note, 13, MUTED, align="end")

    def save(self, path: Path) -> None:
        markers = "".join(
            f'<marker id="arrow-{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="11" markerHeight="11" '
            f'markerUnits="userSpaceOnUse" orient="auto" overflow="visible"><path d="M-2 0L9 5L-2 10z" fill="{c}"/></marker>'
            for c in (LINE, BLUE, INDIGO, GREEN, RUST))
        body = "\n".join(self.items)
        path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
            f'role="img" aria-labelledby="title desc" font-family="{SANS}">\n'
            f'<title id="title">{escape(self.name)}</title>\n<desc id="desc">{escape(self.desc)}</desc>\n'
            f'<defs>{markers}<filter id="shadow" x="-5%" y="-10%" width="110%" height="130%">'
            f'<feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#0F172A" flood-opacity="0.10"/></filter></defs>\n'
            f'<rect x="0.5" y="0.5" width="{self.w - 1}" height="{self.h - 1}" rx="10" fill="{CANVAS}" stroke="{BORDER}"/>\n'
            f'{body}\n</svg>\n', encoding="utf-8", newline="\n")
        print(f"Saved diagram -> {path}")


def native_architecture() -> Diagram:
    d = Diagram(1200, 906,
                [("Three threads keep a slow webcam ", INK), ("from freezing the 3D view", BLUE)],
                "Components inside the desktop app, which runs as one Python process (C4 level 3)",
                "A capture thread keeps the newest webcam frame. The tracker thread crops the face, runs one "
                "TensorRT engine and maps the result to avatar channels. The Qt main thread smooths and draws the avatar.")
    # Boundaries first, so connectors sit on top of them
    d.boundary(235, 122, 270, 136, "Capture thread", right=True)
    d.boundary(235, 316, 930, 232, "Tracker thread, the only one that uses CUDA", BLUE, right=True)
    d.boundary(235, 612, 930, 226, "Qt main thread", right=True)

    d.card(40, 148, 145, 58, "Webcam", "[MJPG video]", external=True)
    d.card(40, 404, 145, 58, "Video, photo", "[File]", external=True)
    d.card(40, 696, 145, 58, "Avatar", "[.glb or .npz file]", external=True)

    d.card(250, 148, 240, 96, "_AsyncCameraReader", "[Python thread]",
           ["Keeps only the newest frame"], "camera")
    d.card(250, 381, 205, 104, "FaceRoiTracker", "[OpenCV · YuNet]",
           ["Finds the face and crops", "it to 252² or 448² pixels"], "crop")
    d.card(572, 344, 232, 84, "GmrTrtEngine", "[TensorRT · gmr_head]",
           ["Predicts the face directly"], "chip", BLUE)
    d.card(572, 450, 232, 84, "GlrTrtEngine", "[TensorRT + NumPy]",
           ["729 landmarks, then 3D fit"], "chip", BLUE)
    d.card(880, 381, 274, 104, "OpenXRExpressionMapper", "[NumPy · small neural net]",
           ["Converts to 68 avatar channels,", "then a filter smooths them"], "map")

    d.card(250, 673, 205, 104, "AvatarGLWidget", "[QOpenGLWidget]",
           ["Moves smoothly between", "tracker results"], "screen")
    d.card(572, 640, 232, 84, "GnmHeadMeshDriver", "[NumPy]", ["Uses all 383 values"], "cube")
    d.card(572, 740, 232, 84, "OpenXRAvatarDriver", "[NumPy]", ["Uses the 68 channels"], "cube")
    d.card(880, 673, 274, 104, "ModernGLAvatarRenderer", "[OpenGL 3.3]",
           ["Draws at the screen's refresh", "rate, whatever the tracker does"], "screen")

    d.rect(575, 122, 590, 136, fill=CARD, stroke=INDIGO, r=12, dash="2 4")
    d.card(590, 136, 560, 58, "GnmTrtTracker", "[Python SDK · gnm_tracker]", icon="code", color=INDIGO, frame=False)
    d.text(604, 218, "No window needed: runs the same crop, engine and mapper steps on", 14, max_w=540)
    d.text(604, 238, "your own thread, and returns a TrackingFrame per image.", 14, max_w=540)

    d.path([(185, 177), (250, 177)])
    d.text(210, 169, "BGR", 13, BODY, align="middle")
    d.path([(352, 244), (352, 381)])
    d.text(362, 288, "Newest frame, or waits up to 100 ms", 14)
    d.path([(185, 433), (250, 433)])
    d.text(210, 425, "BGR", 13, BODY, align="middle")

    d.path([(455, 433), (515, 433), (515, 386), (572, 386)], BLUE)
    d.path([(515, 433), (515, 492), (572, 492)], BLUE)
    d.text(484, 425, "RGB", 13, BODY, align="middle")
    d.path([(804, 386), (838, 386), (838, 433), (880, 433)], BLUE)
    d.path([(804, 492), (838, 492), (838, 433)], BLUE, arrow=False)
    d.text(859, 425, "383", 13, BODY, align="middle")

    d.path([(1021, 485), (1021, 580), (352, 580), (352, 673)])
    d.pill(686, 580, "TrackingPacket · Qt signal")
    d.path([(185, 725), (250, 725)])
    d.text(210, 717, "loads", 13, BODY, align="middle")
    d.path([(455, 725), (515, 725), (515, 682), (572, 682)])
    d.path([(515, 725), (515, 782), (572, 782)])
    d.text(484, 717, "pose", 13, BODY, align="middle")
    d.path([(804, 682), (838, 682), (838, 725), (880, 725)])
    d.path([(804, 782), (838, 782), (838, 725)], arrow=False)
    d.text(859, 717, "mesh", 13, BODY, align="middle")

    d.legend([("box", BLUE, "Runs on the GPU with CUDA"), ("box", SLATE, "Other component"),
              ("external", "#94A3B8", "Outside the app"), ("boundary", SLATE, "Thread"), ("arrow", LINE, "Data flow")],
             "Stacked cards: one is active at a time")
    return d


def web_architecture() -> Diagram:
    d = Diagram(1040, 1080,
                [("Two trackers run in the browser and ", INK), ("drive the same avatar", BLUE)],
                "Components inside the web app; no server does any tracking (C4 level 3)",
                "GnmTracker sends each frame to GNM HQ, which runs on the GPU, or to Turbo 60, which runs on the CPU. "
                "Both return 68 OpenXR channels that drive one Three.js avatar.")
    d.boundary(40, 222, 960, 588, "gnm-tracker/core, usable without Three.js", INDIGO)
    d.boundary(40, 878, 960, 126, "Avatar, built on Three.js")

    d.card(380, 112, 280, 58, "Camera, video or photo", "[Browser media]", icon="camera", external=True)
    d.card(720, 112, 250, 58, "Model files", "[Static hosting]", icon="file", external=True)
    d.card(380, 250, 280, 84, "GnmTracker", "[TypeScript]", ["Runs the tracker the user picked"], "switch")

    d.card(70, 412, 420, 104, "WgslGlrSession", "[WebGPU compute shaders · 9.24 GFLOPs]",
           ["Finds 729 landmarks, including the tongue.", "ONNX Runtime steps in if shader-f16 is missing."], "chip", BLUE)
    d.card(70, 568, 420, 84, "GnmLandmarkFitter", "[TypeScript · CPU]",
           ["Fits a 3D head: pose, gaze and expression"], "fit")
    d.card(70, 704, 420, 84, "OpenXRExpressionMapper", "[TypeScript · CPU]",
           ["Converts the expression to 68 avatar channels"], "map")
    d.card(550, 412, 420, 104, "FaceLandmarker", "[MediaPipe WebAssembly · CPU · 0.15 GFLOPs]",
           ["Finds 478 landmarks and 52 expressions.", "Does not track the tongue."], "chip", GREEN)
    d.card(550, 704, 420, 84, "MediaPipeTurboTracker", "[TypeScript · CPU]",
           ["Maps the 52 expressions to 68 avatar channels"], "map")

    d.card(70, 906, 420, 84, "OpenXRAvatarDriver", "[TypeScript · Three.js]",
           ["Applies channels and rotations to the avatar"], "cube")
    d.card(550, 906, 420, 84, "OpenXRAvatarScene", "[WebGPU on iOS · WebGL 2 elsewhere]",
           ["Draws the avatar"], "screen")

    d.path([(520, 170), (520, 250)])
    d.text(530, 205, "frames", 14)
    d.path([(845, 170), (845, 292), (660, 292)])
    d.text(752, 284, "loads once, then cached", 13, BODY, align="middle", max_w=175)
    d.path([(520, 334), (520, 372), (280, 372), (280, 412)], BLUE)
    d.path([(520, 372), (760, 372), (760, 412)], GREEN)
    d.pill(390, 372, "GNM HQ", BLUE, solid=True)
    d.pill(650, 372, "Turbo 60", GREEN, solid=True)
    d.path([(280, 516), (280, 568)], BLUE)
    d.text(290, 547, "729 points + confidence", 14)
    d.path([(280, 652), (280, 704)], BLUE)
    d.text(290, 683, "383 expression values", 14)
    d.path([(760, 516), (760, 704)], GREEN)
    d.text(770, 615, "52 expressions + head pose", 14)
    d.path([(760, 788), (760, 842), (280, 842)], GREEN, arrow=False)
    d.path([(280, 788), (280, 906)], BLUE)
    d.pill(520, 842, "TrackingFrame: 68 channels, head and eye rotation")
    d.path([(490, 948), (550, 948)])
    d.text(518, 940, "mesh", 13, BODY, align="middle")

    d.legend([("box", BLUE, "GPU tracking"), ("box", GREEN, "CPU tracking"), ("box", SLATE, "Other component"),
              ("external", "#94A3B8", "Outside the code"), ("boundary", INDIGO, "Package or layer"),
              ("arrow", LINE, "Data flow")])
    return d


def model_architectures() -> Diagram:
    d = Diagram(1200, 846,
                [("Same 24-layer encoder, ", INK), ("different decoders", BLUE), (": one outputs a face, one outputs landmarks", INK)],
                "Layers in the exported ONNX graphs. Token strips are drawn to the same scale.",
                "gmr_head turns 326 tokens into expression, identity, rotation and translation. glr_head_large turns "
                "1,026 tokens into 729 landmarks. Both use the same encoder block with INT8, FP16 and FP32 parts.")
    px_per_token = 0.2

    def lane(y, name, info, size, grid, tokens, dec_tag, dec_lines, out_rows):
        d.boundary(40, y, 1120, 214, name)
        d.text(1144, y + 26, info, 14, MUTED, align="end")
        top = y + 42
        # Patch grid
        d.card(60, top, 190, 152, "Patches", f"[{size} × {size} RGB]")
        gx, gy, side = 76, top + 58, 80
        d.rect(gx, gy, side, side, fill=TINT[SLATE], stroke=SLATE, r=2)
        step = side / grid
        lines = "".join(f"M{gx + i * step:.2f} {gy}v{side}M{gx} {gy + i * step:.2f}h{side}" for i in range(1, grid))
        d.raw(f'<path d="{lines}" stroke="{SLATE}" stroke-width="0.6" opacity="0.6"/>')
        d.text(168, top + 88, f"{grid} × {grid}", 14, max_w=74)
        d.text(168, top + 107, "patches", 14, max_w=74)
        # Encoder
        for off in (10, 5):
            d.rect(330 + off, top - off, 250, 152, stroke=BORDER)
        d.card(330, top, 250, 152, "Encoder", "[ViT-Large · 24 blocks]")
        d.text(344, top + 74, f"{tokens:,} tokens", 15, INK, bold=True)
        d.rect(344, top + 86, tokens * px_per_token, 14, fill=SLATE, stroke="none", r=3)
        d.text(344, top + 126, "16 heads, 1,024 wide", 14)
        # Decoder
        for off in (10, 5):
            d.rect(662 + off, top - off, 216, 152, stroke=BORDER)
        d.card(662, top, 216, 152, "Decoder", dec_tag)
        for i, line in enumerate(dec_lines):
            d.text(676, top + 74 + 21 * i, line, 14, INK if i == 0 else BODY, bold=i == 0, max_w=194)
        # Output
        d.card(952, top, 190, 152, "Output", "[FP32 numbers]", color=RUST)
        for i, (label, value) in enumerate(out_rows):
            d.text(966, top + 72 + 21 * i, label, 14, max_w=100)
            d.text(1130, top + 72 + 21 * i, value, 14, INK, bold=True, align="end")
        mid = top + 76
        d.path([(250, mid), (330, mid)], LINE)
        d.text(286, mid - 9, "embed", 13, align="middle")
        d.path([(580, mid), (662, mid)], LINE)
        d.text(625, mid - 9, "tokens", 13, align="middle")
        d.path([(878, mid), (952, mid)], LINE)
        d.text(915, mid - 9, "project", 13, align="middle")

    lane(122, "gmr_head", "468M parameters · 634 MB engine · 16.5 ms", 252, 18, 326,
         "[10 blocks]",
         ["9 learned queries", "Look at the image tokens", "10 times, and at each", "other 9 times"],
         [("Expression", "383"), ("Identity", "253"), ("Rotations", "4 × 3 × 3"), ("Translation", "3")])
    lane(366, "glr_head_large", "397M parameters · 540 MB engine · 45.5 ms", 448, 32, 1026,
         "[3 + 8 blocks]",
         ["729 landmark queries", "3 blocks prepare 4 context", "tokens, then 8 blocks look", "at the image tokens"],
         [("Positions", "729 × 2"), ("Uncertainty", "729 × 1")])

    # One encoder block, drawn once because both models share it
    y = 614
    d.boundary(40, y, 1120, 158, "Inside every encoder block, and how it is stored after INT8 conversion")
    yc = y + 86
    boxes = [(130, 170, "Query, key, value", "INT8", BLUE), (340, 120, "Attention", "FP16", INDIGO),
             (490, 120, "Projection", "FP16", INDIGO), (700, 130, "Expand to 4×", "INT8", BLUE),
             (870, 170, "GELU and shrink", "FP16", INDIGO)]
    d.text(56, yc + 5, "Tokens", 14, INK, bold=True)
    d.path([(108, yc), (130, yc)])
    for (x, w, label, prec, color), nxt in zip(boxes, [340, 490, 636, 870, 1066]):
        d.rect(x, yc - 28, w, 56, fill=TINT[color], stroke=color)
        d.text(x + w / 2, yc - 4, label, 14, INK, bold=True, align="middle", max_w=w - 12)
        d.text(x + w / 2, yc + 16, prec, 13, color, bold=True, align="middle")
        d.path([(x + w, yc), (nxt, yc)])
    for cx, start in ((650, 118), (1080, 682)):
        d.raw(f'<circle cx="{cx}" cy="{yc}" r="14" fill="{CARD}" stroke="{LINE}" stroke-width="2"/>'
              f'<path d="M{cx - 6} {yc}h12M{cx} {yc - 6}v12" stroke="{LINE}" stroke-width="2"/>')
        d.path([(start, yc), (start, yc - 46), (cx, yc - 46), (cx, yc - 14)])
    d.path([(664, yc), (700, yc)])
    d.path([(1094, yc), (1140, yc)])
    d.text(384, yc - 52, "skip connection", 13, align="middle")
    d.text(881, yc - 52, "skip connection", 13, align="middle")
    d.text(56, y + 146, "Each half starts with a LayerNorm. SmoothQuant's scaling is folded into it, so it adds no extra work.", 14, max_w=1080)

    d.legend([("box", BLUE, "INT8"), ("box", INDIGO, "FP16"), ("box", RUST, "FP32"),
              ("box", SLATE, "Several precisions"), ("boundary", SLATE, "Group"), ("arrow", LINE, "Data flow")], "Latency: RTX 3050 Laptop, 4 GB")
    return d


def conversion_pipeline() -> Diagram:
    d = Diagram(1280, 822,
                [("Four steps shrink both models ", INK), ("2.8×", BLUE), (" and run them ", INK),
                 ("1.6–2.2× faster", BLUE), (" than plain FP16", INK)],
                "From Google's TFLite files to TensorRT 11.5 engines, with the same measurements after every step",
                "Convert to ONNX, cast to FP16, fuse attention, quantize to INT8, then check accuracy and speed. "
                "Recipes that fail the check are listed with the reason.")
    top, h = 118, 142
    mid = top + h / 2
    d.card(40, top, 150, h, "TFLite", "[FP32 originals]", external=True)
    for i, line in enumerate(["gmr_head", "1,786 MB", "glr_head_large", "1,514 MB"]):
        d.text(54, top + 72 + 18 * i, line, 14, BODY if i % 2 == 0 else INK, bold=i % 2 == 1)

    stages = [
        ("1. Convert", "[ONNX · FP32]", ["Fuses LayerNorm", "layers (78 / 64)"], "fp32.onnx", SLATE),
        ("2. Cast", "[TensorRT · FP16]", ["Output layers stay", "in FP32"], "fp16.engine", SLATE),
        ("3. Fuse", "[FlashAttention]", ["43 of 43 / 33 of 35", "attention blocks"], "fp16_flash.engine", SLATE),
        ("4. Quantize", "[SmoothQuant INT8]", ["Tuned on 96 inputs", "from the sample clip"], "sq_int8_flash.engine", BLUE),
    ]
    xs, w = [218, 414, 610, 806], 168
    cols = [x + w / 2 for x in xs]
    d.path([(190, mid), (218, mid)])
    for i, (x, (name, tag, desc, artifact, color)) in enumerate(zip(xs, stages)):
        d.card(x, top, w, h, name, tag, desc, color=color)
        d.pill(x + w / 2, top + h - 20, artifact, color, solid=color == BLUE, mono=True, size=12.5)
        if i:
            d.path([(xs[i - 1] + w, mid), (x, mid)])

    gx = 1040
    d.path([(974, mid), (gx - 38, mid)], BLUE)
    d.raw(f'<path d="M{gx} {mid - 38}l38 38-38 38-38-38z" fill="{CARD}" stroke="{BLUE}" stroke-width="2"/>')
    d.text(gx, mid + 5, "Check", 14, INK, bold=True, align="middle")
    d.text(gx, top + 8, "Accurate", 14, align="middle")
    d.text(gx, top + 25, "and faster?", 14, align="middle")
    d.path([(gx + 38, mid), (1120, mid)], GREEN)
    d.text(1097, mid - 9, "Yes", 14, GREEN, bold=True, align="middle")
    d.rect(1120, mid - 44, 120, 88, fill=GREEN, stroke=GREEN)
    d.text(1180, mid - 16, "Ship", 17, "#FFFFFF", bold=True, align="middle")
    d.text(1180, mid + 6, "60.7 FPS gmr", 14, "#FFFFFF", align="middle", max_w=112)
    d.text(1180, mid + 25, "22.0 FPS glr", 14, "#FFFFFF", align="middle", max_w=112)

    # Metrics ladder, one column per step
    ly = 290
    d.rect(40, ly, 934, 252, shadow=True)
    d.rect(806, ly + 1, w - 1, 250, fill=TINT[BLUE], stroke="none")
    groups = [
        ("gmr_head", [
            ("Size", ["1,784 MB", "897 MB", "896 MB", "634 MB"]),
            ("Latency", ["not run", "26.2 ms", "19.5 ms", "16.5 ms"]),
            ("Avatar error", ["not run", "0.0004", "0.0003", "0.0058"]),
        ]),
        ("glr_head_large", [
            ("Size", ["1,514 MB", "759 MB", "760 MB", "540 MB"]),
            ("Latency", ["not run", "99.5 ms", "59.0 ms", "45.5 ms"]),
            ("Landmark error", ["0.0002 px", "0.41 px", "0.42 px", "0.53 px"]),
        ]),
    ]
    y = ly + 26
    for gi, (model, rows) in enumerate(groups):
        if gi:
            d.raw(f'<path d="M54 {y - 17}H960" stroke="{BORDER}"/>')
            y += 6
        d.text(54, y, model, 15, INK, bold=True)
        for label, values in rows:
            y += 28
            d.text(54, y, label, 14, max_w=150)
            for i, (cx, value) in enumerate(zip(cols, values)):
                last = i == 3
                d.text(cx, y, value, 15, BLUE if last else MUTED if value in ("not run", "original") else INK,
                       bold=last, align="middle", max_w=w - 10)
        y += 36
    d.text(1062, ly + 176, "Errors are averages against", 14, max_w=190)
    d.text(1062, ly + 195, "the original model on 14", 14, max_w=190)
    d.text(1062, ly + 214, "held-out images. Avatar", 14, max_w=190)
    d.text(1062, ly + 233, "channels run from 0 to 1.", 14, max_w=190)

    ry = 602
    d.boundary(40, ry, 1200, 134, "INT8 recipes that failed on gmr_head (early test on two photos; the chosen one had 7–12% expression error)", RUST)
    d.path([(gx, mid + 38), (gx, ry)], RUST, dash="7 5")
    d.pill(gx, ly + 4, "No", RUST)
    fails = [
        ("Without SmoothQuant", "18.2 ms · 58–69% expression error", "A few outlier channels ruin the scale"),
        ("Without output Q/DQ nodes", "28.5 ms · 15–20% expression error", "TensorRT falls back to slow software code"),
        ("Attention projection in INT8", "15.1 ms · 36–47% expression error", "Quick, but head rotation is 17% off"),
    ]
    for i, (name, nums, why) in enumerate(fails):
        x = 60 + i * 392
        d.rect(x, ry + 28, 376, 90, stroke=RUST, shadow=True)
        d.text(x + 16, ry + 53, name, 16, INK, bold=True, max_w=344)
        d.text(x + 16, ry + 76, nums, 14, RUST, bold=True, max_w=344)
        d.text(x + 16, ry + 99, why, 14, max_w=344)

    d.legend([("box", SLATE, "Step"), ("box", BLUE, "Chosen recipe"), ("gate", BLUE, "Check"), ("fill", GREEN, "Shipped"),
              ("box", RUST, "Rejected"), ("arrow", LINE, "Model file")],
             "Measured on RTX 3050 Laptop, 4 GB")
    return d


def rig_mapping() -> Diagram:
    d = Diagram(1200, 792,
                [("The GNM head uses ", INK), ("all 383 expression values", BLUE), ("; other avatars get 68 channels", INK)],
                "How one photo becomes a moving 3D face. Channel values are for the photo shown.",
                "A photo is tracked by gmr_head or by a landmark model plus 3D fit. The resulting expression drives either "
                "the GNM head mesh directly, or any OpenXR avatar through a mapper with 68 channels.")
    # 1. Track
    d.text(40, 128, "1. Track the face", 17, INK, bold=True)
    d.rect(40, 146, 210, 236, shadow=True)
    d.image(52, 158, 186, 186, ROOT / "public" / "samples" / "image_01.jpg")
    d.text(145, 367, "Photo or video frame", 14, align="middle")
    d.rect(40, 452, 210, 236, shadow=True)
    d.image(52, 464, 186, 186, ASSETS / "landmarks.jpg")
    d.text(145, 673, "729 landmarks", 14, align="middle")
    d.path([(145, 382), (145, 452)])
    d.text(155, 414, "landmark model", 14)
    d.text(155, 432, "(GLR)", 14)

    # 2. Describe
    d.text(372, 128, "2. Describe it in numbers", 17, INK, bold=True)
    d.rect(372, 250, 226, 306, stroke=BLUE, shadow=True)
    d.text(388, 280, "Tracking result", 16, INK, bold=True)
    rows = [("383", "expression values", BLUE), ("253", "face shape values", SLATE),
            ("3", "head rotation", SLATE), ("2 × 3", "eye rotations", SLATE)]
    for i, (n, label, color) in enumerate(rows):
        y = 322 + 54 * i
        d.text(388, y, n, 22, BLUE if color == BLUE else INK, bold=True)
        d.text(388, y + 19, label, 14, max_w=200)
    d.text(388, 542, "Face shape: gmr_head only", 13, MUTED, max_w=200)
    d.path([(250, 252), (310, 252), (310, 380), (372, 380)], BLUE)
    d.text(262, 226, "gmr_head", 14, INK, bold=True)
    d.text(262, 243, "(GMR)", 14)
    d.path([(250, 570), (310, 570), (310, 430), (372, 430)])
    d.text(262, 592, "3D fit", 14)

    # 3. Drive
    d.text(690, 128, "3. Drive a 3D face", 17, INK, bold=True)
    d.rect(690, 146, 470, 262, stroke=BLUE, shadow=True)
    d.text(708, 176, "GNM head", 16, INK, bold=True)
    d.text(708, 195, "[Native app only]", 13, BLUE)
    for i, (head, line) in enumerate([
            ("Shape the mesh", "Adds expression and face shape"), ("", "to 17,821 vertices"),
            ("Pose it", "Rotates neck, head and both eyes")]):
        y = [234, 253, 306][i]
        if head:
            d.text(708, y - 2, head, 14, INK, bold=True)
        d.text(708, y + 17, line, 14, max_w=220)
    d.text(708, 376, "Nothing is compressed", 14, BLUE, bold=True)
    d.image(959, 160, 176, 234, ASSETS / "gnm_head.jpg")

    d.rect(690, 432, 470, 262, shadow=True)
    d.text(708, 462, "Any OpenXR avatar", 16, INK, bold=True)
    d.text(708, 481, "[Native and web apps]", 13, MUTED)
    d.text(708, 512, "A neural net converts to 68 channels", 14, max_w=240)
    d.text(708, 540, "Strongest for this photo", 14, INK, bold=True)
    bars = [("Outer brow L", 0.82), ("Outer brow R", 0.78), ("Upper lid L", 0.59), ("Lip press R", 0.57), ("Upper lid R", 0.45)]
    for i, (label, v) in enumerate(bars):
        y = 566 + 26 * i
        d.text(708, y, label, 14, max_w=92)
        d.rect(804, y - 11, 90, 12, fill="#E8ECF2", stroke="none", r=3)
        d.rect(804, y - 11, 90 * v, 12, fill=SLATE, stroke="none", r=3)
        d.text(902, y, f"{v:.2f}", 14, INK, bold=True)
    d.image(948, 446, 198, 234, ASSETS / "avatar.jpg")

    d.path([(598, 380), (644, 380), (644, 277), (690, 277)], BLUE)
    d.pill(644, 318, "383", BLUE, solid=True)
    d.path([(598, 430), (644, 430), (644, 563), (690, 563)])
    d.pill(644, 500, "68", SLATE, solid=True)

    d.legend([("box", BLUE, "Direct route, native app"), ("box", SLATE, "Portable route, all avatars"), ("arrow", LINE, "Data flow")],
             "Not shown: the web app's Turbo 60 mode, which uses MediaPipe")
    return d


def model_comparison() -> Diagram:
    d = Diagram(1200, 780,
                [("gmr_head predicts the face directly; ", BLUE), ("glr_head_large finds points, then fits a face", GREEN)],
                "The same photo through both models. The crops, points and values are real output, and the crops are drawn to scale.",
                "gmr_head turns a 252 pixel crop into face numbers in one network pass. glr_head_large turns a 448 pixel "
                "crop into 729 landmarks, and a separate CPU step then fits a 3D head to those points.")
    data = json.loads((ASSETS / "model_comparison.json").read_text(encoding="utf-8"))
    scale = 0.43  # drawn size of one crop pixel
    limit = max(abs(v) for key in ("gmr_expression", "glr_expression") for v in data[key])

    def result(y, key, color, shape) -> None:
        values = data[key]
        d.rect(812, y, 330, 168, stroke=color, shadow=True)
        d.text(828, y + 27, "Face numbers", 16, INK, bold=True)
        used = sum(v != 0 for v in values)
        d.text(828, y + 48, f"Sets {used} of {len(values)} expression values", 14, max_w=300)
        mid, step = y + 88, 298 / len(values)
        d.rect(828, mid - 28, 298, 56, fill="#F1F5F9", stroke="none", r=3)
        bars = "".join(f"M{828 + (i + 0.5) * step:.1f} {mid}v{-26 * v / limit:.1f}" for i, v in enumerate(values) if v)
        d.raw(f'<path d="{bars}" stroke="{color}" stroke-width="{step:.2f}"/>')
        d.text(828, y + 137, "Head pose and gaze", 14)
        d.text(828, y + 156, shape, 14, max_w=300)

    # One step
    d.boundary(40, 124, 1120, 214, "gmr_head: one step", BLUE)
    size, mid = 252 * scale, 238
    d.image(64, mid - size / 2, size, size, ASSETS / "crop_252.jpg", r=4)
    d.text(64, mid + size / 2 + 21, "252 × 252 pixels", 14)
    d.path([(64 + size + 10, mid), (812, mid)], BLUE, sw=3)
    d.pill(490, mid, "Neural network · 16.5 ms", BLUE, solid=True, size=14)
    d.text(490, mid + 34, "Every number comes straight from the network", 14, align="middle")
    result(154, "gmr_expression", BLUE, "Face shape: 253 values")

    # Two steps
    d.boundary(40, 384, 1120, 312, "glr_head_large: two steps", GREEN)
    size, mid = 448 * scale, 520
    top = mid - size / 2
    d.image(64, top, size, size, ASSETS / "crop_448.jpg", r=4)
    d.text(64, top + size + 21, "448 × 448 pixels", 14)
    d.path([(64 + size + 8, mid), (376, mid)], GREEN, sw=3)
    d.text(316, mid - 32, "Neural network", 14, INK, bold=True, align="middle", max_w=116)
    d.text(316, mid - 13, "45.5 ms", 14, align="middle")
    box_h = max(py for _, py in data["landmarks_448"]) * scale + 6  # a few neck points lie below the crop
    d.rect(376, top, size, box_h, stroke=GREEN, r=4, shadow=True)
    tongue = set(data["tongue"])
    for i, (px, py) in enumerate(data["landmarks_448"]):
        d.raw(f'<circle cx="{376 + px * scale:.1f}" cy="{top + py * scale:.1f}" r="1.3" '
              f'fill="{RUST if i in tongue else GREEN}"/>')
    d.text(376, top + box_h + 21, "729 points on the image,", 14)
    d.text(376, top + box_h + 40, "each with a confidence", 14)
    d.path([(376 + size, mid), (606, mid)], GREEN, sw=3)
    d.card(606, mid - 60, 168, 120, "Fit a 3D head", "[NumPy · CPU]",
           ["Moves the head until", "it matches the points", "4–5 ms"], color=GREEN)
    d.path([(774, mid), (812, mid)], GREEN, sw=3)
    result(mid - 84, "glr_expression", GREEN, "Face shape: used for the fit, not returned")

    d.legend([("fill", GREEN, "Landmark"), ("fill", RUST, "Tongue landmark"), ("arrow", LINE, "Data flow")],
             "Bars: one per expression value, up or down from zero · RTX 3050 Laptop, 4 GB")
    return d


DIAGRAMS = {
    "native_architecture": native_architecture,
    "web_architecture": web_architecture,
    "model_comparison": model_comparison,
    "gnm_model_architectures": model_architectures,
    "tensorrt_conversion_pipeline": conversion_pipeline,
    "rig_mapping_pipeline": rig_mapping,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the SVG diagrams used in docs/.")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "images", help="output directory")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name, build in DIAGRAMS.items():
        build().save(out / f"{name}.svg")


if __name__ == "__main__":
    main()
