"""Generate light & dark standalone SVGs for MVC-MLX README & technical report.

Follows the caru-ini/stack-diagram visual language (cool graph-paper canvas, white rounded
icon tiles, tinted group boxes with top-left badges, orthogonal rounded arrows with
paper-colored label halos, dual light/dark themes).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "paper": "#f8f9fc",
        "paper2": "#eff2f7",
        "grid": "#e5e9f2",
        "rule": "#cbd5e1",
        "ink": "#182030",
        "ink2": "#334155",
        "muted": "#64748b",
        "accent": "#2563eb",
        "accent_soft": "#93c5fd",
        "accent_tint": "#eff6ff",
        "orange": "#d97706",
        "orange_soft": "#fcd34d",
        "orange_tint": "#fffbeb",
        "green": "#059669",
        "green_soft": "#6ee7b7",
        "green_tint": "#ecfdf5",
        "purple": "#7c3aed",
        "purple_soft": "#c4b5fd",
        "purple_tint": "#f5f3ff",
        "red": "#dc2626",
        "red_tint": "#fef2f2",
        "tile": "#ffffff",
        "tile_stroke": "#cbd5e1",
        "card": "#ffffff",
        "shadow": "rgba(15, 23, 42, 0.06)",
        "bar_bg": "#e2e8f0",
    },
    "dark": {
        "paper": "#121620",
        "paper2": "#1a202e",
        "grid": "#1e2636",
        "rule": "#334155",
        "ink": "#f1f5f9",
        "ink2": "#cbd5e1",
        "muted": "#94a3b8",
        "accent": "#60a5fa",
        "accent_soft": "#2563eb",
        "accent_tint": "#172540",
        "orange": "#fbbf24",
        "orange_soft": "#b45309",
        "orange_tint": "#271f14",
        "green": "#34d399",
        "green_soft": "#047857",
        "green_tint": "#112822",
        "purple": "#a78bfa",
        "purple_soft": "#6d28d9",
        "purple_tint": "#211936",
        "red": "#f87171",
        "red_tint": "#2d161b",
        "tile": "#ffffff",
        "tile_stroke": "#475569",
        "card": "#181e2b",
        "shadow": "rgba(0, 0, 0, 0.35)",
        "bar_bg": "#253045",
    },
}

FONT_SANS = "'Geist', 'Hiragino Sans', 'Yu Gothic UI', 'Noto Sans CJK JP', 'Noto Sans JP', -apple-system, BlinkMacSystemFont, sans-serif"
FONT_MONO = "'JetBrains Mono', 'SF Mono', Menlo, Monaco, ui-monospace, monospace"


def _svg_defs(t: Dict[str, str]) -> str:
    return f"""  <defs>
    <pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse">
      <path d="M 24 0 L 0 0 0 24" fill="none" stroke="{t['grid']}" stroke-width="1"/>
    </pattern>
    <filter id="tileShadow" x="-12%" y="-12%" width="124%" height="130%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="{t['shadow']}"/>
    </filter>
    <marker id="arrAccent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{t['accent']}"/>
    </marker>
    <marker id="arrNeutral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{t['muted']}"/>
    </marker>
    <marker id="arrOrange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{t['orange']}"/>
    </marker>
    <marker id="arrGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{t['green']}"/>
    </marker>
  </defs>
  <style>
    .title {{ font-family: {FONT_SANS}; font-weight: 700; fill: {t['ink']}; }}
    .sub {{ font-family: {FONT_SANS}; font-weight: 400; fill: {t['muted']}; }}
    .glabel {{ font-family: {FONT_SANS}; font-weight: 700; font-size: 12.5px; }}
    .nname {{ font-family: {FONT_SANS}; font-weight: 700; font-size: 12.5px; fill: {t['ink']}; text-anchor: middle; }}
    .nrole {{ font-family: {FONT_MONO}; font-weight: 500; font-size: 10px; fill: {t['muted']}; text-anchor: middle; letter-spacing: 0.03em; }}
    .elabel {{ font-family: {FONT_MONO}; font-weight: 600; font-size: 10px; fill: {t['ink2']}; text-anchor: middle;
               paint-order: stroke; stroke: {t['paper']}; stroke-width: 5px; stroke-linejoin: round; letter-spacing: 0.03em; }}
    .elabel-a {{ fill: {t['accent']}; }}
    .elabel-o {{ fill: {t['orange']}; }}
    .elabel-g {{ fill: {t['green']}; }}
    .mono {{ font-family: {FONT_MONO}; }}
    .sans {{ font-family: {FONT_SANS}; }}
  </style>"""


def _icon_svg(kind: str, cx: float, cy: float) -> str:
    """Clean crisp vector glyphs inside 58x58 white rounded tiles (stack-diagram style)."""
    x, y = cx - 29, cy - 29
    tile = f'<rect x="{x}" y="{y}" width="58" height="58" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2" filter="url(#tileShadow)"/>'
    if kind == "mic":
        glyph = f"""
        <rect x="{cx-6}" y="{cy-15}" width="12" height="20" rx="6" fill="none" stroke="#1e293b" stroke-width="2.2"/>
        <path d="M {cx-11} {cy-1} A 11 11 0 0 0 {cx+11} {cy-1}" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-linecap="round"/>
        <line x1="{cx}" y1="{cy+10}" x2="{cx}" y2="{cy+16}" stroke="#1e293b" stroke-width="2.2" stroke-linecap="round"/>
        <line x1="{cx-6}" y1="{cy+16}" x2="{cx+6}" y2="{cy+16}" stroke="#1e293b" stroke-width="2.2" stroke-linecap="round"/>"""
    elif kind == "mel":
        glyph = f"""
        <rect x="{cx-15}" y="{cy-12}" width="30" height="24" rx="4" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>
        <path d="M {cx-11} {cy+6} L {cx-6} {cy-4} L {cx-1} {cy+3} L {cx+4} {cy-8} L {cx+9} {cy+1} L {cx+12} {cy-2}" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>"""
    elif kind == "transformer":
        glyph = f"""
        <rect x="{cx-15}" y="{cy-14}" width="30" height="8" rx="3" fill="#2563eb"/>
        <rect x="{cx-15}" y="{cy-4}" width="30" height="8" rx="3" fill="#60a5fa"/>
        <rect x="{cx-15}" y="{cy+6}" width="30" height="8" rx="3" fill="#93c5fd"/>
        <circle cx="{cx-9}" cy="{cy-10}" r="1.5" fill="#fff"/><circle cx="{cx-9}" cy="{cy}" r="1.5" fill="#fff"/><circle cx="{cx-9}" cy="{cy+10}" r="1.5" fill="#fff"/>"""
    elif kind == "pitch":
        glyph = f"""
        <path d="M {cx-15} {cy+8} C {cx-8} {cy+8}, {cx-8} {cy-10}, {cx} {cy-10} C {cx+8} {cy-10}, {cx+8} {cy+4}, {cx+15} {cy-4}" fill="none" stroke="#059669" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="{cx}" cy="{cy-10}" r="3" fill="#059669"/>
        <circle cx="{cx+15}" cy="{cy-4}" r="3" fill="#10b981"/>"""
    elif kind == "vits":
        glyph = f"""
        <circle cx="{cx}" cy="{cy}" r="15" fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>
        <path d="M {cx-11} {cy} Q {cx-6} {cy-12} {cx} {cy} T {cx+11} {cy}" fill="none" stroke="#2563eb" stroke-width="2.4" stroke-linecap="round"/>
        <circle cx="{cx-11}" cy="{cy}" r="2.2" fill="#1d4ed8"/><circle cx="{cx+11}" cy="{cy}" r="2.2" fill="#1d4ed8"/>"""
    elif kind == "speaker":
        glyph = f"""
        <path d="M {cx-13} {cy-5} L {cx-6} {cy-5} L {cx+2} {cy-12} L {cx+2} {cy+12} L {cx-6} {cy+5} L {cx-13} {cy+5} Z" fill="#059669"/>
        <path d="M {cx+6} {cy-6} A 9 9 0 0 1 {cx+6} {cy+6}" fill="none" stroke="#059669" stroke-width="2.2" stroke-linecap="round"/>
        <path d="M {cx+10} {cy-10} A 14 14 0 0 1 {cx+10} {cy+10}" fill="none" stroke="#34d399" stroke-width="2.2" stroke-linecap="round"/>"""
    elif kind == "gui":
        glyph = f"""
        <rect x="{cx-16}" y="{cy-13}" width="32" height="26" rx="4" fill="#f8fafc" stroke="#334155" stroke-width="1.8"/>
        <line x1="{cx-16}" y1="{cy-6}" x2="{cx+16}" y2="{cy-6}" stroke="#cbd5e1" stroke-width="1.4"/>
        <circle cx="{cx-11}" cy="{cy-9.5}" r="1.4" fill="#ef4444"/><circle cx="{cx-7}" cy="{cy-9.5}" r="1.4" fill="#f59e0b"/><circle cx="{cx-3}" cy="{cy-9.5}" r="1.4" fill="#10b981"/>
        <path d="M {cx-11} {cy+5} L {cx-5} {cy} L {cx+1} {cy+6} L {cx+7} {cy-1} L {cx+12} {cy+3}" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round"/>"""
    elif kind == "pytorch":
        glyph = f"""
        <path d="M {cx+2} {cy-14} C {cx+11} {cy-9} {cx+14} {cy+2} {cx+8} {cy+10} C {cx+2} {cy+17} {cx-9} {cy+15} {cx-12} {cy+6} C {cx-15} {cy-2} {cx-9} {cy-10} {cx-2} {cy-13}" fill="none" stroke="#ee4c2c" stroke-width="3" stroke-linecap="round"/>
        <circle cx="{cx+5}" cy="{cy-10}" r="2.8" fill="#ee4c2c"/>"""
    elif kind == "quant":
        glyph = f"""
        <rect x="{cx-15}" y="{cy-14}" width="13" height="13" rx="3" fill="#7c3aed"/>
        <rect x="{cx+2}" y="{cy-14}" width="13" height="13" rx="3" fill="#a78bfa"/>
        <rect x="{cx-15}" y="{cy+2}" width="13" height="13" rx="3" fill="#c4b5fd"/>
        <rect x="{cx+2}" y="{cy+2}" width="13" height="13" rx="3" fill="#2563eb"/>
        <text x="{cx-8.5}" y="{cy-4}" font-family="{FONT_MONO}" font-size="8" font-weight="700" fill="#fff" text-anchor="middle">4b</text>
        <text x="{cx+8.5}" y="{cy-4}" font-family="{FONT_MONO}" font-size="8" font-weight="700" fill="#fff" text-anchor="middle">6b</text>
        <text x="{cx+8.5}" y="{cy+11.5}" font-family="{FONT_MONO}" font-size="8" font-weight="700" fill="#fff" text-anchor="middle">8b</text>"""
    elif kind == "corpus":
        glyph = f"""
        <ellipse cx="{cx}" cy="{cy-10}" rx="13" ry="5" fill="#fef3c7" stroke="#d97706" stroke-width="1.8"/>
        <path d="M {cx-13} {cy-10} L {cx-13} {cy+9} A 13 5 0 0 0 {cx+13} {cy+9} L {cx+13} {cy-10}" fill="none" stroke="#d97706" stroke-width="1.8"/>
        <path d="M {cx-13} {cy} A 13 5 0 0 0 {cx+13} {cy}" fill="none" stroke="#f59e0b" stroke-width="1.6"/>"""
    else:
        glyph = f'<circle cx="{cx}" cy="{cy}" r="12" fill="#2563eb"/>'
    return tile + glyph


def _node(kind: str, cx: float, cy: float, name: str, role: str, role2: str = "") -> str:
    extra = f'<text x="{cx}" y="{cy+69}" class="nrole">{role2}</text>' if role2 else ""
    return f"""  <g>
    {_icon_svg(kind, cx, cy)}
    <text x="{cx}" y="{cy+44}" class="nname">{name}</text>
    <text x="{cx}" y="{cy+57}" class="nrole">{role}</text>
    {extra}
  </g>"""


def build_architecture_svg(theme_name: str, v6_bench_label: str) -> str:
    t = THEMES[theme_name]
    w, h = 1120, 670
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
{_svg_defs(t)}
  <!-- Background graph paper -->
  <rect width="{w}" height="{h}" rx="14" fill="{t['paper']}"/>
  <rect width="{w}" height="{h}" rx="14" fill="url(#grid)"/>
  <rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="13.5" fill="none" stroke="{t['rule']}" stroke-width="1.5"/>

  <!-- Header -->
  <text x="32" y="36" class="mono" font-size="11" font-weight="700" fill="{t['accent']}" letter-spacing="0.08em">ARCHITECTURE // STACK-DIAGRAM STYLE</text>
  <text x="{w-32}" y="36" class="mono" font-size="11" fill="{t['muted']}" text-anchor="end">Online 120–140 ms  |  Offline 48 kHz Studio  |  MIT License</text>
  <text x="32" y="64" class="title" font-size="21">MVC-MLX v6 — Apple Silicon 48 kHz Real-Time &amp; Offline Voice Conversion</text>
  <line x1="32" y1="80" x2="{w-32}" y2="80" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Group 1: Apple Silicon MLX Inference Engine -->
  <rect x="32" y="102" width="1056" height="316" rx="14" fill="{t['accent_tint']}" stroke="{t['accent_soft']}" stroke-width="1.6"/>
  <text x="48" y="125" class="glabel" fill="{t['accent']}">Pure Swift Apple Silicon Runtime  (mlx-swift · Zero Python · Unified Memory · {v6_bench_label})</text>

  <!-- Nested Group: Causal Distilled Frontends -->
  <rect x="324" y="140" width="234" height="258" rx="12" fill="none" stroke="{t['accent_soft']}" stroke-width="1.4" stroke-dasharray="6 4"/>
  <text x="338" y="160" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">CAUSAL FRONTENDS (ZERO LEAK)</text>

  <!-- Nested Group: MVC v6 Synthesis Core -->
  <rect x="614" y="140" width="246" height="258" rx="12" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1.4"/>
  <text x="628" y="160" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">MVC v6 SYNTHESIS (48 kHz)</text>

  <!-- Nodes inside MLX Runtime -->
  {_node("mic", 96, 250, "Audio Input", "16 kHz PCM / WAV", "20–40 ms chunk")}
  {_node("mel", 232, 250, "CausalLogMel", "128-bin shared", "zero lookahead")}
  {_node("transformer", 441, 208, "ContentStudent-v3", "10.4M Causal Transf.", "20/40 ms LA · 2.6ms")}
  {_node("pitch", 441, 326, "RMVPEStudent + P2", "3.16M Causal F0", "20 ms LA · 1.4ms")}
  {_node("vits", 737, 248, "MVC v6 VITS Flow", "512ch NSF-HiFiGAN", "ContPhase · 28.7M")}
  {_node("speaker", 992, 210, "48 kHz Output", "Online / Offline", "CoreAudio / WAV")}
  {_node("gui", 992, 330, "MVCStudio (SwiftUI)", "Pure Swift · Zero Py", "In-Process mlx-swift")}

  <!-- Primary Flow Edges (MLX Runtime) -->
  <path d="M 127 250 L 201 250" fill="none" stroke="{t['accent']}" stroke-width="2.2" marker-end="url(#arrAccent)"/>
  <text x="164" y="241" class="elabel elabel-a">16k f32</text>

  <path d="M 263 242 L 294 242 Q 302 242 302 234 L 302 216 Q 302 208 310 208 L 410 208" fill="none" stroke="{t['accent']}" stroke-width="2.2" marker-end="url(#arrAccent)"/>
  <path d="M 263 258 L 294 258 Q 302 258 302 266 L 302 318 Q 302 326 310 326 L 410 326" fill="none" stroke="{t['accent']}" stroke-width="2.2" marker-end="url(#arrAccent)"/>
  <text x="302" y="198" class="elabel elabel-a">mel [T,128]</text>

  <path d="M 472 208 L 574 208 Q 582 208 582 216 L 582 232 Q 582 240 590 240 L 706 240" fill="none" stroke="{t['accent']}" stroke-width="2.2" marker-end="url(#arrAccent)"/>
  <text x="582" y="198" class="elabel elabel-a">768d phone</text>

  <path d="M 472 326 L 574 326 Q 582 326 582 318 L 582 264 Q 582 256 590 256 L 706 256" fill="none" stroke="{t['green']}" stroke-width="2.2" marker-end="url(#arrGreen)"/>
  <text x="582" y="346" class="elabel elabel-g">F0 Hz + UV</text>

  <path d="M 768 240 L 892 240 Q 900 240 900 232 L 900 218 Q 900 210 908 210 L 961 210" fill="none" stroke="{t['green']}" stroke-width="2.4" marker-end="url(#arrGreen)"/>
  <text x="900" y="200" class="elabel elabel-g">48k PCM (ContPhase)</text>

  <path d="M 992 282 L 992 299" fill="none" stroke="{t['muted']}" stroke-width="1.8" marker-end="url(#arrNeutral)"/>
  <path d="M 961 330 L 882 330 Q 874 330 874 322 L 874 274 Q 874 266 866 266 L 768 266" fill="none" stroke="{t['muted']}" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#arrNeutral)"/>
  <text x="846" y="348" class="elabel">MVCEngine · Zero-Copy Voice</text>

  <!-- Group 2: PyTorch Distillation & Adaptation -->
  <rect x="32" y="442" width="710" height="174" rx="14" fill="{t['orange_tint']}" stroke="{t['orange_soft']}" stroke-width="1.6"/>
  <text x="48" y="465" class="glabel" fill="{t['orange']}">Base Model Pretraining &amp; Distillation  (PyTorch · Native 48 kHz Corpus)</text>

  {_node("corpus", 122, 522, "48 kHz Corpus", "Target + Multi-Spk", "Clean + Aug views")}
  {_node("pytorch", 364, 522, "Student Distillation", "ContentVec + RMVPE", "Causal L20/L40 loss")}
  {_node("vits", 622, 522, "MIT f0G48k Adapt", "FP32 VITS + HiFiGAN", "70% Stu / 30% Tch")}

  <path d="M 153 522 L 333 522" fill="none" stroke="{t['orange']}" stroke-width="2" marker-end="url(#arrOrange)"/>
  <text x="243" y="512" class="elabel elabel-o">48k/16k pairs</text>
  <path d="M 395 522 L 591 522" fill="none" stroke="{t['orange']}" stroke-width="2" marker-end="url(#arrOrange)"/>
  <text x="493" y="512" class="elabel elabel-o">distilled students</text>

  <!-- Group 3: Export & On-Device MLX LoRA -->
  <rect x="766" y="442" width="322" height="174" rx="14" fill="{t['purple_tint']}" stroke="{t['purple_soft']}" stroke-width="1.6"/>
  <text x="782" y="465" class="glabel" fill="{t['purple']}">On-Device MLX LoRA &amp; Quantization</text>

  {_node("quant", 927, 522, "Swift MLX LoRA / oQ4e", "On-Device Speaker Adapt", "Zero Py · ~4 MB / Merge")}

  <!-- Offline dashed deploy arrows -->
  <path d="M 653 522 L 896 522" fill="none" stroke="{t['muted']}" stroke-width="1.8" stroke-dasharray="6 4" marker-end="url(#arrNeutral)"/>
  <text x="754" y="512" class="elabel">strip enc_q</text>

  <path d="M 927 491 L 927 429 Q 927 421 919 421 L 745 421 Q 737 421 737 413 L 737 322" fill="none" stroke="{t['muted']}" stroke-width="1.8" stroke-dasharray="6 4" marker-end="url(#arrNeutral)"/>
  <text x="836" y="416" class="elabel">deploy weights (.safetensors)</text>

  <!-- Footer Legend -->
  <line x1="32" y1="636" x2="{w-32}" y2="636" stroke="{t['rule']}" stroke-width="1"/>
  <line x1="36" y1="653" x2="58" y2="653" stroke="{t['accent']}" stroke-width="2.4"/>
  <text x="66" y="657" class="mono" font-size="10.5" fill="{t['muted']}">Primary Realtime Flow</text>
  <line x1="226" y1="653" x2="248" y2="653" stroke="{t['green']}" stroke-width="2.4"/>
  <text x="256" y="657" class="mono" font-size="10.5" fill="{t['muted']}">ContPhase 48 kHz Path</text>
  <line x1="422" y1="653" x2="444" y2="653" stroke="{t['muted']}" stroke-width="1.8" stroke-dasharray="5 4"/>
  <text x="452" y="657" class="mono" font-size="10.5" fill="{t['muted']}">Offline / Control</text>
  <text x="{w-32}" y="657" class="mono" font-size="10.5" fill="{t['muted']}" text-anchor="end">inspired by caru-ini/stack-diagram · tkgstrator/mvc-mlx</text>
</svg>
"""


def build_benchmark_online_svg(theme_name: str, v6_m1_str: str) -> str:
    t = THEMES[theme_name]
    w, h = 1120, 690

    # Left panel: Total Algorithmic Latency strictly sorted ascending (lower is better)
    rows_lat = [
        ("1. Beatrice v2 (24 kHz)", 80, "CPU RT", "UTMOS 1.772 · Sim 0.933 · Cont 0.661", t["muted"], False),
        ("2. MVC Small (24 kHz)", 100, "8.8 ms (M1U)", "UTMOS 2.519 · Sim 0.959 · Cont 0.728", t["muted"], False),
        ("3. MVC v6 Hybrid (48 kHz)", 120, v6_m1_str, "UTMOS 2.227 · Sim 0.944 · Cont 0.692", t["green"], True),
        ("4. MVC v5 NSF-HiFi (48 kHz)", 120, "19.0 ms (M1U)", "UTMOS 2.338 · Sim 0.941 · Cont 0.720", t["muted"], False),
        ("5. RVC v2 Online (40 kHz)", 120, "55.0 ms (GPU)", "UTMOS 2.011 · Sim 0.947 · Cont 0.669", t["red"], False),
        ("6. MVC v6 PureOn (48 kHz)", 140, v6_m1_str, "UTMOS 2.253 · Sim 0.943 · Cont 0.710", t["accent"], True),
        ("7. MVC v6 Hybrid (48 kHz)", 140, v6_m1_str, "UTMOS 2.256 · Sim 0.944 · Cont 0.698", t["green"], True),
        ("8. MVC v4.1 Snake (48 kHz)", 140, "30.0 ms (M1U)", "UTMOS 2.444 · Sim 0.939 · Cont 0.731", t["muted"], False),
        ("9. RVC v2 Online (40 kHz)", 250, "58.0 ms (GPU)", "UTMOS 2.280 · Sim 0.959 · Cont 0.679", t["orange"], False),
    ]

    lat_bars = []
    y0 = 148
    for idx, (label, ms, hw, note, col, highlight) in enumerate(rows_lat):
        y = y0 + idx * 51
        bw = (ms / 280.0) * 188.0
        bg = f'<rect x="44" y="{y-14}" width="516" height="44" rx="8" fill="{t["accent_tint"] if highlight else "none"}" stroke="{t["accent_soft"] if highlight else "none"}" stroke-width="1"/>' if highlight else ""
        lat_bars.append(f"""  {bg}
  <text x="54" y="{y+1}" class="sans" font-size="11.5" font-weight="{'700' if highlight else '600'}" fill="{t['ink']}">{label}</text>
  <text x="54" y="{y+17}" class="mono" font-size="9.2" fill="{t['muted']}">{hw} · {note}</text>
  <rect x="314" y="{y-7}" width="188" height="15" rx="4" fill="{t['bar_bg']}"/>
  <rect x="314" y="{y-7}" width="{bw:.1f}" height="15" rx="4" fill="{col}"/>
  <text x="{320 + bw:.1f}" y="{y+5}" class="mono" font-size="10.5" font-weight="700" fill="{col}">{ms} ms</text>""")

    # Right bottom panel: 50 Hz Comb Artifact strictly sorted ascending (lower is cleaner)
    comb_rows = [
        ("1. MVC v6 Hybrid (120ms)", 0.99, t["green"]),
        ("2. MVC v6 PureOn (140ms)", 1.50, t["accent"]),
        ("3. MVC Small (24k, 100ms)", 1.91, t["muted"]),
        ("4. Beatrice v2 (24k, 80ms)", 2.63, t["muted"]),
        ("5. RVC v2 Online (250ms)", 3.62, t["orange"]),
        ("6. RVC v2 Online (120ms)", 4.07, t["red"]),
        ("7. MVC v4.1 Snake (140ms)", 5.92, t["red"]),
    ]
    comb_bars = []
    cy0 = 406
    for idx, (label, db, col) in enumerate(comb_rows):
        y = cy0 + idx * 30
        bw = (db / 6.5) * 180.0
        comb_bars.append(f"""  <text x="614" y="{y+11}" class="sans" font-size="11" font-weight="{'700' if idx < 2 else '600'}" fill="{t['ink']}">{label}</text>
  <rect x="826" y="{y}" width="180" height="13" rx="4" fill="{t['bar_bg']}"/>
  <rect x="826" y="{y}" width="{bw:.1f}" height="13" rx="4" fill="{col}"/>
  <text x="{832 + bw:.1f}" y="{y+10}" class="mono" font-size="10" font-weight="700" fill="{col}">+{db:.2f} dB</text>""")

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
{_svg_defs(t)}
  <rect width="{w}" height="{h}" rx="14" fill="{t['paper']}"/>
  <rect width="{w}" height="{h}" rx="14" fill="url(#grid)"/>
  <rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="13.5" fill="none" stroke="{t['rule']}" stroke-width="1.5"/>

  <!-- Header -->
  <text x="32" y="36" class="mono" font-size="11" font-weight="700" fill="{t['accent']}" letter-spacing="0.08em">BENCHMARK // ONLINE REAL-TIME STREAMING (OBJECTIVE METRICS)</text>
  <text x="32" y="62" class="title" font-size="21">既存技術との客観比較 — Online Streaming（厳密因果 · Common Voice JA 全8発話）</text>
  <line x1="32" y1="78" x2="{w-32}" y2="78" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Left Card: Latency strictly ascending -->
  <rect x="32" y="94" width="540" height="552" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="48" y="118" class="title" font-size="13.5">総アルゴリズム遅延（上が低遅延）&amp; 計算時間</text>
  <rect x="428" y="103" width="130" height="22" rx="6" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1"/>
  <text x="493" y="118" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}" text-anchor="middle">↓ 低いほど低遅延</text>
  {''.join(lat_bars)}
  <text x="48" y="628" class="mono" font-size="9.5" fill="{t['muted']}">※ 青/緑ハイライト = MVC v6 (48 kHz)。RVC Online は専用 GPU でも 55–58 ms/chunk。</text>

  <!-- Right Top Card: ContPhase Breakthrough & Content Preservation (best-first) -->
  <rect x="596" y="94" width="492" height="250" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="614" y="118" class="title" font-size="13.5">ContPhase 効果 &amp; 発音明瞭度（上が最良）</text>
  <rect x="946" y="103" width="128" height="22" rx="6" fill="{t['accent_tint']}" stroke="{t['accent_soft']}" stroke-width="1"/>
  <text x="1010" y="118" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}" text-anchor="middle">↑ 高いほど良い</text>

  <text x="614" y="148" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">UTMOS 品質スコア (↑ 高いほど良い / 良い順)</text>

  <text x="614" y="172" class="sans" font-size="11" font-weight="700" fill="{t['ink']}">1. MVC v6 + ContPhase (140ms)</text>
  <rect x="826" y="160" width="140" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="826" y="160" width="120" height="14" rx="4" fill="{t['green']}"/>
  <text x="952" y="171" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">2.256 (+0.234)</text>

  <text x="614" y="197" class="sans" font-size="11" fill="{t['ink']}">2. MVC v6 位相リセット (140ms)</text>
  <rect x="826" y="185" width="140" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="826" y="185" width="94" height="14" rx="4" fill="{t['red']}"/>
  <text x="926" y="196" class="mono" font-size="10.5" font-weight="700" fill="{t['red']}">2.022</text>

  <text x="614" y="222" class="sans" font-size="11" fill="{t['ink']}">3. RVC v2 Online (120ms, GPU)</text>
  <rect x="826" y="210" width="140" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="826" y="210" width="92" height="14" rx="4" fill="{t['orange']}"/>
  <text x="924" y="221" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">2.011 (-0.505)</text>

  <line x1="614" y1="241" x2="1070" y2="241" stroke="{t['rule']}" stroke-width="1"/>
  <text x="614" y="261" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">Lag-Aligned Content Cosine (↑ 高いほど発音保持 / 良い順)</text>

  <text x="614" y="285" class="sans" font-size="11" font-weight="700" fill="{t['ink']}">1. MVC v6 PureOn (140ms)</text>
  <rect x="826" y="274" width="140" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="826" y="274" width="124" height="14" rx="4" fill="{t['accent']}"/>
  <text x="956" y="285" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">0.710</text>

  <text x="614" y="309" class="sans" font-size="11" fill="{t['ink']}">2. RVC v2 Online (250ms)</text>
  <rect x="826" y="298" width="140" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="826" y="298" width="102" height="14" rx="4" fill="{t['orange']}"/>
  <text x="934" y="309" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">0.679</text>

  <text x="614" y="333" class="sans" font-size="11" fill="{t['ink']}">3. RVC v2 Online (120ms)</text>
  <rect x="826" y="322" width="140" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="826" y="322" width="95" height="14" rx="4" fill="{t['red']}"/>
  <text x="927" y="333" class="mono" font-size="10.5" font-weight="700" fill="{t['red']}">0.669</text>

  <!-- Right Bottom Card: 50 Hz Comb Artifact strictly ascending -->
  <rect x="596" y="360" width="492" height="286" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="614" y="384" class="title" font-size="13.5">50 Hz コムノイズ成分（上が最良 · 低い順）</text>
  <rect x="942" y="369" width="132" height="22" rx="6" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1"/>
  <text x="1008" y="384" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}" text-anchor="middle">↓ 低いほどクリア</text>
  {''.join(comb_bars)}
  <text x="614" y="628" class="mono" font-size="9.5" fill="{t['muted']}">※ Comb50: チャンク境界 50 Hz 周期ピーク強度 (dB)。MVC v6 ContPhase で最小。</text>

  <!-- Footer -->
  <text x="32" y="670" class="mono" font-size="10.5" fill="{t['muted']}">全指標: Common Voice JA 8発話平均 · UTMOS (16k評価) / WavLM-Base+ Sim / HuBERT-L9 Lag-Aligned Cos / STFT Comb50</text>
</svg>
"""


def build_benchmark_offline_oq4e_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1120, 560

    # Left panel: Offline Division strictly sorted best-first (lowest 3-10 kHz SFM first)
    off_rows = [
        ("1. RVC v2 Fresh f0G40k (40 kHz)", 2.516, 0.954, 0.728, 0.0054, t["muted"]),
        ("2. RVC v2 Ref (40 kHz)", 2.526, 0.950, 0.759, 0.0200, t["orange"]),
        ("3. MVC v6 Hybrid Off (48 kHz)", 2.331, 0.953, 0.712, 0.0342, t["accent"]),
        ("4. MVC v4.1 Snake Off (48 kHz)", 2.370, 0.950, 0.723, 0.0807, t["muted"]),
        ("5. MVC v5 NSF-HiFi Off (48 kHz)", 2.213, 0.950, 0.707, 0.0857, t["muted"]),
    ]
    off_svg = []
    oy0 = 152
    for i, (name, utmos, sim, cont, sfm, col) in enumerate(off_rows):
        y = oy0 + i * 68
        hi = "MVC v6" in name
        bg = f'<rect x="46" y="{y-14}" width="514" height="58" rx="8" fill="{t["accent_tint"]}" stroke="{t["accent_soft"]}" stroke-width="1"/>' if hi else ""
        sfm_w = min(160.0, (sfm / 0.10) * 160.0)
        off_svg.append(f"""  {bg}
  <text x="56" y="{y+3}" class="sans" font-size="12" font-weight="{'700' if hi else '600'}" fill="{t['ink']}">{name}</text>
  <text x="56" y="{y+20}" class="mono" font-size="10" fill="{t['muted']}">UTMOS {utmos:.3f} (↑) · WavLM Sim {sim:.3f} (↑) · Content {cont:.3f} (↑)</text>
  <text x="56" y="{y+36}" class="mono" font-size="10" fill="{t['ink2']}">3–10kHz SFM (↓ 低いほど自然):</text>
  <rect x="252" y="{y+26}" width="160" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="252" y="{y+26}" width="{sfm_w:.1f}" height="12" rx="3" fill="{col}"/>
  <text x="{258+sfm_w:.1f}" y="{y+36}" class="mono" font-size="10.5" font-weight="700" fill="{col}">{sfm:.4f}</text>""")

    # Right panel: oQ4e Mixed-Precision Quantization (best-first: oQ4e on top, Naive Q4 below)
    oq_cards = [
        ("ContentStudent-v2 (10.4M)", "41.7 MB → 7.7 MB (5.4× 圧縮)", "Cosine Drift vs FP32 (↓ 低いほど高精度 · 上が最良)",
         "oQ4e 4/6b (7.7 MB)", 0.00102, "0.00102 (-64% 誤差)", "Naive Q4 (6.7 MB)", 0.00281, "0.00281", 0.0032),
        ("RMVPEStudent (3.16M)", "12.7 MB → 2.8 MB (4.5× 圧縮)", "Mean Pitch Error (cents, ↓ 低いほど高精度 · 上が最良)",
         "oQ4e 4/6b (2.8 MB)", 1.22, "1.22 c (-72% 誤差)", "Naive Q4 (2.6 MB)", 4.29, "4.29 c", 5.0),
        ("Vocoder MVC Base (21.0M)", "84.1 MB → 18.5 MB (4.6× 圧縮)", "Waveform SNR vs FP32 (↑ 高いほど高精度 · 上が最良)",
         "oQ4e 4/6/8b (18.5 MB)", 35.43, "35.43 dB (+10.1 dB!)", "Naive Q4 (16.7 MB)", 25.38, "25.38 dB", 40.0),
    ]
    oq_svg = []
    qy0 = 152
    for i, (title, comp, metric, l1, v1, t1, l2, v2, t2, vmax) in enumerate(oq_cards):
        y = qy0 + i * 116
        w1 = (v1 / vmax) * 145.0
        w2 = (v2 / vmax) * 145.0
        c1 = t["purple"] if i < 2 else t["green"]
        c2 = t["orange"]
        oq_svg.append(f"""  <rect x="612" y="{y-12}" width="460" height="102" rx="9" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="624" y="{y+6}" class="sans" font-size="12" font-weight="700" fill="{t['ink']}">{title}</text>
  <text x="1060" y="{y+6}" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}" text-anchor="end">{comp}</text>
  <text x="624" y="{y+23}" class="mono" font-size="10" fill="{t['muted']}">{metric}</text>

  <text x="624" y="{y+46}" class="mono" font-size="10.5" font-weight="700" fill="{t['ink']}">{l1}</text>
  <rect x="768" y="{y+36}" width="145" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="768" y="{y+36}" width="{w1:.1f}" height="13" rx="3" fill="{c1}"/>
  <text x="{774+w1:.1f}" y="{y+46}" class="mono" font-size="10" font-weight="700" fill="{c1}">{t1}</text>

  <text x="624" y="{y+72}" class="mono" font-size="10.5" fill="{t['ink2']}">{l2}</text>
  <rect x="768" y="{y+62}" width="145" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="768" y="{y+62}" width="{w2:.1f}" height="13" rx="3" fill="{c2}"/>
  <text x="{774+w2:.1f}" y="{y+72}" class="mono" font-size="10" font-weight="700" fill="{c2}">{t2}</text>""")

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
{_svg_defs(t)}
  <rect width="{w}" height="{h}" rx="14" fill="{t['paper']}"/>
  <rect width="{w}" height="{h}" rx="14" fill="url(#grid)"/>
  <rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="13.5" fill="none" stroke="{t['rule']}" stroke-width="1.5"/>

  <text x="32" y="36" class="mono" font-size="11" font-weight="700" fill="{t['purple']}" letter-spacing="0.08em">BENCHMARK // OFFLINE STUDIO FIDELITY &amp; oQ4e MIXED-PRECISION QUANTIZATION</text>
  <text x="32" y="62" class="title" font-size="21">Offline 品質比較（対 RVC v2）&amp; oQ4e 混合精度量子化（imatrix + LSQ）</text>
  <line x1="32" y1="78" x2="{w-32}" y2="78" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Left Card: Offline Division -->
  <rect x="32" y="94" width="540" height="422" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="48" y="118" class="title" font-size="14">Offline Division（上が最良 · SFM 低い順）</text>
  <rect x="434" y="103" width="124" height="22" rx="6" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1"/>
  <text x="496" y="118" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}" text-anchor="middle">SFM ↓ 低いほど自然</text>
  {''.join(off_svg)}
  <text x="48" y="500" class="mono" font-size="10" fill="{t['muted']}">※ MVC v6 は単一モデルで Online (140ms) と Offline (48kHz Studio) の両方をカバー</text>

  <!-- Right Card: oQ4e Quantization -->
  <rect x="596" y="94" width="492" height="422" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="614" y="118" class="title" font-size="13">oQ4e 量子化（Naive Q4 比 0.46–0.59× 誤差）</text>
  <rect x="954" y="103" width="120" height="22" rx="6" fill="{t['purple_tint']}" stroke="{t['purple_soft']}" stroke-width="1"/>
  <text x="1014" y="118" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}" text-anchor="middle">MLX QMM 互換</text>
  {''.join(oq_svg)}
  <text x="614" y="500" class="mono" font-size="10" fill="{t['muted']}">※ Apple M1 Ultra MLX 0.32.5 実測 (500 iters · held-out CV-JA)</text>

  <text x="32" y="540" class="mono" font-size="10.5" fill="{t['muted']}">oQ4e: activation-weighted imatrix + least-squares scale/zero-point refit + sensitivity-guided 4/6/8-bit allocation</text>
</svg>
"""


def build_benchmark_speed_svg(theme_name: str, lora_step_label: str) -> str:
    t = THEMES[theme_name]
    w, h = 1120, 610

    # Left panel: Online chunk compute time strictly ascending (fastest first)
    speed_rows = [
        ("1. MVC Stage 3.5 Small (24 kHz)", 8.8, "M1 Ultra · 20ms chunk · RTF 0.44", t["muted"], False),
        ("2. MVC v6 Pure Swift (48 kHz)", 16.5, "M1 Ultra · 20ms chunk · p95 19.0ms · RTF 0.83", t["green"], True),
        ("3. MVC v5 NSF-HiFiGAN (48 kHz)", 19.0, "M1 Ultra · 20ms chunk · RTF 0.95", t["muted"], False),
        ("4. MVC v4.1 Snake (48 kHz)", 30.0, "M1 Ultra · 40ms chunk · RTF 0.75", t["muted"], False),
        ("5. RVC v2 Online 120ms (40 kHz)", 55.0, "専用 GPU · 20ms枠超過 (長チャンク必須)", t["orange"], False),
        ("6. RVC v2 Online 250ms (40 kHz)", 58.0, "専用 GPU · 20ms枠超過 (長チャンク必須)", t["red"], False),
    ]
    bars_left = []
    y0 = 152
    bar_x = 296
    bar_max = 198.0
    max_ms = 65.0
    rt20_x = bar_x + (20.0 / max_ms) * bar_max
    for idx, (label, ms, sub, col, hi) in enumerate(speed_rows):
        y = y0 + idx * 66
        bw = (ms / max_ms) * bar_max
        bg = f'<rect x="44" y="{y-14}" width="516" height="54" rx="8" fill="{t["green_tint"]}" stroke="{t["green_soft"]}" stroke-width="1"/>' if hi else ""
        bars_left.append(f"""  {bg}
  <text x="54" y="{y+3}" class="sans" font-size="11.5" font-weight="{'700' if hi else '600'}" fill="{t['ink']}">{label}</text>
  <text x="54" y="{y+20}" class="mono" font-size="9.2" fill="{t['muted']}">{sub}</text>
  <rect x="{bar_x}" y="{y-7}" width="{bar_max:.0f}" height="15" rx="4" fill="{t['bar_bg']}"/>
  <rect x="{bar_x}" y="{y-7}" width="{bw:.1f}" height="15" rx="4" fill="{col}"/>
  <text x="{bar_x + bw + 6:.1f}" y="{y+5}" class="mono" font-size="10.5" font-weight="700" fill="{col}">{ms:.1f} ms</text>""")

    # Right top panel: Offline throughput (xRT, highest first)
    off_speed = [
        ("1. MVC v6 長尺バッチ (48 kHz · 6.84s→363ms)", 18.8, "1分音声を約 3.2 秒", t["accent"]),
        ("2. MVC v6 Pure Swift (48 kHz · 1.00s→86ms)", 11.6, "単発クリップ &lt; 0.1 秒", t["green"]),
        ("3. リアルタイム等倍ライン (1.0× RT)", 1.0, "基準", t["muted"]),
    ]
    bars_off = []
    oy0 = 152
    for idx, (label, xrt, note, col) in enumerate(off_speed):
        y = oy0 + idx * 44
        bw = max(6.0, (xrt / 20.0) * 190.0)
        bars_off.append(f"""  <text x="614" y="{y+1}" class="sans" font-size="11" font-weight="{'700' if idx < 2 else '500'}" fill="{t['ink']}">{label}</text>
  <rect x="614" y="{y+9}" width="190" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="614" y="{y+9}" width="{bw:.1f}" height="12" rx="3" fill="{col}"/>
  <text x="{620+bw:.1f}" y="{y+19}" class="mono" font-size="10.5" font-weight="700" fill="{col}">{xrt:.1f}× RT ({note})</text>""")

    # Right bottom panel: Pipeline stage breakdown (stacked horizontal bar) + KPI tiles
    stages = [
        ("Content-v3", 2.6, t["accent"]),
        ("RMVPE", 1.4, t["green"]),
        ("VITS48", 10.3, t["purple"]),
        ("Mel/Audio", 2.2, t["orange"]),
    ]
    total_s = sum(v for _, v, _ in stages)
    sx = 614.0
    sw_total = 454.0
    seg_svg = []
    leg_svg = []
    lx = 614
    for name, ms, col in stages:
        sw = (ms / total_s) * sw_total
        seg_svg.append(f'<rect x="{sx:.1f}" y="384" width="{max(2.0, sw - 2):.1f}" height="22" rx="4" fill="{col}"/>')
        if sw > 42:
            seg_svg.append(f'<text x="{sx + sw/2:.1f}" y="399" class="mono" font-size="9.5" font-weight="700" fill="#ffffff" text-anchor="middle">{ms:.1f}ms</text>')
        leg_svg.append(f'<rect x="{lx}" y="416" width="9" height="9" rx="2" fill="{col}"/><text x="{lx+13}" y="424" class="mono" font-size="9.5" fill="{t["ink2"]}">{name} {ms:.1f}ms</text>')
        sx += sw
        lx += 114

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
{_svg_defs(t)}
  <rect width="{w}" height="{h}" rx="14" fill="{t['paper']}"/>
  <rect width="{w}" height="{h}" rx="14" fill="url(#grid)"/>
  <rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="13.5" fill="none" stroke="{t['rule']}" stroke-width="1.5"/>

  <text x="32" y="36" class="mono" font-size="11" font-weight="700" fill="{t['green']}" letter-spacing="0.08em">BENCHMARK // CONVERSION SPEED &amp; THROUGHPUT (PURE SWIFT MLX · ZERO PYTHON)</text>
  <text x="32" y="62" class="title" font-size="21">変換速度・スループット実測（Apple M1 Ultra · Pure Swift mlx-swift vs RVC v2）</text>
  <line x1="32" y1="78" x2="{w-32}" y2="78" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Left Card: Online Compute Speed -->
  <rect x="32" y="94" width="540" height="476" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="48" y="118" class="title" font-size="13.5">Online チャンク処理時間（上が高速 · 速い順）</text>
  <rect x="434" y="103" width="124" height="22" rx="6" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1"/>
  <text x="496" y="118" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}" text-anchor="middle">↓ 短いほど高速</text>
  <line x1="{rt20_x:.1f}" y1="136" x2="{rt20_x:.1f}" y2="544" stroke="{t['green']}" stroke-width="1.3" stroke-dasharray="4 3"/>
  <text x="{rt20_x + 4:.1f}" y="544" class="mono" font-size="9.2" font-weight="700" fill="{t['green']}">20ms RT上限 (RTF=1.0)</text>
  {''.join(bars_left)}
  <text x="48" y="558" class="mono" font-size="9.5" fill="{t['muted']}">※ Pure Swift mlx-swift (Release + Metal グラフ融合) は p95=18.95ms でも 20ms 枠内</text>

  <!-- Right Top Card: Offline Speed -->
  <rect x="596" y="94" width="492" height="214" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="614" y="118" class="title" font-size="13.5">Offline 48 kHz ファイル変換速度（上が高速）</text>
  <rect x="954" y="103" width="120" height="22" rx="6" fill="{t['accent_tint']}" stroke="{t['accent_soft']}" stroke-width="1"/>
  <text x="1014" y="118" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}" text-anchor="middle">↑ 高いほど高速</text>
  {''.join(bars_off)}
  <text x="614" y="294" class="mono" font-size="9.5" fill="{t['muted']}">※ 同一 .safetensors 重みで Online / Offline 両対応・変換品質劣化ゼロ</text>

  <!-- Right Bottom Card: Stage Breakdown & Runtime KPIs -->
  <rect x="596" y="324" width="492" height="246" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="614" y="348" class="title" font-size="13.5">20 ms チャンク処理内訳（計 16.5 ms）&amp; ランタイム指標</text>
  <text x="614" y="370" class="mono" font-size="10" fill="{t['muted']}">Apple M1 Ultra · FP16 Decoder + FP32 Flow · In-Process SwiftUI</text>
  {''.join(seg_svg)}
  {''.join(leg_svg)}

  <!-- 3 Flat KPI Tiles -->
  <rect x="614" y="446" width="144" height="72" rx="8" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="626" y="465" class="mono" font-size="9.5" fill="{t['muted']}">VOICE SWITCH</text>
  <text x="626" y="489" class="mono" font-size="16" font-weight="700" fill="{t['green']}">&lt; 1 ms</text>
  <text x="626" y="506" class="mono" font-size="9" fill="{t['muted']}">Zero-Copy 切替</text>

  <rect x="770" y="446" width="144" height="72" rx="8" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="782" y="465" class="mono" font-size="9.5" fill="{t['muted']}">ONLINE P50 / P95</text>
  <text x="782" y="489" class="mono" font-size="14.5" font-weight="700" fill="{t['accent']}">16.5 / 19.0ms</text>
  <text x="782" y="506" class="mono" font-size="9" fill="{t['muted']}">48 kHz フル推論</text>

  <rect x="926" y="446" width="144" height="72" rx="8" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="938" y="465" class="mono" font-size="9.5" fill="{t['muted']}">MLX LORA TRAIN</text>
  <text x="938" y="489" class="mono" font-size="14.5" font-weight="700" fill="{t['purple']}">{lora_step_label}</text>
  <text x="938" y="506" class="mono" font-size="9" fill="{t['muted']}">On-Device Swift</text>

  <text x="614" y="550" class="mono" font-size="9.5" fill="{t['muted']}">※ 推論・ボイス切替・LoRA 学習のすべてが Python 不要の単一ネイティブアプリで完結</text>

  <text x="32" y="592" class="mono" font-size="10.5" fill="{t['muted']}">実測環境: Apple M1 Ultra (macOS / mlx-swift Release) · 比較対象: RVC v2 Online (専用 GPU)</text>
</svg>
"""


def _card_shell(w: int, h: int, t: Dict[str, str], eyebrow: str, eyebrow_col: str, title: str, badge_text: str, badge_bg: str, badge_stroke: str, badge_col: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
{_svg_defs(t)}
  <rect width="{w}" height="{h}" rx="14" fill="{t['paper']}"/>
  <rect width="{w}" height="{h}" rx="14" fill="url(#grid)"/>
  <rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="13.5" fill="none" stroke="{t['rule']}" stroke-width="1.5"/>
  <text x="28" y="30" class="mono" font-size="10.5" font-weight="700" fill="{eyebrow_col}" letter-spacing="0.08em">{eyebrow}</text>
  <rect x="{w-224}" y="16" width="196" height="24" rx="6" fill="{badge_bg}" stroke="{badge_stroke}" stroke-width="1"/>
  <text x="{w-126}" y="32" class="mono" font-size="10.5" font-weight="700" fill="{badge_col}" text-anchor="middle">{badge_text}</text>
  <text x="28" y="54" class="title" font-size="18.5">{title}</text>
  <line x1="28" y1="68" x2="{w-28}" y2="68" stroke="{t['rule']}" stroke-width="1"/>"""


def build_feature_advantage_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1040, 290
    head = _card_shell(
        w, h, t,
        "01 // ADVANTAGE OVER RVC v2 ONLINE", t["green"],
        "既存技術に劣らない品質と、リアルタイム低遅延（120–140 ms）での圧倒的優位性",
        "48 kHz Native · 120ms RT", t["green_tint"], t["green_soft"], t["green"],
    )
    return head + f"""
  <!-- Left Panel: Comb50 + Content Cosine -->
  <rect x="28" y="84" width="484" height="176" rx="10" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.2"/>

  <text x="44" y="108" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">50 Hz コムノイズ（↓ 低いほどクリア）</text>
  <text x="44" y="130" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">MVC-MLX v6</text>
  <rect x="164" y="119" width="210" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="119" width="46" height="13" rx="3" fill="{t['green']}"/>
  <text x="218" y="130" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">+0.99 dB (-76% ノイズ)</text>

  <text x="44" y="152" class="mono" font-size="10.5" fill="{t['muted']}">RVC v2 Online</text>
  <rect x="164" y="141" width="210" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="141" width="190" height="13" rx="3" fill="{t['red']}"/>
  <text x="362" y="152" class="mono" font-size="10.5" font-weight="700" fill="{t['red']}">+4.07 dB</text>

  <line x1="44" y1="168" x2="496" y2="168" stroke="{t['rule']}" stroke-width="1"/>
  <text x="44" y="190" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">発音保持 Content Cosine（↑ 高いほど発音が明瞭）</text>
  <text x="44" y="212" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">MVC-MLX v6</text>
  <rect x="164" y="201" width="210" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="201" width="182" height="13" rx="3" fill="{t['green']}"/>
  <text x="354" y="212" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">0.710</text>

  <text x="44" y="234" class="mono" font-size="10.5" fill="{t['muted']}">RVC v2 Online</text>
  <rect x="164" y="223" width="210" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="223" width="152" height="13" rx="3" fill="{t['orange']}"/>
  <text x="324" y="234" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">0.669</text>

  <!-- Right Panel: Compute Speed + Offline Similarity -->
  <rect x="528" y="84" width="484" height="176" rx="10" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.2"/>

  <text x="544" y="108" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">チャンク計算時間（↓ 短いほど高速・低負荷）</text>
  <text x="544" y="130" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">MVC-MLX (M1U)</text>
  <rect x="664" y="119" width="210" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="664" y="119" width="58" height="13" rx="3" fill="{t['accent']}"/>
  <text x="730" y="130" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">16.5 ms (3.3× 高速)</text>

  <text x="544" y="152" class="mono" font-size="10.5" fill="{t['muted']}">RVC v2 (GPU)</text>
  <rect x="664" y="141" width="210" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="664" y="141" width="194" height="13" rx="3" fill="{t['orange']}"/>
  <text x="866" y="152" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">55.0 ms</text>

  <line x1="544" y1="168" x2="996" y2="168" stroke="{t['rule']}" stroke-width="1"/>
  <text x="544" y="190" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">オフライン話者類似度 WavLM Sim（単一モデルで RVC 相当）</text>
  <text x="544" y="212" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">MVC-MLX (48k)</text>
  <rect x="664" y="201" width="210" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="664" y="201" width="198" height="13" rx="3" fill="{t['accent']}"/>
  <text x="870" y="212" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">0.953</text>

  <text x="544" y="234" class="mono" font-size="10.5" fill="{t['muted']}">RVC v2 (40k)</text>
  <rect x="664" y="223" width="210" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="664" y="223" width="199" height="13" rx="3" fill="{t['muted']}"/>
  <text x="871" y="234" class="mono" font-size="10.5" font-weight="700" fill="{t['muted']}">0.954</text>

  <text x="28" y="278" class="mono" font-size="10" fill="{t['muted']}">Common Voice JA 全 8 発話平均 · RVC 120ms は UTMOS -0.505 低下に対し MVC v6 ContPhase は安定動作</text>
</svg>
"""


def build_feature_lora_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1040, 290
    head = _card_shell(
        w, h, t,
        "02 // ON-DEVICE MLX LORA ADAPTATION", t["purple"],
        "オンデバイス LoRA 学習（RVC 比で圧倒的に軽量・高速・推論オーバーヘッドゼロ）",
        "推論速度への影響 +0.0 ms", t["green_tint"], t["green_soft"], t["green"],
    )
    return head + f"""
  <!-- Left Panel: Size & Training Time Bars -->
  <rect x="28" y="84" width="548" height="176" rx="10" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.2"/>

  <text x="44" y="108" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">モデルサイズ比較（ベース凍結・差分約 2% のみ保存）</text>
  <text x="44" y="130" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}">MVC-MLX LoRA</text>
  <rect x="168" y="119" width="224" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="168" y="119" width="15" height="13" rx="3" fill="{t['purple']}"/>
  <text x="190" y="130" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}">~3–6 MB (RVC 比 1/15!)</text>

  <text x="44" y="152" class="mono" font-size="10.5" fill="{t['muted']}">RVC フルモデル</text>
  <rect x="168" y="141" width="224" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="168" y="141" width="210" height="13" rx="3" fill="{t['orange']}"/>
  <text x="386" y="152" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">~55–72 MB</text>

  <line x1="44" y1="168" x2="560" y2="168" stroke="{t['rule']}" stroke-width="1"/>
  <text x="44" y="190" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">新しい声の学習時間（全やり直し不要・Mac 単体で完結）</text>
  <text x="44" y="212" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">MVC LoRA (Mac)</text>
  <rect x="168" y="201" width="224" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="168" y="201" width="32" height="13" rx="3" fill="{t['green']}"/>
  <text x="208" y="212" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">約 2〜10 分 (200–1000 step)</text>

  <text x="44" y="234" class="mono" font-size="10.5" fill="{t['muted']}">RVC フル再学習</text>
  <rect x="168" y="223" width="224" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="168" y="223" width="210" height="13" rx="3" fill="{t['orange']}"/>
  <text x="386" y="234" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">30 分〜数時間</text>

  <!-- Right Panel: 3 Clear Metric Cards -->
  <rect x="592" y="84" width="420" height="52" rx="9" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.2"/>
  <text x="608" y="103" class="mono" font-size="9.5" fill="{t['muted']}">必要な音声データ目安 (.wav / .m4a / .mp3 / .flac)</text>
  <text x="608" y="124" class="sans" font-size="13.5" font-weight="700" fill="{t['ink']}">クリーン音声 5〜30 分（50〜300 ファイル）</text>

  <rect x="592" y="146" width="420" height="52" rx="9" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1.2"/>
  <text x="608" y="165" class="mono" font-size="9.5" fill="{t['green']}">推論時の速度劣化・マージ誤差</text>
  <text x="608" y="186" class="mono" font-size="13.5" font-weight="700" fill="{t['green']}">速度低下 +0.0 ms · マージ誤差 MAE 3.0e-6 (実質 0)</text>

  <rect x="592" y="208" width="420" height="52" rx="9" fill="{t['purple_tint']}" stroke="{t['purple_soft']}" stroke-width="1.2"/>
  <text x="608" y="227" class="mono" font-size="9.5" fill="{t['purple']}">Apple M1 Ultra 実測学習スループット</text>
  <text x="608" y="248" class="mono" font-size="13.5" font-weight="700" fill="{t['purple']}">~0.6 s / step · ロード時 &lt; 5 ms で自動マージ</text>

  <text x="28" y="278" class="mono" font-size="10" fill="{t['muted']}">アプリ内「LoRA 学習 (MLX)」からフォルダ指定のみで学習完了・ボイス一覧へ自動登録＆ホットロード</text>
</svg>
"""


def build_feature_swift_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1040, 290
    head = _card_shell(
        w, h, t,
        "03 // ZERO-PYTHON PURE SWIFT DIRECT EXECUTION", t["accent"],
        "完全 Python レス・Pure Swift (mlx-swift) 直結による超低オーバーヘッド",
        "IPC / 通信遅延 = 0.0 ms", t["accent_tint"], t["accent_soft"], t["accent"],
    )
    return head + f"""
  <!-- Track 1: MVC-MLX Direct -->
  <rect x="28" y="84" width="984" height="76" rx="10" fill="{t['card']}" stroke="{t['green_soft']}" stroke-width="1.3"/>
  <text x="44" y="105" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">MVC-MLX（Pure Swift 単一プロセス・Python / ローカルサーバー / ブリッジ一切なし）</text>

  <rect x="44" y="114" width="168" height="34" rx="7" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1.2"/>
  <text x="128" y="135" class="sans" font-size="11.5" font-weight="700" fill="{t['ink']}" text-anchor="middle">CoreAudio マイク入力</text>
  <path d="M 216 131 L 260 131" fill="none" stroke="{t['green']}" stroke-width="2.2" marker-end="url(#arrGreen)"/>

  <rect x="266" y="114" width="290" height="34" rx="7" fill="{t['accent_tint']}" stroke="{t['accent_soft']}" stroke-width="1.4"/>
  <text x="411" y="135" class="sans" font-size="11.5" font-weight="700" fill="{t['accent']}" text-anchor="middle">mlx-swift Metal GPU (Compiled Graph)</text>
  <path d="M 560 131 L 604 131" fill="none" stroke="{t['green']}" stroke-width="2.2" marker-end="url(#arrGreen)"/>

  <rect x="610" y="114" width="154" height="34" rx="7" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1.2"/>
  <text x="687" y="135" class="sans" font-size="11.5" font-weight="700" fill="{t['ink']}" text-anchor="middle">48 kHz 直接出力</text>

  <rect x="782" y="114" width="214" height="34" rx="7" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="889" y="135" class="mono" font-size="11" font-weight="700" fill="{t['green']}" text-anchor="middle">p50 16.5ms · 切替 &lt; 1ms</text>

  <!-- Track 2: Legacy Python Bridge -->
  <rect x="28" y="172" width="984" height="86" rx="10" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.1"/>
  <text x="44" y="193" class="mono" font-size="10.5" fill="{t['muted']}">従来構成（Python + HTTP / IPC ブリッジアダプタ経由）</text>

  <rect x="44" y="203" width="110" height="32" rx="6" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="99" y="223" class="mono" font-size="10" fill="{t['muted']}" text-anchor="middle">GUI / Mic</text>
  <path d="M 158 219 L 184 219" fill="none" stroke="{t['muted']}" stroke-width="1.5" stroke-dasharray="3 2"/>

  <rect x="188" y="203" width="136" height="32" rx="6" fill="{t['red_tint']}" stroke="{t['red']}" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="256" y="223" class="mono" font-size="10" font-weight="700" fill="{t['red']}" text-anchor="middle">HTTP / IPC 通信</text>
  <path d="M 328 219 L 354 219" fill="none" stroke="{t['muted']}" stroke-width="1.5" stroke-dasharray="3 2"/>

  <rect x="358" y="203" width="144" height="32" rx="6" fill="{t['red_tint']}" stroke="{t['red']}" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="430" y="223" class="mono" font-size="10" font-weight="700" fill="{t['red']}" text-anchor="middle">Python + GIL</text>
  <path d="M 506 219 L 532 219" fill="none" stroke="{t['muted']}" stroke-width="1.5" stroke-dasharray="3 2"/>

  <rect x="536" y="203" width="116" height="32" rx="6" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="594" y="223" class="mono" font-size="10" fill="{t['muted']}" text-anchor="middle">GPU 推論</text>
  <path d="M 656 219 L 682 219" fill="none" stroke="{t['muted']}" stroke-width="1.5" stroke-dasharray="3 2"/>

  <rect x="686" y="203" width="118" height="32" rx="6" fill="{t['red_tint']}" stroke="{t['red']}" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="745" y="223" class="mono" font-size="10" font-weight="700" fill="{t['red']}" text-anchor="middle">再シリアライズ</text>
  <path d="M 808 219 L 834 219" fill="none" stroke="{t['muted']}" stroke-width="1.5" stroke-dasharray="3 2"/>

  <rect x="838" y="203" width="158" height="32" rx="6" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="917" y="223" class="mono" font-size="10" fill="{t['muted']}" text-anchor="middle">音声出力 (+遅延増)</text>

  <text x="28" y="278" class="mono" font-size="10" fill="{t['muted']}">実重み数値パリティ: CausalLogMel MAE 0.000 · RMVPE 0.000 Hz (100/100) · ContentStudent cos 1.0000 · VITS48 2.8e-6</text>
</svg>
"""


def build_feature_oq4e_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1040, 290
    head = _card_shell(
        w, h, t,
        "04 // oQ4e MIXED-PRECISION QUANTIZATION (IMATRIX + LSQ)", t["purple"],
        "高精度混合量子化 oQ4e — 一般的な量子化と違い精度を落とさず 4.5–5.4× 圧縮＆高速化",
        "量子化誤差 -64%〜-72%", t["purple_tint"], t["purple_soft"], t["purple"],
    )
    return head + f"""
  <!-- Left Panel: Accuracy vs Naive Q4 (3 metrics) -->
  <rect x="28" y="84" width="600" height="176" rx="10" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.2"/>

  <text x="44" y="107" class="sans" font-size="11" font-weight="700" fill="{t['ink2']}">Vocoder 波形忠実度 SNR vs FP32（↑ 高いほど無劣化）</text>
  <text x="44" y="126" class="mono" font-size="10" font-weight="700" fill="{t['purple']}">oQ4e (18.5MB)</text>
  <rect x="164" y="116" width="230" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="116" width="204" height="12" rx="3" fill="{t['purple']}"/>
  <text x="376" y="126" class="mono" font-size="10" font-weight="700" fill="{t['purple']}">35.43 dB (+10.1 dB!)</text>
  <text x="44" y="143" class="mono" font-size="10" fill="{t['muted']}">一般 Naive Q4</text>
  <rect x="164" y="133" width="230" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="133" width="146" height="12" rx="3" fill="{t['orange']}"/>
  <text x="318" y="143" class="mono" font-size="10" font-weight="700" fill="{t['orange']}">25.38 dB</text>

  <line x1="44" y1="156" x2="612" y2="156" stroke="{t['rule']}" stroke-width="1"/>
  <text x="44" y="175" class="sans" font-size="11" font-weight="700" fill="{t['ink2']}">RMVPE ピッチ誤差（↓ 低いほど高精度）&amp; Content Cosine</text>
  <text x="44" y="194" class="mono" font-size="10" font-weight="700" fill="{t['purple']}">oQ4e (2.8MB)</text>
  <rect x="164" y="184" width="230" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="184" width="56" height="12" rx="3" fill="{t['purple']}"/>
  <text x="228" y="194" class="mono" font-size="10" font-weight="700" fill="{t['purple']}">1.22 cents (-72% 誤差) · cos 0.9990</text>
  <text x="44" y="212" class="mono" font-size="10" fill="{t['muted']}">一般 Naive Q4</text>
  <rect x="164" y="202" width="230" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="202" width="198" height="12" rx="3" fill="{t['orange']}"/>
  <text x="370" y="212" class="mono" font-size="10" font-weight="700" fill="{t['orange']}">4.29 cents · cos 0.9972</text>

  <text x="44" y="246" class="mono" font-size="9.5" fill="{t['muted']}">※ imatrix 重要度重み + LSQ 最小二乗再適合 + 感度別 4/6/8-bit 割当（MLX QMM 完全互換）</text>

  <!-- Right Panel: Quantized Speedup -->
  <rect x="644" y="84" width="368" height="176" rx="10" fill="{t['card']}" stroke="{t['green_soft']}" stroke-width="1.2"/>
  <text x="660" y="108" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">量子化による推論高速化（M1 Ultra）</text>

  <text x="660" y="134" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">oQ4e (7.7 MB)</text>
  <rect x="660" y="142" width="240" height="14" rx="3" fill="{t['bar_bg']}"/>
  <rect x="660" y="142" width="188" height="14" rx="3" fill="{t['green']}"/>
  <text x="856" y="153" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">2.64 ms (-15%)</text>

  <text x="660" y="177" class="mono" font-size="10.5" fill="{t['muted']}">FP16 基準 (20.9 MB)</text>
  <rect x="660" y="185" width="240" height="14" rx="3" fill="{t['bar_bg']}"/>
  <rect x="660" y="185" width="220" height="14" rx="3" fill="{t['muted']}"/>
  <text x="888" y="196" class="mono" font-size="10.5" font-weight="700" fill="{t['muted']}">3.09 ms</text>

  <rect x="660" y="214" width="336" height="34" rx="7" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1"/>
  <text x="828" y="235" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}" text-anchor="middle">メモリ帯域 1/5 削減 → 精度維持のまま高速化</text>

  <text x="28" y="278" class="mono" font-size="10" fill="{t['muted']}">Apple M1 Ultra 実測（500 iters · held-out Common Voice JA）· 保護対象層は自動で FP16/FP32 維持</text>
</svg>
"""


def build_highlights_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1120, 620

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
{_svg_defs(t)}
  <rect width="{w}" height="{h}" rx="14" fill="{t['paper']}"/>
  <rect width="{w}" height="{h}" rx="14" fill="url(#grid)"/>
  <rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="13.5" fill="none" stroke="{t['rule']}" stroke-width="1.5"/>

  <!-- Header -->
  <text x="32" y="34" class="mono" font-size="11" font-weight="700" fill="{t['accent']}" letter-spacing="0.08em">HIGHLIGHTS // WHY MVC-MLX (ZERO PYTHON · ZERO OVERHEAD · HIGH PRECISION)</text>
  <text x="32" y="60" class="title" font-size="21">MVC-MLX の 4 つの優位性（品質・高精度量子化・Pure Swift 直結・軽量 LoRA）</text>
  <line x1="32" y1="74" x2="{w-32}" y2="74" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Q1 (Top-Left): Advantage vs RVC v2 Online -->
  <rect x="32" y="90" width="516" height="242" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="48" y="114" class="title" font-size="13.5">1. 既存技術（RVC v2 Online）に対する優位性</text>
  <rect x="404" y="99" width="130" height="21" rx="6" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1"/>
  <text x="469" y="113" class="mono" font-size="10" font-weight="700" fill="{t['green']}" text-anchor="middle">48kHz · 低遅延 120ms</text>

  <!-- Bar 1a: 50Hz Comb Noise (lower better) -->
  <text x="48" y="142" class="sans" font-size="11" font-weight="700" fill="{t['ink2']}">50 Hz コムノイズ（↓ 低いほどクリア）</text>
  <text x="48" y="162" class="mono" font-size="10" font-weight="700" fill="{t['green']}">MVC-MLX v6</text>
  <rect x="164" y="152" width="210" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="152" width="46" height="12" rx="3" fill="{t['green']}"/>
  <text x="216" y="162" class="mono" font-size="10" font-weight="700" fill="{t['green']}">+0.99 dB (-76%)</text>
  <text x="48" y="180" class="mono" font-size="10" fill="{t['muted']}">RVC v2 Online</text>
  <rect x="164" y="170" width="210" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="170" width="190" height="12" rx="3" fill="{t['red']}"/>
  <text x="360" y="180" class="mono" font-size="10" font-weight="700" fill="{t['red']}">+4.07 dB</text>

  <!-- Bar 1b: Compute Time per Chunk (lower faster) -->
  <text x="48" y="206" class="sans" font-size="11" font-weight="700" fill="{t['ink2']}">チャンク計算時間（↓ 短いほど高速）</text>
  <text x="48" y="226" class="mono" font-size="10" font-weight="700" fill="{t['accent']}">MVC-MLX (M1U)</text>
  <rect x="164" y="216" width="210" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="216" width="58" height="12" rx="3" fill="{t['accent']}"/>
  <text x="228" y="226" class="mono" font-size="10" font-weight="700" fill="{t['accent']}">16.5 ms (3.3× 高速)</text>
  <text x="48" y="244" class="mono" font-size="10" fill="{t['muted']}">RVC v2 (GPU)</text>
  <rect x="164" y="234" width="210" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="234" width="194" height="12" rx="3" fill="{t['orange']}"/>
  <text x="364" y="244" class="mono" font-size="10" font-weight="700" fill="{t['orange']}">55.0 ms</text>

  <!-- Bar 1c: Content Preservation (higher better) -->
  <text x="48" y="270" class="sans" font-size="11" font-weight="700" fill="{t['ink2']}">発音保持 Content Cosine（↑ 高いほど明瞭）</text>
  <text x="48" y="290" class="mono" font-size="10" font-weight="700" fill="{t['green']}">MVC-MLX v6</text>
  <rect x="164" y="280" width="210" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="280" width="178" height="12" rx="3" fill="{t['green']}"/>
  <text x="348" y="290" class="mono" font-size="10" font-weight="700" fill="{t['green']}">0.710</text>
  <text x="48" y="308" class="mono" font-size="10" fill="{t['muted']}">RVC v2 Online</text>
  <rect x="164" y="298" width="210" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="164" y="298" width="152" height="12" rx="3" fill="{t['orange']}"/>
  <text x="322" y="308" class="mono" font-size="10" font-weight="700" fill="{t['orange']}">0.669</text>

  <!-- Q2 (Top-Right): oQ4e Quantization (Precision Maintained + Faster) -->
  <rect x="572" y="90" width="516" height="242" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="588" y="114" class="title" font-size="13.5">2. 高精度量子化 oQ4e（劣化ほぼゼロ × 高速化）</text>
  <rect x="942" y="99" width="132" height="21" rx="6" fill="{t['purple_tint']}" stroke="{t['purple_soft']}" stroke-width="1"/>
  <text x="1008" y="113" class="mono" font-size="10" font-weight="700" fill="{t['purple']}" text-anchor="middle">4.5–5.4× 圧縮</text>

  <!-- Bar 2a: Vocoder SNR (higher better) -->
  <text x="588" y="142" class="sans" font-size="11" font-weight="700" fill="{t['ink2']}">Vocoder 波形忠実度 SNR（↑ 高いほど無劣化）</text>
  <text x="588" y="162" class="mono" font-size="10" font-weight="700" fill="{t['purple']}">oQ4e 4/6/8b</text>
  <rect x="704" y="152" width="196" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="704" y="152" width="174" height="12" rx="3" fill="{t['purple']}"/>
  <text x="884" y="162" class="mono" font-size="10" font-weight="700" fill="{t['purple']}">35.43 dB (+10.1 dB!)</text>
  <text x="588" y="180" class="mono" font-size="10" fill="{t['muted']}">一般 Naive Q4</text>
  <rect x="704" y="170" width="196" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="704" y="170" width="124" height="12" rx="3" fill="{t['orange']}"/>
  <text x="834" y="180" class="mono" font-size="10" font-weight="700" fill="{t['orange']}">25.38 dB</text>

  <!-- Bar 2b: Pitch Error (lower better) -->
  <text x="588" y="206" class="sans" font-size="11" font-weight="700" fill="{t['ink2']}">RMVPE ピッチ誤差（↓ 低いほど高精度）</text>
  <text x="588" y="226" class="mono" font-size="10" font-weight="700" fill="{t['purple']}">oQ4e (2.8 MB)</text>
  <rect x="704" y="216" width="196" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="704" y="216" width="48" height="12" rx="3" fill="{t['purple']}"/>
  <text x="758" y="226" class="mono" font-size="10" font-weight="700" fill="{t['purple']}">1.22 c (-72% 誤差)</text>
  <text x="588" y="244" class="mono" font-size="10" fill="{t['muted']}">一般 Naive Q4</text>
  <rect x="704" y="234" width="196" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="704" y="234" width="168" height="12" rx="3" fill="{t['orange']}"/>
  <text x="878" y="244" class="mono" font-size="10" font-weight="700" fill="{t['orange']}">4.29 c</text>

  <!-- Bar 2c: Quantized Speedup -->
  <text x="588" y="270" class="sans" font-size="11" font-weight="700" fill="{t['ink2']}">量子化による推論高速化（ContentStudent 20ms）</text>
  <text x="588" y="290" class="mono" font-size="10" font-weight="700" fill="{t['green']}">oQ4e (cos 0.999)</text>
  <rect x="704" y="280" width="196" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="704" y="280" width="144" height="12" rx="3" fill="{t['green']}"/>
  <text x="854" y="290" class="mono" font-size="10" font-weight="700" fill="{t['green']}">2.64 ms (-15% 高速)</text>
  <text x="588" y="308" class="mono" font-size="10" fill="{t['muted']}">FP16 基準</text>
  <rect x="704" y="298" width="196" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="704" y="298" width="168" height="12" rx="3" fill="{t['muted']}"/>
  <text x="878" y="308" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">3.09 ms</text>

  <!-- Q3 (Bottom-Left): Zero-Python Pure Swift Direct Path -->
  <rect x="32" y="350" width="516" height="234" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="48" y="374" class="title" font-size="13.5">3. 完全 Python レス・Pure Swift 直接実行</text>
  <rect x="404" y="359" width="130" height="21" rx="6" fill="{t['accent_tint']}" stroke="{t['accent_soft']}" stroke-width="1"/>
  <text x="469" y="373" class="mono" font-size="10" font-weight="700" fill="{t['accent']}" text-anchor="middle">通信・変換遅延 0 ms</text>

  <!-- Track A: Pure Swift -->
  <text x="48" y="404" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">MVC-MLX（単一 SwiftUI プロセス・アダプタ無し）</text>
  <rect x="48" y="414" width="118" height="36" rx="7" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1.2"/>
  <text x="107" y="436" class="sans" font-size="11" font-weight="700" fill="{t['ink']}" text-anchor="middle">CoreAudio 入力</text>
  <path d="M 168 432 L 194 432" fill="none" stroke="{t['green']}" stroke-width="2" marker-end="url(#arrGreen)"/>
  <rect x="198" y="414" width="182" height="36" rx="7" fill="{t['accent_tint']}" stroke="{t['accent_soft']}" stroke-width="1.4"/>
  <text x="289" y="436" class="sans" font-size="11" font-weight="700" fill="{t['accent']}" text-anchor="middle">mlx-swift Metal GPU</text>
  <path d="M 382 432 L 408 432" fill="none" stroke="{t['green']}" stroke-width="2" marker-end="url(#arrGreen)"/>
  <rect x="412" y="414" width="120" height="36" rx="7" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1.2"/>
  <text x="472" y="436" class="sans" font-size="11" font-weight="700" fill="{t['ink']}" text-anchor="middle">48 kHz 出力</text>

  <!-- Track B: Legacy Python Bridge -->
  <text x="48" y="482" class="mono" font-size="10.5" fill="{t['muted']}">従来構成（Python + HTTP / IPC ブリッジ経由）</text>
  <rect x="48" y="492" width="76" height="32" rx="6" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="86" y="512" class="mono" font-size="9.5" fill="{t['muted']}" text-anchor="middle">UI/Mic</text>
  <path d="M 126 508 L 146 508" fill="none" stroke="{t['muted']}" stroke-width="1.4" stroke-dasharray="3 2"/>
  <rect x="148" y="492" width="84" height="32" rx="6" fill="{t['red_tint']}" stroke="{t['red']}" stroke-width="1" stroke-dasharray="3 2"/>
  <text x="190" y="512" class="mono" font-size="9.5" font-weight="700" fill="{t['red']}" text-anchor="middle">HTTP/IPC</text>
  <path d="M 234 508 L 254 508" fill="none" stroke="{t['muted']}" stroke-width="1.4" stroke-dasharray="3 2"/>
  <rect x="256" y="492" width="94" height="32" rx="6" fill="{t['red_tint']}" stroke="{t['red']}" stroke-width="1" stroke-dasharray="3 2"/>
  <text x="303" y="512" class="mono" font-size="9.5" font-weight="700" fill="{t['red']}" text-anchor="middle">Python+GIL</text>
  <path d="M 352 508 L 372 508" fill="none" stroke="{t['muted']}" stroke-width="1.4" stroke-dasharray="3 2"/>
  <rect x="374" y="492" width="74" height="32" rx="6" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="411" y="512" class="mono" font-size="9.5" fill="{t['muted']}" text-anchor="middle">GPU</text>
  <path d="M 450 508 L 468 508" fill="none" stroke="{t['muted']}" stroke-width="1.4" stroke-dasharray="3 2"/>
  <rect x="470" y="492" width="62" height="32" rx="6" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="501" y="512" class="mono" font-size="9.5" fill="{t['muted']}" text-anchor="middle">出力</text>

  <text x="48" y="550" class="mono" font-size="9.8" fill="{t['ink2']}">・Python 環境構築不要（Xcode / .app のみ）  ・話者切替 &lt; 1 ms (Zero-Copy)</text>
  <text x="48" y="568" class="mono" font-size="9.8" fill="{t['ink2']}">・数値パリティ: CausalLogMel 0.000 / RMVPE 0.000 Hz / VITS48 2.8e-6</text>

  <!-- Q4 (Bottom-Right): On-Device LoRA (Lightweight, Fast, Zero Inference Overhead) -->
  <rect x="572" y="350" width="516" height="234" rx="12" fill="{t['card']}" stroke="{t['rule']}" stroke-width="1.3"/>
  <text x="588" y="374" class="title" font-size="13.5">4. オンデバイス LoRA（軽量・高速・推論劣化ゼロ）</text>
  <rect x="936" y="359" width="138" height="21" rx="6" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1"/>
  <text x="1005" y="373" class="mono" font-size="10" font-weight="700" fill="{t['green']}" text-anchor="middle">推論オーバーヘッド 0ms</text>

  <!-- Model Size Bar -->
  <text x="588" y="404" class="sans" font-size="11" font-weight="700" fill="{t['ink2']}">配布・保存モデルサイズ（↓ 軽いほど扱いやすい）</text>
  <text x="588" y="424" class="mono" font-size="10" font-weight="700" fill="{t['purple']}">MVC LoRA (約2%)</text>
  <rect x="708" y="414" width="210" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="708" y="414" width="14" height="12" rx="3" fill="{t['purple']}"/>
  <text x="728" y="424" class="mono" font-size="10" font-weight="700" fill="{t['purple']}">~3–6 MB (RVC 比 1/15!)</text>
  <text x="588" y="442" class="mono" font-size="10" fill="{t['muted']}">RVC フルモデル</text>
  <rect x="708" y="432" width="210" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="708" y="432" width="196" height="12" rx="3" fill="{t['orange']}"/>
  <text x="910" y="442" class="mono" font-size="10" font-weight="700" fill="{t['orange']}">~55–72 MB</text>

  <!-- Training Time Bar -->
  <text x="588" y="468" class="sans" font-size="11" font-weight="700" fill="{t['ink2']}">新話者の学習時間（ベース凍結の差分学習 vs フル再学習）</text>
  <text x="588" y="488" class="mono" font-size="10" font-weight="700" fill="{t['green']}">MVC LoRA (Mac)</text>
  <rect x="708" y="478" width="210" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="708" y="478" width="28" height="12" rx="3" fill="{t['green']}"/>
  <text x="742" y="488" class="mono" font-size="10" font-weight="700" fill="{t['green']}">約 2〜10 分 (200–1000 step)</text>
  <text x="588" y="506" class="mono" font-size="10" fill="{t['muted']}">RVC フル再学習</text>
  <rect x="708" y="496" width="210" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="708" y="496" width="196" height="12" rx="3" fill="{t['orange']}"/>
  <text x="910" y="506" class="mono" font-size="10" font-weight="700" fill="{t['orange']}">30 分〜数時間</text>

  <!-- Bottom KPI Summary Strip inside Q4 -->
  <rect x="588" y="524" width="154" height="46" rx="7" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="598" y="541" class="mono" font-size="9" fill="{t['muted']}">必要音声データ</text>
  <text x="598" y="560" class="mono" font-size="12" font-weight="700" fill="{t['ink']}">5〜30分 (50〜300個)</text>

  <rect x="752" y="524" width="154" height="46" rx="7" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="762" y="541" class="mono" font-size="9" fill="{t['muted']}">マージ誤差</text>
  <text x="762" y="560" class="mono" font-size="12" font-weight="700" fill="{t['green']}">MAE 3.0e-6 (実質0)</text>

  <rect x="916" y="524" width="156" height="46" rx="7" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="926" y="541" class="mono" font-size="9" fill="{t['muted']}">推論速度への影響</text>
  <text x="926" y="560" class="mono" font-size="12" font-weight="700" fill="{t['accent']}">+0.0 ms (自動マージ)</text>

  <!-- Footer -->
  <text x="32" y="604" class="mono" font-size="10.2" fill="{t['muted']}">実測環境: Apple M1 Ultra (macOS / Pure Swift mlx-swift) · 全数値は Common Voice JA 8発話および実重み検証に基づく</text>
</svg>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--v6-bench-label", default="M1 Ultra 17.3ms p50 · 48kHz RT")
    ap.add_argument("--v6-m1-str", default="17.3 ms (M1U Swift)")
    ap.add_argument("--lora-step-label", default="On-Device MLX")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        (args.out_dir / f"mvc-stack-diagram-{theme}.svg").write_text(
            build_architecture_svg(theme, args.v6_bench_label), encoding="utf-8"
        )
        (args.out_dir / f"feature-advantage-{theme}.svg").write_text(
            build_feature_advantage_svg(theme), encoding="utf-8"
        )
        (args.out_dir / f"feature-lora-{theme}.svg").write_text(
            build_feature_lora_svg(theme), encoding="utf-8"
        )
        (args.out_dir / f"feature-swift-{theme}.svg").write_text(
            build_feature_swift_svg(theme), encoding="utf-8"
        )
        (args.out_dir / f"feature-oq4e-{theme}.svg").write_text(
            build_feature_oq4e_svg(theme), encoding="utf-8"
        )
        (args.out_dir / f"benchmark-speed-{theme}.svg").write_text(
            build_benchmark_speed_svg(theme, args.lora_step_label), encoding="utf-8"
        )
        (args.out_dir / f"benchmark-online-{theme}.svg").write_text(
            build_benchmark_online_svg(theme, args.v6_m1_str), encoding="utf-8"
        )
        (args.out_dir / f"benchmark-offline-oq4e-{theme}.svg").write_text(
            build_benchmark_offline_oq4e_svg(theme), encoding="utf-8"
        )
    print(f"Generated 16 SVGs in {args.out_dir}")


if __name__ == "__main__":
    main()
