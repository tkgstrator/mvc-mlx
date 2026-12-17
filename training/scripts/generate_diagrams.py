"""Generate light & dark standalone SVGs for MVC-MLX README & technical docs.

Design system:
- Zero Box-in-Box: clean flat canvas with subtle graph-paper grid, 1px hairline rules,
  whitespace separation, and at most 1 level of surface hierarchy.
- Dual light/dark themes, all comparison charts strictly sorted best-first.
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
        "shadow": "rgba(15, 23, 42, 0.05)",
        "bar_bg": "#e2e8f0",
    },
    "dark": {
        "paper": "#121620",
        "paper2": "#1a202e",
        "grid": "#1e2636",
        "rule": "#2d3748",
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
      <feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="{t['shadow']}"/>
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


def _canvas_open(w: int, h: int, t: Dict[str, str]) -> str:
    """Flat borderless graph-paper canvas (zero outer frame so inner elements are never Box-in-Box)."""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
{_svg_defs(t)}
  <rect width="{w}" height="{h}" rx="12" fill="{t['paper']}"/>
  <rect width="{w}" height="{h}" rx="12" fill="url(#grid)"/>"""


def _header_band(w: int, t: Dict[str, str], eyebrow: str, eyebrow_col: str, title: str, right_tag: str, right_col: str) -> str:
    return f"""  <text x="28" y="32" class="mono" font-size="10.5" font-weight="700" fill="{eyebrow_col}" letter-spacing="0.08em">{eyebrow}</text>
  <text x="{w-28}" y="32" class="mono" font-size="10.5" font-weight="700" fill="{right_col}" text-anchor="end">{right_tag}</text>
  <text x="28" y="57" class="title" font-size="19">{title}</text>
  <line x1="28" y1="72" x2="{w-28}" y2="72" stroke="{t['rule']}" stroke-width="1"/>"""


def _icon_svg(kind: str, cx: float, cy: float) -> str:
    """Crisp vector glyphs inside 58x58 white rounded tiles (1-level flat, no enclosing boxes)."""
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


# ---------------------------------------------------------------------------
# 1. Architecture Diagram (Strictly flat: hairline lane rules, ZERO nested boxes)
# ---------------------------------------------------------------------------

def build_architecture_svg(theme_name: str, v6_bench_label: str) -> str:
    t = THEMES[theme_name]
    w, h = 1120, 640
    return _canvas_open(w, h, t) + f"""
{_header_band(w, t, "ARCHITECTURE // ZERO BOX-IN-BOX", t['accent'], "MVC-MLX v6 — Apple Silicon 48 kHz Real-Time &amp; Offline Voice Conversion", "Online 120–140 ms  ·  Offline 48 kHz  ·  MIT", t['muted'])}

  <!-- Top Lane: Pure Swift Apple Silicon Runtime (no nested boxes, hairline section labels only) -->
  <rect x="28" y="88" width="4" height="16" rx="2" fill="{t['accent']}"/>
  <text x="40" y="101" class="glabel" fill="{t['accent']}">Pure Swift Apple Silicon Runtime  (mlx-swift · Zero Python · {v6_bench_label})</text>

  <text x="441" y="128" class="mono" font-size="10" font-weight="700" fill="{t['accent']}" text-anchor="middle">CAUSAL FRONTENDS (ZERO LEAK)</text>
  <text x="737" y="128" class="mono" font-size="10" font-weight="700" fill="{t['green']}" text-anchor="middle">MVC v6 SYNTHESIS (48 kHz)</text>

  {_node("mic", 96, 224, "Audio Input", "16 kHz PCM / WAV", "20–40 ms chunk")}
  {_node("mel", 232, 224, "CausalLogMel", "128-bin shared", "zero lookahead")}
  {_node("transformer", 441, 180, "ContentStudent-v3", "10.4M Causal Transf.", "20/40 ms LA · 2.6ms")}
  {_node("pitch", 441, 304, "RMVPEStudent + P2", "3.16M Causal F0", "20 ms LA · 1.4ms")}
  {_node("vits", 737, 224, "MVC v6 VITS Flow", "512ch NSF-HiFiGAN", "ContPhase · 28.7M")}
  {_node("speaker", 992, 182, "48 kHz Output", "Online / Offline", "CoreAudio / WAV")}
  {_node("gui", 992, 304, "MVCStudio (SwiftUI)", "Pure Swift · Zero Py", "In-Process mlx-swift")}

  <!-- Primary Flow Edges -->
  <path d="M 127 224 L 201 224" fill="none" stroke="{t['accent']}" stroke-width="2.2" marker-end="url(#arrAccent)"/>
  <text x="164" y="214" class="elabel elabel-a">16k f32</text>

  <path d="M 263 216 L 294 216 Q 302 216 302 208 L 302 188 Q 302 180 310 180 L 410 180" fill="none" stroke="{t['accent']}" stroke-width="2.2" marker-end="url(#arrAccent)"/>
  <path d="M 263 232 L 294 232 Q 302 232 302 240 L 302 296 Q 302 304 310 304 L 410 304" fill="none" stroke="{t['accent']}" stroke-width="2.2" marker-end="url(#arrAccent)"/>
  <text x="302" y="170" class="elabel elabel-a">mel [T,128]</text>

  <path d="M 472 180 L 574 180 Q 582 180 582 188 L 582 208 Q 582 216 590 216 L 706 216" fill="none" stroke="{t['accent']}" stroke-width="2.2" marker-end="url(#arrAccent)"/>
  <text x="582" y="170" class="elabel elabel-a">768d phone</text>

  <path d="M 472 304 L 574 304 Q 582 304 582 296 L 582 240 Q 582 232 590 232 L 706 232" fill="none" stroke="{t['green']}" stroke-width="2.2" marker-end="url(#arrGreen)"/>
  <text x="582" y="324" class="elabel elabel-g">F0 Hz + UV</text>

  <path d="M 768 216 L 892 216 Q 900 216 900 208 L 900 190 Q 900 182 908 182 L 961 182" fill="none" stroke="{t['green']}" stroke-width="2.4" marker-end="url(#arrGreen)"/>
  <text x="900" y="172" class="elabel elabel-g">48k PCM (ContPhase)</text>

  <path d="M 992 254 L 992 273" fill="none" stroke="{t['muted']}" stroke-width="1.8" marker-end="url(#arrNeutral)"/>
  <path d="M 961 304 L 882 304 Q 874 304 874 296 L 874 248 Q 874 240 866 240 L 768 240" fill="none" stroke="{t['muted']}" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#arrNeutral)"/>
  <text x="846" y="322" class="elabel">MVCEngine · Zero-Copy Voice</text>

  <!-- Horizontal Hairline Divider between Runtime and Offline Training / LoRA -->
  <line x1="28" y1="398" x2="{w-28}" y2="398" stroke="{t['rule']}" stroke-width="1"/>
  <line x1="748" y1="414" x2="748" y2="588" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Bottom-Left Lane: Base Model Pretraining -->
  <rect x="28" y="416" width="4" height="16" rx="2" fill="{t['orange']}"/>
  <text x="40" y="429" class="glabel" fill="{t['orange']}">Base Model Pretraining &amp; Distillation  (PyTorch · Native 48 kHz Corpus)</text>

  {_node("corpus", 122, 496, "48 kHz Corpus", "Multi-Spk Speech", "Clean + Aug views")}
  {_node("pytorch", 364, 496, "Student Distillation", "ContentVec + RMVPE", "Causal L20/L40 loss")}
  {_node("vits", 622, 496, "MIT f0G48k Base", "FP32 VITS + HiFiGAN", "48 kHz Pretrained")}

  <path d="M 153 496 L 333 496" fill="none" stroke="{t['orange']}" stroke-width="2" marker-end="url(#arrOrange)"/>
  <text x="243" y="486" class="elabel elabel-o">48k/16k pairs</text>
  <path d="M 395 496 L 591 496" fill="none" stroke="{t['orange']}" stroke-width="2" marker-end="url(#arrOrange)"/>
  <text x="493" y="486" class="elabel elabel-o">distilled students</text>

  <!-- Bottom-Right Lane: On-Device MLX LoRA & oQ4e -->
  <rect x="770" y="416" width="4" height="16" rx="2" fill="{t['purple']}"/>
  <text x="782" y="429" class="glabel" fill="{t['purple']}">On-Device MLX LoRA &amp; oQ4e</text>

  {_node("quant", 927, 496, "Swift MLX LoRA / oQ4e", "On-Device Speaker Adapt", "Zero Py · ~4 MB / Merge")}

  <!-- Offline dashed deploy arrows -->
  <path d="M 653 496 L 896 496" fill="none" stroke="{t['muted']}" stroke-width="1.8" stroke-dasharray="6 4" marker-end="url(#arrNeutral)"/>
  <text x="754" y="486" class="elabel">base .safetensors</text>

  <path d="M 927 465 L 927 386 Q 927 378 919 378 L 745 378 Q 737 378 737 370 L 737 298" fill="none" stroke="{t['muted']}" stroke-width="1.8" stroke-dasharray="6 4" marker-end="url(#arrNeutral)"/>
  <text x="836" y="373" class="elabel">deploy weights (.safetensors)</text>

  <!-- Footer Legend -->
  <line x1="28" y1="604" x2="{w-28}" y2="604" stroke="{t['rule']}" stroke-width="1"/>
  <line x1="32" y1="622" x2="54" y2="622" stroke="{t['accent']}" stroke-width="2.4"/>
  <text x="62" y="626" class="mono" font-size="10.5" fill="{t['muted']}">Primary Realtime Flow</text>
  <line x1="222" y1="622" x2="244" y2="622" stroke="{t['green']}" stroke-width="2.4"/>
  <text x="252" y="626" class="mono" font-size="10.5" fill="{t['muted']}">ContPhase 48 kHz Path</text>
  <line x1="418" y1="622" x2="440" y2="622" stroke="{t['muted']}" stroke-width="1.8" stroke-dasharray="5 4"/>
  <text x="448" y="626" class="mono" font-size="10.5" fill="{t['muted']}">Offline / Control</text>
  <text x="{w-28}" y="626" class="mono" font-size="10.5" fill="{t['muted']}" text-anchor="end">tkgstrator/mvc-mlx</text>
</svg>
"""


# ---------------------------------------------------------------------------
# 2. Four Dedicated End-User Feature SVGs (Zero Box-in-Box, hairline dividers)
# ---------------------------------------------------------------------------

def build_feature_advantage_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1040, 276
    return _canvas_open(w, h, t) + f"""
{_header_band(w, t, "01 // ADVANTAGE OVER RVC v2 ONLINE", t['green'], "既存技術に劣らない品質と、リアルタイム低遅延（120–140 ms）での圧倒的優位性", "48 kHz Native · 120ms RT", t['green'])}

  <!-- Single vertical hairline divider (ZERO box containers) -->
  <line x1="520" y1="88" x2="520" y2="238" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Left Column: Comb50 + Content Cosine -->
  <text x="28" y="102" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">50 Hz コムノイズ（↓ 低いほどクリア）</text>
  <text x="28" y="124" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">MVC-MLX v6</text>
  <rect x="148" y="113" width="214" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="148" y="113" width="46" height="13" rx="3" fill="{t['green']}"/>
  <text x="202" y="124" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">+0.99 dB (-76% ノイズ)</text>

  <text x="28" y="146" class="mono" font-size="10.5" fill="{t['muted']}">RVC v2 Online</text>
  <rect x="148" y="135" width="214" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="148" y="135" width="194" height="13" rx="3" fill="{t['red']}"/>
  <text x="350" y="146" class="mono" font-size="10.5" font-weight="700" fill="{t['red']}">+4.07 dB</text>

  <line x1="28" y1="164" x2="496" y2="164" stroke="{t['rule']}" stroke-width="1"/>
  <text x="28" y="186" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">発音保持 Content Cosine（↑ 高いほど発音が明瞭）</text>
  <text x="28" y="208" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">MVC-MLX v6</text>
  <rect x="148" y="197" width="214" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="148" y="197" width="184" height="13" rx="3" fill="{t['green']}"/>
  <text x="340" y="208" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">0.710</text>

  <text x="28" y="230" class="mono" font-size="10.5" fill="{t['muted']}">RVC v2 Online</text>
  <rect x="148" y="219" width="214" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="148" y="219" width="154" height="13" rx="3" fill="{t['orange']}"/>
  <text x="310" y="230" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">0.669</text>

  <!-- Right Column: Compute Time + Offline Similarity -->
  <text x="544" y="102" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">チャンク計算時間（↓ 短いほど高速・低負荷）</text>
  <text x="544" y="124" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">MVC-MLX (M1U)</text>
  <rect x="666" y="113" width="214" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="666" y="113" width="58" height="13" rx="3" fill="{t['accent']}"/>
  <text x="732" y="124" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">16.5 ms (3.3× 高速)</text>

  <text x="544" y="146" class="mono" font-size="10.5" fill="{t['muted']}">RVC v2 (GPU)</text>
  <rect x="666" y="135" width="214" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="666" y="135" width="196" height="13" rx="3" fill="{t['orange']}"/>
  <text x="870" y="146" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">55.0 ms</text>

  <line x1="544" y1="164" x2="1012" y2="164" stroke="{t['rule']}" stroke-width="1"/>
  <text x="544" y="186" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">オフライン話者類似度 WavLM Sim（単一モデルで RVC 相当）</text>
  <text x="544" y="208" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">MVC-MLX (48k)</text>
  <rect x="666" y="197" width="214" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="666" y="197" width="200" height="13" rx="3" fill="{t['accent']}"/>
  <text x="874" y="208" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">0.953</text>

  <text x="544" y="230" class="mono" font-size="10.5" fill="{t['muted']}">RVC v2 (40k)</text>
  <rect x="666" y="219" width="214" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="666" y="219" width="201" height="13" rx="3" fill="{t['muted']}"/>
  <text x="875" y="230" class="mono" font-size="10.5" font-weight="700" fill="{t['muted']}">0.954</text>

  <line x1="28" y1="248" x2="{w-28}" y2="248" stroke="{t['rule']}" stroke-width="1"/>
  <text x="28" y="266" class="mono" font-size="10" fill="{t['muted']}">Common Voice JA 全 8 発話平均 · RVC 120ms は UTMOS -0.505 低下に対し MVC v6 ContPhase は安定動作</text>
</svg>
"""


def build_feature_lora_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1040, 276
    return _canvas_open(w, h, t) + f"""
{_header_band(w, t, "02 // ON-DEVICE MLX LORA ADAPTATION", t['purple'], "オンデバイス LoRA 学習（RVC 比で圧倒的に軽量・高速・推論オーバーヘッドゼロ）", "推論速度への影響 +0.0 ms", t['green'])}

  <!-- Single vertical hairline divider (ZERO box containers) -->
  <line x1="576" y1="88" x2="576" y2="238" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Left Column: Model Size & Training Time -->
  <text x="28" y="102" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">モデルサイズ比較（ベース凍結・差分約 2% のみ保存）</text>
  <text x="28" y="124" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}">MVC-MLX LoRA</text>
  <rect x="152" y="113" width="234" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="152" y="113" width="16" height="13" rx="3" fill="{t['purple']}"/>
  <text x="176" y="124" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}">~3–6 MB (RVC 比 1/15!)</text>

  <text x="28" y="146" class="mono" font-size="10.5" fill="{t['muted']}">RVC フルモデル</text>
  <rect x="152" y="135" width="234" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="152" y="135" width="220" height="13" rx="3" fill="{t['orange']}"/>
  <text x="380" y="146" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">~55–72 MB</text>

  <line x1="28" y1="164" x2="552" y2="164" stroke="{t['rule']}" stroke-width="1"/>
  <text x="28" y="186" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">新しい声の学習時間（全やり直し不要・Mac 単体で完結）</text>
  <text x="28" y="208" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">MVC LoRA (Mac)</text>
  <rect x="152" y="197" width="234" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="152" y="197" width="34" height="13" rx="3" fill="{t['green']}"/>
  <text x="194" y="208" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">約 2〜10 分 (200–1000 step)</text>

  <text x="28" y="230" class="mono" font-size="10.5" fill="{t['muted']}">RVC フル再学習</text>
  <rect x="152" y="219" width="234" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="152" y="219" width="220" height="13" rx="3" fill="{t['orange']}"/>
  <text x="380" y="230" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">30 分〜数時間</text>

  <!-- Right Column: 3 Flat Typographic Metric Rows (hairline rules + 3px accent stripes, ZERO boxes) -->
  <rect x="600" y="92" width="3" height="36" rx="1.5" fill="{t['ink2']}"/>
  <text x="614" y="104" class="mono" font-size="9.5" fill="{t['muted']}">必要な音声データ目安 (.wav / .m4a / .mp3 / .flac)</text>
  <text x="614" y="124" class="sans" font-size="13.5" font-weight="700" fill="{t['ink']}">クリーン音声 5〜30 分（50〜300 ファイル）</text>
  <line x1="600" y1="138" x2="1012" y2="138" stroke="{t['rule']}" stroke-width="1"/>

  <rect x="600" y="148" width="3" height="36" rx="1.5" fill="{t['green']}"/>
  <text x="614" y="160" class="mono" font-size="9.5" fill="{t['green']}">推論時の速度劣化・マージ誤差</text>
  <text x="614" y="180" class="mono" font-size="13.5" font-weight="700" fill="{t['green']}">速度低下 +0.0 ms · マージ誤差 MAE 3.0e-6 (実質 0)</text>
  <line x1="600" y1="194" x2="1012" y2="194" stroke="{t['rule']}" stroke-width="1"/>

  <rect x="600" y="204" width="3" height="36" rx="1.5" fill="{t['purple']}"/>
  <text x="614" y="216" class="mono" font-size="9.5" fill="{t['purple']}">Apple M1 Ultra 実測学習スループット</text>
  <text x="614" y="236" class="mono" font-size="13.5" font-weight="700" fill="{t['purple']}">~0.6 s / step · ロード時 &lt; 5 ms で自動マージ</text>

  <line x1="28" y1="248" x2="{w-28}" y2="248" stroke="{t['rule']}" stroke-width="1"/>
  <text x="28" y="266" class="mono" font-size="10" fill="{t['muted']}">アプリ内「LoRA 学習 (MLX)」からフォルダ指定のみで学習完了・ボイス一覧へ自動登録＆ホットロード</text>
</svg>
"""


def build_feature_swift_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1040, 276
    return _canvas_open(w, h, t) + f"""
{_header_band(w, t, "03 // ZERO-PYTHON PURE SWIFT DIRECT EXECUTION", t['accent'], "完全 Python レス・Pure Swift (mlx-swift) 直結による超低オーバーヘッド", "IPC / 通信遅延 = 0.0 ms", t['accent'])}

  <!-- Track 1: Pure Swift Direct (1-level flat nodes directly on canvas, ZERO outer track box) -->
  <text x="28" y="98" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">MVC-MLX（Pure Swift 単一プロセス・Python / ローカルサーバー / ブリッジ一切なし）</text>

  <rect x="28" y="108" width="174" height="38" rx="8" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1.2"/>
  <text x="115" y="131" class="sans" font-size="12" font-weight="700" fill="{t['ink']}" text-anchor="middle">CoreAudio マイク入力</text>
  <path d="M 206 127 L 254 127" fill="none" stroke="{t['green']}" stroke-width="2.2" marker-end="url(#arrGreen)"/>

  <rect x="260" y="108" width="300" height="38" rx="8" fill="{t['accent_tint']}" stroke="{t['accent_soft']}" stroke-width="1.4"/>
  <text x="410" y="131" class="sans" font-size="12" font-weight="700" fill="{t['accent']}" text-anchor="middle">mlx-swift Metal GPU (Compiled Graph)</text>
  <path d="M 564 127 L 612 127" fill="none" stroke="{t['green']}" stroke-width="2.2" marker-end="url(#arrGreen)"/>

  <rect x="618" y="108" width="160" height="38" rx="8" fill="{t['green_tint']}" stroke="{t['green_soft']}" stroke-width="1.2"/>
  <text x="698" y="131" class="sans" font-size="12" font-weight="700" fill="{t['ink']}" text-anchor="middle">48 kHz 直接出力</text>

  <text x="802" y="124" class="mono" font-size="11.5" font-weight="700" fill="{t['green']}">p50 16.5 ms · 切替 &lt; 1 ms</text>
  <text x="802" y="140" class="mono" font-size="9.5" fill="{t['muted']}">ゼロコピー · Python 環境不要</text>

  <line x1="28" y1="164" x2="{w-28}" y2="164" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Track 2: Legacy Python Bridge (1-level flat nodes directly on canvas) -->
  <text x="28" y="186" class="mono" font-size="10.5" fill="{t['muted']}">従来構成（Python + HTTP / IPC ブリッジアダプタ経由）</text>

  <rect x="28" y="196" width="114" height="34" rx="7" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="85" y="217" class="mono" font-size="10.5" fill="{t['muted']}" text-anchor="middle">GUI / Mic</text>
  <path d="M 146 213 L 174 213" fill="none" stroke="{t['muted']}" stroke-width="1.5" stroke-dasharray="3 2"/>

  <rect x="178" y="196" width="144" height="34" rx="7" fill="{t['red_tint']}" stroke="{t['red']}" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="250" y="217" class="mono" font-size="10.5" font-weight="700" fill="{t['red']}" text-anchor="middle">HTTP / IPC 通信</text>
  <path d="M 326 213 L 354 213" fill="none" stroke="{t['muted']}" stroke-width="1.5" stroke-dasharray="3 2"/>

  <rect x="358" y="196" width="150" height="34" rx="7" fill="{t['red_tint']}" stroke="{t['red']}" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="433" y="217" class="mono" font-size="10.5" font-weight="700" fill="{t['red']}" text-anchor="middle">Python + GIL</text>
  <path d="M 512 213 L 540 213" fill="none" stroke="{t['muted']}" stroke-width="1.5" stroke-dasharray="3 2"/>

  <rect x="544" y="196" width="122" height="34" rx="7" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="605" y="217" class="mono" font-size="10.5" fill="{t['muted']}" text-anchor="middle">GPU 推論</text>
  <path d="M 670 213 L 698 213" fill="none" stroke="{t['muted']}" stroke-width="1.5" stroke-dasharray="3 2"/>

  <rect x="702" y="196" width="124" height="34" rx="7" fill="{t['red_tint']}" stroke="{t['red']}" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="764" y="217" class="mono" font-size="10.5" font-weight="700" fill="{t['red']}" text-anchor="middle">再シリアライズ</text>
  <path d="M 830 213 L 858 213" fill="none" stroke="{t['muted']}" stroke-width="1.5" stroke-dasharray="3 2"/>

  <rect x="862" y="196" width="150" height="34" rx="7" fill="{t['paper2']}" stroke="{t['rule']}" stroke-width="1"/>
  <text x="937" y="217" class="mono" font-size="10.5" fill="{t['muted']}" text-anchor="middle">音声出力 (+遅延増)</text>

  <line x1="28" y1="248" x2="{w-28}" y2="248" stroke="{t['rule']}" stroke-width="1"/>
  <text x="28" y="266" class="mono" font-size="10" fill="{t['muted']}">実重み数値パリティ: CausalLogMel MAE 0.000 · RMVPE 0.000 Hz (100/100) · ContentStudent cos 1.0000 · VITS48 2.8e-6</text>
</svg>
"""


def build_feature_oq4e_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1040, 276
    return _canvas_open(w, h, t) + f"""
{_header_band(w, t, "04 // oQ4e MIXED-PRECISION QUANTIZATION (IMATRIX + LSQ)", t['purple'], "高精度混合量子化 oQ4e — 精度を落とさず 4.5–5.4× 圧縮＆高速化", "量子化誤差 -64%〜-72%", t['purple'])}

  <!-- Single vertical hairline divider (ZERO box containers) -->
  <line x1="636" y1="88" x2="636" y2="238" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Left Column: Accuracy vs Naive Q4 -->
  <text x="28" y="102" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">Vocoder 波形忠実度 SNR vs FP32（↑ 高いほど無劣化）</text>
  <text x="28" y="123" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}">oQ4e (18.5MB)</text>
  <rect x="152" y="112" width="234" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="152" y="112" width="208" height="13" rx="3" fill="{t['purple']}"/>
  <text x="368" y="123" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}">35.43 dB (+10.1 dB!)</text>

  <text x="28" y="144" class="mono" font-size="10.5" fill="{t['muted']}">一般 Naive Q4</text>
  <rect x="152" y="133" width="234" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="152" y="133" width="149" height="13" rx="3" fill="{t['orange']}"/>
  <text x="309" y="144" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">25.38 dB</text>

  <line x1="28" y1="162" x2="612" y2="162" stroke="{t['rule']}" stroke-width="1"/>
  <text x="28" y="182" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">RMVPE ピッチ誤差（↓ 低いほど高精度）&amp; Content Cosine</text>
  <text x="28" y="203" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}">oQ4e (2.8MB)</text>
  <rect x="152" y="192" width="234" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="152" y="192" width="56" height="13" rx="3" fill="{t['purple']}"/>
  <text x="216" y="203" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}">1.22 cents (-72% 誤差) · cos 0.9990</text>

  <text x="28" y="224" class="mono" font-size="10.5" fill="{t['muted']}">一般 Naive Q4</text>
  <rect x="152" y="213" width="234" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="152" y="213" width="198" height="13" rx="3" fill="{t['orange']}"/>
  <text x="358" y="224" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">4.29 cents · cos 0.9972</text>

  <!-- Right Column: Quantized Speedup -->
  <text x="660" y="102" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">量子化による推論高速化（ContentStudent 20ms）</text>

  <text x="660" y="128" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">oQ4e (7.7 MB · 5.4× 圧縮)</text>
  <rect x="660" y="137" width="236" height="14" rx="3" fill="{t['bar_bg']}"/>
  <rect x="660" y="137" width="186" height="14" rx="3" fill="{t['green']}"/>
  <text x="854" y="148" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">2.64 ms (-15%)</text>

  <text x="660" y="174" class="mono" font-size="10.5" fill="{t['muted']}">FP16 基準 (20.9 MB)</text>
  <rect x="660" y="183" width="236" height="14" rx="3" fill="{t['bar_bg']}"/>
  <rect x="660" y="183" width="218" height="14" rx="3" fill="{t['muted']}"/>
  <text x="886" y="194" class="mono" font-size="10.5" font-weight="700" fill="{t['muted']}">3.09 ms</text>

  <rect x="660" y="212" width="3" height="24" rx="1.5" fill="{t['green']}"/>
  <text x="672" y="228" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">メモリ帯域 1/5 削減 → 精度維持のまま高速化</text>

  <line x1="28" y1="248" x2="{w-28}" y2="248" stroke="{t['rule']}" stroke-width="1"/>
  <text x="28" y="266" class="mono" font-size="10" fill="{t['muted']}">Apple M1 Ultra 実測（imatrix + LSQ + 感度別 4/6/8-bit 割当 · MLX QMM 完全互換 · 保護対象層は自動で FP16/FP32 維持）</text>
</svg>
"""


# ---------------------------------------------------------------------------
# 3. Conversion Speed Benchmark SVG (Zero Box-in-Box)
# ---------------------------------------------------------------------------

def build_benchmark_speed_svg(theme_name: str, lora_step_label: str) -> str:
    t = THEMES[theme_name]
    w, h = 1120, 576

    speed_rows = [
        ("1. MVC Stage 3.5 Small (24 kHz)", 8.8, "M1 Ultra · 20ms chunk · RTF 0.44", t["muted"], False),
        ("2. MVC v6 Pure Swift (48 kHz)", 16.5, "M1 Ultra · 20ms chunk · p95 19.0ms · RTF 0.83", t["green"], True),
        ("3. MVC v5 NSF-HiFiGAN (48 kHz)", 19.0, "M1 Ultra · 20ms chunk · RTF 0.95", t["muted"], False),
        ("4. MVC v4.1 Snake (48 kHz)", 30.0, "M1 Ultra · 40ms chunk · RTF 0.75", t["muted"], False),
        ("5. RVC v2 Online 120ms (40 kHz)", 55.0, "専用 GPU · 20ms枠超過 (長チャンク必須)", t["orange"], False),
        ("6. RVC v2 Online 250ms (40 kHz)", 58.0, "専用 GPU · 20ms枠超過 (長チャンク必須)", t["red"], False),
    ]
    bars_left = []
    y0 = 132
    bar_x = 286
    bar_max = 198.0
    max_ms = 65.0
    rt20_x = bar_x + (20.0 / max_ms) * bar_max
    for idx, (label, ms, sub, col, hi) in enumerate(speed_rows):
        y = y0 + idx * 62
        bw = (ms / max_ms) * bar_max
        stripe = f'<rect x="28" y="{y-12}" width="3.5" height="36" rx="1.75" fill="{t["green"]}"/>' if hi else ""
        bars_left.append(f"""  {stripe}
  <text x="40" y="{y+2}" class="sans" font-size="11.5" font-weight="{'700' if hi else '600'}" fill="{t['ink']}">{label}</text>
  <text x="40" y="{y+19}" class="mono" font-size="9.2" fill="{t['muted']}">{sub}</text>
  <rect x="{bar_x}" y="{y-7}" width="{bar_max:.0f}" height="15" rx="4" fill="{t['bar_bg']}"/>
  <rect x="{bar_x}" y="{y-7}" width="{bw:.1f}" height="15" rx="4" fill="{col}"/>
  <text x="{bar_x + bw + 6:.1f}" y="{y+5}" class="mono" font-size="10.5" font-weight="700" fill="{col}">{ms:.1f} ms</text>""")

    off_speed = [
        ("1. MVC v6 長尺バッチ (48 kHz · 6.84s→363ms)", 18.8, "1分音声を約 3.2 秒", t["accent"]),
        ("2. MVC v6 Pure Swift (48 kHz · 1.00s→86ms)", 11.6, "単発クリップ &lt; 0.1 秒", t["green"]),
        ("3. リアルタイム等倍ライン (1.0× RT)", 1.0, "基準", t["muted"]),
    ]
    bars_off = []
    oy0 = 132
    for idx, (label, xrt, note, col) in enumerate(off_speed):
        y = oy0 + idx * 46
        bw = max(6.0, (xrt / 20.0) * 204.0)
        bars_off.append(f"""  <text x="596" y="{y+1}" class="sans" font-size="11.5" font-weight="{'700' if idx < 2 else '500'}" fill="{t['ink']}">{label}</text>
  <rect x="596" y="{y+10}" width="204" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="596" y="{y+10}" width="{bw:.1f}" height="12" rx="3" fill="{col}"/>
  <text x="{604+bw:.1f}" y="{y+20}" class="mono" font-size="10.5" font-weight="700" fill="{col}">{xrt:.1f}× RT ({note})</text>""")

    stages = [
        ("Content-v3", 2.6, t["accent"]),
        ("RMVPE", 1.4, t["green"]),
        ("VITS48", 10.3, t["purple"]),
        ("Mel/Audio", 2.2, t["orange"]),
    ]
    total_s = sum(v for _, v, _ in stages)
    sx = 596.0
    sw_total = 492.0
    seg_svg = []
    leg_svg = []
    lx = 596
    for name, ms, col in stages:
        sw = (ms / total_s) * sw_total
        seg_svg.append(f'<rect x="{sx:.1f}" y="352" width="{max(2.0, sw - 2):.1f}" height="22" rx="4" fill="{col}"/>')
        if sw > 42:
            seg_svg.append(f'<text x="{sx + sw/2:.1f}" y="367" class="mono" font-size="9.5" font-weight="700" fill="#ffffff" text-anchor="middle">{ms:.1f}ms</text>')
        leg_svg.append(f'<rect x="{lx}" y="384" width="9" height="9" rx="2" fill="{col}"/><text x="{lx+13}" y="392" class="mono" font-size="9.5" fill="{t["ink2"]}">{name} {ms:.1f}ms</text>')
        sx += sw
        lx += 123

    return _canvas_open(w, h, t) + f"""
{_header_band(w, t, "BENCHMARK // CONVERSION SPEED &amp; THROUGHPUT (PURE SWIFT MLX · ZERO PYTHON)", t['green'], "変換速度・スループット実測（Apple M1 Ultra · Pure Swift mlx-swift vs RVC v2）", "Zero Python · Metal Compiled", t['muted'])}

  <!-- Single vertical hairline divider + right horizontal divider (ZERO box containers) -->
  <line x1="566" y1="88" x2="566" y2="532" stroke="{t['rule']}" stroke-width="1"/>
  <line x1="596" y1="286" x2="1092" y2="286" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Left Column: Online Compute Speed -->
  <text x="28" y="104" class="title" font-size="13.5">Online チャンク処理時間（上が高速 · 速い順）</text>
  <text x="546" y="104" class="mono" font-size="10" font-weight="700" fill="{t['green']}" text-anchor="end">↓ 短いほど高速</text>
  <line x1="{rt20_x:.1f}" y1="118" x2="{rt20_x:.1f}" y2="504" stroke="{t['green']}" stroke-width="1.3" stroke-dasharray="4 3"/>
  <text x="{rt20_x + 4:.1f}" y="504" class="mono" font-size="9.2" font-weight="700" fill="{t['green']}">20ms RT上限 (RTF=1.0)</text>
  {''.join(bars_left)}
  <text x="28" y="524" class="mono" font-size="9.5" fill="{t['muted']}">※ Pure Swift mlx-swift (Release + Metal グラフ融合) は p95=18.95ms でも 20ms 枠内</text>

  <!-- Right Top: Offline Speed -->
  <text x="596" y="104" class="title" font-size="13.5">Offline 48 kHz ファイル変換速度（上が高速）</text>
  <text x="1092" y="104" class="mono" font-size="10" font-weight="700" fill="{t['accent']}" text-anchor="end">↑ 高いほど高速</text>
  {''.join(bars_off)}
  <text x="596" y="272" class="mono" font-size="9.5" fill="{t['muted']}">※ 同一 .safetensors 重みで Online / Offline 両対応・変換品質劣化ゼロ</text>

  <!-- Right Bottom: Stage Breakdown & Flat KPI Strip (hairline rules only, ZERO boxes) -->
  <text x="596" y="314" class="title" font-size="13.5">20 ms チャンク処理内訳（計 16.5 ms）&amp; ランタイム指標</text>
  <text x="596" y="336" class="mono" font-size="10" fill="{t['muted']}">Apple M1 Ultra · FP16 Decoder + FP32 Flow · In-Process SwiftUI</text>
  {''.join(seg_svg)}
  {''.join(leg_svg)}

  <line x1="596" y1="414" x2="1092" y2="414" stroke="{t['rule']}" stroke-width="1"/>
  <line x1="760" y1="426" x2="760" y2="494" stroke="{t['rule']}" stroke-width="1"/>
  <line x1="926" y1="426" x2="926" y2="494" stroke="{t['rule']}" stroke-width="1"/>

  <text x="596" y="438" class="mono" font-size="9.5" fill="{t['muted']}">VOICE SWITCH</text>
  <text x="596" y="464" class="mono" font-size="18" font-weight="700" fill="{t['green']}">&lt; 1 ms</text>
  <text x="596" y="484" class="mono" font-size="9.5" fill="{t['muted']}">Zero-Copy 切替</text>

  <text x="776" y="438" class="mono" font-size="9.5" fill="{t['muted']}">ONLINE P50 / P95</text>
  <text x="776" y="464" class="mono" font-size="16" font-weight="700" fill="{t['accent']}">16.5 / 19.0 ms</text>
  <text x="776" y="484" class="mono" font-size="9.5" fill="{t['muted']}">48 kHz フル推論</text>

  <text x="942" y="438" class="mono" font-size="9.5" fill="{t['muted']}">MLX LORA TRAIN</text>
  <text x="942" y="464" class="mono" font-size="16" font-weight="700" fill="{t['purple']}">{lora_step_label}</text>
  <text x="942" y="484" class="mono" font-size="9.5" fill="{t['muted']}">On-Device Swift</text>

  <text x="596" y="524" class="mono" font-size="9.5" fill="{t['muted']}">※ 推論・ボイス切替・LoRA 学習のすべてが Python 不要の単一ネイティブアプリで完結</text>

  <line x1="28" y1="544" x2="{w-28}" y2="544" stroke="{t['rule']}" stroke-width="1"/>
  <text x="28" y="562" class="mono" font-size="10" fill="{t['muted']}">実測環境: Apple M1 Ultra (macOS / mlx-swift Release) · 比較対象: RVC v2 Online (専用 GPU)</text>
</svg>
"""


# ---------------------------------------------------------------------------
# 4. Technical Docs Benchmark SVGs (Zero Box-in-Box)
# ---------------------------------------------------------------------------

def build_benchmark_online_svg(theme_name: str, v6_m1_str: str) -> str:
    t = THEMES[theme_name]
    w, h = 1120, 660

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
    y0 = 132
    for idx, (label, ms, hw, note, col, hi) in enumerate(rows_lat):
        y = y0 + idx * 51
        bw = (ms / 280.0) * 188.0
        stripe = f'<rect x="28" y="{y-11}" width="3.5" height="32" rx="1.75" fill="{col}"/>' if hi else ""
        lat_bars.append(f"""  {stripe}
  <text x="40" y="{y+1}" class="sans" font-size="11.5" font-weight="{'700' if hi else '600'}" fill="{t['ink']}">{label}</text>
  <text x="40" y="{y+17}" class="mono" font-size="9.2" fill="{t['muted']}">{hw} · {note}</text>
  <rect x="304" y="{y-7}" width="188" height="15" rx="4" fill="{t['bar_bg']}"/>
  <rect x="304" y="{y-7}" width="{bw:.1f}" height="15" rx="4" fill="{col}"/>
  <text x="{310 + bw:.1f}" y="{y+5}" class="mono" font-size="10.5" font-weight="700" fill="{col}">{ms} ms</text>""")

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
    cy0 = 384
    for idx, (label, db, col) in enumerate(comb_rows):
        y = cy0 + idx * 30
        bw = (db / 6.5) * 190.0
        comb_bars.append(f"""  <text x="596" y="{y+11}" class="sans" font-size="11" font-weight="{'700' if idx < 2 else '600'}" fill="{t['ink']}">{label}</text>
  <rect x="816" y="{y}" width="190" height="13" rx="4" fill="{t['bar_bg']}"/>
  <rect x="816" y="{y}" width="{bw:.1f}" height="13" rx="4" fill="{col}"/>
  <text x="{822 + bw:.1f}" y="{y+10}" class="mono" font-size="10" font-weight="700" fill="{col}">+{db:.2f} dB</text>""")

    return _canvas_open(w, h, t) + f"""
{_header_band(w, t, "BENCHMARK // ONLINE REAL-TIME STREAMING (OBJECTIVE METRICS)", t['accent'], "既存技術との客観比較 — Online Streaming（厳密因果 · Common Voice JA 全 8 発話）", "Best-First Sorted", t['muted'])}

  <line x1="566" y1="88" x2="566" y2="616" stroke="{t['rule']}" stroke-width="1"/>
  <line x1="596" y1="336" x2="1092" y2="336" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Left Column: Latency -->
  <text x="28" y="104" class="title" font-size="13.5">総アルゴリズム遅延（上が低遅延）&amp; 計算時間</text>
  <text x="546" y="104" class="mono" font-size="10" font-weight="700" fill="{t['green']}" text-anchor="end">↓ 低いほど低遅延</text>
  {''.join(lat_bars)}
  <text x="28" y="608" class="mono" font-size="9.5" fill="{t['muted']}">※ 縦ライン印 = MVC v6 (48 kHz)。RVC Online は専用 GPU でも 55–58 ms/chunk。</text>

  <!-- Right Top: ContPhase & Content -->
  <text x="596" y="104" class="title" font-size="13.5">ContPhase 効果 &amp; 発音明瞭度（上が最良）</text>
  <text x="1092" y="104" class="mono" font-size="10" font-weight="700" fill="{t['accent']}" text-anchor="end">↑ 高いほど良い</text>

  <text x="596" y="132" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">UTMOS 品質スコア (↑ 高いほど良い)</text>
  <text x="596" y="156" class="sans" font-size="11" font-weight="700" fill="{t['ink']}">1. MVC v6 + ContPhase (140ms)</text>
  <rect x="816" y="144" width="145" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="816" y="144" width="124" height="14" rx="4" fill="{t['green']}"/>
  <text x="946" y="155" class="mono" font-size="10.5" font-weight="700" fill="{t['green']}">2.256 (+0.234)</text>

  <text x="596" y="181" class="sans" font-size="11" fill="{t['ink']}">2. MVC v6 位相リセット (140ms)</text>
  <rect x="816" y="169" width="145" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="816" y="169" width="96" height="14" rx="4" fill="{t['red']}"/>
  <text x="918" y="180" class="mono" font-size="10.5" font-weight="700" fill="{t['red']}">2.022</text>

  <text x="596" y="206" class="sans" font-size="11" fill="{t['ink']}">3. RVC v2 Online (120ms, GPU)</text>
  <rect x="816" y="194" width="145" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="816" y="194" width="94" height="14" rx="4" fill="{t['orange']}"/>
  <text x="916" y="205" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">2.011 (-0.505)</text>

  <line x1="596" y1="224" x2="1092" y2="224" stroke="{t['rule']}" stroke-width="1"/>
  <text x="596" y="244" class="sans" font-size="11.5" font-weight="700" fill="{t['ink2']}">Lag-Aligned Content Cosine (↑ 高いほど発音保持)</text>
  <text x="596" y="268" class="sans" font-size="11" font-weight="700" fill="{t['ink']}">1. MVC v6 PureOn (140ms)</text>
  <rect x="816" y="257" width="145" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="816" y="257" width="128" height="14" rx="4" fill="{t['accent']}"/>
  <text x="950" y="268" class="mono" font-size="10.5" font-weight="700" fill="{t['accent']}">0.710</text>

  <text x="596" y="292" class="sans" font-size="11" fill="{t['ink']}">2. RVC v2 Online (250ms)</text>
  <rect x="816" y="281" width="145" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="816" y="281" width="105" height="14" rx="4" fill="{t['orange']}"/>
  <text x="927" y="292" class="mono" font-size="10.5" font-weight="700" fill="{t['orange']}">0.679</text>

  <text x="596" y="316" class="sans" font-size="11" fill="{t['ink']}">3. RVC v2 Online (120ms)</text>
  <rect x="816" y="305" width="145" height="14" rx="4" fill="{t['bar_bg']}"/>
  <rect x="816" y="305" width="98" height="14" rx="4" fill="{t['red']}"/>
  <text x="920" y="316" class="mono" font-size="10.5" font-weight="700" fill="{t['red']}">0.669</text>

  <!-- Right Bottom: 50Hz Comb -->
  <text x="596" y="362" class="title" font-size="13.5">50 Hz コムノイズ成分（上が最良 · 低い順）</text>
  <text x="1092" y="362" class="mono" font-size="10" font-weight="700" fill="{t['green']}" text-anchor="end">↓ 低いほどクリア</text>
  {''.join(comb_bars)}
  <text x="596" y="608" class="mono" font-size="9.5" fill="{t['muted']}">※ Comb50: チャンク境界 50 Hz 周期ピーク強度 (dB)。MVC v6 ContPhase で最小。</text>

  <line x1="28" y1="628" x2="{w-28}" y2="628" stroke="{t['rule']}" stroke-width="1"/>
  <text x="28" y="646" class="mono" font-size="10" fill="{t['muted']}">全指標: Common Voice JA 8発話平均 · UTMOS (16k評価) / WavLM-Base+ Sim / HuBERT-L9 Lag-Aligned Cos / STFT Comb50</text>
</svg>
"""


def build_benchmark_offline_oq4e_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1120, 536

    off_rows = [
        ("1. RVC v2 Fresh f0G40k (40 kHz)", 2.516, 0.954, 0.728, 0.0054, t["muted"]),
        ("2. RVC v2 Ref (40 kHz)", 2.526, 0.950, 0.759, 0.0200, t["orange"]),
        ("3. MVC v6 Hybrid Off (48 kHz)", 2.331, 0.953, 0.712, 0.0342, t["accent"]),
        ("4. MVC v4.1 Snake Off (48 kHz)", 2.370, 0.950, 0.723, 0.0807, t["muted"]),
        ("5. MVC v5 NSF-HiFi Off (48 kHz)", 2.213, 0.950, 0.707, 0.0857, t["muted"]),
    ]
    off_svg = []
    oy0 = 132
    for i, (name, utmos, sim, cont, sfm, col) in enumerate(off_rows):
        y = oy0 + i * 68
        hi = "MVC v6" in name
        stripe = f'<rect x="28" y="{y-10}" width="3.5" height="46" rx="1.75" fill="{t["accent"]}"/>' if hi else ""
        sep = f'<line x1="28" y1="{y+48}" x2="544" y2="{y+48}" stroke="{t["rule"]}" stroke-width="1"/>' if i < len(off_rows) - 1 else ""
        sfm_w = min(160.0, (sfm / 0.10) * 160.0)
        off_svg.append(f"""  {stripe}
  <text x="40" y="{y+3}" class="sans" font-size="12" font-weight="{'700' if hi else '600'}" fill="{t['ink']}">{name}</text>
  <text x="40" y="{y+20}" class="mono" font-size="10" fill="{t['muted']}">UTMOS {utmos:.3f} (↑) · WavLM Sim {sim:.3f} (↑) · Content {cont:.3f} (↑)</text>
  <text x="40" y="{y+36}" class="mono" font-size="10" fill="{t['ink2']}">3–10kHz SFM (↓ 低いほど自然):</text>
  <rect x="236" y="{y+26}" width="160" height="12" rx="3" fill="{t['bar_bg']}"/>
  <rect x="236" y="{y+26}" width="{sfm_w:.1f}" height="12" rx="3" fill="{col}"/>
  <text x="{242+sfm_w:.1f}" y="{y+36}" class="mono" font-size="10.5" font-weight="700" fill="{col}">{sfm:.4f}</text>
  {sep}""")

    oq_cards = [
        ("ContentStudent-v2 (10.4M)", "41.7 MB → 7.7 MB (5.4× 圧縮)", "Cosine Drift vs FP32 (↓ 低いほど高精度)",
         "oQ4e 4/6b (7.7 MB)", 0.00102, "0.00102 (-64% 誤差)", "Naive Q4 (6.7 MB)", 0.00281, "0.00281", 0.0032),
        ("RMVPEStudent (3.16M)", "12.7 MB → 2.8 MB (4.5× 圧縮)", "Mean Pitch Error (cents, ↓ 低いほど高精度)",
         "oQ4e 4/6b (2.8 MB)", 1.22, "1.22 c (-72% 誤差)", "Naive Q4 (2.6 MB)", 4.29, "4.29 c", 5.0),
        ("Vocoder MVC Base (21.0M)", "84.1 MB → 18.5 MB (4.6× 圧縮)", "Waveform SNR vs FP32 (↑ 高いほど高精度)",
         "oQ4e 4/6/8b (18.5 MB)", 35.43, "35.43 dB (+10.1 dB!)", "Naive Q4 (16.7 MB)", 25.38, "25.38 dB", 40.0),
    ]
    oq_svg = []
    qy0 = 132
    for i, (title, comp, metric, l1, v1, t1, l2, v2, t2, vmax) in enumerate(oq_cards):
        y = qy0 + i * 114
        w1 = (v1 / vmax) * 150.0
        w2 = (v2 / vmax) * 150.0
        c1 = t["purple"] if i < 2 else t["green"]
        c2 = t["orange"]
        sep = f'<line x1="596" y1="{y+94}" x2="1092" y2="{y+94}" stroke="{t["rule"]}" stroke-width="1"/>' if i < len(oq_cards) - 1 else ""
        oq_svg.append(f"""  <text x="596" y="{y+6}" class="sans" font-size="12" font-weight="700" fill="{t['ink']}">{title}</text>
  <text x="1092" y="{y+6}" class="mono" font-size="10.5" font-weight="700" fill="{t['purple']}" text-anchor="end">{comp}</text>
  <text x="596" y="{y+23}" class="mono" font-size="10" fill="{t['muted']}">{metric}</text>

  <text x="596" y="{y+46}" class="mono" font-size="10.5" font-weight="700" fill="{t['ink']}">{l1}</text>
  <rect x="748" y="{y+36}" width="150" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="748" y="{y+36}" width="{w1:.1f}" height="13" rx="3" fill="{c1}"/>
  <text x="{754+w1:.1f}" y="{y+46}" class="mono" font-size="10" font-weight="700" fill="{c1}">{t1}</text>

  <text x="596" y="{y+72}" class="mono" font-size="10.5" fill="{t['ink2']}">{l2}</text>
  <rect x="748" y="{y+62}" width="150" height="13" rx="3" fill="{t['bar_bg']}"/>
  <rect x="748" y="{y+62}" width="{w2:.1f}" height="13" rx="3" fill="{c2}"/>
  <text x="{754+w2:.1f}" y="{y+72}" class="mono" font-size="10" font-weight="700" fill="{c2}">{t2}</text>
  {sep}""")

    return _canvas_open(w, h, t) + f"""
{_header_band(w, t, "BENCHMARK // OFFLINE STUDIO FIDELITY &amp; oQ4e MIXED-PRECISION QUANTIZATION", t['purple'], "Offline 品質比較（対 RVC v2）&amp; oQ4e 混合精度量子化（imatrix + LSQ）", "MLX QMM Compatible", t['purple'])}

  <line x1="566" y1="88" x2="566" y2="492" stroke="{t['rule']}" stroke-width="1"/>

  <!-- Left Column: Offline Division -->
  <text x="28" y="104" class="title" font-size="13.5">Offline Division（上が最良 · SFM 低い順）</text>
  <text x="546" y="104" class="mono" font-size="10" font-weight="700" fill="{t['green']}" text-anchor="end">SFM ↓ 低いほど自然</text>
  {''.join(off_svg)}
  <text x="28" y="484" class="mono" font-size="9.5" fill="{t['muted']}">※ MVC v6 は単一モデルで Online (140ms) と Offline (48kHz Studio) の両方をカバー</text>

  <!-- Right Column: oQ4e Quantization -->
  <text x="596" y="104" class="title" font-size="13.5">oQ4e 量子化（Naive Q4 比 0.46–0.59× 誤差）</text>
  <text x="1092" y="104" class="mono" font-size="10" font-weight="700" fill="{t['purple']}" text-anchor="end">↑ 上が高精度</text>
  {''.join(oq_svg)}
  <text x="596" y="484" class="mono" font-size="9.5" fill="{t['muted']}">※ Apple M1 Ultra 実測 (500 iters · held-out CV-JA)</text>

  <line x1="28" y1="504" x2="{w-28}" y2="504" stroke="{t['rule']}" stroke-width="1"/>
  <text x="28" y="522" class="mono" font-size="10" fill="{t['muted']}">oQ4e: activation-weighted imatrix + least-squares scale/zero-point refit + sensitivity-guided 4/6/8-bit allocation</text>
</svg>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--v6-bench-label", default="M1 Ultra 16.5ms p50 · 48kHz RT")
    ap.add_argument("--v6-m1-str", default="16.5 ms (M1U Swift)")
    ap.add_argument("--lora-step-label", default="~0.6 s/step")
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
