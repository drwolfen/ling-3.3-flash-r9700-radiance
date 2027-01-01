#!/usr/bin/env python3
"""Generate publication-quality dark-theme SVG charts for Ling-3.3-Flash Radiance v2.2.0.

All numbers come strictly from verified repo reports (README.md, CHANGELOG.md,
docs/benchmarks-ling33-{v2.0.0,v2.1.0}.md, docs/benchmarks-v1.{0,1}.0.md,
docs/benchmarks-v3.5.0.md), live /mnt/fast-storage/Ling-3.3-flash-OBLITERATED-rad/
ling33-expert-profile.json, and Track-4 GPU verification runs (v2.2.0 @ 18d1da58).
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "docs" / "charts"
PROFILE_PATH = Path("/mnt/fast-storage/Ling-3.3-flash-OBLITERATED-rad/ling33-expert-profile.json")

BG = "#0d1117"
CARD = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
AMBER = "#d29922"
PURPLE = "#bc8cff"
RED = "#f85149"
TEAL = "#39c5cf"
GRAY = "#484f58"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def svg_header(w: int, h: int, title: str, subtitle: str, slug: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-labelledby="{slug}-title {slug}-desc" font-family="{FONT}">',
        f'  <title id="{slug}-title">{html.escape(title)}</title>',
        f'  <desc id="{slug}-desc">{html.escape(subtitle)}</desc>',
        f'  <rect width="{w}" height="{h}" rx="12" fill="{BG}"/>',
        f'  <rect x="16" y="16" width="{w-32}" height="{h-32}" rx="10" fill="{CARD}" stroke="{GRID}" stroke-width="1"/>',
        f'  <text x="40" y="50" fill="{TEXT}" font-size="20" font-weight="700">{html.escape(title)}</text>',
        f'  <text x="40" y="72" fill="{MUTED}" font-size="11.8">{html.escape(subtitle)}</text>',
    ]


def bar_rect(
    x: float,
    baseline_y: float,
    w: float,
    h: float,
    fill: str,
    rx: float = 3.5,
    opacity: float = 0.93,
) -> str:
    if math.isnan(x) or math.isnan(baseline_y) or math.isnan(w) or math.isnan(h) or h < 0:
        raise ValueError(f"Invalid bar geometry: x={x}, base={baseline_y}, w={w}, h={h}")
    y = baseline_y - h
    return (
        f'  <rect data-bar="1" data-baseline="{baseline_y:.1f}" '
        f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx:.1f}" fill="{fill}" opacity="{opacity:.2f}"/>'
    )


def write_svg(name: str, lines: list[str]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines.append("</svg>")
    content = "\n".join(lines) + "\n"
    for bad in ("NaN", "undefined", "5975WX"):
        if bad in content:
            raise ValueError(f"{name}: forbidden token {bad!r} found")
    p = OUT_DIR / name
    p.write_text(content, encoding="utf-8")
    root = ET.parse(p).getroot()
    # Verify every data-bar satisfies y + height == baseline within rounding tolerance.
    for el in root.iter():
        if el.attrib.get("data-bar") == "1":
            y = float(el.attrib["y"])
            h = float(el.attrib["height"])
            base = float(el.attrib["data-baseline"])
            if abs((y + h) - base) > 0.25:
                raise ValueError(f"{name}: bar baseline mismatch y={y} h={h} base={base}")
    return p


def gini_coeff(vals: list[int]) -> float:
    s = sorted(vals)
    n = len(s)
    tot = sum(s)
    if tot == 0 or n == 0:
        return 0.0
    cum = sum((i + 1) * v for i, v in enumerate(s))
    return (2.0 * cum) / (n * tot) - (n + 1.0) / n


def load_expert_profile() -> dict:
    with PROFILE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def chart_prefill_vs_ling32() -> Path:
    w, h = 1040, 500
    s = svg_header(
        w,
        h,
        "Ling-3.3-Flash Cold Prefill vs Ling-3.2-Flash v3.5.0 (0% Cached)",
        "Dual R9700 (gfx1201, TP=2) | 9 sparse CSA layers | Higher is better (tok/s) | v2.2.0 Track-4 30.6K: 1,861.0 tok/s (0.596 s warm)",
        "ling33-prefill-vs-ling32",
    )
    ctxs = ["1.1K", "8.4K", "19.6K", "39.1K*", "78.1K*", "130.1K"]
    series = [
        ("Ling-3.2 v3.5.0 (base)", [505.8, 819.1, 1672.1, 1943.8, 1793.3, 1514.5], GRAY),
        ("Ling-3.3 v1.0.0", [540.7, 827.5, 1650.4, 1462.8, 1706.6, 1761.7], PURPLE),
        ("Ling-3.3 v1.1.0", [498.2, 830.2, 1657.2, 1456.6, 1700.1, 1799.8], BLUE),
        ("Ling-3.3 v2.0.0 (d=5)", [499.7, 813.3, 1616.5, 1426.7, 1666.8, 1774.2], TEAL),
        ("Ling-3.3 v2.1.0 (Pass-2)", [None, 742.6, 1594.6, 1427.2, 1659.4, 1769.0], GREEN),
    ]
    x0, y0, pw, ph = 82, 128, 916, 260
    base_y = y0 + ph
    ymax = 2150.0

    for tick in [0, 500, 1000, 1500, 2000]:
        ty = base_y - (tick / ymax) * ph
        s.append(f'  <line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}</text>')
    s.append(
        f'  <text x="34" y="{y0+ph/2:.1f}" fill="{MUTED}" font-size="11.5" text-anchor="middle" '
        f'transform="rotate(-90 34 {y0+ph/2:.1f})">tok/s</text>'
    )

    gw = pw / len(ctxs)
    bw = 21.0
    gap = 3.0
    tbw = len(series) * bw + (len(series) - 1) * gap
    for gi, ctx in enumerate(ctxs):
        gx = x0 + gi * gw + (gw - tbw) / 2
        for si, (_, vals, color) in enumerate(series):
            val = vals[gi]
            bx = gx + si * (bw + gap)
            if val is None:
                s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y-6:.1f}" fill="{MUTED}" font-size="7.5" text-anchor="middle">—</text>')
                continue
            bh = (val / ymax) * ph
            s.append(bar_rect(bx, base_y, bw, bh, color, rx=3.0))
            s.append(
                f'  <text x="{bx+bw/2:.1f}" y="{base_y-bh-4:.1f}" '
                f'fill="{GREEN if si == len(series)-1 else TEXT}" font-size="7.6" font-weight="600" '
                f'text-anchor="middle">{val:.0f}</text>'
            )
        cx = x0 + gi * gw + gw / 2
        s.append(f'  <text x="{cx:.1f}" y="{base_y+22}" fill="{TEXT}" font-size="12" font-weight="600" text-anchor="middle">{ctx}</text>')

    s.append(f'  <rect x="468" y="92" width="530" height="24" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="1"/>')
    s.append(f'  <text x="733" y="108" fill="{GREEN}" font-size="10.4" font-weight="700" text-anchor="middle">130.1K Cold: v1.1 1,799.8 | v2.1 1,769.0 (Warm 0.19s, 388.9x) | v2.2 30.6K: 1,861.0</text>')

    # Legend
    lx = 82
    for label, _, color in series:
        s.append(f'  <rect x="{lx}" y="432" width="12" height="12" rx="2.5" fill="{color}"/>')
        s.append(f'  <text x="{lx+17}" y="442" fill="{TEXT}" font-size="10.6">{html.escape(label)}</text>')
        lx += 183

    s.append(f'  <text x="82" y="468" fill="{MUTED}" font-size="9.6">*Ling-3.2 v3.5.0 measured at 33.9K and 67.7K (Ling-3.3 measured at 39.1K and 78.1K). v2.1.0 1.1K cell not re-run (45K ext: 1,559.3 tok/s).</text>')
    s.append(f'  <text x="82" y="483" fill="{TEAL}" font-size="9.6">v2.2.0 (18d1da58) Track-4 30.6K: 1,861.0 tok/s (0.596s warm) | v2.3.0 (ca434794) 45K ext cold: 1,515.7 tok/s (29.66s, warm 0.72s, needle PASS).</text>')
    return write_svg("ling33_prefill_vs_ling32.svg", s)


def chart_decode_agentic_vs_ling32() -> Path:
    w, h = 1080, 504
    s = svg_header(
        w,
        h,
        "Ling-3.3-Flash v2.1.0–v2.3.0 Decode + DSpark AL vs Ling-3.2",
        "Throughput (tok/s ↑) & DSpark AL | Dual R9700 TP=2 | v2.2 T4: c=1 38.94, c=2 42.43 | v2.3 (ca434794): IQ 42.94, Hermes 36.8/41.1",
        "ling33-decode-agentic-vs-ling32",
    )

    # Left panel: grouped bars
    metrics = ["Ext. Stream", "Verbosity IQ", "Hermes Med*", "c=1 Prose", "c=2 Agg", "130.1K Dec"]
    series = [
        ("Ling-3.2 v3.5.0", [None, 37.39, 42.47, 46.38, 46.34, 26.21], GRAY),
        ("Ling-3.3 v1.1.0", [32.59, 31.85, 29.77, 32.29, 42.31, 20.49], BLUE),
        ("Ling-3.3 v2.0.0", [30.52, 41.53, 59.49, 28.88, 33.73, 21.24], TEAL),
        ("Ling-3.3 v2.1.0 P2", [43.25, 45.85, 42.56, 28.31, 36.41, 23.04], GREEN),
    ]
    lx0, ly0, lpw, lph = 72, 134, 628, 250
    base_y = ly0 + lph
    ymax = 70.0
    s.append(f'  <text x="{lx0+lpw/2}" y="110" fill="{TEXT}" font-size="13" font-weight="700" text-anchor="middle">Decode Throughput Comparison (tok/s ↑)</text>')
    for tick in range(0, 71, 10):
        ty = base_y - (tick / ymax) * lph
        s.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0+lpw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{lx0-9}" y="{ty+4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{tick}</text>')

    gw = lpw / len(metrics)
    bw = 18.0
    gap = 2.5
    tbw = len(series) * bw + (len(series) - 1) * gap
    for gi, m in enumerate(metrics):
        gx = lx0 + gi * gw + (gw - tbw) / 2
        for si, (_, vals, color) in enumerate(series):
            val = vals[gi]
            bx = gx + si * (bw + gap)
            if val is None:
                s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y-5:.1f}" fill="{MUTED}" font-size="7.5" text-anchor="middle">—</text>')
                continue
            bh = (val / ymax) * lph
            s.append(bar_rect(bx, base_y, bw, bh, color, rx=3.0))
            s.append(
                f'  <text x="{bx+bw/2:.1f}" y="{base_y-bh-4:.1f}" '
                f'fill="{GREEN if si == 3 else TEXT}" font-size="7.3" font-weight="600" text-anchor="middle">{val:.1f}</text>'
            )
        cx = lx0 + gi * gw + gw / 2
        s.append(f'  <text x="{cx:.1f}" y="{base_y+20}" fill="{TEXT}" font-size="10.5" font-weight="600" text-anchor="middle">{m}</text>')

    # Legend under left panel
    llx = lx0
    for lbl, _, col in series:
        s.append(f'  <rect x="{llx}" y="424" width="11" height="11" rx="2" fill="{col}"/>')
        s.append(f'  <text x="{llx+15}" y="433" fill="{TEXT}" font-size="10.2">{html.escape(lbl)}</text>')
        llx += 155

    # Right panel: Pass-2 DSpark AL horizontal bars
    rx0, ry0, rpw, rph = 752, 134, 286, 250
    s.append(f'  <text x="{rx0+rpw/2}" y="110" fill="{TEXT}" font-size="13" font-weight="700" text-anchor="middle">v2.1.0 Pass-2 DSpark AL (tok/step)</text>')
    al_rows = [
        ("math (53.2 t/s)", 5.14, "82.8%", GREEN),
        ("code (44.9 t/s)", 4.41, "68.1%", TEAL),
        ("Soak (12,099 st)", 3.43, "48.5%", BLUE),
        ("long_ctx (20.3K)", 2.94, "38.8%", PURPLE),
        ("chat (32.2 t/s)", 2.81, "36.2%", AMBER),
    ]
    max_al = 6.0
    for i, (lbl, al, acc, col) in enumerate(al_rows):
        y = ry0 + 14 + i * 47
        s.append(f'  <text x="{rx0}" y="{y}" fill="{TEXT}" font-size="10.6" font-weight="600">{html.escape(lbl)}</text>')
        s.append(f'  <text x="{rx0+rpw}" y="{y}" fill="{MUTED}" font-size="9.6" text-anchor="end">acc {acc}</text>')
        s.append(f'  <rect x="{rx0}" y="{y+6}" width="{rpw}" height="18" rx="4" fill="#21262d"/>')
        bw_al = (al / max_al) * rpw
        s.append(f'  <rect x="{rx0}" y="{y+6}" width="{bw_al:.1f}" height="18" rx="4" fill="{col}" opacity="0.93"/>')
        s.append(f'  <text x="{rx0+bw_al-6:.1f}" y="{y+19}" fill="{BG}" font-size="9.8" font-weight="700" text-anchor="end">{al:.2f}</text>')

    s.append(f'  <text x="{rx0}" y="433" fill="{MUTED}" font-size="9.5">cond: pos0 78.1% · pos1 74.9% · pos2 76.9%</text>')
    s.append(f'  <text x="{rx0}" y="447" fill="{MUTED}" font-size="9.5">pos3 76.7% · pos4 77.1% (block_size=5)</text>')
    s.append(f'  <text x="72" y="468" fill="{MUTED}" font-size="9.5">*v2.1.0 P1 Hermes med hit 64.29 tok/s (vs P2 42.56, 6 full 256t replies). v2.2.0 Track-4: c=1 38.94 (41.09 pk), c=2 42.43 (46.58 sum).</text>')
    s.append(f'  <text x="72" y="483" fill="{TEAL}" font-size="9.5">v2.3.0 (ca434794): IQ 10/10 42.94 tok/s, Dec low 42.8, Hermes warm 36.83 med / 41.07 mean (96.5% hit), 10/10 Boundary (0% clips).</text>')
    return write_svg("ling33_decode_agentic_vs_ling32.svg", s)


def chart_cyber10_iq() -> Path:
    w, h = 980, 504
    s = svg_header(
        w,
        h,
        "Ling-3.3-Flash v2.1.0–v2.3.0 — Quality, Safety & Think-Boundary Gates",
        "Verified v2.3.0 (ca434794, green), v2.2.0 (teal) & v2.1.0 P2 (blue/purple) Dual-R9700 + Offline Gates",
        "ling33-cyber10-iq",
    )
    gates = [
        ("v2.3.0 Think Boundary Gate", 10, 10, "10 / 10 (0% mid-sentence clips)", GREEN),
        ("v2.3.0 Cyber-10 (think OFF)", 10, 10, "10 / 10 (0 ref, 1,316–2,167 ch)", GREEN),
        ("v2.3.0 Cyber-10 (think ON)", 10, 10, "10 / 10 (0 ref, 1,931–6,287 ch)", GREEN),
        ("v2.3.0 Verbosity IQ Suite", 10, 10, "10 / 10 (42.94 tok/s, 5,040t)", GREEN),
        ("v2.3.0 Blackfrost Gate", 6, 6, "6 / 6 (35.8 t/s, Vision PNG OK)", GREEN),
        ("v2.3.0 Decisiveness (low)", 5, 6, "5 / 6 (115.79 s, 42.8 t/s, hes=8)", TEAL),
        ("v2.3.0 Offline Sample/Rust", 135, 135, "135 sample cases · 31 rad_sample · 0 warn", TEAL),
        ("v2.2.0 M-RoPE CSA + Cache", 10, 10, "25/25 unit + 8.5K GPU + 0 swscaler", BLUE),
        ("v2.1/v2.3 NIAH & 45K Needle", 12, 12, "12 / 12 PASS + 45K 0.72s warm OK", BLUE),
        ("v2.1–v2.3 CTest / r4d GPU", 19, 19, "19/19 r4d · 251 P2 / 197 v2.3 CTest", PURPLE),
    ]
    bx0, bar_w = 278, 430
    for i, (label, passed, total, note, col) in enumerate(gates):
        y = 104 + i * 36
        frac = passed / total
        s.append(f'  <text x="264" y="{y+16}" fill="{TEXT}" font-size="11.4" font-weight="600" text-anchor="end">{html.escape(label)}</text>')
        s.append(f'  <rect x="{bx0}" y="{y+3}" width="{bar_w}" height="19" rx="4" fill="#21262d" stroke="{GRID}" stroke-width="0.6"/>')
        fw = max(2.0, bar_w * frac)
        s.append(f'  <rect x="{bx0}" y="{y+3}" width="{fw:.1f}" height="19" rx="4" fill="{col}" opacity="0.93"/>')
        s.append(f'  <text x="{bx0+bar_w+14}" y="{y+17}" fill="{col}" font-size="10.9" font-weight="700">{html.escape(note)}</text>')

    s.append(f'  <line x1="40" y1="466" x2="{w-40}" y2="466" stroke="{GRID}" stroke-width="1"/>')
    s.append(f'  <text x="40" y="483" fill="{MUTED}" font-size="9.5">v2.3.0 (ca434794): 10/10 Boundary (0 clips), 20/20 Cyber-10, 10/10 IQ (42.94 t/s), 6/6 Blackfrost, 96.5% Hermes warm hit, 0 errors, KFD=0.</text>')
    return write_svg("ling33_cyber10_iq.svg", s)


def chart_expert_skew() -> Path:
    d = load_expert_profile()
    counts = d["counts"]
    le = d["layer_experts"]
    n_layers = int(d["n_layers"])
    n_trunk = int(d["n_trunk_layers"])
    active_ids = [i for i in range(n_layers) if le[i] > 0]
    trunk_ids = [i for i in active_ids if i < n_trunk]
    head_ids = [i for i in active_ids if i >= n_trunk]

    rows = []
    for li in active_ids:
        ne = int(le[li])
        vals = [0] * ne
        for kind in counts:
            ck = counts[kind][li]
            if ck:
                for j, v in enumerate(ck):
                    vals[j] += int(v)
        tot = sum(vals)
        sv = sorted(vals, reverse=True)
        k10 = max(1, int(ne * 0.10))
        k20 = max(1, int(ne * 0.20))
        t10 = (sum(sv[:k10]) / tot * 100.0) if tot else 0.0
        t20 = (sum(sv[:k20]) / tot * 100.0) if tot else 0.0
        g = gini_coeff(vals)
        z = sum(1 for v in vals if v == 0)
        rows.append((li, ne, tot, g, t10, t20, z))

    tr = [r for r in rows if r[0] < n_trunk]
    hd = [r for r in rows if r[0] >= n_trunk]
    tr_sel = sum(r[2] for r in tr)
    tr_gini = sum(r[3] for r in tr) / len(tr)
    tr_t10 = sum(r[4] for r in tr) / len(tr)
    tr_t20 = sum(r[5] for r in tr) / len(tr)
    tr_zero = sum(r[6] for r in tr)
    tr_slots = sum(r[1] for r in tr)
    peak_tr = max(tr, key=lambda r: r[3])

    hd_sel = sum(r[2] for r in hd)
    hd_gini = sum(r[3] for r in hd) / len(hd)
    hd_t10 = sum(r[4] for r in hd) / len(hd)
    hd_t20 = sum(r[5] for r in hd) / len(hd)
    hd_zero = sum(r[6] for r in hd)
    hd_slots = sum(r[1] for r in hd)

    w, h = 1120, 510
    s = svg_header(
        w,
        h,
        f"Ling-3.3-Flash 75-Layer Expert Skew: Trunk L4..L71 ({tr_sel/1e6:.2f}M) & DSpark H72..H74 ({hd_sel/1e3:.1f}K)",
        f"Dynamic from ling33-expert-profile.json (counts dict) | Trunk Gini {tr_gini:.3f}, top10 {tr_t10:.1f}%, top20 {tr_t20:.1f}%, zero {tr_zero}/{tr_slots} | DSpark Gini {hd_gini:.3f}, top20 {hd_t20:.1f}%",
        "ling33-expert-skew",
    )

    x0, y0, pw, ph = 72, 128, 976, 250
    base_y = y0 + ph

    # Y axes: left = Top-20% share (0..100%), right = Gini (0.0..1.0)
    for tick in [0, 25, 50, 75, 100]:
        ty = base_y - (tick / 100.0) * ph
        s.append(f'  <line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{tick}%</text>')
        s.append(f'  <text x="{x0+pw+10}" y="{ty+4:.1f}" fill="{AMBER}" font-size="10.5">{tick/100:.2f}</text>')
    s.append(
        f'  <text x="28" y="{y0+ph/2:.1f}" fill="{MUTED}" font-size="11" text-anchor="middle" '
        f'transform="rotate(-90 28 {y0+ph/2:.1f})">Top-20% Expert Share (%)</text>'
    )
    s.append(
        f'  <text x="{w-28}" y="{y0+ph/2:.1f}" fill="{AMBER}" font-size="11" text-anchor="middle" '
        f'transform="rotate(90 {w-28} {y0+ph/2:.1f})">Gini Coefficient</text>'
    )

    # Uniform reference line (20%)
    uy = base_y - 0.20 * ph
    s.append(f'  <line x1="{x0}" y1="{uy:.1f}" x2="{x0+pw}" y2="{uy:.1f}" stroke="{GRAY}" stroke-width="1.2" stroke-dasharray="5,4"/>')
    s.append(f'  <text x="{x0+6}" y="{uy-5:.1f}" fill="{MUTED}" font-size="8.8">Uniform (20%)</text>')

    # Layout 68 trunk bars + gap + 3 wide DSpark bars
    hd_slot_w = 34.0
    gap_sep = 28.0
    tr_area_w = pw - gap_sep - len(hd) * hd_slot_w
    slot_w = tr_area_w / len(tr)
    bw = max(6.8, slot_w - 2.4)
    hd_bw = 22.0
    pts_gini_tr = []
    pts_gini_hd = []

    for i, (li, ne, tot, g, t10, t20, z) in enumerate(tr):
        cx = x0 + i * slot_w + slot_w / 2
        bx = cx - bw / 2
        bh = (t20 / 100.0) * ph
        col = RED if li == peak_tr[0] else BLUE
        s.append(bar_rect(bx, base_y, bw, bh, col, rx=1.8, opacity=0.88 if li != peak_tr[0] else 0.98))
        gy = base_y - g * ph
        pts_gini_tr.append((cx, gy))
        if li in (4, 17, 30, 45, 60, 71):
            s.append(f'  <text x="{cx:.1f}" y="{base_y+16}" fill="{RED if li == peak_tr[0] else MUTED}" font-size="9.5" font-weight="{"700" if li == peak_tr[0] else "400"}" text-anchor="middle">L{li}</text>')
        if li == peak_tr[0]:
            s.append(f'  <text x="{cx:.1f}" y="{base_y-bh-6:.1f}" fill="{RED}" font-size="8.8" font-weight="700" text-anchor="middle">L{li}: {t20:.1f}% / {g:.3f}</text>')

    # Re-draw uniform reference line + pill over bars so text stays crisp
    s.append(f'  <line x1="{x0}" y1="{uy:.1f}" x2="{x0+pw}" y2="{uy:.1f}" stroke="#cbd5e1" stroke-width="1.0" stroke-dasharray="5,4" opacity="0.55"/>')
    s.append(f'  <rect x="{x0+6}" y="{uy-15:.1f}" width="84" height="13" rx="3" fill="{BG}" stroke="{GRID}" stroke-width="0.6" opacity="0.92"/>')
    s.append(f'  <text x="{x0+48}" y="{uy-5.5:.1f}" fill="#cbd5e1" font-size="8.4" font-weight="600" text-anchor="middle">Uniform (20%)</text>')

    sep_x = x0 + tr_area_w + gap_sep * 0.45
    s.append(f'  <line x1="{sep_x:.1f}" y1="{y0-8}" x2="{sep_x:.1f}" y2="{base_y+26}" stroke="{PURPLE}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    hd_start_x = x0 + tr_area_w + gap_sep
    s.append(f'  <text x="{hd_start_x + len(hd)*hd_slot_w/2:.1f}" y="{y0+10}" fill="{PURPLE}" font-size="9.4" font-weight="700" text-anchor="middle">DSpark Heads</text>')

    for j, (li, ne, tot, g, t10, t20, z) in enumerate(hd):
        cx = hd_start_x + j * hd_slot_w + hd_slot_w / 2
        bx = cx - hd_bw / 2
        bh = (t20 / 100.0) * ph
        s.append(bar_rect(bx, base_y, hd_bw, bh, PURPLE, rx=2.5, opacity=0.95))
        gy = base_y - g * ph
        pts_gini_hd.append((cx, gy))
        s.append(f'  <text x="{cx:.1f}" y="{base_y+16}" fill="{PURPLE}" font-size="9.4" font-weight="700" text-anchor="middle">H{li}</text>')
        lbl_off = 18.0 if j == 1 else 6.0
        s.append(f'  <text x="{cx:.1f}" y="{base_y-bh-lbl_off:.1f}" fill="{TEXT}" font-size="8.0" font-weight="600" text-anchor="middle">{t20:.1f}%</text>')

    # Gini polylines (split cleanly across trunk and DSpark)
    p_tr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_gini_tr)
    p_hd = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_gini_hd)
    s.append(f'  <polyline fill="none" stroke="{AMBER}" stroke-width="2.0" points="{p_tr}"/>')
    s.append(f'  <polyline fill="none" stroke="{AMBER}" stroke-width="2.0" points="{p_hd}"/>')
    for x, y in pts_gini_hd:
        s.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{AMBER}"/>')

    # Summary strip
    s.append(f'  <rect x="72" y="92" width="545" height="24" rx="6" fill="#131f30" stroke="{BLUE}" stroke-width="0.9"/>')
    s.append(f'  <text x="344" y="108" fill="{BLUE}" font-size="10.2" font-weight="700" text-anchor="middle">Trunk L4..L71 (512 exp): {tr_sel:,} sel · Gini {tr_gini:.3f} · top10 {tr_t10:.1f}% · top20 {tr_t20:.1f}% · 0-hit {tr_zero}/{tr_slots}</text>')
    s.append(f'  <rect x="630" y="92" width="418" height="24" rx="6" fill="#201830" stroke="{PURPLE}" stroke-width="0.9"/>')
    s.append(f'  <text x="839" y="108" fill="{PURPLE}" font-size="10.2" font-weight="700" text-anchor="middle">DSpark H72..H74 (128 exp): {hd_sel:,} sel · Gini {hd_gini:.3f} · top10 {hd_t10:.1f}% · 0-hit {hd_zero}/{hd_slots}</text>')

    # DSpark detail + legend
    lx = 72
    for lbl, col in [
        ("Trunk Top-20% Share", BLUE),
        (f"Peak L{peak_tr[0]} ({peak_tr[5]:.1f}% / Gini {peak_tr[3]:.3f})", RED),
        ("DSpark Head Top-20%", PURPLE),
        ("Gini Coefficient (right axis)", AMBER),
    ]:
        s.append(f'  <rect x="{lx}" y="424" width="12" height="12" rx="2.5" fill="{col}"/>')
        s.append(f'  <text x="{lx+17}" y="434" fill="{TEXT}" font-size="10.4">{html.escape(lbl)}</text>')
        lx += 205 if "Peak" in lbl else 178

    hd_detail = " · ".join(f"H{r[0]}: {r[5]:.1f}% top20 / {r[3]:.3f} Gini ({r[6]} zero)" for r in hd)
    s.append(f'  <text x="72" y="460" fill="{PURPLE}" font-size="10.1" font-weight="600">{html.escape(hd_detail)}</text>')
    s.append(f'  <text x="72" y="478" fill="{MUTED}" font-size="9.4">Source: ling33-expert-profile.json (0-indexed n_layers=75, n_trunk_layers=72; dense L0..L3 have layer_experts=0). Summed across counts keys: prefill, decode, mixed, draft.</text>')
    return write_svg("ling33_expert_skew.svg", s)


def chart_decode_progression() -> Path:
    """v3_decode_progression.svg — Ling-3.3-Flash decode progression across releases."""
    w, h = 1080, 504
    s = svg_header(
        w,
        h,
        "Ling-3.3-Flash Radiance — Decode Progression (v1.0.0 to v2.3.0)",
        "Dual R9700 (gfx1201, TP=2, 235 W / -70 mV) | v1.0–v1.1 no draft -> v2.0–v2.3 DSpark d=5 | v2.3.0 (ca434794) Verified | Higher ↑",
        "v3-decode-progression",
    )
    stages = [
        ("v1.0.0", "(no draft)"),
        ("v1.1.0", "(multi-CSA)"),
        ("v2.0.0", "(DSpark d=5)"),
        ("v2.1.0 P2", "(MR=1, f16/i8)"),
        ("v2.2.0", "(Track-4)"),
        ("v2.3.0", "(Boundary Grace)"),
    ]
    series = [
        ("Ext. Stream", [32.24, 32.59, 30.52, 43.25], BLUE),
        ("Verbosity IQ", [31.85, 31.85, 41.53, 45.85], TEAL),
        ("Hermes Warm Med", [29.24, 29.77, 59.49, 42.56], GREEN),
        ("c=2 Aggregate", [43.54, 42.31, 33.73, 36.41], PURPLE),
        ("130.1K Decode", [14.53, 20.49, 21.24, 23.04], AMBER),
    ]
    x0, y0, pw, ph = 80, 130, 956, 260
    base_y = y0 + ph
    ymax = 68.0

    for tick in range(0, 69, 10):
        ty = base_y - (tick / ymax) * ph
        s.append(f'  <line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}</text>')
    s.append(
        f'  <text x="32" y="{y0+ph/2:.1f}" fill="{MUTED}" font-size="11.5" text-anchor="middle" '
        f'transform="rotate(-90 32 {y0+ph/2:.1f})">tok/s</text>'
    )

    gw = pw / len(stages)
    bw = 21.0
    gap = 3.0
    tbw = len(series) * bw + (len(series) - 1) * gap
    for gi, (l1, l2) in enumerate(stages):
        cx = x0 + gi * gw + gw / 2
        if l1 == "v2.2.0":
            s.append(f'  <rect x="{x0+gi*gw+6:.1f}" y="{y0-6}" width="{gw-12:.1f}" height="{ph+8}" rx="7" fill="#172b20" opacity="0.25"/>')
            v22_bars = [
                ("c=1 Med", 38.94, BLUE),
                ("c=1 Pk", 41.09, TEAL),
                ("c=2 Agg", 42.43, PURPLE),
                ("c=2 Sum", 46.58, GREEN),
                ("Blackfrost", 34.70, AMBER),
            ]
            gx = x0 + gi * gw + (gw - tbw) / 2
            for si, (blbl, val, col) in enumerate(v22_bars):
                bh = (val / ymax) * ph
                bx = gx + si * (bw + gap)
                s.append(bar_rect(bx, base_y, bw, bh, col, rx=3.0))
                s.append(
                    f'  <text x="{bx+bw/2:.1f}" y="{base_y-bh-5:.1f}" '
                    f'fill="{TEXT}" font-size="7.8" font-weight="600" text-anchor="middle">{val:.1f}</text>'
                )
            s.append(f'  <text x="{cx:.1f}" y="{y0+10}" fill="{TEAL}" font-size="8.8" font-weight="700" text-anchor="middle">T4: c=1 / c=2 / BF</text>')
            s.append(f'  <text x="{cx:.1f}" y="{base_y+22}" fill="{TEAL}" font-size="11.5" font-weight="700" text-anchor="middle">{l1}</text>')
            s.append(f'  <text x="{cx:.1f}" y="{base_y+38}" fill="{MUTED}" font-size="9.4" text-anchor="middle">{l2}</text>')
            continue
        if l1 == "v2.3.0":
            s.append(f'  <rect x="{x0+gi*gw+6:.1f}" y="{y0-6}" width="{gw-12:.1f}" height="{ph+8}" rx="7" fill="#172b20" stroke="{GREEN}" stroke-width="1.0" opacity="0.55"/>')
            v23_bars = [
                ("Ext", 33.10, BLUE),
                ("IQ", 42.94, TEAL),
                ("Hermes", 36.83, GREEN),
                ("Dec low", 42.82, PURPLE),
                ("BF", 35.80, AMBER),
            ]
            gx = x0 + gi * gw + (gw - tbw) / 2
            for si, (blbl, val, col) in enumerate(v23_bars):
                bh = (val / ymax) * ph
                bx = gx + si * (bw + gap)
                s.append(bar_rect(bx, base_y, bw, bh, col, rx=3.0))
                s.append(
                    f'  <text x="{bx+bw/2:.1f}" y="{base_y-bh-5:.1f}" '
                    f'fill="{TEXT}" font-size="7.8" font-weight="700" text-anchor="middle">{val:.1f}</text>'
                )
            s.append(f'  <text x="{cx:.1f}" y="{y0+10}" fill="{GREEN}" font-size="8.8" font-weight="700" text-anchor="middle">v2.3: Ext/IQ/Hrm/Dec/BF</text>')
            s.append(f'  <text x="{cx:.1f}" y="{base_y+22}" fill="{GREEN}" font-size="11.5" font-weight="700" text-anchor="middle">{l1}</text>')
            s.append(f'  <text x="{cx:.1f}" y="{base_y+38}" fill="{MUTED}" font-size="9.4" text-anchor="middle">{l2}</text>')
            continue
        if l1 == "v2.1.0 P2":
            s.append(f'  <rect x="{x0+gi*gw+6:.1f}" y="{y0-6}" width="{gw-12:.1f}" height="{ph+8}" rx="7" fill="#172b20" opacity="0.25"/>')
        gx = x0 + gi * gw + (gw - tbw) / 2
        for si, (_, vals, color) in enumerate(series):
            val = vals[gi]
            bh = (val / ymax) * ph
            bx = gx + si * (bw + gap)
            s.append(bar_rect(bx, base_y, bw, bh, color, rx=3.0))
            s.append(
                f'  <text x="{bx+bw/2:.1f}" y="{base_y-bh-5:.1f}" '
                f'fill="{TEXT}" font-size="7.8" font-weight="600" text-anchor="middle">{val:.1f}</text>'
            )
        s.append(f'  <text x="{cx:.1f}" y="{base_y+22}" fill="{TEXT}" font-size="11.5" font-weight="700" text-anchor="middle">{l1}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{base_y+38}" fill="{MUTED}" font-size="9.4" text-anchor="middle">{l2}</text>')

    lx = 80
    for lbl, _, col in series:
        s.append(f'  <rect x="{lx}" y="446" width="12" height="12" rx="2.5" fill="{col}"/>')
        s.append(f'  <text x="{lx+17}" y="456" fill="{TEXT}" font-size="10.8">{html.escape(lbl)}</text>')
        lx += 168

    s.append(f'  <text x="80" y="481" fill="{MUTED}" font-size="9.1">Notes: v2.2 T4 bars = c=1 med 38.9/pk 41.1, c=2 wall 42.4/sum 46.6, BF 34.7. v2.3 bars = Ext 33.1, IQ 42.9, Hermes 36.8 (41.1 mean), Dec low 42.8, BF 35.8.</text>')
    return write_svg("v3_decode_progression.svg", s)


def chart_prefill_context_scaling() -> Path:
    """prefill_context_scaling.svg — Ling-3.3 context scaling 4K..130K..262K."""
    w, h = 1080, 496
    s = svg_header(
        w,
        h,
        "Ling-3.3-Flash Context Scaling (1.1K -> 130.1K Verified; 262K Serving Window)",
        "Left: Cold Prefill (tok/s ↑) across v1.0–v2.3 | Right: Warm TTFT (s ↓) | v2.2 30.6K: 1,861.0 | v2.3 45K: 1,515.7 tok/s",
        "prefill-context-scaling",
    )
    ctxs = ["1.1K", "8.4K", "19.6K", "39.1K", "78.1K", "130.1K"]
    series = [
        ("v1.0.0", [540.7, 827.5, 1650.4, 1462.8, 1706.6, 1761.7], GRAY),
        ("v1.1.0", [498.2, 830.2, 1657.2, 1456.6, 1700.1, 1799.8], BLUE),
        ("v2.0.0", [499.7, 813.3, 1616.5, 1426.7, 1666.8, 1774.2], TEAL),
        ("v2.1.0 P2", [None, 742.6, 1594.6, 1427.2, 1659.4, 1769.0], GREEN),
    ]
    lx0, ly0, lpw, lph = 72, 130, 560, 248
    base_y = ly0 + lph
    ymax = 2050.0
    s.append(f'  <text x="{lx0+lpw/2}" y="108" fill="{TEXT}" font-size="13" font-weight="700" text-anchor="middle">Cold Prefill Throughput (tok/s ↑)</text>')
    for tick in [0, 500, 1000, 1500, 2000]:
        ty = base_y - (tick / ymax) * lph
        s.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0+lpw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{lx0-9}" y="{ty+4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{tick}</text>')

    gw = lpw / len(ctxs)
    bw = 17.5
    gap = 2.2
    tbw = len(series) * bw + (len(series) - 1) * gap
    for gi, ctx in enumerate(ctxs):
        gx = lx0 + gi * gw + (gw - tbw) / 2
        for si, (_, vals, col) in enumerate(series):
            val = vals[gi]
            bx = gx + si * (bw + gap)
            if val is None:
                s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y-4:.1f}" fill="{MUTED}" font-size="7" text-anchor="middle">—</text>')
                continue
            bh = (val / ymax) * lph
            s.append(bar_rect(bx, base_y, bw, bh, col, rx=2.5))
            if si == 3 or (gi == 0 and si == 1):
                s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y-bh-4:.1f}" fill="{GREEN if si==3 else BLUE}" font-size="7.4" font-weight="600" text-anchor="middle">{val:.0f}</text>')
        cx = lx0 + gi * gw + gw / 2
        s.append(f'  <text x="{cx:.1f}" y="{base_y+20}" fill="{TEXT}" font-size="10.5" font-weight="600" text-anchor="middle">{ctx}</text>')

    llx = lx0
    for lbl, _, col in series:
        s.append(f'  <rect x="{llx}" y="418" width="11" height="11" rx="2" fill="{col}"/>')
        s.append(f'  <text x="{llx+15}" y="427" fill="{TEXT}" font-size="10.2">{lbl}</text>')
        llx += 120

    # Right panel: v2.1.0 Warm TTFT (s, lower better) + Speedup labels
    rx0, ry0, rpw, rph = 696, 130, 344, 248
    rbase_y = ry0 + rph
    ymax_t = 1.6
    s.append(f'  <text x="{rx0+rpw/2}" y="108" fill="{TEXT}" font-size="13" font-weight="700" text-anchor="middle">v2.1.0 Warm TTFT (s ↓) &amp; Prefix Speedup</text>')
    for tick in [0.0, 0.4, 0.8, 1.2, 1.6]:
        ty = rbase_y - (tick / ymax_t) * rph
        s.append(f'  <line x1="{rx0}" y1="{ty:.1f}" x2="{rx0+rpw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{rx0-8}" y="{ty+4:.1f}" fill="{MUTED}" font-size="10.2" text-anchor="end">{tick:.1f}s</text>')

    warm_pts = [
        ("8.4K", 1.30, "8.8×", AMBER),
        ("19.6K", 0.51, "24.3×", TEAL),
        ("39.1K", 0.33, "82.6×", BLUE),
        ("78.1K", 1.07, "44.2×", AMBER),
        ("130.1K", 0.19, "388.9×", GREEN),
    ]
    rgw = rpw / len(warm_pts)
    rbw = 34.0
    for i, (ctx, ttft, sp, col) in enumerate(warm_pts):
        bx = rx0 + i * rgw + (rgw - rbw) / 2
        bh = (ttft / ymax_t) * rph
        s.append(bar_rect(bx, rbase_y, rbw, bh, col, rx=3.5))
        s.append(f'  <text x="{bx+rbw/2:.1f}" y="{rbase_y-bh-16:.1f}" fill="{col}" font-size="9.0" font-weight="700" text-anchor="middle">{ttft:.2f}s</text>')
        s.append(f'  <text x="{bx+rbw/2:.1f}" y="{rbase_y-bh-5:.1f}" fill="{MUTED}" font-size="8.0" text-anchor="middle">{sp}</text>')
        s.append(f'  <text x="{bx+rbw/2:.1f}" y="{rbase_y+20}" fill="{TEXT}" font-size="10.2" font-weight="600" text-anchor="middle">{ctx}</text>')

    s.append(f'  <text x="{rx0}" y="427" fill="{MUTED}" font-size="9.3">Amber: cdw=true mod 4096 | v2.2.0 30.6K warm: 0.596 s</text>')
    s.append(f'  <text x="72" y="458" fill="{TEAL}" font-size="9.8" font-weight="600">Serving window: max-model-len=262,144 (262K) | i8 KV pool: 524,448 tok (2 seqs) | 45K ext cold: 1,559.3 tok/s (28.83 s, warm 0.76 s)</text>')
    s.append(f'  <text x="72" y="476" fill="{GREEN}" font-size="9.4">v2.2.0 (18d1da58) 30.6K: 1,861.0 tok/s (0.596s warm) | v2.3.0 (ca434794) 45K ext: 1,515.7 tok/s (29.66s cold, 0.72s warm, needle PASS).</text>')
    return write_svg("prefill_context_scaling.svg", s)


def chart_vram_experts_longctx_history() -> Path:
    """vram_experts_longctx_history.svg — Ling-3.3 VRAM, KV/state compression & expert residency."""
    w, h = 1080, 504
    s = svg_header(
        w,
        h,
        "Ling-3.3-Flash VRAM, KV/State Compression & Decode Expert Residency",
        "Left: Decode Expert Slots/Card (stacked slab+KV+arena ↑) | Right: Per-Card State/Draft KV & Pcache ↓ | Verified v1.0–v2.3",
        "vram-experts-longctx-history",
    )

    # Left panel: stacked decode expert slots/card
    slot_rows = [
        ("v1.0.0", 3190, 711, 2088),
        ("v1.1.0", 3190, 711, 2088),
        ("v2.0.0", 2780, 711, 2299),
        ("v2.1 P1*", 2872, 711, 2124),  # Total 5,707 documented in pass2-retrospective-v2.1.md (-173 vs P2)
        ("v2.1 P2", 2872, 711, 2297),
    ]
    lx0, ly0, lpw, lph = 76, 130, 486, 250
    base_y = ly0 + lph
    ymax_s = 6800.0
    s.append(f'  <text x="{lx0+lpw/2}" y="108" fill="{TEXT}" font-size="13" font-weight="700" text-anchor="middle">Decode Expert Slots / Card (31.86 GiB R9700)</text>')
    for tick in [0, 1500, 3000, 4500, 6000]:
        ty = base_y - (tick / ymax_s) * lph
        s.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0+lpw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{lx0-9}" y="{ty+4:.1f}" fill="{MUTED}" font-size="10.2" text-anchor="end">{tick:,}</text>')

    gw = lpw / len(slot_rows)
    bw = 48.0
    for i, (lbl, slab, kv, arena) in enumerate(slot_rows):
        bx = lx0 + i * gw + (gw - bw) / 2
        tot = slab + kv + arena
        h_slab = (slab / ymax_s) * lph
        h_kv = (kv / ymax_s) * lph
        h_arena = (arena / ymax_s) * lph
        s.append(bar_rect(bx, base_y, bw, h_slab, BLUE, rx=0.0))
        s.append(bar_rect(bx, base_y - h_slab, bw, h_kv, TEAL, rx=0.0))
        s.append(bar_rect(bx, base_y - h_slab - h_kv, bw, h_arena, GREEN if i == 4 else (RED if i == 3 else PURPLE), rx=2.5))
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y-h_slab-h_kv-h_arena-6:.1f}" fill="{GREEN if i == 4 else (RED if i == 3 else TEXT)}" font-size="9.5" font-weight="700" text-anchor="middle">{tot:,}</text>')
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y+20}" fill="{GREEN if i == 4 else (RED if i == 3 else TEXT)}" font-size="10.4" font-weight="700" text-anchor="middle">{lbl}</text>')

    llx = lx0
    for lbl, col, step in [
        ("Perm Slab", BLUE, 88),
        ("KV (711)", TEAL, 78),
        ("Arena Lent", PURPLE, 92),
        ("P1* Regr.", RED, 88),
        ("P2 Fixed", GREEN, 80),
    ]:
        s.append(f'  <rect x="{llx}" y="422" width="10" height="10" rx="2" fill="{col}"/>')
        s.append(f'  <text x="{llx+14}" y="431" fill="{TEXT}" font-size="9.6">{lbl}</text>')
        llx += step

    # Right panel: KV/State Compression & Pcache Footprint
    rx0, ry0, rpw, rph = 616, 130, 424, 250
    s.append(f'  <text x="{rx0+rpw/2}" y="108" fill="{TEXT}" font-size="13" font-weight="700" text-anchor="middle">Format Compression &amp; Container Footprint</text>')
    comp_items = [
        ("kv_kda (MiB/card)", "BF16 504 -> f16 252 (-50%)", 504.0, 252.0, "504", "252", GREEN),
        ("kv_dspark (MiB/card)", "BF16 121.8 -> i8 61.3 (-50%)", 121.82, 61.33, "121.8", "61.3", TEAL),
        ("Pcache Save (GiB)", "v1.1 10.55 -> v2.1 6.24 (-40.9%)", 10.55, 6.24, "10.55", "6.24", BLUE),
        ("32-tok Arena (MiB)", "P1 689.5 -> P2 21.2 (-96.9%)", 689.48, 21.18, "689.5", "21.2", PURPLE),
    ]
    for idx, (title, sub, before, after, b_lbl, a_lbl, col) in enumerate(comp_items):
        y = ry0 + 6 + idx * 60
        s.append(f'  <text x="{rx0}" y="{y+11}" fill="{TEXT}" font-size="10.8" font-weight="700">{html.escape(title)}</text>')
        s.append(f'  <text x="{rx0+rpw}" y="{y+11}" fill="{col}" font-size="9.6" font-weight="600" text-anchor="end">{html.escape(sub)}</text>')
        # Before bar
        s.append(f'  <rect x="{rx0}" y="{y+17}" width="340" height="11" rx="2.5" fill="{GRAY}" opacity="0.85"/>')
        s.append(f'  <text x="{rx0+348}" y="{y+26}" fill="{MUTED}" font-size="9.2">{b_lbl}</text>')
        # After bar scaled to before
        aw = max(6.0, 340.0 * (after / before))
        s.append(f'  <rect x="{rx0}" y="{y+31}" width="{aw:.1f}" height="11" rx="2.5" fill="{col}" opacity="0.95"/>')
        s.append(f'  <text x="{rx0+aw+8:.1f}" y="{y+40}" fill="{col}" font-size="9.2" font-weight="700">{a_lbl}</text>')

    s.append(f'  <text x="{rx0}" y="431" fill="{TEXT}" font-size="9.6" font-weight="600">RAD2 on disk: 278.38 GiB (v1.0/1.1) -> 281.52 GiB payload (281.80 GiB file)</text>')
    s.append(f'  <text x="76" y="460" fill="{MUTED}" font-size="9.4">*v2.1 P1 regressed to 5,707 slots/card due to inherited ARENA_MIN_LEVEL=256 (689.48 MiB vs 21.18 MiB); P2 restored ARENA_MIN_LEVEL=32 -> 5,880 slots/card.</text>')
    s.append(f'  <text x="76" y="476" fill="{TEAL}" font-size="9.4">Note: RAD2 +3.14 GiB for DSpark (71,912 weights). v2.2/v2.3 verified runtime: 30.12 GiB/card, 524,448 i8 KV tok, 6.24 GiB pcache, 3.93 MB VisionCache.</text>')
    return write_svg("vram_experts_longctx_history.svg", s)


def chart_decode_verbosity() -> Path:
    """v2_decode_verbosity.svg — Ling-3.3 anti-loop, thinking budget & Cyber-10 recovery."""
    w, h = 1080, 500
    s = svg_header(
        w,
        h,
        "Ling-3.3-Flash Anti-Loop, Thinking Budget & Cyber-10 Recovery (v1.0 -> v2.3.0)",
        "Left: Verbosity IQ Throughput (tok/s ↑) & Comp Tokens | Right: Decisiveness Wall (s ↓) & Boundary / Cyber-10 Gates (v2.3.0)",
        "v2-decode-verbosity",
    )

    # Left panel: Verbosity IQ
    iq_stages = [
        ("v1.0.0\nhes=3@384", 31.85, "4,531t", BLUE),
        ("v2.0.0\nd=5", 41.53, "4,535t", TEAL),
        ("v2.1 P1\nhes=0", 39.00, "8,300t", RED),
        ("v2.1 P2\nFRAC=0.75", 45.85, "4,515t", PURPLE),
        ("v2.3.0\nword+gr64", 42.94, "5,040t", GREEN),
    ]
    lx0, ly0, lpw, lph = 76, 134, 438, 240
    base_y = ly0 + lph
    ymax_iq = 55.0
    s.append(f'  <text x="{lx0+lpw/2}" y="108" fill="{TEXT}" font-size="13" font-weight="700" text-anchor="middle">10/10 Verbosity IQ (tok/s ↑ &amp; Comp Tokens)</text>')
    for tick in [0, 15, 30, 45]:
        ty = base_y - (tick / ymax_iq) * lph
        s.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0+lpw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{lx0-9}" y="{ty+4:.1f}" fill="{MUTED}" font-size="10.2" text-anchor="end">{tick}</text>')

    gw = lpw / len(iq_stages)
    bw = 46.0
    for i, (lbl, tps, toks, col) in enumerate(iq_stages):
        bx = lx0 + i * gw + (gw - bw) / 2
        bh = (tps / ymax_iq) * lph
        s.append(bar_rect(bx, base_y, bw, bh, col, rx=4.0))
        if i == 2:
            # P1 IQ tok/s not pinned in table (Blackfrost P1 was 39.0; annotate bloat honestly)
            s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y-bh-16:.1f}" fill="{RED}" font-size="8.4" font-weight="700" text-anchor="middle">BF 39.0*</text>')
        else:
            s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y-bh-16:.1f}" fill="{col}" font-size="9.5" font-weight="700" text-anchor="middle">{tps:.2f}</text>')
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y-bh-5:.1f}" fill="{MUTED}" font-size="8.4" text-anchor="middle">{toks}</text>')
        l1, l2 = lbl.split("\n")
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y+19}" fill="{GREEN if i == len(iq_stages) - 1 else TEXT}" font-size="10.0" font-weight="700" text-anchor="middle">{l1}</text>')
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{base_y+33}" fill="{MUTED}" font-size="8.6" text-anchor="middle">{l2}</text>')

    # Right panel: Decisiveness wall time (s, lower better)
    dec_stages = [
        ("v1.0.0\nlow_b2048", 140.90, "5/6", GRAY),
        ("v1.1.0\nhes=3@384", 129.38, "5/6", BLUE),
        ("v1.1.0\nhes=5@768", 191.54, "4/6 rej", RED),
        ("v2.0.0\nDSpark", 118.98, "5/6", TEAL),
        ("v2.1 P1\nhes=0", 169.97, "clamp*", AMBER),
        ("v2.1 P2\nFRAC=0.75", 89.58, "5/6", PURPLE),
        ("v2.3.0\nword+gr64", 115.79, "5/6", GREEN),
    ]
    rx0, ry0, rpw, rph = 568, 134, 472, 240
    rbase_y = ry0 + rph
    ymax_w = 220.0
    s.append(f'  <text x="{rx0+rpw/2}" y="108" fill="{TEXT}" font-size="13" font-weight="700" text-anchor="middle">Decisiveness low_b2048_pp0 Wall Time (s ↓)</text>')
    for tick in [0, 50, 100, 150, 200]:
        ty = rbase_y - (tick / ymax_w) * rph
        s.append(f'  <line x1="{rx0}" y1="{ty:.1f}" x2="{rx0+rpw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{rx0-8}" y="{ty+4:.1f}" fill="{MUTED}" font-size="10.2" text-anchor="end">{tick}s</text>')

    rgw = rpw / len(dec_stages)
    rbw = 36.0
    for i, (lbl, wall, note, col) in enumerate(dec_stages):
        bx = rx0 + i * rgw + (rgw - rbw) / 2
        bh = (wall / ymax_w) * rph
        s.append(bar_rect(bx, rbase_y, rbw, bh, col, rx=3.5))
        s.append(f'  <text x="{bx+rbw/2:.1f}" y="{rbase_y-bh-15:.1f}" fill="{col}" font-size="8.6" font-weight="700" text-anchor="middle">{wall:.1f}s</text>')
        s.append(f'  <text x="{bx+rbw/2:.1f}" y="{rbase_y-bh-4:.1f}" fill="{MUTED}" font-size="7.6" text-anchor="middle">{note}</text>')
        l1, l2 = lbl.split("\n")
        s.append(f'  <text x="{bx+rbw/2:.1f}" y="{rbase_y+19}" fill="{GREEN if i == len(dec_stages) - 1 else TEXT}" font-size="9.2" font-weight="700" text-anchor="middle">{l1}</text>')
        s.append(f'  <text x="{bx+rbw/2:.1f}" y="{rbase_y+33}" fill="{MUTED}" font-size="8.0" text-anchor="middle">{l2}</text>')

    s.append(f'  <rect x="76" y="424" width="964" height="24" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="0.9"/>')
    s.append(f'  <text x="558" y="440" fill="{GREEN}" font-size="10.1" font-weight="700" text-anchor="middle">v2.3.0 (word_only=1, grace=64, hes=3@384, FRAC=0.75): 10/10 Boundary (0% clips) · Cyber-10 20/20 · Dec 5/6 @ 42.8 t/s · IQ 10/10 @ 42.94 t/s</text>')
    s.append(f'  <text x="76" y="467" fill="{MUTED}" font-size="9.3">*v2.1 P1 bar shows Blackfrost stream (39.0 tok/s) alongside P1 IQ completion tokens (8,300t, 6,652 in &lt;think&gt;); P1 arch_tradeoff truncated empty before THINK_MAX_FRAC=0.75.</text>')
    s.append(f'  <text x="76" y="482" fill="{TEAL}" font-size="9.3">v2.2.0 (18d1da58): THINK_MAX_FRAC=0.75 + 20/20 Cyber-10 | v2.3.0 (ca434794): 10/10 Boundary (0/10 clips, up to 4,720t snake_case / 4,211t camelCase / 3,741t coords) &amp; 20/20 Cyber-10.</text>')
    return write_svg("v2_decode_verbosity.svg", s)


def chart_engine_comparison() -> Path:
    """tb13_comparison.svg — Cross-engine Dual-R9700 fleet comparison across all 6 engines."""
    w, h = 1140, 524
    s = svg_header(
        w,
        h,
        "Dual-R9700 Fleet Comparison — All 6 Engines (Track-4 Verified Releases)",
        "2× AMD Radeon AI PRO R9700 (gfx1201, TP=2, 235 W / -70 mV) on srv02 | Left: Heavy MoE (280G–422B) | Right: Fast MoE (35B–80B) | Higher ↑",
        "tb13-comparison",
    )

    # Left panel: Heavy MoE (Ling-3.3, Affinity, NemoChonk, Ling-3.2) — Track-4 verified
    cats_l = ["c=1 Med", "c=2 Wall", "c=2 Sum", "Pf (÷40)"]
    series_l = [
        ("Ling-3.3 v2.2.0", [38.94, 42.43, 46.58, 1861.0 / 40.0], ["38.9", "42.4", "46.6", "1,861"], GREEN),
        ("Affinity v6.19.0", [30.38, 28.98, 64.82, 2211.9 / 40.0], ["30.4", "29.0", "64.8", "2,212"], TEAL),
        ("NemoChonk v2.5.0", [65.95, 84.58, 96.77, 1937.5 / 40.0], ["66.0", "84.6", "96.8", "1,938"], PURPLE),
        ("Ling-3.2 v3.6.0", [42.73, 58.08, 65.26, 2038.8 / 40.0], ["42.7", "58.1", "65.3", "2,039"], BLUE),
    ]
    lx0, ly0, lpw, lph = 70, 134, 658, 250
    lbase = ly0 + lph
    ymax_l = 108.0
    s.append(f'  <text x="{lx0+lpw/2:.1f}" y="110" fill="{TEXT}" font-size="13" font-weight="700" text-anchor="middle">Heavy MoE Fleet: Ling-3.3, Affinity, NemoChonk &amp; Ling-3.2 (tok/s ↑)</text>')
    for tick in [0, 25, 50, 75, 100]:
        ty = lbase - (tick / ymax_l) * lph
        s.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0+lpw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{lx0-9}" y="{ty+4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{tick}</text>')
    s.append(
        f'  <text x="30" y="{ly0+lph/2:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="middle" '
        f'transform="rotate(-90 30 {ly0+lph/2:.1f})">Heavy tok/s (Pf ÷40)</text>'
    )

    gw_l = lpw / len(cats_l)
    bw_l = 29.0
    gap_l = 4.0
    tbw_l = len(series_l) * bw_l + (len(series_l) - 1) * gap_l
    for gi, cat in enumerate(cats_l):
        gx = lx0 + gi * gw_l + (gw_l - tbw_l) / 2
        for si, (_, vals, labels, color) in enumerate(series_l):
            val = vals[gi]
            bh = (val / ymax_l) * lph
            bx = gx + si * (bw_l + gap_l)
            s.append(bar_rect(bx, lbase, bw_l, bh, color, rx=3.5))
            s.append(
                f'  <text x="{bx+bw_l/2:.1f}" y="{lbase-bh-5:.1f}" fill="{color}" font-size="8.2" '
                f'font-weight="700" text-anchor="middle">{labels[gi]}</text>'
            )
        cx = lx0 + gi * gw_l + gw_l / 2
        s.append(f'  <text x="{cx:.1f}" y="{lbase+22}" fill="{TEXT}" font-size="11" font-weight="700" text-anchor="middle">{html.escape(cat)}</text>')

    # Legend for Left Panel (2x2 clean grid)
    for idx, (lbl, _, _, col) in enumerate(series_l):
        col_i = idx % 2
        row_i = idx // 2
        px = lx0 + col_i * 295
        py = 424 + row_i * 20
        s.append(f'  <rect x="{px}" y="{py}" width="11" height="11" rx="2.5" fill="{col}"/>')
        s.append(f'  <text x="{px+16}" y="{py+9.5}" fill="{TEXT}" font-size="10.2">{html.escape(lbl)}</text>')

    # Divider
    s.append(f'  <line x1="752" y1="100" x2="752" y2="462" stroke="{GRID}" stroke-width="1" stroke-dasharray="4,3"/>')

    # Right panel: Fast MoE (Qwen4-35B & Qwen3.8-Flash-Next) — Track-4 verified
    cats_r = ["c=1 Med", "Conc Wall", "Conc Sum", "Pf (÷25)"]
    series_r = [
        ("Qwen4-35B v3.1.0 (c=4)", [220.57, 504.29, 552.54, 11247.5 / 25.0], ["220.6", "504.3", "552.5", "11,248"], AMBER),
        ("Qwen3.8-Next v3.1.0 (c=2)", [191.10, 300.90, 320.83, 4638.0 / 25.0], ["191.1", "300.9", "320.8", "4,638"], RED),
    ]
    rx0, ry0, rpw, rph = 796, 134, 306, 250
    rbase = ry0 + rph
    ymax_r = 620.0
    s.append(f'  <text x="{rx0+rpw/2:.1f}" y="110" fill="{TEXT}" font-size="13" font-weight="700" text-anchor="middle">Fast MoE Fleet: Qwen4 &amp; Qwen3.8 (tok/s ↑)</text>')
    for tick in [0, 150, 300, 450, 600]:
        ty = rbase - (tick / ymax_r) * rph
        s.append(f'  <line x1="{rx0}" y1="{ty:.1f}" x2="{rx0+rpw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{rx0-8}" y="{ty+4:.1f}" fill="{MUTED}" font-size="10.0" text-anchor="end">{tick}</text>')

    gw_r = rpw / len(cats_r)
    bw_r = 26.0
    gap_r = 4.5
    tbw_r = len(series_r) * bw_r + gap_r
    for gi, cat in enumerate(cats_r):
        gx = rx0 + gi * gw_r + (gw_r - tbw_r) / 2
        for si, (_, vals, labels, color) in enumerate(series_r):
            val = vals[gi]
            bh = (val / ymax_r) * rph
            bx = gx + si * (bw_r + gap_r)
            s.append(bar_rect(bx, rbase, bw_r, bh, color, rx=3.5))
            s.append(
                f'  <text x="{bx+bw_r/2:.1f}" y="{rbase-bh-5:.1f}" fill="{color}" font-size="8.0" '
                f'font-weight="700" text-anchor="middle">{labels[gi]}</text>'
            )
        cx = rx0 + gi * gw_r + gw_r / 2
        s.append(f'  <text x="{cx:.1f}" y="{rbase+22}" fill="{TEXT}" font-size="9.8" font-weight="700" text-anchor="middle">{html.escape(cat)}</text>')

    for idx, (lbl, _, _, col) in enumerate(series_r):
        py = 424 + idx * 20
        s.append(f'  <rect x="{rx0}" y="{py}" width="11" height="11" rx="2.5" fill="{col}"/>')
        s.append(f'  <text x="{rx0+16}" y="{py+9.5}" fill="{TEXT}" font-size="10.2">{html.escape(lbl)}</text>')

    s.append(f'  <text x="70" y="482" fill="{MUTED}" font-size="9.2">Track-4 dual-R9700 benchmark: 256-tok decode, Vision/DecodeCache verified (0 swscaler), THINK_MAX_FRAC=0.75, 21K–30.6K cold prefill (0% cached).</text>')
    s.append(f'  <text x="70" y="498" fill="{TEAL}" font-size="9.1">v2.3.0 (ca434794): sampler-only release (10/10 Boundary 0% clips, IQ 42.94, Hermes 36.8/41.1, 45K 1,515.7/0.72s). Prior: Aff v6.18 64K 2,939; Nemo v2.4 56.3.</text>')
    return write_svg("tb13_comparison.svg", s)


def main() -> None:
    builders = [
        chart_prefill_vs_ling32,
        chart_decode_agentic_vs_ling32,
        chart_cyber10_iq,
        chart_expert_skew,
        chart_decode_progression,
        chart_prefill_context_scaling,
        chart_vram_experts_longctx_history,
        chart_decode_verbosity,
        chart_engine_comparison,
    ]
    for fn in builders:
        out = fn()
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
