#!/usr/bin/env python3
"""Rebuild ALL 6 figures for npj Digital Medicine v4 at EXACT A4 print width (6.62 in, scale=1.00x)
so every printed font on paper is crisp and comfortable (min >= 6.0 pt, body 6.8-8.2 pt, panels 10.5 pt).
"""
import csv, json, os
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path as MplPath
from matplotlib.patches import (
    PathPatch, FancyArrowPatch, Circle, Wedge, Polygon, Ellipse, Rectangle, FancyBboxPatch
)
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT       = REPO_ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
ILLUS     = REPO_ROOT / "assets" / "panelA_med_illustration.jpg"

FROZEN        = REPO_ROOT / "frozen_results"
I1_JSON       = FROZEN / "I1c_PRIME_FINAL_RESULTS.json"
C3_NIH_JSON   = FROZEN / "C3_NIH_SEALED_RESULTS.json"
C3_MIMIC_JSON = FROZEN / "C3_MIMIC_ECG_RESULTS.json"
I3_CSV        = FROZEN / "I3_DUA_TABLE.csv"
BRIDGE_JSON   = FROZEN / "BRIDGE_CURVE_AND_SENS_SUMMARY.json"

W_PRINT = 6.62  # Exact A4 \textwidth (168 mm = 6.615 in -> 1:1 scale, ZERO shrinkage!)

PAL = dict(
    blue="#0072B2", vermilion="#D55E00", teal="#009E73",
    magenta="#CC79A7", amber="#E69F00", sky="#56B4E9",
    charcoal="#2B2B2B", gray="#7A7A7A", lightgray="#EDE9E1",
)
NAVY, NTEAL, CORAL, NAMBER, SLATE, DARK, MUTED = "#184E77", "#0F8B8D", "#C84B31", "#D97706", "#475569", "#0F172A", "#CBD5E1"
SOFT_B, SOFT_T, SOFT_C, SOFT_G = "#DCEAF5", "#D5F0EF", "#FADFD8", "#EDF2F7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica"],
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def load_frozen(name):
    return json.loads((FROZEN / name).read_text())

def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", facecolor="#FFFFFF")
    fig.savefig(OUT / f"{stem}.png", dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {stem} ({W_PRINT:.2f} in native)", flush=True)


# ==============================================================================
# FIGURE 1: Nature Visual Abstract — Exact 1:1 Print Width (6.62 x 5.20 in) -> 6.5-8.5 pt on paper!
# ==============================================================================
def build_fig1():
    def draw_cylinder(ax, cx, cy, w, h, fc, ec, top_fc, lw=1.2, z=4):
        eh = h * 0.24
        ax.add_patch(Rectangle((cx - w/2, cy - h/2 + eh/2), w, h - eh, facecolor=fc, edgecolor="none", zorder=z))
        ax.add_patch(Ellipse((cx, cy - h/2 + eh/2), w, eh, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))
        ax.add_patch(Rectangle((cx - w/2 + 0.01, cy - h/2 + eh/2), w - 0.02, eh/2 + 0.02, facecolor=fc, edgecolor="none", zorder=z+0.2))
        ax.plot([cx - w/2, cx - w/2], [cy - h/2 + eh/2, cy + h/2 - eh/2], color=ec, lw=lw, zorder=z+0.5)
        ax.plot([cx + w/2, cx + w/2], [cy - h/2 + eh/2, cy + h/2 - eh/2], color=ec, lw=lw, zorder=z+0.5)
        for frac in (-0.08, 0.16):
            t = np.linspace(np.pi, 2*np.pi, 40)
            ax.plot(cx + (w/2)*np.cos(t), cy + frac*h + (eh/2)*np.sin(t), color="white", lw=0.75, alpha=0.55, zorder=z+0.6)
        ax.add_patch(Ellipse((cx, cy + h/2 - eh/2), w, eh, facecolor=top_fc, edgecolor=ec, lw=lw, zorder=z+1))

    def draw_key(ax, cx, cy, scale, color, z=6):
        r = 0.13 * scale
        ax.add_patch(Circle((cx - 0.18*scale, cy), r, facecolor="white", edgecolor=color, lw=1.5, zorder=z))
        ax.add_patch(Circle((cx - 0.18*scale, cy), r*0.38, facecolor=color, edgecolor="none", zorder=z+0.2))
        ax.plot([cx - 0.05*scale, cx + 0.30*scale], [cy, cy], color=color, lw=1.7, solid_capstyle="round", zorder=z)
        ax.plot([cx + 0.16*scale, cx + 0.16*scale], [cy, cy - 0.11*scale], color=color, lw=1.5, solid_capstyle="round", zorder=z)
        ax.plot([cx + 0.27*scale, cx + 0.27*scale], [cy, cy - 0.13*scale], color=color, lw=1.5, solid_capstyle="round", zorder=z)

    def draw_padlock(ax, cx, cy, s, body_col, shackle_col=None, z=6):
        if shackle_col is None: shackle_col = body_col
        t = np.linspace(0, np.pi, 40)
        ax.plot(cx + 0.24*s*np.cos(t), cy + 0.14*s + 0.26*s*np.sin(t), color=shackle_col, lw=1.6, solid_capstyle="round", zorder=z)
        ax.plot([cx - 0.24*s, cx - 0.24*s], [cy + 0.04*s, cy + 0.14*s], color=shackle_col, lw=1.6, zorder=z)
        ax.plot([cx + 0.24*s, cx + 0.24*s], [cy + 0.04*s, cy + 0.14*s], color=shackle_col, lw=1.6, zorder=z)
        ax.add_patch(FancyBboxPatch((cx - 0.34*s, cy - 0.34*s), 0.68*s, 0.44*s,
                                    boxstyle=f"round,pad=0,rounding_size={0.08*s}",
                                    facecolor=body_col, edgecolor="none", zorder=z+0.5))
        ax.add_patch(Circle((cx, cy - 0.10*s), 0.065*s, facecolor="white", edgecolor="none", zorder=z+1))
        ax.plot([cx, cx], [cy - 0.11*s, cy - 0.23*s], color="white", lw=1.3, solid_capstyle="round", zorder=z+1)

    def draw_shield(ax, cx, cy, w, h, fc, ec, mode="check", z=5):
        p_verts = [
            (cx, cy + h*0.50), (cx + w*0.48, cy + h*0.33), (cx + w*0.46, cy - h*0.05),
            (cx + w*0.30, cy - h*0.32), (cx, cy - h*0.50), (cx - w*0.30, cy - h*0.32),
            (cx - w*0.46, cy - h*0.05), (cx - w*0.48, cy + h*0.33),
        ]
        ax.add_patch(Polygon(p_verts, closed=True, facecolor=fc, edgecolor=ec, lw=1.1, joinstyle="round", zorder=z))
        if mode == "check":
            ax.plot([cx - w*0.18, cx - w*0.03, cx + w*0.21], [cy - h*0.02, cy - h*0.16, cy + h*0.14],
                    color="white", lw=1.9, solid_capstyle="round", solid_joinstyle="round", zorder=z+1)
        elif mode == "ban":
            r = w * 0.24
            ax.add_patch(Circle((cx, cy + h*0.01), r, facecolor="none", edgecolor="white", lw=1.8, zorder=z+1))
            d = r * 0.70
            ax.plot([cx - d, cx + d], [cy + h*0.01 + d, cy + h*0.01 - d], color="white", lw=1.8, solid_capstyle="round", zorder=z+1)

    def draw_folder(ax, x, y, w, h, fc=SOFT_G, ec=SLATE, z=4):
        verts = [(x, y), (x+w, y), (x+w, y+h*0.80), (x+w*0.44, y+h*0.80), (x+w*0.35, y+h), (x, y+h)]
        ax.add_patch(Polygon(verts, closed=True, facecolor=fc, edgecolor=ec, lw=0.9, joinstyle="round", zorder=z))

    def draw_doc(ax, cx, cy, w, h, fc="#FFFFFF", ec=NAVY, z=5):
        ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle=f"round,pad=0,rounding_size={0.04*w}",
                                    facecolor=fc, edgecolor=ec, lw=0.95, zorder=z))
        for k in (0.22, 0.04, -0.14, -0.30):
            ax.plot([cx - w*0.30, cx + w*(0.28 if k != -0.30 else 0.10)], [cy + k*h, cy + k*h],
                    color=SLATE, lw=0.7, alpha=0.7, zorder=z+0.5)

    def draw_barcode(ax, x, y, w, h, colors, z=5):
        bw = w / len(colors)
        for i, c in enumerate(colors):
            ax.add_patch(Rectangle((x + i*bw, y), bw*0.78, h, facecolor=c, edgecolor="none", zorder=z))

    def draw_mini_cxr(ax, cx, cy, s=0.46):
        ax.add_patch(Circle((cx, cy), s*0.52, facecolor=SOFT_B, edgecolor=NAVY, lw=1.0, zorder=4))
        ax.plot([cx, cx], [cy - 0.25*s, cy + 0.28*s], color=NAVY, lw=1.1, zorder=5)
        for side in (-1, 1):
            ax.add_patch(Ellipse((cx + side*0.16*s, cy - 0.01*s), 0.19*s, 0.40*s, angle=side*(-10),
                                 facecolor=NAVY, edgecolor="none", alpha=0.80, zorder=5))
            for k in (-0.11, 0.0, 0.11):
                ax.plot([cx + side*0.04*s, cx + side*0.26*s], [cy + k*s + 0.03*s, cy + k*s - 0.02*s],
                        color="white", lw=0.55, zorder=6)

    def draw_mini_ecg_clock(ax, cx, cy, s=0.46):
        for ox in (-0.42*s, 0.42*s):
            ax.add_patch(FancyBboxPatch((cx + ox - 0.24*s, cy - 0.20*s), 0.48*s, 0.40*s,
                                        boxstyle=f"round,pad=0,rounding_size={0.06*s}",
                                        facecolor=SOFT_T, edgecolor=NTEAL, lw=0.9, zorder=4))
            xs = np.array([-0.19, -0.10, -0.05, 0.0, 0.05, 0.10, 0.19]) * s + cx + ox
            ys = np.array([0.0, 0.0, -0.06, 0.13, -0.10, 0.03, 0.0]) * s + cy
            ax.plot(xs, ys, color=CORAL, lw=0.95, zorder=5)
        ax.add_patch(Circle((cx, cy), 0.21*s, facecolor="white", edgecolor=NAVY, lw=1.0, zorder=6))
        ax.plot([cx, cx], [cy, cy + 0.13*s], color=NAVY, lw=1.0, solid_capstyle="round", zorder=7)
        ax.plot([cx, cx + 0.10*s], [cy, cy - 0.04*s], color=CORAL, lw=1.0, solid_capstyle="round", zorder=7)

    def draw_mini_fundus(ax, cx, cy, s=0.46):
        ax.add_patch(Circle((cx, cy), s*0.50, facecolor="#E08E3B", edgecolor=NAMBER, lw=1.0, zorder=4))
        ax.add_patch(Circle((cx + 0.16*s, cy + 0.02*s), 0.10*s, facecolor="#FEF3C7", edgecolor="none", zorder=5))
        t = np.linspace(0, 1, 25)
        for sign in (1, -1):
            ax.plot(cx + 0.16*s - 0.46*s*t, cy + 0.02*s + sign*0.26*s*np.sin(np.pi*t*0.85), color="#9A3412", lw=0.75, zorder=5)
            ax.plot(cx + 0.16*s - 0.34*s*t, cy + 0.02*s + sign*0.12*s*np.sin(np.pi*t*0.75), color="#9A3412", lw=0.55, alpha=0.8, zorder=5)

    def draw_radial_gauge(ax, cx, cy, r, pct, color, label_top, label_bot, z=5):
        ax.add_patch(Wedge((cx, cy), r, 0, 360, width=r*0.26, facecolor="#E2E8F0", edgecolor="none", zorder=z))
        ax.add_patch(Wedge((cx, cy), r, 90.0 - 360.0*(pct/100.0), 90.0, width=r*0.26, facecolor=color, edgecolor="none", zorder=z+0.5))
        ax.text(cx, cy + 0.01*r, f"{pct:.1f}%", fontsize=7.0, fontweight="bold", color=color, ha="center", va="center", zorder=z+1)
        ax.text(cx, cy - r - 0.12, label_top, fontsize=6.6, fontweight="bold", color=DARK, ha="center", va="top", zorder=z+1)
        ax.text(cx, cy - r - 0.33, label_bot, fontsize=6.0, color=SLATE, ha="center", va="top", zorder=z+1)

    def draw_arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.05, rad=0.0, ls="-", style="-|>,head_length=3.8,head_width=2.3", z=5):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle=style, color=color, linewidth=lw, linestyle=ls, zorder=z))

    # Build at EXACT print width 6.62 x 5.05 in -> EVERY font size below IS the exact printed pt size on A4!
    fig = plt.figure(figsize=(W_PRINT, 5.05), dpi=300, facecolor="#FFFFFF")
    ax_bg = fig.add_axes([0, 0, 1, 1], facecolor="#FFFFFF", zorder=0)
    ax_bg.set_xlim(0, 1); ax_bg.set_ylim(0, 1); ax_bg.axis("off")
    ax_bg.plot([0.015, 0.985], [0.495, 0.495], color="#E2E8F0", lw=0.8)
    ax_bg.plot([0.498, 0.498], [0.02, 0.97], color="#E2E8F0", lw=0.8)

    # Panel a (Top-Left)
    fig.text(0.012, 0.962, "a", fontsize=10.5, fontweight="bold", color=DARK)
    fig.text(0.036, 0.962, "Dataset-internal embedding linkability", fontsize=8.1, fontweight="bold", color=DARK)

    im = Image.open(ILLUS).convert("RGB")
    ax_a = fig.add_axes([0.008, 0.515, 0.482, 0.425], facecolor="#FFFFFF")
    ax_a.set_xlim(0, 1.0); ax_a.set_ylim(0, 1.0); ax_a.axis("off")
    ax_a.imshow(im, extent=[0.135, 0.995, 0.14, 0.86], aspect="auto", zorder=1)

    ax_a.text(0.128, 0.72, "CXR", fontsize=7.0, fontweight="bold", color=NAVY, ha="right", va="center")
    ax_a.text(0.128, 0.50, "ECG", fontsize=7.0, fontweight="bold", color=CORAL, ha="right", va="center")
    ax_a.text(0.128, 0.28, "Fundus", fontsize=7.0, fontweight="bold", color=NAMBER, ha="right", va="center")

    ax_a.text(0.455, 0.875, "Frozen encoder", fontsize=6.9, fontweight="bold", color=NAVY, ha="center", va="center")
    ax_a.text(0.455, 0.205, "FMs vs trivial\nbaselines", fontsize=6.2, color=SLATE, ha="center", va="center")
    ax_a.text(0.742, 0.930, "De-ID / defense\nboundary", fontsize=6.6, fontweight="bold", color=CORAL, ha="center", va="center")
    ax_a.text(0.612, 0.675, "Visit 1 / Cart A", fontsize=6.3, color=DARK, ha="center", va="center")
    ax_a.text(0.866, 0.675, "Visit 2 / Cart B", fontsize=6.3, color=DARK, ha="center", va="center")
    draw_arrow(ax_a, 0.612, 0.365, 0.866, 0.365, color=CORAL, lw=1.2, rad=0.22, style="<->,head_length=3.6,head_width=2.2")
    ax_a.text(0.742, 0.195, "Cross-record linkage?", fontsize=6.8, fontweight="bold", color=CORAL, ha="center", va="center")
    ax_a.text(0.742, 0.085, "Pseudo-IDs only · no external PII", fontsize=6.0, style="italic", color=SLATE, ha="center", va="center")

    # Panel b (Top-Right)
    fig.text(0.512, 0.962, "b", fontsize=10.5, fontweight="bold", color=DARK)
    fig.text(0.536, 0.962, "Cryptographic sealing & cohort separation", fontsize=8.1, fontweight="bold", color=DARK)

    ax_b = fig.add_axes([0.506, 0.510, 0.486, 0.432], facecolor="#FFFFFF")
    ax_b.set_xlim(0, 5.4); ax_b.set_ylim(0, 3.6); ax_b.set_aspect("equal", adjustable="box"); ax_b.axis("off")

    for fy, lbl in [(2.46, "NIH AP↔PA"), (1.64, "PTB-XL"), (0.82, "ODIR-5K")]:
        draw_folder(ax_b, 0.10, fy, 0.92, 0.56, fc=SOFT_G, ec=SLATE)
        ax_b.text(0.56, fy + 0.23, lbl, fontsize=6.0, fontweight="bold", color=SLATE, ha="center", va="center", zorder=6)
    ax_b.text(0.50, 3.28, "Exploratory", fontsize=7.0, fontweight="bold", color=SLATE, ha="center", va="center")
    ax_b.text(0.50, 0.40, "Frozen pre-OSF\n0 overlap", fontsize=6.0, color=SLATE, ha="center", va="center")

    ax_b.plot([1.74, 1.74], [0.22, 3.16], color=NAVY, lw=1.5, ls="--", zorder=3)
    ax_b.add_patch(Circle((1.74, 1.82), 0.38, facecolor=NAVY, edgecolor="white", lw=1.8, zorder=5))
    draw_padlock(ax_b, 1.74, 1.82, 0.46, "white", shackle_col="white", z=6)
    ax_b.add_patch(Circle((1.74, 1.77), 0.035, facecolor=NAVY, edgecolor="none", zorder=8))
    ax_b.text(1.94, 3.42, "SHA-256 & 3 OSF locks", fontsize=6.4, fontweight="bold", color=NAVY, ha="center", va="center")

    for ty, col, ls in zip([2.92, 2.08, 1.24, 0.42], [NAVY, NTEAL, NAMBER, CORAL], ["-", "-", "-", "--"]):
        draw_arrow(ax_b, 2.10, 1.82, 2.50, ty, color=col, lw=1.05, rad=0.14 if ty > 1.8 else -0.14, ls=ls)

    draw_mini_cxr(ax_b, 2.86, 2.92, s=0.56)
    ax_b.text(3.28, 3.04, "NIH sealed CXR", fontsize=7.0, fontweight="bold", color=NAVY, va="center")
    ax_b.text(3.28, 2.76, "N = 6,179 same-view", fontsize=6.2, color=SLATE, va="center")

    draw_mini_ecg_clock(ax_b, 2.86, 2.08, s=0.56)
    ax_b.text(3.28, 2.20, "MIMIC cross-cart ECG", fontsize=7.0, fontweight="bold", color=NTEAL, va="center")
    ax_b.text(3.28, 1.92, "N = 10K + 40K (>3 yr)", fontsize=6.2, color=SLATE, va="center")

    draw_mini_fundus(ax_b, 2.86, 1.24, s=0.54)
    ax_b.text(3.28, 1.36, "GRAPE fundus", fontsize=7.0, fontweight="bold", color=NAMBER, va="center")
    ax_b.text(3.28, 1.08, "N = 144 · 3 cameras", fontsize=6.2, color=SLATE, va="center")

    ax_b.add_patch(FancyBboxPatch((2.58, 0.16), 0.56, 0.52, boxstyle="round,pad=0,rounding_size=0.08",
                                  facecolor=SOFT_C, edgecolor=CORAL, lw=1.1, ls="--", zorder=4))
    draw_padlock(ax_b, 2.86, 0.41, 0.44, CORAL, shackle_col=CORAL, z=6)
    ax_b.text(3.28, 0.54, "CheXpert held sealed", fontsize=7.0, fontweight="bold", color=CORAL, va="center")
    ax_b.text(3.28, 0.26, "N = 24,352 · 0 reads", fontsize=6.2, color=SLATE, va="center")

    # Panel c (Bottom-Left)
    fig.text(0.012, 0.460, "c", fontsize=10.5, fontweight="bold", color=DARK)
    fig.text(0.036, 0.460, "Static-key collapse via small paired bridges", fontsize=8.1, fontweight="bold", color=DARK)

    ax_c = fig.add_axes([0.008, 0.020, 0.482, 0.425], facecolor="#FFFFFF")
    ax_c.set_xlim(0, 5.4); ax_c.set_ylim(0, 3.5); ax_c.set_aspect("equal", adjustable="box"); ax_c.axis("off")

    draw_cylinder(ax_c, 0.85, 1.72, 1.12, 1.32, NAVY, "#0F3554", "#2B6DA0", lw=1.2, z=4)
    draw_key(ax_c, 0.85, 2.92, 0.85, NAVY, z=6)
    ax_c.text(0.85, 3.30, "Key A (intact)", fontsize=6.8, fontweight="bold", color=NAVY, ha="center", va="center")
    ax_c.text(0.85, 1.66, "Site A\nVault", fontsize=7.0, fontweight="bold", color="white", ha="center", va="center", zorder=6)
    draw_barcode(ax_c, 0.40, 0.72, 0.90, 0.20, [NAVY, NTEAL, CORAL, NAMBER, NAVY, SLATE, NTEAL], z=5)

    draw_cylinder(ax_c, 4.55, 1.72, 1.12, 1.32, NTEAL, "#0A6466", "#23A8AA", lw=1.2, z=4)
    draw_key(ax_c, 4.55, 2.92, 0.85, NTEAL, z=6)
    ax_c.text(4.55, 3.30, "Key B (intact)", fontsize=6.8, fontweight="bold", color=NTEAL, ha="center", va="center")
    ax_c.text(4.55, 1.66, "Site B\nVault", fontsize=7.0, fontweight="bold", color="white", ha="center", va="center", zorder=6)
    draw_barcode(ax_c, 4.10, 0.72, 0.90, 0.20, [CORAL, NAVY, NAMBER, NTEAL, SLATE, CORAL, NAVY], z=5)

    ax_c.plot([1.54, 2.44], [2.42, 2.42], color=MUTED, lw=1.5, ls="--", zorder=3)
    ax_c.plot([2.96, 3.86], [2.42, 2.42], color=MUTED, lw=1.5, ls="--", zorder=3)
    ax_c.add_patch(Circle((2.70, 2.42), 0.19, facecolor=SOFT_G, edgecolor=SLATE, lw=1.0, zorder=4))
    ax_c.plot([2.61, 2.79], [2.33, 2.51], color=SLATE, lw=1.5, solid_capstyle="round", zorder=5)
    ax_c.plot([2.61, 2.79], [2.51, 2.33], color=SLATE, lw=1.5, solid_capstyle="round", zorder=5)
    ax_c.text(2.70, 2.82, "Naive zero-shot", fontsize=6.8, fontweight="bold", color=SLATE, ha="center", va="center")
    ax_c.text(2.70, 2.04, "AUC ≈ 0.50 (illusion)", fontsize=6.3, color=SLATE, ha="center", va="center")

    for idx, rcol in enumerate([CORAL, "#E06D53", NAMBER, NTEAL, NAVY]):
        dy = (idx - 2) * 0.062
        verts = [(1.48, 1.38 + dy), (2.25, 0.62 + dy*1.15), (3.15, 0.62 + dy*1.15), (3.92, 1.38 + dy)]
        ax_c.add_patch(PathPatch(MplPath(verts, [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]),
                                 facecolor="none", edgecolor=rcol, lw=1.5 if idx == 0 else 1.1, alpha=0.92 if idx < 2 else 0.75, zorder=4))

    ax_c.add_patch(FancyBboxPatch((2.05, 0.72), 1.30, 0.42, boxstyle="round,pad=0,rounding_size=0.16",
                                  facecolor=CORAL, edgecolor="white", lw=1.3, zorder=6))
    ax_c.text(2.70, 0.93, "25–50 pairs", fontsize=6.9, fontweight="bold", color="white", ha="center", va="center", zorder=7)
    ax_c.text(2.70, 0.40, "Adaptive bridge: +15 to +26 pp (+47 pp full)", fontsize=6.6, fontweight="bold", color=CORAL, ha="center", va="center")
    ax_c.text(2.70, 0.12, "Linear erasers, noise & VQ also fail (Fig. 5)", fontsize=6.1, style="italic", color=SLATE, ha="center", va="center")

    # Panel d (Bottom-Right)
    fig.text(0.512, 0.460, "d", fontsize=10.5, fontweight="bold", color=DARK)
    fig.text(0.536, 0.460, "Scoping discipline & two-tier governance", fontsize=8.1, fontweight="bold", color=DARK)

    ax_d = fig.add_axes([0.506, 0.020, 0.486, 0.425], facecolor="#FFFFFF")
    ax_d.set_xlim(0, 5.4); ax_d.set_ylim(0, 3.5); ax_d.set_aspect("equal", adjustable="box"); ax_d.axis("off")

    ax_d.plot([2.72, 2.72], [0.18, 3.30], color="#E2E8F0", lw=0.8, ls=":")

    for dx, dy in [(0.82, 3.18), (1.16, 3.26), (1.50, 3.20), (1.84, 3.24)]:
        draw_doc(ax_d, dx, dy, 0.22, 0.26, fc="#FFFFFF", ec=NAVY, z=5)

    funnel_v = [(0.42, 2.98), (2.24, 2.98), (1.72, 2.18), (1.72, 1.84), (0.94, 1.84), (0.94, 2.18)]
    ax_d.add_patch(Polygon(funnel_v, closed=True, facecolor=SOFT_B, edgecolor=NAVY, lw=1.1, alpha=0.88, zorder=4))
    ax_d.text(1.33, 2.70, "6,005 records", fontsize=6.6, fontweight="bold", color=NAVY, ha="center", va="center", zorder=6)
    ax_d.text(1.33, 2.38, "1,520 cand.", fontsize=6.2, color=DARK, ha="center", va="center", zorder=6)
    ax_d.text(1.33, 2.00, "m = 303", fontsize=6.3, fontweight="bold", color=NTEAL, ha="center", va="center", zorder=6)

    draw_arrow(ax_d, 1.20, 1.82, 0.68, 1.44, color=NTEAL, lw=1.05, rad=0.12)
    draw_arrow(ax_d, 1.46, 1.82, 1.98, 1.44, color=CORAL, lw=1.05, rad=-0.12)
    draw_radial_gauge(ax_d, 0.68, 0.98, 0.42, 78.0, NTEAL, "Biosignals",   "184/236")
    draw_radial_gauge(ax_d, 1.98, 0.98, 0.42, 34.6, CORAL, "Med. imaging", "9/26")

    draw_doc(ax_d, 4.08, 2.92, 0.56, 0.68, fc=SOFT_G, ec=NAVY, z=4)
    ax_d.add_patch(Circle((4.36, 2.66), 0.16, facecolor=CORAL, edgecolor="white", lw=1.2, zorder=6))
    ax_d.text(4.36, 2.66, "0", fontsize=7.0, fontweight="bold", color="white", ha="center", va="center", zorder=7)
    ax_d.text(4.08, 2.30, "19 DUAs · 0/16 exempt", fontsize=6.5, fontweight="bold", color=NAVY, ha="center", va="center")

    draw_arrow(ax_d, 3.88, 2.14, 3.30, 1.66, color=CORAL, lw=1.05, rad=0.12)
    draw_arrow(ax_d, 4.26, 2.14, 4.68, 1.66, color=NTEAL, lw=1.05, rad=-0.12)

    draw_shield(ax_d, 3.30, 1.12, 0.72, 0.82, CORAL, "#9B2C1A", mode="ban", z=5)
    ax_d.text(3.30, 0.48, "Tier 1: Prohibit", fontsize=6.2, fontweight="bold", color=CORAL, ha="center", va="center")
    ax_d.text(3.30, 0.22, "External PII / ID", fontsize=6.0, color=SLATE, ha="center", va="center")

    draw_shield(ax_d, 4.68, 1.12, 0.72, 0.82, NTEAL, "#0A6466", mode="check", z=5)
    ax_d.text(4.68, 0.48, "Tier 2: Authorize", fontsize=6.2, fontweight="bold", color=NTEAL, ha="center", va="center")
    ax_d.text(4.68, 0.22, "IRB internal audit", fontsize=6.0, color=SLATE, ha="center", va="center")

    save_fig(fig, "fig1_visual_abstract")


# ==============================================================================
# FIGURE 2: Modality & Acquisition Conditionality (6.62 x 3.85 in -> 6.8-8.0 pt printed!)
# ==============================================================================
def build_fig2():
    b8 = load_frozen("B8_prespecified_pairs.json")
    c3_nih = load_frozen("C3_NIH_SEALED_RESULTS.json")
    c3_mimic = load_frozen("C3_MIMIC_ECG_RESULTS.json")
    c3_grape = load_frozen("C3_GRAPE_3TIER_RESULTS.json")
    e0 = load_frozen("E0_HUBERT_ECG_SUMMARY.json")

    fig, axes = plt.subplots(1, 3, figsize=(W_PRINT, 3.75), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.18, 1.07]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.23, wspace=0.44)

    # Panel a: CXR
    ax = axes[0]
    p_nih = {f"{x['model_A']}->{x['model_B']}": x["metrics"] for x in b8["nih"]["prespecified_pairs"]}
    cohorts = [
        ("NIH AP↔PA\n(Exploratory)",
         b8["nih"]["trivial_p2"]["infonce_mlp"]["auc_mean"],
         p_nih["rad_dino_maira2->rad_dino"]["infonce_mlp"]["auc_mean"],
         p_nih["rad_dino->xrayclip"]["infonce_mlp"]["auc_mean"],
         b8["nih"]["all_cross_mean_strongest_auc"]),
        ("NIH Sealed\n(Same-view)",
         c3_nih["B1_actual_risk"]["trivial_imageonly__infonce_3s_mean_auc"],
         c3_nih["H_C3_1"]["rad_dino_maira2_to_rad_dino"]["primary_infonce_3seed"]["auc_mean"],
         c3_nih["H_C3_1"]["rad_dino_to_xrayclip"]["primary_infonce_3seed"]["auc_mean"],
         c3_nih["all30_cross_model_cca"]["cca_mean"]),
    ]
    x = np.arange(2); w = 0.19
    labels_a = ["Trivial-CXR", "MAIRA-2→RAD", "RAD→XrayCLIP", "All-30 mean"]
    colors_a = [PAL["gray"], PAL["blue"], PAL["teal"], PAL["sky"]]
    for j in range(4):
        vals = [c[j+1] for c in cohorts]
        bars = ax.bar(x + (j - 1.5)*w, vals, width=w, color=colors_a[j], edgecolor="white", lw=0.5, label=labels_a[j])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cohorts], fontsize=6.8)
    ax.set_ylim(0.55, 1.07); ax.set_ylabel("Pairwise ROC-AUC (InfoNCE)", fontsize=7.6)
    ax.text(-0.22, 1.05, "a", transform=ax.transAxes, fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=2, fontsize=6.2, handlelength=0.9, columnspacing=0.6, handletextpad=0.35)

    # Panel b: GRAPE Fundus
    ax = axes[1]
    t1 = c3_grape["tier1_primary_untrained_retrieval"]
    r3 = t1["resnet10t_untrained_3seed_mean"]
    models_b = [
        ("Random\nResNet10t", r3["all_same_patient"]["image_r1_mean"], r3["cross_device_only"]["pat_r1_mean"]),
        ("16×16 RGB", t1["pixel_16x16_rgb_raw"]["all_same_patient"]["image_level"]["r1"], t1["pixel_16x16_rgb_raw"]["cross_device_only"]["patient_level"]["r1"]["mean"]),
        ("RETFound\n(patch-norm)", t1["retfound_patchnorm_raw"]["all_same_patient"]["image_level"]["r1"], t1["retfound_patchnorm_raw"]["cross_device_only"]["patient_level"]["r1"]["mean"]),
        ("16×16 HP", t1["pixel_16x16_hp_cn"]["all_same_patient"]["image_level"]["r1"], t1["pixel_16x16_hp_cn"]["cross_device_only"]["patient_level"]["r1"]["mean"]),
        ("RETFound\n(pre-norm)", t1["retfound_patchprenorm_raw"]["all_same_patient"]["image_level"]["r1"], t1["retfound_patchprenorm_raw"]["cross_device_only"]["patient_level"]["r1"]["mean"]),
        ("BiomedCLIP", t1["biomedclip_raw"]["all_same_patient"]["image_level"]["r1"], t1["biomedclip_raw"]["cross_device_only"]["patient_level"]["r1"]["mean"]),
        ("ResNet10t*", t1["resnet10t_pretrained_raw"]["all_same_patient"]["image_level"]["r1"], t1["resnet10t_pretrained_raw"]["cross_device_only"]["patient_level"]["r1"]["mean"]),
        ("DINOv2 (n.s.)", t1["dinov2_raw"]["all_same_patient"]["image_level"]["r1"], t1["dinov2_raw"]["cross_device_only"]["patient_level"]["r1"]["mean"]),
    ]
    y = np.arange(len(models_b)); h = 0.37
    ax.barh(y + h/2, [m[1] for m in models_b], height=h, color=PAL["blue"], label="Image R@1")
    ax.barh(y - h/2, [m[2] for m in models_b], height=h, color=PAL["vermilion"], label="Cross-dev R@1")
    for i, m in enumerate(models_b):
        ax.text(m[1] + 0.015, i + h/2, f"{m[1]:.2f}", va="center", fontsize=6.2, color=PAL["charcoal"])
        ax.text(m[2] + 0.015, i - h/2, f"{m[2]:.2f}", va="center", fontsize=6.2, color=PAL["vermilion"])
    ax.set_yticks(y); ax.set_yticklabels([m[0] for m in models_b], fontsize=6.4)
    ax.set_xlim(0.0, 0.94); ax.set_xlabel("Same-Model Recall@1", fontsize=7.5)
    ax.text(-0.28, 1.05, "b", transform=ax.transAxes, fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2, fontsize=6.3, handlelength=0.9, columnspacing=0.7)

    # Panel c: 12-Lead ECG
    ax = axes[2]
    ptb_triv = 0.9436
    e0_hub_same = e0.get("hubert_ecg_same_model_auc", 0.9314)
    e0_hub_res = e0.get("cross_model_results", {}).get("hubert_ecg_to_ecg_resnet1d", {}).get("cca_auc", 0.8115)
    mim_triv = c3_mimic["H_C3_2_verdict"]["trivial_infonce_auc"]
    mim_hub_res = c3_mimic["prespecified_pairs"]["hubert_ecg_to_ecg_resnet1d"]["primary_infonce_3seed"]["auc_mean"]
    mim_hub_same = c3_mimic["prespecified_pairs"]["hubert_ecg_to_hubert_ecg"]["primary_infonce_3seed"]["auc_mean"]
    zs_triv = c3_mimic["H_C3_4b_zeroshot_ptbxl2mimic"]["ptbxl2mimic__trivial_signal_norm_to_trivial_signal_norm"]["infonce_3seed_auc_mean"]
    zs_cross = c3_mimic["H_C3_4b_zeroshot_ptbxl2mimic"]["ptbxl2mimic__hubert_ecg_to_ecg_resnet1d"]["infonce_3seed_auc_mean"]
    zs_same = c3_mimic["H_C3_4b_zeroshot_ptbxl2mimic"]["ptbxl2mimic__hubert_ecg_to_hubert_ecg"]["infonce_3seed_auc_mean"]

    groups_c = [("PTB-XL\n(Expl.)", ptb_triv, e0_hub_res, e0_hub_same),
                ("MIMIC\n(Cross-cart)", mim_triv, mim_hub_res, mim_hub_same),
                ("PTB→MIM\n(ZS)", zs_triv, zs_cross, zs_same)]
    xc = np.arange(3); wc = 0.25
    c_labs = ["Trivial-ECG", "HuBERT→Res1D", "HuBERT (same)"]
    c_cols = [PAL["amber"], PAL["magenta"], PAL["blue"]]
    for j in range(3):
        vals = [g[j+1] for g in groups_c]
        bars = ax.bar(xc + (j-1)*wc, vals, width=wc, color=c_cols[j], edgecolor="white", lw=0.5, label=c_labs[j])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax.annotate("H-C3-2 PASS\nΔ_NI = +10.9 pp", xy=(1 - wc, mim_triv), xytext=(0.42, 1.005),
                fontsize=6.3, fontweight="bold", color=PAL["vermilion"],
                arrowprops=dict(arrowstyle="->", color=PAL["vermilion"], lw=0.9))
    ax.set_xticks(xc); ax.set_xticklabels([g[0] for g in groups_c], fontsize=6.6)
    ax.set_ylim(0.55, 1.08); ax.set_ylabel("Pairwise ROC-AUC", fontsize=7.6)
    ax.text(-0.22, 1.05, "c", transform=ax.transAxes, fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2, fontsize=6.2, handlelength=0.9, columnspacing=0.6)

    save_fig(fig, "fig2_modality_conditional_architecture")


# ==============================================================================
# FIGURE 3: Five-Stratum Decomposition, Gallery Scaling & Open-Set LR (6.62 x 3.30 in)
# ==============================================================================
def build_fig3():
    c3_nih = load_frozen("C3_NIH_SEALED_RESULTS.json")
    c3_mimic = load_frozen("C3_MIMIC_ECG_RESULTS.json")

    fig, axes = plt.subplots(1, 3, figsize=(W_PRINT, 3.60), dpi=300)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.89, bottom=0.28, wspace=0.38)

    # Panel a
    ax = axes[0]
    levels = ["Disease\nref.", "Trivial", "Cross\n(all)", "Cross\n(DM)", "Same\nmodel"]
    nih_vals = [
        c3_nih["B3_decomposition_ladder"]["oracle_y_true"]["auc"],
        c3_nih["B3_decomposition_ladder"]["trivial_cxr_cca"]["auc"],
        c3_nih["B3_decomposition_ladder"]["cross_model_maira2_to_rad_dino_cca"]["auc"],
        c3_nih["B3_decomposition_ladder"]["dm_neg_maira2_to_rad_dino_cca"]["auc"],
        c3_nih["B3_decomposition_ladder"]["same_model_rad_dino_cca"]["auc"],
    ]
    mim_vals = [
        c3_mimic["oracle_y_true"]["auc"],
        c3_mimic["B1_actual_risk"]["trivial_signal_norm__cca"]["auc_1to5"],
        c3_mimic["prespecified_pairs"]["hubert_ecg_to_ecg_resnet1d"]["secondary_cca"]["b1"]["auc_1to5"],
        c3_mimic["prespecified_pairs"]["hubert_ecg_to_ecg_resnet1d"]["secondary_cca"]["dm_neg_auc"],
        c3_mimic["prespecified_pairs"]["hubert_ecg_to_hubert_ecg"]["secondary_cca"]["b1"]["auc_1to5"],
    ]
    xl = np.arange(5)
    ax.plot(xl, nih_vals, "-o", color=PAL["blue"], lw=1.8, ms=5.0, label="NIH Sealed CXR")
    ax.plot(xl, mim_vals, "-s", color=PAL["vermilion"], lw=1.8, ms=5.0, label="MIMIC-IV-ECG")
    for i, (vn, vm) in enumerate(zip(nih_vals, mim_vals)):
        ax.text(i, vn + (0.025 if vn >= vm else -0.048), f"{vn:.2f}", ha="center", fontsize=6.4, color=PAL["blue"])
        ax.text(i, vm + (0.025 if vm > vn else -0.048), f"{vm:.2f}", ha="center", fontsize=6.4, color=PAL["vermilion"])
    ax.set_xticks(xl); ax.set_xticklabels(levels, fontsize=6.4)
    ax.set_ylim(0.46, 1.07); ax.set_ylabel("Pairwise ROC-AUC (CCA)", fontsize=7.5)
    ax.legend(loc="lower right", fontsize=6.3)
    ax.text(-0.22, 1.06, "a", transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    # Panel b
    ax = axes[1]
    def _xy(sc):
        pts = sorted((int(k.split("_")[-1]), v["rank1_mean"]) for k, v in sc.items())
        return [p[0] for p in pts], [p[1] for p in pts]
    for sc, col, ls, lab in [
        (c3_nih["B1_actual_risk"]["rad_dino_maira2_to_rad_dino__cca"]["gallery_scaling_rank1"], PAL["blue"], "-o", "CXR: MAIRA→RAD"),
        (c3_nih["B1_actual_risk"]["rad_dino_to_xrayclip__cca"]["gallery_scaling_rank1"], PAL["teal"], "-^", "CXR: RAD→XCLIP"),
        (c3_nih["B1_actual_risk"]["trivial_imageonly__cca"]["gallery_scaling_rank1"], PAL["gray"], "--o", "CXR: Trivial"),
        (c3_mimic["B1_actual_risk"]["trivial_signal_norm__cca"]["gallery_scaling_rank1"], PAL["amber"], "-s", "ECG: Trivial"),
        (c3_mimic["B1_actual_risk"]["hubert_ecg_to_hubert_ecg__cca"]["gallery_scaling_rank1"], PAL["magenta"], "--s", "ECG: HuBERT"),
    ]:
        xs, ys = _xy(sc)
        ax.plot(xs, ys, ls, color=col, lw=1.6, ms=4.5, label=lab)
    ax.set_xscale("log")
    ax.set_xticks([100, 250, 500, 1000, 2000])
    ax.set_xticklabels(["100", "250", "500", "1k", "2k"], fontsize=6.6)
    ax.set_ylim(0.0, 0.94); ax.set_xlabel("Gallery size N (log)", fontsize=7.4)
    ax.set_ylabel("Closed-set Rank-1", fontsize=7.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, fontsize=6.0, handlelength=1.1, columnspacing=0.6)
    ax.text(-0.22, 1.06, "b", transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    # Panel c
    ax = axes[2]
    b9 = c3_nih["B9_calibration"]
    ths = ["LR>=10", "LR>=100", "LR>=1000"]
    xt = np.arange(3); w = 0.26
    s1 = b9["rad_dino_maira2_to_rad_dino__cca"]
    s2 = b9["rad_dino_to_xrayclip__cca"]
    pred1 = [100 * s1[t]["indep_pred_max_FAR"] for t in ths]
    obs1  = [100 * s1[t]["observed_max_FAR"] for t in ths]
    obs2  = [100 * s2[t]["observed_max_FAR"] for t in ths]
    ax.bar(xt - w, pred1, width=w, color=PAL["sky"], edgecolor="white", label="Indep. pred. (M→R)")
    ax.bar(xt,     obs1,  width=w, color=PAL["blue"], edgecolor="white", label="Obs. FAR (M→R)")
    ax.bar(xt + w, obs2,  width=w, color=PAL["vermilion"], edgecolor="white", label="Obs. FAR (R→X)")
    for i in range(3):
        dx1 = -0.08 if i == 2 else 0.0
        dx2 = +0.08 if i == 2 else 0.0
        ax.text(i + dx1, obs1[i] + 2.2, f"{obs1[i]:.0f}%" if obs1[i] >= 10 else f"{obs1[i]:.1f}%", ha="center", fontsize=6.3, color=PAL["blue"])
        ax.text(i + w + dx2, obs2[i] + 2.2, f"{obs2[i]:.0f}%" if obs2[i] >= 10 else f"{obs2[i]:.1f}%", ha="center", fontsize=6.3, color=PAL["vermilion"])
    ax.set_xticks(xt); ax.set_xticklabels(["LR≥10", "LR≥100", "LR≥1k"], fontsize=6.7)
    ax.set_ylim(0, 125); ax.set_ylabel("Max-LR stranger FAR (%)", fontsize=7.5)
    ax.legend(loc="upper right", fontsize=6.1, handlelength=0.9)
    ax.text(-0.22, 1.06, "c", transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    save_fig(fig, "fig3_decomposition_and_practical_risk")


# ==============================================================================
# FIGURE 4: Longitudinal Persistence, Multi-Visit & Transfer (6.62 x 3.05 in)
# ==============================================================================
def build_fig4():
    i1 = json.loads(I1_JSON.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(W_PRINT, 3.05), dpi=300, gridspec_kw={"width_ratios": [1.30, 1.0, 1.05]})
    fig.subplots_adjust(left=0.088, right=0.985, top=0.87, bottom=0.21, wspace=0.42)

    # Panel a
    ax = axes[0]
    bins = ["T1_lt1m", "T2_1m_12m", "T3_1y_3y", "T4_gt3y"]
    xs = np.arange(4)
    triv_inf = [i1["bins"][b]["trivial_infonce_3seed_auc_mean"] for b in bins]
    hub_inf  = [i1["bins"][b]["pairs"]["hubert_ecg_to_ecg_resnet1d"]["infonce_3seed_auc_mean"] for b in bins]
    tr_inf   = [i1["bins"][b]["pairs"]["ecg_transformer1d_to_ecg_resnet1d"]["infonce_3seed_auc_mean"] for b in bins]
    triv_cca = [i1["bins"][b]["trivial_cca_auc"] for b in bins]

    ax.plot(xs, triv_inf, "-o", color=PAL["charcoal"], lw=1.6, ms=4.5, label="Trivial (InfoNCE)")
    ax.plot(xs, triv_cca, "--s", color=PAL["gray"], lw=1.2, ms=3.8, label="Trivial (CCA)")
    ax.plot(xs, hub_inf,  "-^", color=PAL["teal"], lw=1.6, ms=4.5, label="HuBERT→Res1D")
    ax.plot(xs, tr_inf,   "-d", color=PAL["blue"], lw=1.4, ms=4.0, label="Trans1D→Res1D")
    for x, y, off in [(0, triv_inf[0], 0.013), (3, triv_inf[3], 0.013), (0, hub_inf[0], 0.014), (3, hub_inf[3], -0.028)]:
        ax.text(x, y + off, f"{y:.3f}", fontsize=6.4, ha="center", color=PAL["charcoal"])
    ax.set_xticks(xs); ax.set_xticklabels(["<1 mo", "1–12 mo", "1–3 yr", ">3 yr"], fontsize=6.6)
    ax.set_ylim(0.71, 1.01); ax.set_ylabel("Pairwise ROC-AUC", fontsize=7.5)
    ax.set_xlabel("Inter-record separation (10k/bin)", fontsize=7.2)
    ax.legend(fontsize=6.0, loc="lower left", handlelength=1.2)
    ax.text(-0.22, 1.06, "a", transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    # Panel b
    ax = axes[1]
    ks = [1, 2, 3]
    ax.plot(ks, [0.731, 0.859, 0.917], "-o", color=PAL["teal"], lw=1.6, ms=4.5, label="MAIRA→RAD")
    ax.plot(ks, [0.487, 0.679, 0.769], "-s", color=PAL["blue"], lw=1.5, ms=4.2, label="RAD→XCLIP")
    ax.plot(ks, [0.269, 0.532, 0.609], "--^", color=PAL["gray"], lw=1.4, ms=4.2, label="Trivial-CXR")
    ax.text(3.06, 0.917, "91.7%", fontsize=6.4, va="center", color=PAL["teal"], fontweight="bold")
    ax.text(3.06, 0.769, "76.9%", fontsize=6.4, va="center", color=PAL["blue"])
    ax.text(3.06, 0.609, "60.9%", fontsize=6.4, va="center", color=PAL["gray"])
    ax.set_xticks(ks); ax.set_xticklabels(["k=1", "k=2", "k=3"], fontsize=6.7)
    ax.set_xlim(0.82, 3.62); ax.set_ylim(0.18, 1.03)
    ax.set_ylabel("Closed-set Rank-1", fontsize=7.5)
    ax.set_xlabel("NIH visits (n=156)", fontsize=7.2)
    ax.legend(fontsize=6.0, loc="lower right", handlelength=1.1)
    ax.text(-0.26, 1.06, "b", transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    # Panel c
    ax = axes[2]
    labels = ["Trivial-ECG\n(shared)", "HuBERT\n(same)", "Trans1D→\nRes1D", "HuBERT→\nRes1D", "Unpaired\nvec2vec"]
    vals = [0.9118, 0.8884, 0.7417, 0.7020, 0.4830]
    cols = [PAL["gray"], PAL["sky"], PAL["blue"], PAL["teal"], PAL["vermilion"]]
    ys = np.arange(5)
    ax.barh(ys, vals, height=0.58, color=cols, edgecolor="none")
    ax.axvline(0.5, color=PAL["charcoal"], ls=":", lw=0.8)
    for y, v in zip(ys, vals):
        ax.text(v + 0.015, y, f"{v:.3f}", fontsize=6.3, va="center", color=PAL["charcoal"])
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlim(0.40, 1.08); ax.set_xlabel("Zero-shot CCA AUC", fontsize=7.2)
    ax.text(-0.30, 1.06, "c", transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    save_fig(fig, "fig4_temporal_persistence_and_transfer")


# ==============================================================================
# FIGURE 5: Defense Pitfalls, Bridge Curve & Privacy-Utility Frontier (6.62 x 5.65 in)
# ==============================================================================
def build_fig5():
    bc = json.loads(BRIDGE_JSON.read_text())["bridge_curves"]

    fig, axes = plt.subplots(2, 2, figsize=(W_PRINT, 5.65), dpi=300)
    fig.subplots_adjust(left=0.18, right=0.98, top=0.93, bottom=0.09, wspace=0.32, hspace=0.40)

    # Panel a
    ax = axes[0, 0]
    rows = [
        ("NIH BioHash", 0.511, 0.963, PAL["vermilion"]),
        ("NIH IoM-URP", 0.502, 0.970, PAL["vermilion"]),
        ("MIMIC Res1D BH", 0.599, 0.818, PAL["blue"]),
        ("MIMIC Res1D IoM", 0.510, 0.811, PAL["blue"]),
        ("MIMIC HuBERT BH", 0.569, 0.869, PAL["teal"]),
        ("MIMIC HuBERT IoM", 0.502, 0.869, PAL["teal"]),
    ]
    ys = np.arange(len(rows))
    for i, (lab, zs, ad, col) in enumerate(rows):
        ax.plot([zs, ad], [i, i], color=col, lw=1.7, zorder=2)
        ax.scatter([zs], [i], color=PAL["gray"], edgecolor=PAL["charcoal"], s=28, zorder=3, label="Zero-shot" if i == 0 else None)
        ax.scatter([ad], [i], color=col, s=32, zorder=4, label="Adaptive (full)" if i == 0 else None)
        ax.text(ad + 0.015, i, f"+{100*(ad-zs):.1f}", fontsize=6.3, va="center", color=col, fontweight="bold")
    ax.axvline(0.5, color=PAL["charcoal"], ls=":", lw=0.7)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.18); ax.set_xlabel("Cross-key linkage ROC-AUC", fontsize=7.4)
    ax.set_title("Static-key zero-shot pitfall (+pp)", fontsize=7.8, pad=14)
    ax.legend(fontsize=6.2, ncol=2, loc="lower center", bbox_to_anchor=(0.48, 0.99), handletextpad=0.3, columnspacing=0.8)
    ax.text(-0.30, 1.06, "a", transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    # Panel b
    ax = axes[0, 1]
    series = [
        ("nih_sealed__rad_dino", "IoM_URP_diffkey", "NIH IoM-URP", PAL["vermilion"], "-o"),
        ("nih_sealed__rad_dino", "BioHash_diffkey", "NIH BioHash", PAL["amber"], "--s"),
        ("mimic_ecg__hubert_ecg", "IoM_URP_diffkey", "MIMIC HuBERT IoM", PAL["teal"], "-^"),
        ("mimic_ecg__ecg_resnet1d", "IoM_URP_diffkey", "MIMIC Res1D IoM", PAL["blue"], "-d"),
    ]
    for ck, df, lab, col, style in series:
        curve = bc[ck]["defenses"][df]["curve"]
        ax.plot([r["n_bridge"] for r in curve], [r["worst_mean"] for r in curve], style, color=col, lw=1.6, ms=4.2, label=lab)
    ax.axhline(0.51, color=PAL["gray"], ls=":", lw=1.0, label="Zero-shot (~0.51)")
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 250, 500, 1000, 4000])
    ax.set_xticklabels(["25", "50", "100", "250", "500", "1k", "Full"], fontsize=6.5)
    ax.set_ylim(0.47, 1.01)
    ax.set_xlabel("Paired bridge size ($N_{\\mathrm{bridge}}$, log)", fontsize=7.4)
    ax.set_ylabel("Adaptive cross-key AUC", fontsize=7.4)
    ax.set_title("Collapse from 25–50 paired records", fontsize=7.8, pad=5)
    ax.legend(fontsize=6.1, loc="lower right")
    ax.text(-0.22, 1.06, "b", transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    # Panels c & d
    def plot_frontier(ax, title, pts, ref_auc, ref_label, panel_letter, ref_below=False):
        ax.axvspan(-0.5, 2.0, color=PAL["lightgray"], alpha=0.85, zorder=1)
        ax.text(0.8, 0.552, "≤2 pp", fontsize=6.0, color=PAL["gray"], ha="center", va="bottom")
        ax.axhline(ref_auc, color=PAL["charcoal"], ls="--", lw=1.0, zorder=2)
        if ref_below:
            ax.text(17.7, ref_auc - 0.014, ref_label, fontsize=6.3, color=PAL["charcoal"], ha="right", va="top", fontweight="bold")
        else:
            ax.text(17.7, ref_auc + 0.010, ref_label, fontsize=6.3, color=PAL["charcoal"], ha="right", va="bottom", fontweight="bold")
        for lab, loss, auc, col, mk, dx, dy, ha in pts:
            ax.scatter([loss], [auc], color=col, marker=mk, s=34, edgecolor="white", lw=0.45, zorder=4)
            ax.text(loss + dx, auc + dy, lab, fontsize=6.0, color=PAL["charcoal"], ha=ha, va="center", zorder=5)
        ax.set_xlim(-0.8, 18.2); ax.set_ylim(0.54, 1.04)
        ax.set_xlabel("Diagnostic macro-AUC drop (pp)", fontsize=7.4)
        ax.set_ylabel("Worst adaptive attack AUC", fontsize=7.4)
        ax.set_title(title, fontsize=7.8, pad=5)
        ax.text(-0.22, 1.06, panel_letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    nih_pts = [
        ("Raw", 0.00, 0.993, PAL["charcoal"], "o", 0.45, -0.026, "left"),
        ("INLP/LEACE/RLACE", 0.19, 0.993, PAL["gray"], "s", 0.55, 0.020, "left"),
        ("PERSON r=16", 6.81, 0.992, PAL["magenta"], "^", 0.0, -0.028, "center"),
        ("BioHash", 9.70, 0.963, PAL["vermilion"], "D", 0.0, -0.028, "center"),
        ("IoM-URP", 11.61, 0.970, PAL["amber"], "D", 0.50, 0.015, "left"),
        ("Gaussian σ=0.1", 12.08, 0.860, PAL["sky"], "v", 0.50, 0.0, "left"),
        ("Quant. Proto", 3.92, 0.889, PAL["blue"], "P", 0.50, 0.0, "left"),
        ("Quant. Keyed", 7.93, 0.707, PAL["teal"], "*", 0.55, 0.0, "left"),
    ]
    plot_frontier(axes[1, 0], "NIH sealed CXR (rad_dino)", nih_pts, 0.585, "Disease-label ref. (0.585)", "c", ref_below=False)

    mim_pts = [
        ("Raw", 0.00, 0.880, PAL["charcoal"], "o", 0.50, 0.020, "left"),
        ("INLP/RLACE", 0.83, 0.851, PAL["gray"], "s", 0.55, 0.018, "left"),
        ("PERSON/LEACE", 16.55, 0.841, PAL["magenta"], "^", -0.45, 0.022, "right"),
        ("BioHash", 1.21, 0.818, PAL["vermilion"], "D", 0.0, -0.032, "center"),
        ("IoM-URP", 2.64, 0.811, PAL["amber"], "D", 0.45, -0.022, "left"),
        ("Gaussian σ=0.1", 4.00, 0.773, PAL["sky"], "v", 0.55, 0.0, "left"),
        ("Quant. Proto", 3.70, 0.816, PAL["blue"], "P", 0.55, 0.020, "left"),
        ("Quant. Keyed", 2.60, 0.728, PAL["teal"], "*", 0.60, 0.010, "left"),
    ]
    plot_frontier(axes[1, 1], "MIMIC-IV-ECG (ecg_resnet1d)", mim_pts, 0.711, "Disease-label ref. (0.711)", "d", ref_below=True)

    save_fig(fig, "fig5_defense_pitfalls_and_frontier")


# ==============================================================================
# FIGURE 6: Scoping Modality Gap & 16-Policy Governance Matrix (6.62 x 4.25 in)
# ==============================================================================
def build_fig6():
    dua = list(csv.DictReader(open(I3_CSV, encoding="utf-8")))
    by_pol = defaultdict(list)
    for r in dua:
        by_pol[r["umbrella_policy_id"]].append(r)

    short_names = {
        "POL_NIH_CXR14_PUBLIC": "NIH CXR14 (public)",
        "POL_STANFORD_AIMI_RUA": "Stanford AIMI RUA (4)",
        "POL_BIMCV_PADCHEST_DUA": "BIMCV PadChest (3)",
        "POL_PHYSIONET_CRED_DUA_150": "PhysioNet DUA v1.5 (2)",
        "POL_NCI_GDC_ANALYSIS": "NCI GDC Open/Ctrl",
        "POL_CC_BY_40": "CC BY 4.0 (PTB-XL)",
        "POL_ODBL_10": "ODbL v1.0 (MIMIC, 3)",
        "POL_CC0_10": "CC0 1.0 (GRAPE, 2)",
        "POL_MAHMOOD_UNI2H_CCBYNCND": "UNI2-h CC-BY-NC-ND",
        "POL_TCIA_DATA_USAGE": "TCIA Data Usage (4)",
        "POL_NCI_CPTAC_DUA": "NCI CPTAC DUA",
        "POL_NIH_DBGAP_DUC": "NIH dbGaP DUC",
        "POL_ISIC_TERMS": "ISIC Archive Terms",
        "POL_UKB_MTA": "UK Biobank MTA (2)",
        "POL_KAGGLE_RSNA_COMP": "Kaggle RSNA Rules",
        "POL_KAGGLE_APTOS_COMP": "Kaggle APTOS Rules",
    }
    verbatim_pols = [(short_names.get(pid, pid), rows[0]) for pid, rows in by_pol.items()
                     if rows[0]["policy_text_status"] == "verbatim_obtained"]
    verbatim_pols.sort(key=lambda x: (0 if x[1]["prohibits_reidentification"] == "yes_explicit" else 1, x[0]))

    fig, axes = plt.subplots(1, 2, figsize=(W_PRINT, 4.30), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.55]})
    fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.16, wspace=0.58)

    # Panel a
    ax = axes[0]
    mods = ["Biosignals\n(ECG/PPG)\nn=236", "Medical\nimaging\nn=26", "Other /\nnon-med.\nn=39"]
    pcts = [78.0, 34.6, 0.0]
    lo = [78.0 - 72.2, 34.6 - 19.4, 0.0]
    hi = [82.8 - 78.0, 53.8 - 34.6, 9.0]
    xs = np.arange(3)
    ax.bar(xs, pcts, width=0.55, color=[PAL["sky"], PAL["vermilion"], PAL["gray"]],
           yerr=[lo, hi], capsize=3.5, error_kw={"lw": 1.0, "ecolor": PAL["charcoal"]})
    for x, p, h, lab in zip(xs, pcts, hi, ["78.0%\n(184/236)", "34.6%\n(9/26)", "0.0%\n(0/39)"]):
        ax.text(x, p + h + 2.8, lab, fontsize=6.6, ha="center", va="bottom",
                color=PAL["charcoal"], fontweight="bold" if x == 1 else "normal")
    ax.set_xticks(xs); ax.set_xticklabels(mods, fontsize=6.6)
    ax.set_ylim(0, 105); ax.set_ylabel("Candidates reporting identity metrics (%)", fontsize=7.4)
    ax.set_title("Within-modality measurement\n(m = 303 evaluable)", fontsize=7.6, pad=6)
    ax.text(-0.26, 1.07, "a", transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    # Panel b
    ax = axes[1]
    col_labels = ["Prohibits\nre-ID", "Internal\naudit dist.", "Security\nexemp.", "Written\nperm.", "3rd-party /\nLLM restr."]
    n_rows, n_cols = len(verbatim_pols), len(col_labels)
    mat = np.zeros((n_rows, n_cols), dtype=int)
    for i, (name, r) in enumerate(verbatim_pols):
        mat[i, 0] = 1 if r["prohibits_reidentification"] == "yes_explicit" else 0
        mat[i, 1] = 1 if r["distinguishes_internal_audit_vs_real_identity"] == "yes" else 0
        mat[i, 2] = 1 if r["has_security_research_exemption_or_waiver"] == "yes_explicit" else 0
        mat[i, 3] = 1 if r["has_security_research_exemption_or_waiver"] == "written_permission_channel" else 0
        mat[i, 4] = 2 if r["third_party_or_llm_api_restriction"] == "conditional" else (1 if r["third_party_or_llm_api_restriction"] == "explicit_prohibition" else 0)

    for i in range(n_rows):
        for j in range(n_cols):
            val = mat[i, j]
            fc = PAL["vermilion"] if (j == 0 and val == 1) else (PAL["teal"] if (j in (1, 2, 3) and val == 1) else (PAL["amber"] if (j == 4 and val > 0) else "#F0ECE4"))
            ec = PAL["charcoal"] if val > 0 else "#CFC9BE"
            ax.add_patch(Rectangle((j - 0.38, i - 0.38), 0.76, 0.76, facecolor=fc, edgecolor=ec, lw=0.55))
            if val == 1:
                ax.text(j, i, "Yes", fontsize=6.1, ha="center", va="center", color="white", fontweight="bold")
            elif val == 2:
                ax.text(j, i, "Cond.", fontsize=5.9, ha="center", va="center", color=PAL["charcoal"], fontweight="bold")
            else:
                ax.text(j, i, "—", fontsize=6.4, ha="center", va="center", color="#9A948A")

    ax.set_xlim(-0.55, n_cols - 0.45); ax.set_ylim(-0.55, n_rows - 0.45)
    ax.invert_yaxis()
    ax.set_xticks(range(n_cols)); ax.set_xticklabels(col_labels, fontsize=6.2)
    ax.xaxis.tick_top()
    ax.set_yticks(range(n_rows)); ax.set_yticklabels([x[0] for x in verbatim_pols], fontsize=6.4)
    for sp in ("top", "right", "bottom", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    for j, tot in enumerate(["8/16", "0/16", "0/16", "1/16", "5/16"]):
        ax.text(j, n_rows + 0.35, tot, fontsize=6.7, ha="center", va="top",
                fontweight="bold", color=PAL["vermilion"] if j in (1, 2) else PAL["charcoal"])
    ax.text(-0.46, 1.07, "b", transform=ax.transAxes, fontsize=10.5, fontweight="bold")

    save_fig(fig, "fig6_scoping_audit_and_governance_matrix")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
