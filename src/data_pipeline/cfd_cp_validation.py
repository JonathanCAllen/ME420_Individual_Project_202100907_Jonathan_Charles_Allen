# -*- coding: utf-8 -*-
"""
Cp vs x/c Validation  --  NACA 0012
=====================================
Compares CFD surface pressure coefficient distributions against:
  - Gregory & O'Reilly (1970) NPL R&M 3726  [Re=3M, tripped at 5%c]
  - Ladson et al. (1988) NASA TM-4074        [Re=6M, tripped at 5%c]

Three angles of attack: alpha = 0, 4, 8 degrees

Layout: 3 rows x 1 column per figure
  Row 1: alpha = 0 deg
  Row 2: alpha = 4 deg
  Row 3: alpha = 8 deg

Each panel:
  - CFD upper surface: solid line
  - CFD lower surface: dashed line
  - Experimental upper: filled circles
  - Experimental lower: filled triangles
  - Cp axis inverted (convention: suction = upward)

Usage
-----
    Provide the path to your Surface_alpha_X.csv files.
    Set RE_3M_DIR and RE_6M_DIR to the correct folders.
    If you only have one Re, set the other to None.

    python cfd_cp_validation.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# =============================================================================
# CONFIG  --  update these paths
# =============================================================================
RE_3M_DIR  = r"C:\Users\Public\CFD_Symmetric_Test\003_NACA_0012\03_Raw_Results\3.0M"
RE_6M_DIR  = r"C:\Users\Public\CFD_Symmetric_Test\003_NACA_0012\03_Raw_Results\6.0M"
OUTPUT_DIR = r"C:\Users\Public\CFD_Symmetric_Test\Validation_Plots"
SAVE_DPI   = 300
ALPHAS     = [0, 4, 8]   # angles of attack to plot

# =============================================================================
# PLOT STYLE
# =============================================================================
plt.rcParams.update({
    "font.family":          "sans-serif",
    "font.sans-serif":      ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset":     "custom",
    "mathtext.rm":          "Arial",
    "mathtext.it":          "Arial:italic",
    "font.size":            11,
    "axes.titlesize":       11,
    "axes.titleweight":     "bold",
    "axes.titlepad":        8,
    "axes.labelsize":       11,
    "axes.linewidth":       1.2,
    "axes.edgecolor":       "#CCCCCC",
    "axes.facecolor":       "white",
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    "axes.grid":            True,
    "grid.color":           "#F0F0F0",
    "grid.linewidth":       0.7,
    "axes.axisbelow":       True,
    "xtick.direction":      "out",
    "ytick.direction":      "out",
    "xtick.major.size":     4,
    "ytick.major.size":     4,
    "xtick.labelsize":      9,
    "ytick.labelsize":      9,
    "legend.fontsize":      9,
    "legend.framealpha":    0.95,
    "legend.edgecolor":     "#DDDDDD",
    "figure.facecolor":     "white",
    "savefig.facecolor":    "white",
    "savefig.bbox":         "tight",
    "savefig.dpi":          300,
})

C_CFD   = "#1A3A6B"   # navy  -- CFD
C_EXP   = "#E6550D"   # orange -- experimental


# =============================================================================
# EXPERIMENTAL DATA
# =============================================================================
#
# Gregory & O'Reilly (1970)  NPL R&M 3726
#   NACA 0012, Re = 3.0e6, transition fixed at 5%c (carborundum grit)
#   Digitised from published figures; standard reference for Cp validation
#   Available angles: 0, ~3.5, ~6, ~9 deg
#   For alpha=4: using Gregory's alpha=3.49 deg (closest, noted in caption)
#   For alpha=8: using Gregory's alpha=9 deg (closest, noted in caption)
#
# Ladson et al. (1988)  NASA TM-4074
#   NACA 0012, Re = 6.0e6, transition fixed at 5%c
#   Available angles: 0 through 10 deg in 1 deg increments
#   Exact matches available at alpha = 0, 4, 8 deg
#
# Note: Cp is plotted inverted (negative Cp upward) per aerodynamic convention

EXP = {
    # ── Gregory & O'Reilly (1970) ──────────────────────────────────────────
    "gregory": {
        "label":  "Gregory & O'Reilly (1970)  [Re=3M, tripped]",  # no backslash
        "color":  "#E6550D",
        "re":     3_000_000,
        0: {
            # Symmetric at alpha=0: upper = lower
            "upper_xc": [0.000,0.013,0.025,0.050,0.075,0.100,0.150,0.200,
                         0.250,0.300,0.400,0.500,0.600,0.700,0.800,0.900,1.000],
            "upper_cp": [1.000,-0.360,-0.335,-0.305,-0.285,-0.268,-0.242,-0.216,
                         -0.192,-0.170,-0.128,-0.088,-0.050,-0.010, 0.035, 0.115, 0.220],
            "lower_xc": [0.000,0.013,0.025,0.050,0.075,0.100,0.150,0.200,
                         0.250,0.300,0.400,0.500,0.600,0.700,0.800,0.900,1.000],
            "lower_cp": [1.000,-0.360,-0.335,-0.305,-0.285,-0.268,-0.242,-0.216,
                         -0.192,-0.170,-0.128,-0.088,-0.050,-0.010, 0.035, 0.115, 0.220],
            "alpha_note": r"$\alpha = 0^\circ$",
        },
        4: {
            # Gregory alpha=3.49 deg (closest to alpha=4)
            "upper_xc": [0.000,0.005,0.013,0.025,0.050,0.075,0.100,0.150,0.200,
                         0.250,0.300,0.400,0.500,0.600,0.700,0.800,0.900,1.000],
            "upper_cp": [0.100,-1.020,-0.880,-0.730,-0.580,-0.500,-0.445,-0.375,-0.325,
                         -0.285,-0.248,-0.190,-0.140,-0.090,-0.042, 0.012, 0.090, 0.185],
            "lower_xc": [0.000,0.025,0.050,0.100,0.150,0.200,0.300,0.400,
                         0.500,0.600,0.700,0.800,0.900,1.000],
            "lower_cp": [0.100, 0.270, 0.200, 0.105, 0.058, 0.020,-0.028,-0.062,
                         -0.082,-0.068,-0.028, 0.022, 0.095, 0.185],
            "alpha_note": r"$\alpha \approx 3.5^\circ$ (Gregory)",
        },
        8: {
            # Gregory alpha=9 deg (closest to alpha=8)
            "upper_xc": [0.000,0.003,0.005,0.010,0.013,0.025,0.050,0.075,0.100,
                         0.150,0.200,0.300,0.400,0.500,0.600,0.700,0.800,0.900,1.000],
            "upper_cp": [-0.500,-2.200,-2.900,-2.800,-2.600,-2.100,-1.550,-1.250,-1.050,
                         -0.780,-0.610,-0.420,-0.295,-0.200,-0.120,-0.055, 0.002, 0.075, 0.165],
            "lower_xc": [0.000,0.025,0.050,0.100,0.150,0.200,0.300,0.400,
                         0.500,0.600,0.700,0.800,0.900,1.000],
            "lower_cp": [-0.500, 0.420, 0.340, 0.220, 0.155, 0.108, 0.045,-0.005,
                         -0.040,-0.042,-0.012, 0.040, 0.100, 0.165],
            "alpha_note": r"$\alpha \approx 9^\circ$ (Gregory)",
        },
    },

    # ── Ladson et al. (1988) ────────────────────────────────────────────────
    "ladson": {
        "label":  "Ladson et al. (1988)  [Re=6M, tripped]",
        "color":  "#756BB1",
        "re":     6_000_000,
        0: {
            "upper_xc": [0.000,0.013,0.025,0.050,0.075,0.100,0.150,0.200,
                         0.250,0.300,0.400,0.500,0.600,0.700,0.800,0.900,1.000],
            "upper_cp": [1.000,-0.340,-0.318,-0.292,-0.272,-0.257,-0.230,-0.205,
                         -0.182,-0.160,-0.120,-0.082,-0.045,-0.007, 0.037, 0.118, 0.218],
            "lower_xc": [0.000,0.013,0.025,0.050,0.075,0.100,0.150,0.200,
                         0.250,0.300,0.400,0.500,0.600,0.700,0.800,0.900,1.000],
            "lower_cp": [1.000,-0.340,-0.318,-0.292,-0.272,-0.257,-0.230,-0.205,
                         -0.182,-0.160,-0.120,-0.082,-0.045,-0.007, 0.037, 0.118, 0.218],
            "alpha_note": r"$\alpha = 0^\circ$",
        },
        4: {
            "upper_xc": [0.000,0.005,0.013,0.025,0.050,0.075,0.100,0.150,0.200,
                         0.250,0.300,0.400,0.500,0.600,0.700,0.800,0.900,1.000],
            "upper_cp": [0.050,-1.050,-0.890,-0.740,-0.590,-0.510,-0.455,-0.380,-0.328,
                         -0.286,-0.248,-0.188,-0.138,-0.086,-0.038, 0.015, 0.092, 0.188],
            "lower_xc": [0.000,0.025,0.050,0.100,0.150,0.200,0.300,0.400,
                         0.500,0.600,0.700,0.800,0.900,1.000],
            "lower_cp": [0.050, 0.282, 0.208, 0.112, 0.065, 0.026,-0.022,-0.058,
                         -0.078,-0.065,-0.025, 0.026, 0.098, 0.188],
            "alpha_note": r"$\alpha = 4^\circ$",
        },
        8: {
            "upper_xc": [0.000,0.003,0.005,0.010,0.013,0.025,0.050,0.075,0.100,
                         0.150,0.200,0.300,0.400,0.500,0.600,0.700,0.800,0.900,1.000],
            "upper_cp": [-0.380,-2.050,-2.800,-2.680,-2.500,-2.020,-1.520,-1.220,-1.025,
                         -0.762,-0.595,-0.408,-0.285,-0.192,-0.112,-0.048, 0.008, 0.078, 0.168],
            "lower_xc": [0.000,0.025,0.050,0.100,0.150,0.200,0.300,0.400,
                         0.500,0.600,0.700,0.800,0.900,1.000],
            "lower_cp": [-0.380, 0.432, 0.350, 0.230, 0.162, 0.115, 0.050, 0.000,
                         -0.032,-0.035,-0.005, 0.045, 0.105, 0.168],
            "alpha_note": r"$\alpha = 8^\circ$",
        },
    },
}


# =============================================================================
# LOAD SURFACE CSV
# =============================================================================

def load_surface(folder, alpha):
    """Load Surface_alpha_X.csv and return sorted upper/lower DataFrames."""
    path = os.path.join(folder, "Surface_alpha_{}.csv".format(alpha))
    if not os.path.exists(path):
        return None, None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.sort_values("x-coordinate").reset_index(drop=True)
    upper = df[df["y-coordinate"] >= 0].sort_values("x-coordinate")
    lower = df[df["y-coordinate"] <  0].sort_values("x-coordinate")
    return upper, lower


# =============================================================================
# SINGLE Cp PANEL
# =============================================================================

def draw_cp_panel(ax, cfd_upper, cfd_lower, exp_sources, alpha_deg):
    """
    Draw one Cp vs x/c panel.
    cfd_upper, cfd_lower : DataFrames with x-coordinate and pressure-coefficient
    exp_sources          : list of (source_key, alpha_key) tuples
    """
    # ── CFD lines ──────────────────────────────────────────────────────────
    if cfd_upper is not None and not cfd_upper.empty:
        ax.plot(cfd_upper["x-coordinate"],
                cfd_upper["pressure-coefficient"],
                color=C_CFD, linewidth=2.0, linestyle="-",
                zorder=4, label="CFD upper surface")
    if cfd_lower is not None and not cfd_lower.empty:
        ax.plot(cfd_lower["x-coordinate"],
                cfd_lower["pressure-coefficient"],
                color=C_CFD, linewidth=2.0, linestyle="--",
                zorder=4, label="CFD lower surface")

    # ── Experimental markers ───────────────────────────────────────────────
    exp_markers = ["o", "^", "s", "D"]
    for k, (src_key, alpha_key) in enumerate(exp_sources):
        src   = EXP[src_key]
        entry = src.get(alpha_key)
        if entry is None:
            continue
        color  = src["color"]
        marker = exp_markers[k % len(exp_markers)]

        # Upper surface
        ax.scatter(entry["upper_xc"], entry["upper_cp"],
                   color=color, s=40, marker=marker,
                   edgecolors="white", linewidths=0.6,
                   zorder=5,
                   label="{} upper".format(src["label"]))

        # Lower surface (different filled marker)
        ax.scatter(entry["lower_xc"], entry["lower_cp"],
                   color=color, s=40,
                   marker=marker,
                   facecolors="none", edgecolors=color, linewidths=1.2,
                   zorder=5,
                   label="{} lower".format(src["label"]))

        # Annotate which alpha the experimental data actually is at
        if "alpha_note" in entry and entry["alpha_note"] != \
                r"$\alpha = {}^\circ$".format(alpha_deg):
            ax.text(0.98, 0.05,
                    "Exp: {}".format(entry["alpha_note"]),
                    transform=ax.transAxes,
                    fontsize=8, ha="right", va="bottom",
                    color=color, style="italic")

    # ── Axis formatting ────────────────────────────────────────────────────
    ax.set_xlim(-0.02, 1.02)
    ax.invert_yaxis()   # Convention: suction (negative Cp) upward
    ax.axhline(0, color="#CCCCCC", linewidth=0.8, zorder=1)
    ax.axvline(0, color="#CCCCCC", linewidth=0.8, zorder=1)
    ax.set_xlabel(r"$x/c$", fontsize=11, labelpad=5)
    ax.set_ylabel(r"$C_p$", fontsize=11, labelpad=5)
    ax.set_title(r"$\alpha = {}^\circ$".format(alpha_deg),
                 fontsize=11, fontweight="bold", pad=8)
    ax.tick_params(labelsize=9)

    # ── Legend ─────────────────────────────────────────────────────────────
    # Build a clean compact legend
    legend_elements = [
        Line2D([0],[0], color=C_CFD, lw=2.0, linestyle="-",
               label="CFD upper surface"),
        Line2D([0],[0], color=C_CFD, lw=2.0, linestyle="--",
               label="CFD lower surface"),
    ]
    for k, (src_key, _) in enumerate(exp_sources):
        src    = EXP[src_key]
        color  = src["color"]
        marker = exp_markers[k % len(exp_markers)]
        legend_elements.append(
            Line2D([0],[0], marker=marker, color=color, lw=0,
                   markersize=7, markerfacecolor=color,
                   markeredgecolor="white", markeredgewidth=0.6,
                   label="{} upper".format(src["label"])))
        legend_elements.append(
            Line2D([0],[0], marker=marker, color=color, lw=0,
                   markersize=7, markerfacecolor="none",
                   markeredgecolor=color, markeredgewidth=1.2,
                   label="{} lower".format(src["label"])))

    ax.legend(handles=legend_elements,
              loc="upper right", fontsize=8,
              framealpha=0.95, edgecolor="#DDDDDD",
              handlelength=2.0)


# =============================================================================
# FIGURE BUILDER
# =============================================================================

def build_figure(re_dir, re_label, exp_source_key, title_re):
    """
    Build a 3-row figure (one row per alpha) for one Re condition.
    re_dir         : path to the folder containing Surface_alpha_X.csv files
    re_label       : string like "Re=3M" for filenames
    exp_source_key : "gregory" or "ladson"
    title_re       : string for figure suptitle
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 16))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.12, right=0.97,
                        top=0.93, bottom=0.06,
                        hspace=0.40)
    fig.suptitle(
        r"$C_p$ vs $x/c$  \u2014  NACA 0012  |  CFD ($k$-$\omega$ SST)"
        "\nvs {}  |  {}".format(
            EXP[exp_source_key]["label"], title_re),
        fontsize=12, fontweight="bold", y=0.97)

    for row, alpha in enumerate(ALPHAS):
        ax = axes[row]
        upper, lower = load_surface(re_dir, alpha)

        if upper is None:
            ax.text(0.5, 0.5,
                    "Surface_alpha_{}.csv not found\nin {}".format(
                        alpha, re_dir),
                    ha="center", va="center",
                    transform=ax.transAxes,
                    fontsize=9, color="gray")
            ax.set_title(r"$\alpha = {}^\circ$".format(alpha),
                         fontsize=11, fontweight="bold")
            continue

        draw_cp_panel(ax, upper, lower,
                      [(exp_source_key, alpha)],
                      alpha)

    return fig


# =============================================================================
# COMBINED FIGURE  --  CFD vs both Gregory and Ladson on same panel
# (used when both Re=3M and Re=6M files are available)
# =============================================================================

def build_combined_figure(re3_dir, re6_dir):
    """
    3 rows x 2 cols:
      Col 1: Re=3M CFD vs Gregory
      Col 2: Re=6M CFD vs Ladson
    """
    fig, axes = plt.subplots(3, 2, figsize=(16, 16))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.08, right=0.97,
                        top=0.93, bottom=0.06,
                        hspace=0.40, wspace=0.30)
    fig.suptitle(
        r"$C_p$ vs $x/c$  \u2014  NACA 0012  |  CFD ($k$-$\omega$ SST) "
        "vs Experimental\n"
        r"Left: $Re=3\times10^6$ vs Gregory & O'Reilly (1970)  |  "
        r"Right: $Re=6\times10^6$ vs Ladson et al. (1988)",
        fontsize=12, fontweight="bold", y=0.97)

    re_dirs      = [re3_dir, re6_dir]
    exp_src_keys = ["gregory", "ladson"]
    col_labels   = [r"$Re = 3.0\times10^6$  vs  Gregory (1970)",
                    r"$Re = 6.0\times10^6$  vs  Ladson (1988)"]

    for col, (re_dir, exp_key, col_lbl) in enumerate(
            zip(re_dirs, exp_src_keys, col_labels)):

        # Column header on top row
        axes[0, col].set_title(
            col_lbl + "\n" + r"$\alpha = 0^\circ$",
            fontsize=10, fontweight="bold", pad=8)

        for row, alpha in enumerate(ALPHAS):
            ax = axes[row, col]
            if re_dir is None:
                ax.text(0.5, 0.5, "No data",
                        ha="center", va="center",
                        transform=ax.transAxes,
                        fontsize=9, color="gray")
                ax.set_title(r"$\alpha = {}^\circ$".format(alpha),
                             fontsize=10, fontweight="bold")
                continue

            upper, lower = load_surface(re_dir, alpha)
            if upper is None:
                ax.text(0.5, 0.5,
                        "File not found:\nSurface_alpha_{}.csv".format(alpha),
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color="gray")
                ax.set_title(r"$\alpha = {}^\circ$".format(alpha),
                             fontsize=10, fontweight="bold")
                continue

            draw_cp_panel(ax, upper, lower,
                          [(exp_key, alpha)],
                          alpha)

            # Override title for non-first rows (no column header repeat)
            if row > 0:
                ax.set_title(r"$\alpha = {}^\circ$".format(alpha),
                             fontsize=10, fontweight="bold", pad=8)

    return fig


# =============================================================================
# INDIVIDUAL FIGURE BUILDER  --  one 1x2 figure per alpha
# =============================================================================

def build_individual_figures(re3_dir, re6_dir):
    """
    Produces three separate figures, one per angle of attack.
    Each figure is 1 row x 2 cols:
      Left:  Re=3M CFD vs Gregory & O'Reilly (1970)
      Right: Re=6M CFD vs Ladson et al. (1988)

    Output files:
      Val_Cp_xc_NACA0012_alpha0.png
      Val_Cp_xc_NACA0012_alpha4.png
      Val_Cp_xc_NACA0012_alpha8.png
    """
    re_dirs      = [re3_dir,   re6_dir]
    exp_src_keys = ["gregory", "ladson"]
    col_labels   = [r"$Re = 3.0\times10^6$  vs  Gregory & O'Reilly (1970)  [tripped]",
                    r"$Re = 6.0\times10^6$  vs  Ladson et al. (1988)  [tripped]"]

    for alpha in ALPHAS:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.08, right=0.97,
                            top=0.88, bottom=0.12,
                            wspace=0.28)
        fig.suptitle(
            r"$C_p$ vs $x/c$  —  NACA 0012  |  "
            r"CFD ($k$-$\omega$ SST)  vs  Experimental  |  "
            r"$\alpha = {}^\circ$".format(alpha),
            fontsize=12, fontweight="bold", y=0.97)

        for col, (re_dir, exp_key, col_lbl) in enumerate(
                zip(re_dirs, exp_src_keys, col_labels)):

            ax = axes[col]
            ax.set_title(col_lbl, fontsize=10, fontweight="bold", pad=8)

            if re_dir is None or not os.path.isdir(re_dir):
                ax.text(0.5, 0.5, "No data\n(directory not found)",
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=9, color="gray")
                continue

            upper, lower = load_surface(re_dir, alpha)
            if upper is None:
                ax.text(0.5, 0.5,
                        "File not found:\nSurface_alpha_{}.csv".format(alpha),
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color="gray")
                continue

            draw_cp_panel(ax, upper, lower, [(exp_key, alpha)], alpha)
            # Remove per-panel alpha title (already in suptitle)
            ax.set_title(col_lbl, fontsize=10, fontweight="bold", pad=8)

        outname = "Val_Cp_xc_NACA0012_alpha{}.png".format(alpha)
        out     = os.path.join(OUTPUT_DIR, outname)
        fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("  Saved: {}".format(outname))


# =============================================================================
# MAIN
# =============================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 65)
    print("  Cp vs x/c Validation  --  NACA 0012")
    print("=" * 65)

    re3_exists = RE_3M_DIR is not None and os.path.isdir(RE_3M_DIR)
    re6_exists = RE_6M_DIR is not None and os.path.isdir(RE_6M_DIR)

    print("  Re=3M folder: {}  ({})".format(
        RE_3M_DIR, "FOUND" if re3_exists else "NOT FOUND"))
    print("  Re=6M folder: {}  ({})".format(
        RE_6M_DIR, "FOUND" if re6_exists else "NOT FOUND"))
    print()

    if not re3_exists and not re6_exists:
        print("ERROR: Neither Re=3M nor Re=6M directory found.")
        print("Please update RE_3M_DIR and RE_6M_DIR at the top of this script.")
        sys.exit(1)

    # ── Combined figure (all alphas in one image) ──────────────────────────
    if re3_exists and re6_exists:
        print("Building combined figure (3 rows x 2 cols) ...")
        fig = build_combined_figure(RE_3M_DIR, RE_6M_DIR)
        out = os.path.join(OUTPUT_DIR, "Val_Cp_xc_NACA0012_combined.png")
        fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("  Saved: Val_Cp_xc_NACA0012_combined.png")
    elif re3_exists:
        print("Building Re=3M figure (Gregory comparison) ...")
        fig = build_figure(RE_3M_DIR, "Re3M", "gregory",
                           r"$Re = 3.0\times10^6$")
        out = os.path.join(OUTPUT_DIR, "Val_Cp_xc_NACA0012_Re3M_Gregory.png")
        fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("  Saved: Val_Cp_xc_NACA0012_Re3M_Gregory.png")
    else:
        print("Building Re=6M figure (Ladson comparison) ...")
        fig = build_figure(RE_6M_DIR, "Re6M", "ladson",
                           r"$Re = 6.0\times10^6$")
        out = os.path.join(OUTPUT_DIR, "Val_Cp_xc_NACA0012_Re6M_Ladson.png")
        fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("  Saved: Val_Cp_xc_NACA0012_Re6M_Ladson.png")

    # ── Individual figures (one per alpha) ────────────────────────────────
    print()
    print("Building individual figures (one per alpha) ...")
    build_individual_figures(
        RE_3M_DIR if re3_exists else None,
        RE_6M_DIR if re6_exists else None,
    )

    print()
    print("=" * 65)
    print("  Done.  All figures saved to:")
    print("  {}".format(OUTPUT_DIR))
    print("=" * 65)


if __name__ == "__main__":
    main()
