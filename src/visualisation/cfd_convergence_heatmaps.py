# -*- coding: utf-8 -*-
"""
CFD Convergence Heatmap Generator
===================================
Styled identically to the y+ heatmap script:
  - White background, YlOrRd colourmap
  - White cell grid lines
  - Bold titles with Unicode characters
  - Consistent colourbar with target/threshold line
  - tight_layout, 300 DPI

Produces the following figures in 'Heatmaps/' inside BASE_DIR:

  Summary heatmaps  (% of angles converged per aerofoil per Re):
    Heatmap_SUMMARY_001_020.png
    Heatmap_SUMMARY_021_040.png
    Heatmap_SUMMARY_041_060.png
    Heatmap_SUMMARY_061_080.png
    Heatmap_MASTER_SUMMARY.png

  Re comparison grid  (convergence status per angle per aerofoil):
    Heatmap_Re_Comparison_Grid.png

  Individual per-aerofoil heatmaps  (angle vs Re):
    Heatmap_NACA_XXXX.png  (one per aerofoil)

Usage
-----
    cd C:\\Users\\Public\\CFD_Symmetric_Test
    python cfd_convergence_heatmaps.py
"""

import os
import re
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR   = r"C:\Users\Public\CFD_Symmetric_Test"
RAW_SUBDIR = "03_Raw_Results"
OUTPUT_DIR = os.path.join(BASE_DIR, "Heatmaps")

RE_ORDER  = ["0.5M", "1.0M", "1.5M", "3.0M", "4.5M", "6.0M"]
RE_LABELS = ["0.5\u00d710\u2076", "1.0\u00d710\u2076", "1.5\u00d710\u2076",
             "3.0\u00d710\u2076", "4.5\u00d710\u2076", "6.0\u00d710\u2076"]
ALPHAS    = [-18,-16,-14,-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,14,16,18]

CONV_GOOD    = 1e-4   # below  -> converged     (shown as 1.0 in fraction)
CONV_PARTIAL = 1e-2   # below  -> partial
SAVE_DPI     = 300

GROUPS = [
    ("001_020", range(1,  21)),
    ("021_040", range(21, 41)),
    ("041_060", range(41, 61)),
    ("061_080", range(61, 81)),
]
# =============================================================================


# =============================================================================
# PARSING
# =============================================================================

def extract_final_continuity(filepath):
    """Return final continuity residual from a Fluent TUI transcript."""
    pattern = re.compile(
        r"^\s+(\d+)\s+([\d.eE+\-]+)\s+([\d.eE+\-]+)\s+([\d.eE+\-]+)")
    last = None
    try:
        with open(filepath, "r", errors="ignore") as f:
            for line in f:
                m = pattern.match(line)
                if m:
                    try:
                        last = float(m.group(2))
                    except ValueError:
                        pass
    except OSError:
        pass
    return last


def discover_aerofoils(dir_range=range(1, 81)):
    result = []
    for d in sorted(os.listdir(BASE_DIR)):
        m = re.match(r"^(\d{3})_NACA_", d)
        if m and int(m.group(1)) in dir_range:
            if os.path.isdir(os.path.join(BASE_DIR, d)):
                result.append((d, d.split("_", 1)[1]))
    return result


def collect_data(aerofoils):
    """
    Parse all residual files for the given aerofoil list.
    Returns nested dict: data[afoil_name][re_label][alpha] = continuity
    """
    data = {}
    total  = len(aerofoils) * len(RE_ORDER) * len(ALPHAS)
    parsed = 0

    print("  Parsing {:,} residual files...".format(total))

    for afoil_dir, afoil_name in aerofoils:
        data[afoil_name] = {}
        raw_path = os.path.join(BASE_DIR, afoil_dir, RAW_SUBDIR)

        if not os.path.isdir(raw_path):
            continue

        for re_label in RE_ORDER:
            re_path = os.path.join(raw_path, re_label)
            data[afoil_name][re_label] = {}
            for alpha in ALPHAS:
                fpath = os.path.join(
                    re_path, "Residuals_alpha_{}.txt".format(alpha))
                val = (extract_final_continuity(fpath)
                       if os.path.isfile(fpath) else None)
                data[afoil_name][re_label][alpha] = val
                parsed += 1

        if parsed % (len(RE_ORDER) * len(ALPHAS) * 10) == 0 and parsed > 0:
            print("    {:,}/{:,}  ({:.0f}%)".format(
                parsed, total, 100 * parsed / total))

    print("  Done. {:,} files processed.".format(parsed))
    return data


# =============================================================================
# CONVERGENCE FRACTION MATRIX
# Returns (n_afoil, n_re) array of values in [0, 1]
# 1.0 = all angles converged, 0.0 = none converged
# =============================================================================

def conv_fraction_matrix(data, afoil_names):
    mat = np.full((len(afoil_names), len(RE_ORDER)), np.nan)
    for i, name in enumerate(afoil_names):
        if name not in data:
            continue
        for j, re_label in enumerate(RE_ORDER):
            vals    = [data[name].get(re_label, {}).get(a) for a in ALPHAS]
            n_valid = sum(1 for v in vals if v is not None)
            n_conv  = sum(1 for v in vals
                          if v is not None and v < CONV_GOOD)
            if n_valid > 0:
                mat[i, j] = n_conv / n_valid
    return mat


# =============================================================================
# SUMMARY HEATMAP  --  styled identically to y+ heatmap
# Colourmap: RdYlGn  (red=0% converged, green=100% converged)
# Inverted relative to y+ (lower is worse here, not better)
# =============================================================================

def make_summary_heatmap(mat, aerofoil_names, title, tick_fontsize=8.5):
    """
    Draw a convergence fraction summary heatmap.
    mat             : (n_afoil, n_re) array, values 0.0-1.0
    aerofoil_names  : list of name strings
    Returns fig.
    """
    n_afoil = len(aerofoil_names)
    n_re    = len(RE_ORDER)

    # Flip so first aerofoil is at top (same as y+ heatmap)
    mat_plot   = mat[::-1]
    names_plot = list(reversed(aerofoil_names))

    fig_h = max(6, n_afoil * 0.42 + 2)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    fig.patch.set_facecolor("white")

    # RdYlGn: red=0% (no convergence), green=100% (full convergence)
    cmap = plt.cm.RdYlGn

    im = ax.imshow(mat_plot, aspect="auto", cmap=cmap,
                   vmin=0, vmax=1, interpolation="nearest",
                   extent=[-0.5, n_re-0.5, -0.5, n_afoil-0.5],
                   origin="lower")

    # Cell annotations -- same style as y+ heatmap
    for i in range(n_afoil):
        for j in range(n_re):
            val = mat_plot[i, j]
            if np.isfinite(val):
                txt   = "{:.0f}%".format(val * 100)
                # Dark text on light cells, white text on dark cells
                color = "white" if (val < 0.25 or val > 0.80) else "black"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=7.5, color=color, fontweight="normal")
            else:
                ax.text(j, i, "--", ha="center", va="center",
                        fontsize=7, color="#bbbbbb")

    # White cell grid lines -- identical to y+ heatmap
    for x in np.arange(-0.5, n_re, 1):
        ax.axvline(x, color="white", linewidth=0.7)
    for y in np.arange(-0.5, n_afoil, 1):
        ax.axhline(y, color="white", linewidth=0.7)

    # Axes -- identical formatting to y+ heatmap
    ax.set_xticks(range(n_re))
    ax.set_xticklabels(["Re = {}".format(l) for l in RE_LABELS],
                       fontsize=8.5)
    ax.set_yticks(range(n_afoil))
    ax.set_yticklabels([n.replace("_", " ") for n in names_plot],
                       fontsize=tick_fontsize)
    ax.set_xlabel("Reynolds Number", fontsize=11, labelpad=8)
    ax.set_ylabel("Aerofoil", fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)

    # Colourbar -- same style as y+ heatmap colourbar
    cbar = fig.colorbar(im, ax=ax, orientation="vertical",
                        fraction=0.025, pad=0.03)
    cbar.set_label("Fraction of angles converged", fontsize=9)
    cbar.set_ticks([0, 0.25, 0.50, 0.75, 1.0])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])

    # 100% reference line on colourbar (equivalent to y+=1 line)
    cbar.ax.axhline(1.0, color="black", linewidth=1.5, linestyle="--")

    plt.tight_layout()
    return fig


# =============================================================================
# INDIVIDUAL HEATMAP  (alpha vs Re for one aerofoil)
# Styled identically to y+ heatmap
# =============================================================================

def _conv_to_fraction(val):
    """Map continuity residual to [0,1] fraction for colouring."""
    if val is None:
        return np.nan
    log_v = math.log10(max(val, 1e-20))
    log_g = math.log10(CONV_GOOD)       # -4
    log_p = math.log10(CONV_PARTIAL)    # -2
    if log_v <= log_g:
        return 1.0   # fully converged
    elif log_v <= log_p:
        # Partial: linearly scale from 0.5 to 0.9
        t = (log_v - log_g) / (log_p - log_g)
        return 0.9 - 0.4 * t
    else:
        # Failed: scale from 0.0 to 0.5
        t = min(1.0, (log_v - log_p) / 2.0)
        return max(0.0, 0.5 - 0.5 * t)


def make_individual_heatmap(afoil_name, re_data, title):
    """
    Draw one per-aerofoil convergence heatmap.
    Rows = Re values (top to bottom), Cols = angles of attack.
    Cell value = convergence fraction mapped to colour.
    """
    n_re    = len(RE_ORDER)
    n_alpha = len(ALPHAS)

    # Build matrix: rows=Re, cols=alpha
    mat    = np.full((n_re, n_alpha), np.nan)
    annot  = np.empty((n_re, n_alpha), dtype=object)

    for i, re_label in enumerate(RE_ORDER):
        for j, alpha in enumerate(ALPHAS):
            val = re_data.get(re_label, {}).get(alpha)
            mat[i, j] = _conv_to_fraction(val)
            if val is None:
                annot[i, j] = "--"
            else:
                exp = int(math.floor(math.log10(max(val, 1e-20))))
                annot[i, j] = "1e{}".format(exp)

    # Flip rows so Re=6M at top
    mat_plot   = mat[::-1]
    annot_plot = annot[::-1]
    re_labels_plot = list(reversed(RE_LABELS))

    fig, ax = plt.subplots(figsize=(13, 4.5))
    fig.patch.set_facecolor("white")

    im = ax.imshow(mat_plot, aspect="auto", cmap=plt.cm.RdYlGn,
                   vmin=0, vmax=1, interpolation="nearest",
                   extent=[-0.5, n_alpha-0.5, -0.5, n_re-0.5],
                   origin="lower")

    # Cell annotations
    for i in range(n_re):
        for j in range(n_alpha):
            val = mat_plot[i, j]
            txt = annot_plot[i, j]
            color = "white" if (np.isfinite(val) and
                                (val < 0.25 or val > 0.80)) else "black"
            if txt == "--":
                color = "#bbbbbb"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=7.5, color=color)

    # White grid lines
    for x in np.arange(-0.5, n_alpha, 1):
        ax.axvline(x, color="white", linewidth=0.7)
    for y in np.arange(-0.5, n_re, 1):
        ax.axhline(y, color="white", linewidth=0.7)

    ax.set_xticks(range(n_alpha))
    ax.set_xticklabels(
        ["{}\u00b0".format(a) for a in ALPHAS], fontsize=8.5)
    ax.set_yticks(range(n_re))
    ax.set_yticklabels(
        ["Re = {}".format(l) for l in re_labels_plot], fontsize=8.5)
    ax.set_xlabel("Angle of Attack (\u03b1)", fontsize=11, labelpad=8)
    ax.set_ylabel("Reynolds Number", fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)

    cbar = fig.colorbar(im, ax=ax, orientation="vertical",
                        fraction=0.018, pad=0.02)
    cbar.set_label("Convergence level", fontsize=9)
    cbar.set_ticks([0, 0.5, 1.0])
    cbar.set_ticklabels(["Failed\n(>1e-2)",
                         "Partial\n(1e-4 to 1e-2)",
                         "Converged\n(<1e-4)"])
    cbar.ax.axhline(0.5, color="black", linewidth=1.0,
                    linestyle="--", alpha=0.6)
    cbar.ax.axhline(1.0, color="black", linewidth=1.5, linestyle="--")

    plt.tight_layout()
    return fig


# =============================================================================
# RE COMPARISON GRID
# One panel per Re: rows=aerofoils, cols=angles
# Same colourmap and style as summary heatmap
# =============================================================================

def make_re_grid(data, afoil_names, title):
    n_afoil = len(afoil_names)
    n_alpha = len(ALPHAS)
    n_re    = len(RE_ORDER)

    names_plot = list(reversed(afoil_names))

    fig, axes = plt.subplots(
        1, n_re,
        figsize=(5.0 * n_re, max(8, n_afoil * 0.38 + 3)),
        sharey=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.06, left=0.10,
                        right=0.98, top=0.90, bottom=0.08)

    for j, (re_label, re_lbl_str) in enumerate(zip(RE_ORDER, RE_LABELS)):
        ax = axes[j]
        mat = np.full((n_afoil, n_alpha), np.nan)

        for i, name in enumerate(names_plot):
            for k, alpha in enumerate(ALPHAS):
                val = data.get(name, {}).get(re_label, {}).get(alpha)
                mat[i, k] = _conv_to_fraction(val)

        ax.imshow(mat, aspect="auto", cmap=plt.cm.RdYlGn,
                  vmin=0, vmax=1, interpolation="nearest",
                  extent=[-0.5, n_alpha-0.5, -0.5, n_afoil-0.5],
                  origin="lower")

        # White grid lines
        for x in np.arange(-0.5, n_alpha, 1):
            ax.axvline(x, color="white", linewidth=0.35)
        for y in np.arange(-0.5, n_afoil, 1):
            ax.axhline(y, color="white", linewidth=0.35)

        ax.set_xticks(range(n_alpha))
        ax.set_xticklabels(
            ["{}\u00b0".format(a) if k % 2 == 0 else ""
             for k, a in enumerate(ALPHAS)],
            fontsize=6.5, rotation=60, ha="right")
        ax.set_title("Re = {}".format(re_lbl_str),
                     fontsize=9, fontweight="bold", pad=6)
        ax.set_xlabel("\u03b1", fontsize=9, labelpad=4)

        if j == 0:
            ax.set_yticks(range(n_afoil))
            ax.set_yticklabels(
                [n.replace("_", " ") for n in names_plot],
                fontsize=8 if n_afoil <= 40 else 5.5)
        else:
            ax.set_yticks([])

    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.97)
    return fig


# =============================================================================
# SAVE
# =============================================================================

def save_fig(fig, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  Saved: {}".format(filename))


# =============================================================================
# MAIN
# =============================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 65)
    print("  CFD Convergence Heatmap Generator")
    print("=" * 65)
    print("  Base dir   : {}".format(BASE_DIR))
    print("  Output dir : {}".format(OUTPUT_DIR))
    print()

    # ── 1. Parse all data once ───────────────────────────────────────────────
    print("Discovering aerofoil directories...")
    all_aerofoils = discover_aerofoils(range(1, 81))
    print("  Found {:d} directories.\n".format(len(all_aerofoils)))

    data      = collect_data(all_aerofoils)
    all_names = [a[1] for a in all_aerofoils]

    # ── 2. Individual heatmaps ───────────────────────────────────────────────
    print("\nGenerating individual aerofoil heatmaps...")
    for idx, (_, name) in enumerate(all_aerofoils):
        title = (
            "Solver Convergence \u2014 {}\n"
            "(final continuity residual  |  green = converged < 1\u00d710\u207b\u2074  |  "
            "red = failed > 1\u00d710\u207b\u00b2)"
        ).format(name.replace("_", " "))
        fig = make_individual_heatmap(name, data[name], title)
        save_fig(fig, "Heatmap_{}.png".format(name))
        if (idx + 1) % 10 == 0 or (idx + 1) == len(all_aerofoils):
            print("  [{:02d}/{:02d}] done".format(
                idx + 1, len(all_aerofoils)))

    # ── 3. Master summary heatmap ─────────────────────────────────────────────
    print("\nGenerating master summary heatmap...")
    mat = conv_fraction_matrix(data, all_names)
    n_all = len(all_names)
    tick_fs = 6.5 if n_all > 40 else 8.5
    master_title = (
        "Solver Convergence Summary \u2014 All Aerofoils (001\u2013080) "
        "& All Reynolds Numbers\n"
        "(percentage of angles of attack converged  |  "
        "converged = continuity residual < 1\u00d710\u207b\u2074)"
    )
    fig = make_summary_heatmap(mat, all_names, master_title,
                               tick_fontsize=tick_fs)
    save_fig(fig, "Heatmap_MASTER_SUMMARY.png")

    # ── 4. Group summary heatmaps ─────────────────────────────────────────────
    print("\nGenerating group summary heatmaps...")
    for group_label, dir_range in GROUPS:
        start = min(dir_range)
        end   = max(dir_range)

        group_indices = [
            i for i, (d, _) in enumerate(all_aerofoils)
            if int(d.split("_")[0]) in dir_range
        ]
        if not group_indices:
            print("  Group {:03d}-{:03d}: no data, skipping.".format(
                start, end))
            continue

        group_names = [all_names[i] for i in group_indices]
        group_mat   = mat[group_indices]

        group_title = (
            "Solver Convergence Summary \u2014 "
            "Aerofoils {:03d}\u2013{:03d} & All Reynolds Numbers\n"
            "(percentage of angles of attack converged  |  "
            "converged = continuity residual < 1\u00d710\u207b\u2074)"
        ).format(start, end)

        fig = make_summary_heatmap(group_mat, group_names,
                                   group_title, tick_fontsize=8.5)
        save_fig(fig, "Heatmap_SUMMARY_{}.png".format(group_label))

    # ── 5. Re comparison grid ─────────────────────────────────────────────────
    print("\nGenerating Re comparison grid...")
    grid_title = (
        "Solver Convergence by Reynolds Number \u2014 "
        "All Aerofoils & Angles of Attack\n"
        "(green = converged  |  amber = partial  |  red = failed)"
    )
    fig = make_re_grid(data, all_names, grid_title)
    save_fig(fig, "Heatmap_Re_Comparison_Grid.png")

    total_figs = len(all_aerofoils) + 1 + len(GROUPS) + 1 + 1
    print("\n" + "=" * 65)
    print("  Done!  {:d} figures saved to:".format(total_figs))
    print("  {}".format(OUTPUT_DIR))
    print("=" * 65)


if __name__ == "__main__":
    main()
