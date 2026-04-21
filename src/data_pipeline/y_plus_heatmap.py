# -*- coding: utf-8 -*-
"""
y+ Heatmap Generator  --  Master + Partitioned Groups
======================================================
Produces five heatmap figures:

  Yplus_Master_001_080.png    -- all 80 aerofoils
  Yplus_Group_001_020.png     -- aerofoils 001-020
  Yplus_Group_021_040.png     -- aerofoils 021-040
  Yplus_Group_041_060.png     -- aerofoils 041-060
  Yplus_Group_061_080.png     -- aerofoils 061-080

Each figure shows mean y+ per aerofoil per Reynolds number,
averaged over all 19 angles of attack and all surface nodes.

Usage
-----
    cd C:\\Users\\Public\\CFD_Symmetric_Test
    python y_plus_heatmap.py
"""

import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR   = r"C:\Users\Public\CFD_Symmetric_Test"
RAW_SUBDIR = "03_Raw_Results"
OUTPUT_DIR = os.path.join(BASE_DIR, "Yplus_Heatmap")

RE_ORDER  = ["0.5M", "1.0M", "1.5M", "3.0M", "4.5M", "6.0M"]
RE_LABELS = ["0.5\u00d710\u2076", "1.0\u00d710\u2076", "1.5\u00d710\u2076",
             "3.0\u00d710\u2076", "4.5\u00d710\u2076", "6.0\u00d710\u2076"]
ALPHAS    = [-18,-16,-14,-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,14,16,18]

SAVE_DPI  = 300

# Groups to generate  --  (label, range)
GROUPS = [
    ("001_020", range(1,  21)),
    ("021_040", range(21, 41)),
    ("041_060", range(41, 61)),
    ("061_080", range(61, 81)),
]
# =============================================================================


# -----------------------------------------------------------------------------
# DATA READING
# -----------------------------------------------------------------------------

def read_surface_yplus(filepath):
    """Return mean y+ from a Surface CSV (column index 3), or None."""
    try:
        data = np.genfromtxt(filepath, delimiter=",",
                             skip_header=1, usecols=(3,),
                             invalid_raise=False)
        data = data[np.isfinite(data)]
        return float(np.mean(data)) if len(data) >= 10 else None
    except Exception:
        return None


def discover_aerofoils(dir_range):
    """Return sorted list of (dir_name, aerofoil_name) for dir_range."""
    result = []
    for d in sorted(os.listdir(BASE_DIR)):
        m = re.match(r"^(\d{3})_NACA_", d)
        if m and int(m.group(1)) in dir_range:
            if os.path.isdir(os.path.join(BASE_DIR, d)):
                result.append((d, d.split("_", 1)[1]))
    return result


def collect_yplus(aerofoils):
    """
    Build mean y+ matrix: rows = aerofoils, cols = Re.
    Returns numpy array shape (n_aerofoils, 6).
    """
    n_re  = len(RE_ORDER)
    yp    = np.full((len(aerofoils), n_re), np.nan)

    for i, (afoil_dir, _) in enumerate(aerofoils):
        for j, re_label in enumerate(RE_ORDER):
            vals = []
            for alpha in ALPHAS:
                fpath = os.path.join(BASE_DIR, afoil_dir, RAW_SUBDIR,
                                     re_label,
                                     "Surface_alpha_{}.csv".format(alpha))
                if os.path.isfile(fpath):
                    v = read_surface_yplus(fpath)
                    if v is not None:
                        vals.append(v)
            if vals:
                yp[i, j] = np.mean(vals)
    return yp


# -----------------------------------------------------------------------------
# PLOTTING
# -----------------------------------------------------------------------------

def make_heatmap(yp_mean, aerofoil_names, title, tick_fontsize=8.5):
    """
    Draw a y+ heatmap. Returns fig.
    yp_mean  : (n_aerofoils, 6) array
    """
    n_afoil = len(aerofoil_names)
    n_re    = len(RE_ORDER)

    # Flip so first aerofoil is at top
    yp_plot    = yp_mean[::-1]
    names_plot = list(reversed(aerofoil_names))

    fig_h = max(6, n_afoil * 0.42 + 2)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    fig.patch.set_facecolor("white")

    im = ax.imshow(yp_plot, aspect="auto", cmap=plt.cm.YlOrRd,
                   vmin=0, vmax=1, interpolation="nearest",
                   extent=[-0.5, n_re-0.5, -0.5, n_afoil-0.5],
                   origin="lower")

    # Cell annotations
    for i in range(n_afoil):
        for j in range(n_re):
            val = yp_plot[i, j]
            if np.isfinite(val):
                txt = "{:.2f}".format(val) if val <= 1.0 else ">{:.1f}".format(val)
                color = "white" if val > 0.75 else "black"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=7.5, color=color)
            else:
                ax.text(j, i, "--", ha="center", va="center",
                        fontsize=7, color="#bbbbbb")

    # Grid
    for x in np.arange(-0.5, n_re, 1):
        ax.axvline(x, color="white", linewidth=0.7)
    for y in np.arange(-0.5, n_afoil, 1):
        ax.axhline(y, color="white", linewidth=0.7)

    ax.set_xticks(range(n_re))
    ax.set_xticklabels(["Re = {}".format(l) for l in RE_LABELS],
                       fontsize=8.5)
    ax.set_yticks(range(n_afoil))
    ax.set_yticklabels([n.replace("_", " ") for n in names_plot],
                       fontsize=tick_fontsize)
    ax.set_xlabel("Reynolds Number", fontsize=11, labelpad=8)
    ax.set_ylabel("Aerofoil", fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)

    # Colourbar
    cbar = fig.colorbar(im, ax=ax, orientation="vertical",
                        fraction=0.025, pad=0.03)
    cbar.set_label("Mean y\u207a", fontsize=9)
    cbar.set_ticks([0, 0.25, 0.50, 0.75, 1.0])
    cbar.set_ticklabels(["0", "0.25", "0.50", "0.75", "1.0"])
    # k-omega SST target line on colourbar
    cbar.ax.axhline(1.0, color="black", linewidth=1.5, linestyle="--")

    plt.tight_layout()
    return fig


def save_fig(fig, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  Saved: {}".format(filename))


def print_stats(yp_mean, label):
    valid = yp_mean[np.isfinite(yp_mean)]
    if len(valid) == 0:
        print("  {}: no data".format(label))
        return
    print("  {}:  min={:.3f}  mean={:.3f}  max={:.3f}  "
          "cells>1: {:d}/{:d}".format(
        label,
        valid.min(), valid.mean(), valid.max(),
        int((valid > 1.0).sum()), len(valid)))


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 65)
    print("  y+ Heatmap Generator  --  Master + Partitioned Groups")
    print("=" * 65)
    print("  Base dir   : {}".format(BASE_DIR))
    print("  Output dir : {}".format(OUTPUT_DIR))
    print()

    # ── Step 1: collect data for ALL aerofoils once ──────────────────────────
    print("Discovering all aerofoil directories...")
    all_aerofoils = discover_aerofoils(range(1, 81))
    print("  Found {:d} directories total.\n".format(len(all_aerofoils)))

    print("Reading Surface CSV files (this may take a few minutes)...")
    all_yp    = collect_yplus(all_aerofoils)
    all_names = [a[1] for a in all_aerofoils]
    print("  Done.\n")

    # Print summary stats
    print("y+ summary statistics:")
    print_stats(all_yp, "All aerofoils")
    print()

    # ── Step 2: Master heatmap (all aerofoils) ───────────────────────────────
    print("Generating figures...")
    n_all = len(all_names)
    master_title = (
        "Mean Wall y\u207a  \u2014  All Aerofoils (001\u2013080) "
        "& All Reynolds Numbers\n"
        "(averaged over all angles of attack and surface nodes  |  "
        "k-\u03c9 SST target: y\u207a \u2264 1)"
    )
    # Smaller tick font for master since it has up to 80 rows
    tick_fs = 6.5 if n_all > 40 else 8.0
    fig = make_heatmap(all_yp, all_names, master_title,
                       tick_fontsize=tick_fs)
    save_fig(fig, "Yplus_Master_001_080.png")

    # ── Step 3: Group heatmaps ────────────────────────────────────────────────
    for group_label, dir_range in GROUPS:
        start = min(dir_range)
        end   = max(dir_range)

        # Extract the slice from the already-collected data
        group_indices = [
            i for i, (d, _) in enumerate(all_aerofoils)
            if int(d.split("_")[0]) in dir_range
        ]

        if not group_indices:
            print("  Skipping group {} -- no directories found.".format(
                group_label))
            continue

        group_yp    = all_yp[group_indices]
        group_names = [all_names[i] for i in group_indices]

        print_stats(group_yp,
                    "Group {:03d}-{:03d}".format(start, end))

        group_title = (
            "Mean Wall y\u207a  \u2014  "
            "Aerofoils {:03d}\u2013{:03d} & All Reynolds Numbers\n"
            "(averaged over all angles of attack and surface nodes  |  "
            "k-\u03c9 SST target: y\u207a \u2264 1)"
        ).format(start, end)

        fig = make_heatmap(group_yp, group_names, group_title,
                           tick_fontsize=8.5)
        save_fig(fig, "Yplus_Group_{}.png".format(group_label))

    print()
    print("=" * 65)
    print("  All figures saved to:")
    print("  {}".format(OUTPUT_DIR))
    print("=" * 65)


if __name__ == "__main__":
    main()
