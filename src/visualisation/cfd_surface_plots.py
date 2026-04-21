"""
CFD Surface Data Plotter — Cp and y+ Plots
===========================================
Reads Surface_alpha_*.csv files across all aerofoil directories and Re numbers,
and generates publication-ready pressure coefficient (Cp) and y+ plots.

Given the volume of data (80 aerofoils x 6 Re x 19 angles = 9120 files),
the script is designed to be efficient and selective:

  MODE 1 — SUMMARY PLOTS (always runs)
      - Cp vs x/c for representative angles per aerofoil at each Re
      - y+ vs x/c summary showing max/mean y+ across all angles per Re

  MODE 2 — FULL SWEEP PLOTS (optional, set FULL_SWEEP = True)
      - All 19 angles overlaid on a single Cp plot per aerofoil per Re
      - Warning: generates ~480 figures. Leave False for a first run.

  MODE 3 — COMPARISON PLOTS (always runs)
      - Side-by-side Cp comparison between selected aerofoils at same condition

Usage:
    python cfd_surface_plots.py

Output goes to 'Surface_Plots/' subfolder inside BASE_DIR.
"""

import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

# ── USER CONFIG ────────────────────────────────────────────────────────────────
BASE_DIR   = r"C:\Users\Public\CFD_Symmetric_Test"
RAW_SUBDIR = "03_Raw_Results"
OUTPUT_DIR = os.path.join(BASE_DIR, "Surface_Plots")

RE_ORDER  = ["0.5M", "1.0M", "1.5M", "3.0M", "4.5M", "6.0M"]
RE_LABELS = ["Re = 0.5×10⁶", "Re = 1.0×10⁶", "Re = 1.5×10⁶",
             "Re = 3.0×10⁶", "Re = 4.5×10⁶", "Re = 6.0×10⁶"]
ALPHAS    = [-18,-16,-14,-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,14,16,18]

# Aerofoil directory range to process
DIR_RANGE = range(1, 81)   # 1–80 for all; use range(1,21) for first batch

# Representative angles to use in summary Cp plots
# Covers attached flow, moderate lift, near-stall, post-stall
SUMMARY_ALPHAS = [-10, -6, 0, 6, 10, 14]

# Aerofoils to include in cross-comparison plots
# Add/remove NACA designations as needed
COMPARE_AEROFOILS = [
    "NACA_0012", "NACA_0018", "NACA_2412", "NACA_3212"
]
COMPARE_RE    = "1.5M"
COMPARE_ALPHA = 8

# Set True to generate all-angle sweep plots (warning: ~480 extra figures)
FULL_SWEEP = False

SAVE_DPI = 300
# ──────────────────────────────────────────────────────────────────────────────


# ── CSV PARSER ─────────────────────────────────────────────────────────────────

def read_surface_csv(filepath):
    """
    Parse a Fluent surface CSV export.
    Returns dict with keys: x, y, yplus, cf, cp  (all numpy arrays)
    or None if the file cannot be parsed.

    Expected columns:
        nodenumber, x-coordinate, y-coordinate, y-plus,
        skin-friction-coef, pressure-coefficient, y-coordinate, x-coordinate
    """
    try:
        data = np.genfromtxt(
            filepath,
            delimiter=",",
            skip_header=1,
            usecols=(1, 2, 3, 4, 5),   # x, y, y+, cf, cp
            invalid_raise=False
        )
        if data.ndim != 2 or data.shape[1] != 5:
            return None
        # Remove any rows with NaN
        data = data[~np.any(np.isnan(data), axis=1)]
        if len(data) < 10:
            return None
        return {
            "x":     data[:, 0],
            "y":     data[:, 1],
            "yplus": data[:, 2],
            "cf":    data[:, 3],
            "cp":    data[:, 4],
        }
    except Exception:
        return None


def split_surfaces(d):
    """
    Split surface data into upper (y >= 0) and lower (y < 0) surfaces,
    both sorted by x/c from leading edge to trailing edge.
    Returns (upper, lower) each as dicts with x, cp, yplus, cf arrays.
    """
    mask_upper = d["y"] >= 0
    mask_lower = d["y"] < 0

    def extract_sort(mask):
        idx = np.argsort(d["x"][mask])
        return {
            "x":     d["x"][mask][idx],
            "cp":    d["cp"][mask][idx],
            "yplus": d["yplus"][mask][idx],
            "cf":    d["cf"][mask][idx],
        }

    return extract_sort(mask_upper), extract_sort(mask_lower)


# ── DIRECTORY HELPERS ──────────────────────────────────────────────────────────

def discover_aerofoils():
    """Return sorted list of (dir_name, afoil_name) tuples within DIR_RANGE."""
    result = []
    for d in sorted(os.listdir(BASE_DIR)):
        m = re.match(r"^(\d{3})_NACA_", d)
        if m and int(m.group(1)) in DIR_RANGE:
            if os.path.isdir(os.path.join(BASE_DIR, d)):
                result.append((d, d.split("_", 1)[1]))
    return result


def surface_path(afoil_dir, re_label, alpha):
    return os.path.join(
        BASE_DIR, afoil_dir, RAW_SUBDIR, re_label,
        f"Surface_alpha_{alpha}.csv"
    )


# ── COLOUR HELPERS ─────────────────────────────────────────────────────────────

def alpha_colors(alphas):
    """Map list of angles to a diverging colourmap (blue=negative, red=positive)."""
    cmap = cm.get_cmap("RdBu_r")
    norm = plt.Normalize(vmin=min(alphas), vmax=max(alphas))
    return {a: cmap(norm(a)) for a in alphas}


# ── PLOT FUNCTIONS ─────────────────────────────────────────────────────────────

def plot_cp_summary(afoil_name, afoil_dir, output_dir):
    """
    One figure per aerofoil: 6 panels (one per Re), each showing Cp vs x/c
    for SUMMARY_ALPHAS. Upper surface solid, lower surface dashed.
    Y-axis inverted (aerodynamic convention: suction at top).
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
    fig.patch.set_facecolor("white")
    axes = axes.flatten()

    colors = alpha_colors(SUMMARY_ALPHAS)
    any_data = False

    for j, (re_label, re_title) in enumerate(zip(RE_ORDER, RE_LABELS)):
        ax = axes[j]
        ax.set_facecolor("#f9f9f9")
        plotted = False

        for alpha in SUMMARY_ALPHAS:
            fpath = surface_path(afoil_dir, re_label, alpha)
            if not os.path.isfile(fpath):
                continue
            d = read_surface_csv(fpath)
            if d is None:
                continue

            upper, lower = split_surfaces(d)
            c = colors[alpha]
            lbl = f"α = {alpha}°"

            if len(upper["x"]) > 2:
                ax.plot(upper["x"], upper["cp"], color=c,
                        linewidth=1.4, label=lbl)
            if len(lower["x"]) > 2:
                ax.plot(lower["x"], lower["cp"], color=c,
                        linewidth=1.0, linestyle="--")
            plotted = True
            any_data = True

        ax.invert_yaxis()   # aerodynamic convention
        ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("x/c", fontsize=9)
        ax.set_ylabel("Cp", fontsize=9)
        ax.set_title(re_title, fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=8)

        if j == 0 and plotted:
            ax.legend(fontsize=7.5, loc="lower right", framealpha=0.8,
                      ncol=2, handlelength=1.5)

    # Common title and subtitle
    fig.suptitle(
        f"Pressure Coefficient — {afoil_name.replace('_', ' ')}\n"
        f"Solid = upper surface, dashed = lower surface",
        fontsize=12, fontweight="bold", y=1.01
    )

    plt.tight_layout()
    if not any_data:
        plt.close(fig)
        return None

    out_path = os.path.join(output_dir, "Cp", f"Cp_{afoil_name}.png")
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_yplus_summary(afoil_name, afoil_dir, output_dir):
    """
    One figure per aerofoil: 6 panels (one per Re).
    Each panel shows y+ vs x/c for all available angles,
    with a shaded band showing the min/max envelope and a mean line.
    Also draws a dashed red line at y+ = 1 (k-omega SST target).
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
    fig.patch.set_facecolor("white")
    axes = axes.flatten()
    any_data = False

    for j, (re_label, re_title) in enumerate(zip(RE_ORDER, RE_LABELS)):
        ax = axes[j]
        ax.set_facecolor("#f9f9f9")

        all_x   = []
        all_yp  = []

        for alpha in ALPHAS:
            fpath = surface_path(afoil_dir, re_label, alpha)
            if not os.path.isfile(fpath):
                continue
            d = read_surface_csv(fpath)
            if d is None:
                continue
            idx = np.argsort(d["x"])
            all_x.append(d["x"][idx])
            all_yp.append(d["yplus"][idx])

        if not all_x:
            ax.set_title(re_title + "\n(no data)", fontsize=10)
            continue

        # Interpolate all onto a common x grid for envelope
        x_common = np.linspace(0, 1, 300)
        yp_interp = []
        for xv, yv in zip(all_x, all_yp):
            if len(xv) > 3:
                try:
                    yi = np.interp(x_common, xv, yv)
                    yp_interp.append(yi)
                except Exception:
                    pass

        if yp_interp:
            yp_arr  = np.array(yp_interp)
            yp_mean = np.mean(yp_arr, axis=0)
            yp_min  = np.min(yp_arr, axis=0)
            yp_max  = np.max(yp_arr, axis=0)

            ax.fill_between(x_common, yp_min, yp_max,
                            alpha=0.25, color="#2196F3", label="Min–max envelope")
            ax.plot(x_common, yp_mean, color="#0D47A1",
                    linewidth=1.5, label="Mean y+")
            any_data = True

        # k-omega SST target line
        ax.axhline(1.0, color="red", linewidth=1.2,
                   linestyle="--", label="y⁺ = 1 target")

        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("x/c", fontsize=9)
        ax.set_ylabel("y⁺", fontsize=9)
        ax.set_title(re_title, fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=8)

        if j == 0:
            ax.legend(fontsize=8, loc="upper right", framealpha=0.8)

    fig.suptitle(
        f"Wall y⁺ Distribution — {afoil_name.replace('_', ' ')}\n"
        f"Shaded band = min/max across all angles of attack",
        fontsize=12, fontweight="bold", y=1.01
    )
    plt.tight_layout()

    if not any_data:
        plt.close(fig)
        return None

    out_path = os.path.join(output_dir, "Yplus", f"Yplus_{afoil_name}.png")
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_cp_full_sweep(afoil_name, afoil_dir, output_dir):
    """
    All 19 angles overlaid on a single Cp plot per Re.
    One figure per aerofoil (6 panels). Only runs if FULL_SWEEP = True.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
    fig.patch.set_facecolor("white")
    axes = axes.flatten()
    colors = alpha_colors(ALPHAS)
    any_data = False

    for j, (re_label, re_title) in enumerate(zip(RE_ORDER, RE_LABELS)):
        ax = axes[j]
        ax.set_facecolor("#f9f9f9")

        for alpha in ALPHAS:
            fpath = surface_path(afoil_dir, re_label, alpha)
            if not os.path.isfile(fpath):
                continue
            d = read_surface_csv(fpath)
            if d is None:
                continue
            upper, lower = split_surfaces(d)
            c = colors[alpha]
            if len(upper["x"]) > 2:
                ax.plot(upper["x"], upper["cp"], color=c, linewidth=0.9,
                        label=f"{alpha}°")
            if len(lower["x"]) > 2:
                ax.plot(lower["x"], lower["cp"], color=c,
                        linewidth=0.7, linestyle="--")
            any_data = True

        ax.invert_yaxis()
        ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("x/c", fontsize=9)
        ax.set_ylabel("Cp", fontsize=9)
        ax.set_title(re_title, fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=8)

    # Shared colourbar for angle
    sm = plt.cm.ScalarMappable(
        cmap="RdBu_r",
        norm=plt.Normalize(vmin=min(ALPHAS), vmax=max(ALPHAS))
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation="vertical",
                        fraction=0.015, pad=0.04)
    cbar.set_label("Angle of Attack (°)", fontsize=9)
    cbar.set_ticks([-18, -12, -6, 0, 6, 12, 18])

    fig.suptitle(
        f"Cp Sweep (all α) — {afoil_name.replace('_', ' ')}\n"
        f"Solid = upper surface, dashed = lower surface",
        fontsize=12, fontweight="bold", y=1.01
    )
    plt.tight_layout()

    if not any_data:
        plt.close(fig)
        return None

    out_path = os.path.join(output_dir, "Cp_Sweep", f"CpSweep_{afoil_name}.png")
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_aerofoil_comparison(aerofoil_list, output_dir):
    """
    Side-by-side Cp comparison of selected aerofoils at COMPARE_RE and COMPARE_ALPHA.
    One panel per aerofoil, shared y-axis scale.
    """
    n = len(aerofoil_list)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), sharey=True)
    fig.patch.set_facecolor("white")
    if n == 1:
        axes = [axes]

    any_data = False
    for ax, afoil_name in zip(axes, aerofoil_list):
        # Find matching directory
        afoil_dir = None
        for d in os.listdir(BASE_DIR):
            if d.endswith(afoil_name) and os.path.isdir(os.path.join(BASE_DIR, d)):
                afoil_dir = d
                break
        if afoil_dir is None:
            ax.set_title(f"{afoil_name}\n(not found)", fontsize=9)
            continue

        fpath = surface_path(afoil_dir, COMPARE_RE, COMPARE_ALPHA)
        if not os.path.isfile(fpath):
            ax.set_title(f"{afoil_name}\n(no data)", fontsize=9)
            continue

        d = read_surface_csv(fpath)
        if d is None:
            ax.set_title(f"{afoil_name}\n(parse error)", fontsize=9)
            continue

        upper, lower = split_surfaces(d)
        ax.set_facecolor("#f9f9f9")

        if len(upper["x"]) > 2:
            ax.plot(upper["x"], upper["cp"], color="#1565C0",
                    linewidth=1.8, label="Upper surface")
        if len(lower["x"]) > 2:
            ax.plot(lower["x"], lower["cp"], color="#B71C1C",
                    linewidth=1.8, label="Lower surface")

        ax.fill_between(
            upper["x"], upper["cp"],
            np.interp(upper["x"], lower["x"], lower["cp"])
            if len(lower["x"]) > 2 else 0,
            alpha=0.08, color="#1565C0"
        )

        ax.invert_yaxis()
        ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("x/c", fontsize=10)
        ax.set_ylabel("Cp", fontsize=10)
        ax.set_title(afoil_name.replace("_", " "), fontsize=11, fontweight="bold")
        ax.tick_params(labelsize=9)
        if afoil_name == aerofoil_list[0]:
            ax.legend(fontsize=9, loc="lower right")
        any_data = True

    re_str = COMPARE_RE.replace("M", "×10⁶")
    fig.suptitle(
        f"Cp Comparison at α = {COMPARE_ALPHA}°,  Re = {re_str}",
        fontsize=13, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    if not any_data:
        plt.close(fig)
        return None

    names_str = "_vs_".join([n.replace("NACA_", "") for n in aerofoil_list])
    out_path  = os.path.join(
        output_dir, "Comparison",
        f"Cp_Comparison_{names_str}_alpha{COMPARE_ALPHA}_{COMPARE_RE}.png"
    )
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_yplus_heatmap_summary(all_data, aerofoil_names, output_dir):
    """
    Master y+ summary: heatmap of mean y+ across all aerofoils and Re numbers.
    Rows = aerofoils, columns = Re. Cell = mean y+ across all angles and nodes.
    """
    n_afoil = len(aerofoil_names)
    n_re    = len(RE_ORDER)
    yp_mean = np.full((n_afoil, n_re), np.nan)

    for i, (afoil_name, afoil_dir) in enumerate(all_data):
        for j, re_label in enumerate(RE_ORDER):
            vals = []
            for alpha in ALPHAS:
                fpath = surface_path(afoil_dir, re_label, alpha)
                if not os.path.isfile(fpath):
                    continue
                d = read_surface_csv(fpath)
                if d is not None:
                    vals.extend(d["yplus"].tolist())
            if vals:
                yp_mean[i, j] = np.mean(vals)

    # Flip so first aerofoil is at top
    yp_plot      = yp_mean[::-1]
    names_plot   = list(reversed(aerofoil_names))

    fig, ax = plt.subplots(figsize=(10, max(8, n_afoil * 0.40 + 2)))
    fig.patch.set_facecolor("white")

    cmap = plt.cm.YlOrRd
    im   = ax.imshow(yp_plot, aspect="auto", cmap=cmap,
                     vmin=0, vmax=2,
                     interpolation="nearest",
                     extent=[-0.5, n_re - 0.5, -0.5, n_afoil - 0.5],
                     origin="lower")

    for i in range(n_afoil):
        for j in range(n_re):
            val = yp_plot[i, j]
            if not np.isnan(val):
                txt_color = "white" if val > 1.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=8, color=txt_color)

    ax.set_xticks(range(n_re))
    ax.set_xticklabels(RE_LABELS, fontsize=9)
    ax.set_yticks(range(n_afoil))
    ax.set_yticklabels([n.replace("_", " ") for n in names_plot], fontsize=8.5)
    ax.set_xlabel("Reynolds Number", fontsize=11, labelpad=8)
    ax.set_ylabel("Aerofoil", fontsize=11, labelpad=8)
    ax.set_title("Mean y⁺ — All Aerofoils & Reynolds Numbers\n"
                 "(averaged over all angles of attack and surface nodes)",
                 fontsize=12, fontweight="bold", pad=12)

    for x in np.arange(-0.5, n_re, 1):
        ax.axvline(x, color="white", linewidth=0.7)
    for y in np.arange(-0.5, n_afoil, 1):
        ax.axhline(y, color="white", linewidth=0.7)

    # Target line annotation
    ax.axvline(-0.5, color="none")   # spacer
    cbar = fig.colorbar(im, ax=ax, orientation="vertical",
                        fraction=0.025, pad=0.03)
    cbar.set_label("Mean y⁺", fontsize=9)
    cbar.ax.axhline(1.0, color="red", linewidth=2, linestyle="--")
    cbar.ax.text(2.5, 1.0, " target", va="center",
                 fontsize=7.5, color="red",
                 transform=cbar.ax.get_yaxis_transform())

    plt.tight_layout()
    out_path = os.path.join(output_dir, "Yplus", "Yplus_MASTER_SUMMARY.png")
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ── MAIN ───────────────────────────────────────────────────────────────────────

def main():
    # Create output subdirectories
    for sub in ["Cp", "Cp_Sweep", "Yplus", "Comparison"]:
        os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)

    print("=" * 65)
    print("  CFD Surface Data Plotter — Cp and y+")
    print("=" * 65)
    print(f"  Base directory : {BASE_DIR}")
    print(f"  Output folder  : {OUTPUT_DIR}")
    print(f"  Aerofoil range : {min(DIR_RANGE)}–{max(DIR_RANGE)}")
    print(f"  Full sweep     : {FULL_SWEEP}")
    print()

    aerofoils = discover_aerofoils()
    if not aerofoils:
        print("ERROR: No aerofoil directories found. Check BASE_DIR and DIR_RANGE.")
        return

    print(f"Found {len(aerofoils)} aerofoil directories.\n")

    all_data       = []
    aerofoil_names = []

    for idx, (afoil_dir, afoil_name) in enumerate(aerofoils):
        tag = f"[{idx+1:02d}/{len(aerofoils)}] {afoil_name}"
        print(f"{tag}")

        # Cp summary
        out = plot_cp_summary(afoil_name, afoil_dir, OUTPUT_DIR)
        print(f"    Cp summary    → {'saved' if out else 'no data'}")

        # y+ summary
        out = plot_yplus_summary(afoil_name, afoil_dir, OUTPUT_DIR)
        print(f"    y+ summary    → {'saved' if out else 'no data'}")

        # Full sweep (optional)
        if FULL_SWEEP:
            out = plot_cp_full_sweep(afoil_name, afoil_dir, OUTPUT_DIR)
            print(f"    Cp full sweep → {'saved' if out else 'no data'}")

        all_data.append((afoil_name, afoil_dir))
        aerofoil_names.append(afoil_name)

    # Cross-aerofoil comparison
    print("\nGenerating aerofoil comparison plot...")
    # Filter to only those that exist in the discovered set
    compare_list = [a for a in COMPARE_AEROFOILS if a in aerofoil_names]
    if compare_list:
        out = plot_aerofoil_comparison(compare_list, OUTPUT_DIR)
        print(f"  Comparison → {'saved: ' + os.path.basename(out) if out else 'no data'}")
    else:
        print("  No comparison aerofoils found in the processed range.")

    # Master y+ heatmap
    print("\nGenerating master y+ heatmap...")
    out = plot_yplus_heatmap_summary(all_data, aerofoil_names, OUTPUT_DIR)
    print(f"  Master y+ heatmap → {'saved' if out else 'failed'}")

    print("\n" + "=" * 65)
    print(f"  Done! All figures saved to: {OUTPUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
