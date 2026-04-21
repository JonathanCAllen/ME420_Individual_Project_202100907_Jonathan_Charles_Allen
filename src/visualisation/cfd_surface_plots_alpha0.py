"""
CFD Surface Data Plotter — Alpha = 0° Only
==========================================
Reads Surface_alpha_0.csv files across all aerofoil directories and Re numbers.
Generates Cp vs x/c and y+ vs x/c plots at zero incidence only.

Output goes to 'Surface_Plots_Alpha0/' subfolder inside BASE_DIR.
"""

import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── USER CONFIG ────────────────────────────────────────────────────────────────
BASE_DIR   = r"C:\Users\Public\CFD_Symmetric_Test"
RAW_SUBDIR = "03_Raw_Results"
OUTPUT_DIR = os.path.join(BASE_DIR, "Surface_Plots_Alpha0")

RE_ORDER  = ["0.5M", "1.0M", "1.5M", "3.0M", "4.5M", "6.0M"]
RE_LABELS = ["Re = 0.5×10⁶", "Re = 1.0×10⁶", "Re = 1.5×10⁶",
             "Re = 3.0×10⁶", "Re = 4.5×10⁶", "Re = 6.0×10⁶"]

RE_COLORS = ["#1565C0", "#1976D2", "#42A5F5", "#EF6C00", "#E64A19", "#B71C1C"]

DIR_RANGE = range(1, 81)

ALPHA     = 0

SAVE_DPI  = 300
# ──────────────────────────────────────────────────────────────────────────────


def read_surface_csv(filepath):
    try:
        data = np.genfromtxt(
            filepath,
            delimiter=",",
            skip_header=1,
            usecols=(1, 2, 3, 4, 5),
            invalid_raise=False
        )
        if data.ndim != 2 or data.shape[1] != 5:
            return None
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
    mask_upper = d["y"] >= 0
    mask_lower = d["y"] < 0

    def extract_sort(mask):
        idx = np.argsort(d["x"][mask])
        return {
            "x":     d["x"][mask][idx],
            "cp":    d["cp"][mask][idx],
            "yplus": d["yplus"][mask][idx],
        }

    return extract_sort(mask_upper), extract_sort(mask_lower)


def discover_aerofoils():
    result = []
    for d in sorted(os.listdir(BASE_DIR)):
        m = re.match(r"^(\d{3})_NACA_", d)
        if m and int(m.group(1)) in DIR_RANGE:
            if os.path.isdir(os.path.join(BASE_DIR, d)):
                result.append((d, d.split("_", 1)[1]))
    return result


def surface_path(afoil_dir, re_label):
    return os.path.join(
        BASE_DIR, afoil_dir, RAW_SUBDIR, re_label,
        f"Surface_alpha_{ALPHA}.csv"
    )


# ── PLOT 1: Cp vs x/c at alpha=0, all Re overlaid, one panel per aerofoil ────

def plot_cp_alpha0_all_re(afoil_name, afoil_dir, output_dir):
    """
    Single panel: Cp vs x/c at alpha = 0 for all 6 Re on the same axes.
    Upper surface solid, lower surface dashed.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f9f9f9")
    any_data = False

    for re_label, re_title, color in zip(RE_ORDER, RE_LABELS, RE_COLORS):
        fpath = surface_path(afoil_dir, re_label)
        if not os.path.isfile(fpath):
            continue
        d = read_surface_csv(fpath)
        if d is None:
            continue

        upper, lower = split_surfaces(d)
        if len(upper["x"]) > 2:
            ax.plot(upper["x"], upper["cp"], color=color,
                    linewidth=1.8, label=re_title)
        if len(lower["x"]) > 2:
            ax.plot(lower["x"], lower["cp"], color=color,
                    linewidth=1.2, linestyle="--")
        any_data = True

    if not any_data:
        plt.close(fig)
        return None

    ax.invert_yaxis()
    ax.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("x/c", fontsize=11)
    ax.set_ylabel("$C_p$", fontsize=11)
    ax.set_title(
        f"Pressure Coefficient — {afoil_name.replace('_', ' ')}   "
        f"($\\alpha = 0°$)\n"
        f"Solid = upper surface,  dashed = lower surface",
        fontsize=11, fontweight="bold"
    )
    ax.legend(fontsize=9, loc="lower right", framealpha=0.85,
              title="Reynolds number", title_fontsize=9)
    ax.tick_params(labelsize=9)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "Cp", f"Cp_alpha0_{afoil_name}.png")
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ── PLOT 2: y+ vs x/c at alpha=0, all Re overlaid ────────────────────────────

def plot_yplus_alpha0_all_re(afoil_name, afoil_dir, output_dir):
    """
    Single panel: y+ vs x/c at alpha = 0 for all 6 Re on the same axes.
    Dashed red line at y+ = 1 (k-omega SST target).
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f9f9f9")
    any_data = False

    for re_label, re_title, color in zip(RE_ORDER, RE_LABELS, RE_COLORS):
        fpath = surface_path(afoil_dir, re_label)
        if not os.path.isfile(fpath):
            continue
        d = read_surface_csv(fpath)
        if d is None:
            continue

        idx = np.argsort(d["x"])
        ax.plot(d["x"][idx], d["yplus"][idx], color=color,
                linewidth=1.8, label=re_title)
        any_data = True

    if not any_data:
        plt.close(fig)
        return None

    ax.axhline(1.0, color="red", linewidth=1.4,
               linestyle="--", label="$y^+ = 1$ target")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("x/c", fontsize=11)
    ax.set_ylabel("$y^+$", fontsize=11)
    ax.set_title(
        f"Wall $y^+$ Distribution — {afoil_name.replace('_', ' ')}   "
        f"($\\alpha = 0°$)",
        fontsize=11, fontweight="bold"
    )
    ax.legend(fontsize=9, loc="upper right", framealpha=0.85,
              title="Reynolds number", title_fontsize=9)
    ax.tick_params(labelsize=9)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "Yplus", f"Yplus_alpha0_{afoil_name}.png")
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ── PLOT 3: Master Cp comparison — all aerofoils at alpha=0, one Re ──────────

def plot_cp_master_comparison(aerofoils, output_dir, re_index=3):
    """
    All aerofoils overlaid on a single Cp plot at alpha=0 for one Re.
    Default re_index=3 → Re = 3.0×10⁶ (validation baseline).
    Upper surface only for clarity.
    """
    re_label = RE_ORDER[re_index]
    re_title = RE_LABELS[re_index]

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f9f9f9")

    cmap  = plt.cm.tab20
    count = 0

    for afoil_dir, afoil_name in aerofoils:
        fpath = surface_path(afoil_dir, re_label)
        if not os.path.isfile(fpath):
            continue
        d = read_surface_csv(fpath)
        if d is None:
            continue

        upper, _ = split_surfaces(d)
        if len(upper["x"]) > 2:
            color = cmap(count % 20)
            ax.plot(upper["x"], upper["cp"], color=color,
                    linewidth=1.2, alpha=0.75,
                    label=afoil_name.replace("_", " "))
            count += 1

    if count == 0:
        plt.close(fig)
        return None

    ax.invert_yaxis()
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("x/c", fontsize=11)
    ax.set_ylabel("$C_p$", fontsize=11)
    ax.set_title(
        f"$C_p$ Upper Surface — All Aerofoils   "
        f"($\\alpha = 0°$,  {re_title})",
        fontsize=11, fontweight="bold"
    )
    ax.legend(fontsize=6.5, loc="lower right", framealpha=0.85,
              ncol=3, handlelength=1.2)
    ax.tick_params(labelsize=9)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(
        output_dir, "Cp",
        f"Cp_alpha0_ALL_AEROFOILS_{re_label}.png"
    )
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ── MAIN ───────────────────────────────────────────────────────────────────────

def main():
    for sub in ["Cp", "Yplus"]:
        os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)

    print("=" * 60)
    print("  CFD Surface Plotter — Alpha = 0° Only")
    print("=" * 60)
    print(f"  Base dir   : {BASE_DIR}")
    print(f"  Output dir : {OUTPUT_DIR}")
    print()

    aerofoils = discover_aerofoils()
    if not aerofoils:
        print("ERROR: No aerofoil directories found. Check BASE_DIR.")
        return

    print(f"Found {len(aerofoils)} aerofoil directories.\n")

    for idx, (afoil_dir, afoil_name) in enumerate(aerofoils):
        print(f"[{idx+1:02d}/{len(aerofoils)}] {afoil_name}")

        out = plot_cp_alpha0_all_re(afoil_name, afoil_dir, OUTPUT_DIR)
        print(f"    Cp    → {'saved' if out else 'no data'}")

        out = plot_yplus_alpha0_all_re(afoil_name, afoil_dir, OUTPUT_DIR)
        print(f"    y+    → {'saved' if out else 'no data'}")

    print("\nGenerating master Cp comparison (all aerofoils, Re = 3.0×10⁶)...")
    out = plot_cp_master_comparison(aerofoils, OUTPUT_DIR, re_index=3)
    print(f"  Master Cp → {'saved' if out else 'no data'}")

    print("\n" + "=" * 60)
    print(f"  Done. Figures saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
