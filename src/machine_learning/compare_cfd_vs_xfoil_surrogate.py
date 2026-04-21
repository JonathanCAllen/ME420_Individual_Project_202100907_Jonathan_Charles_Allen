# -*- coding: utf-8 -*-
"""
CFD vs XFOIL Surrogate Comparison -- Against Abbott (1959)
===========================================================
Plots both the CFD cruise surrogate and the XFOIL surrogate
against Abbott & von Doenhoff (1959) experimental data for
NACA 2412 and NACA 4412 at Re = 3.0e6 and Re = 6.0e6.

This figure demonstrates:
  - CFD surrogate systematically overpredicts Cd (fully turbulent)
  - XFOIL surrogate sits close to Abbott free-transition data
  - Both surrogates agree well on Cl (transition-insensitive)
  - Together they bracket the physical drag range

Output:
    surrogate_comparison_NACA2412.png
    surrogate_comparison_NACA4412.png

Usage:
    python compare_cfd_vs_xfoil_surrogate.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import r2_score, mean_absolute_error

# =============================================================================
# PATHS
# =============================================================================
CFD_MODEL_DIR   = r"C:\Users\Public\ML_Test_Update\ML_Models_Cruise"
XFOIL_MODEL_DIR = r"C:\Users\Public\ML_Test_Update\ML_Models_XFOIL"
SAVE_DIR        = r"C:\Users\Public\ML_Test_Update"
SAVE_DPI        = 300

# =============================================================================
# PLOT STYLE
# =============================================================================
plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset":  "custom",
    "mathtext.rm":       "Arial",
    "mathtext.it":       "Arial:italic",
    "font.size":         11,
    "axes.titlesize":    12,
    "axes.titleweight":  "bold",
    "axes.titlepad":     8,
    "axes.labelsize":    11,
    "axes.linewidth":    1.2,
    "axes.edgecolor":    "#E5E5E5",
    "axes.facecolor":    "white",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.color":        "#F0F0F0",
    "grid.linewidth":    0.8,
    "axes.axisbelow":    True,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   9,
    "legend.framealpha": 0.95,
    "legend.edgecolor":  "#DDDDDD",
    "figure.facecolor":  "white",
    "savefig.facecolor": "white",
    "savefig.bbox":      "tight",
    "savefig.dpi":       300,
})

# colours
C_ABBOTT = "#2C3E50"   # dark navy  -- experimental markers
C_CFD    = "#E74C3C"   # red        -- CFD surrogate
C_XFOIL  = "#2980B9"   # blue       -- XFOIL surrogate

# Re line styles
LS_3M = "-"
LS_6M = "--"

# =============================================================================
# ABBOTT EXPERIMENTAL DATA
# Abbott & von Doenhoff (1959) -- free transition
# Filtered to cruise regime: alpha = -4 to +10 deg
# =============================================================================
ABBOTT = {
    "NACA_2412": {
        "m": 2, "p": 4, "t": 12,
        "label": "NACA 2412",
        3_000_000: {
            "alpha": [-4, -2,  0,  2,  4,  6,  8, 10],
            "cl":    [-0.205, 0.050, 0.260, 0.490,
                       0.725, 0.940, 1.125, 1.285],
            "cd":    [ 0.0072, 0.0060, 0.0058, 0.0060,
                       0.0070, 0.0090, 0.0116, 0.0158],
        },
        6_000_000: {
            "alpha": [-4, -2,  0,  2,  4,  6,  8, 10],
            "cl":    [-0.205, 0.050, 0.260, 0.490,
                       0.725, 0.940, 1.125, 1.285],
            "cd":    [ 0.0061, 0.0052, 0.0050, 0.0052,
                       0.0061, 0.0076, 0.0098, 0.0130],
        },
    },
    "NACA_4412": {
        "m": 4, "p": 4, "t": 12,
        "label": "NACA 4412",
        3_000_000: {
            "alpha": [-4, -2,  0,  2,  4,  6,  8, 10],
            "cl":    [ 0.030, 0.270, 0.510, 0.740,
                       0.970, 1.180, 1.360, 1.520],
            "cd":    [ 0.0085, 0.0068, 0.0060, 0.0062,
                       0.0072, 0.0090, 0.0116, 0.0160],
        },
        6_000_000: {
            "alpha": [-4, -2,  0,  2,  4,  6,  8, 10],
            "cl":    [ 0.030, 0.270, 0.510, 0.740,
                       0.970, 1.180, 1.360, 1.520],
            "cd":    [ 0.0072, 0.0058, 0.0052, 0.0054,
                       0.0064, 0.0080, 0.0104, 0.0140],
        },
    },
}

# =============================================================================
# LOAD MODELS
# =============================================================================

def load_models():
    cfd, xfoil = {}, {}
    for tgt in ["cl", "cd"]:
        cfd[tgt] = joblib.load(
            os.path.join(CFD_MODEL_DIR,
                         f"xgb_model_cruise_{tgt}.joblib"))
        xfoil[tgt] = joblib.load(
            os.path.join(XFOIL_MODEL_DIR,
                         f"xgb_model_xfoil_{tgt}.joblib"))
    print("  CFD and XFOIL cruise models loaded.")
    return cfd, xfoil


# =============================================================================
# BUILD PREDICTION DATAFRAME
# =============================================================================

def make_input_cfd(m, p, t, re_val, alphas):
    """CFD cruise models expect Alpha before Re."""
    return pd.DataFrame({
        "m": m, "p": p, "t": t,
        "Alpha": alphas,
        "Re": re_val,
    })

def make_input_xfoil(m, p, t, re_val, alphas):
    """XFOIL models expect lowercase reynolds and alpha."""
    return pd.DataFrame({
        "m": m, "p": p, "t": t,
        "reynolds": re_val,
        "alpha": alphas
    })


# =============================================================================
# PLOT ONE PROFILE
# =============================================================================

def plot_profile(cfd_models, xfoil_models, naca_key):
    data  = ABBOTT[naca_key]
    m, p, t = data["m"], data["p"], data["t"]
    label   = data["label"]
    naca_id = f"NACA{m}{p}{t}"

    alpha_fine = np.arange(-5.0, 10.5, 1.0)
    re_vals    = [3_000_000, 6_000_000]
    re_labels  = [r"$Re = 3.0 \times 10^6$",
                  r"$Re = 6.0 \times 10^6$"]
    re_ls      = [LS_3M, LS_6M]
    re_markers = ["o", "s"]

    targets    = ["cl", "cd"]
    ylabels    = ["$C_l$", "$C_d$"]
    col_titles = ["Lift Coefficient $C_l$",
                  "Drag Coefficient $C_d$"]

    # stats box positions
    box_pos = [
        (0.97, 0.04, "right", "bottom"),  # Cl
        (0.04, 0.96, "left",  "top"),     # Cd
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"CFD Surrogate vs XFOIL Surrogate vs Abbott (1959): {label}\n"
        f"Markers: Abbott free-transition experiment  |  "
        f"Lines: surrogate predictions",
        fontsize=13, fontweight="bold", y=1.02
    )

    print(f"\n  {'=' * 60}")
    print(f"  {label}")
    print(f"  {'=' * 60}")

    for col, tgt in enumerate(targets):
        ax = axes[col]

        all_exp_cfd, all_pred_cfd     = [], []
        all_exp_xfoil, all_pred_xfoil = [], []

        for re_val, re_lbl, ls, mk in zip(
                re_vals, re_labels, re_ls, re_markers):

            entry = data.get(re_val)
            if entry is None:
                continue

            alphas_exp = np.array(entry["alpha"])
            exp_vals   = np.array(entry[tgt])

            # surrogate predictions at fine alpha for smooth curves
            cfd_fine   = cfd_models[tgt].predict(
                make_input_cfd(m, p, t, re_val, alpha_fine))
            xfoil_fine = xfoil_models[tgt].predict(
                make_input_xfoil(m, p, t, re_val, alpha_fine))

            # surrogate predictions at experimental alpha for metrics
            cfd_pts    = cfd_models[tgt].predict(
                make_input_cfd(m, p, t, re_val, alphas_exp))
            xfoil_pts  = xfoil_models[tgt].predict(
                make_input_xfoil(m, p, t, re_val, alphas_exp))

            # Abbott experimental markers
            ax.scatter(alphas_exp, exp_vals,
                       color=C_ABBOTT, s=55,
                       marker=mk,
                       edgecolors="white", linewidths=0.6,
                       zorder=10,
                       label=f"Abbott (1959) {re_lbl}"
                             if col == 0 else "_nolegend_")

            # CFD surrogate line
            lbl_cfd = (f"CFD surrogate {re_lbl}"
                       if col == 0 else "_nolegend_")
            ax.plot(alpha_fine, cfd_fine,
                    color=C_CFD, linewidth=2.0,
                    linestyle=ls, alpha=0.85,
                    zorder=8, label=lbl_cfd)

            # XFOIL surrogate line
            lbl_xfoil = (f"XFOIL surrogate {re_lbl}"
                         if col == 0 else "_nolegend_")
            ax.plot(alpha_fine, xfoil_fine,
                    color=C_XFOIL, linewidth=2.0,
                    linestyle=ls, alpha=0.85,
                    zorder=9, label=lbl_xfoil)

            all_exp_cfd.extend(exp_vals.tolist())
            all_pred_cfd.extend(cfd_pts.tolist())
            all_exp_xfoil.extend(exp_vals.tolist())
            all_pred_xfoil.extend(xfoil_pts.tolist())

        # stats box
        if all_exp_cfd:
            r2_cfd    = r2_score(all_exp_cfd,   all_pred_cfd)
            mae_cfd   = mean_absolute_error(all_exp_cfd,   all_pred_cfd)
            r2_xfoil  = r2_score(all_exp_xfoil, all_pred_xfoil)
            mae_xfoil = mean_absolute_error(all_exp_xfoil, all_pred_xfoil)

            print(f"  {tgt.upper()} -- CFD:   R2={r2_cfd:.4f}  "
                  f"MAE={mae_cfd:.5f}")
            print(f"  {tgt.upper()} -- XFOIL: R2={r2_xfoil:.4f}  "
                  f"MAE={mae_xfoil:.5f}")

            # for Cd, don't show R2 if CFD is negative
            cfd_r2_str = f"$R^2 = {r2_cfd:.4f}$"

            textstr = (
                f"CFD surrogate vs Abbott\n"
                f"  {cfd_r2_str}\n"
                f"  MAE $= {mae_cfd:.5f}$\n\n"
                f"XFOIL surrogate vs Abbott\n"
                f"  $R^2 = {r2_xfoil:.4f}$\n"
                f"  MAE $= {mae_xfoil:.5f}$"
            )
            bx, by, bha, bva = box_pos[col]
            props = dict(boxstyle="square,pad=0.40",
                         facecolor="white", alpha=0.92,
                         edgecolor="#BDC3C7", linewidth=0.8)
            ax.text(bx, by, textstr,
                    transform=ax.transAxes,
                    fontsize=8.5,
                    horizontalalignment=bha,
                    verticalalignment=bva,
                    bbox=props, color="#333333", zorder=20)

        ax.set_title(col_titles[col], fontsize=12,
                     fontweight="bold", pad=8)
        ax.set_xlabel(
            r"Angle of Attack $\alpha$ ($^\circ$)",
            fontsize=11)
        ax.set_ylabel(ylabels[col], fontsize=11)
        ax.set_xlim(-5.5, 10.5)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.margins(y=0.12)

        if col == 0:
            ax.legend(fontsize=8.5, loc="upper left",
                      handlelength=2.0, labelspacing=0.5)

    plt.tight_layout()
    save_path = os.path.join(
        SAVE_DIR, f"surrogate_comparison_{naca_id}.png")
    plt.savefig(save_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved: {save_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 65)
    print("  CFD vs XFOIL Surrogate Comparison -- Abbott (1959)")
    print("=" * 65)

    cfd_models, xfoil_models = load_models()

    for naca_key in ["NACA_2412", "NACA_4412"]:
        plot_profile(cfd_models, xfoil_models, naca_key)

    print("\n" + "=" * 65)
    print(f"  Done. Saved to: {SAVE_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
