# -*- coding: utf-8 -*-
"""
Cm vs alpha Validation  --  NACA 0012, 2412, 4412
CFD (k-omega SST) vs XFOIL panel method only.
CFD Cm negated to match standard aerodynamic sign convention.
"""

import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR   = r"C:\Users\Public\CFD_Symmetric_Test"
DATA_CSV   = os.path.join(BASE_DIR, "cfd_master_dataset.csv")
XFOIL_CSV  = r"C:\Users\Public\XFOIL_Test\xfoil_master_dataset.csv"
OUTPUT_DIR = os.path.join(BASE_DIR, "Validation_Plots")
SAVE_DPI   = 300

plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.sans-serif":  ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm":      "Arial",
    "mathtext.it":      "Arial:italic",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.titleweight": "bold",
    "axes.titlepad":    12,
    "axes.labelsize":   11,
    "axes.linewidth":   1.2,
    "axes.edgecolor":   "#E5E5E5",
    "axes.facecolor":   "white",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.color":       "#F0F0F0",
    "grid.linewidth":   0.8,
    "axes.axisbelow":   True,
    "xtick.direction":  "out",
    "ytick.direction":  "out",
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "legend.fontsize":  9,
    "legend.framealpha":0.95,
    "legend.edgecolor": "#DDDDDD",
    "legend.fancybox":  False,
    "figure.facecolor": "white",
    "savefig.facecolor":"white",
    "savefig.bbox":     "tight",
    "savefig.dpi":      300,
})

# Colour per Reynolds number -- shared between CFD and XFOIL
RE_COLORS = {
    3_000_000: "#377EB8",
    6_000_000: "#A65628",
}

# Legend placement per aerofoil:
# 0012: Cm antisymmetric about zero -> upper left is free at low alpha
# 2412: Cm negative throughout -> upper right is free
# 4412: Cm negative throughout -> upper right is free
LEGEND_LOC = {
    "NACA_0012": ("upper left",  (1.03, 1.0)),
    "NACA_2412": ("upper left",  (1.03, 1.0)),
    "NACA_4412": ("upper left",  (1.03, 1.0)),
}


def load_cfd():
    df = pd.read_csv(DATA_CSV)
    df.columns = [c.strip() for c in df.columns]
    if "alpha" in df.columns and "Alpha" not in df.columns:
        df.rename(columns={"alpha": "Alpha"}, inplace=True)
    df["naca"] = df.apply(lambda r: "NACA_{:01d}{:01d}{:02d}".format(
        int(r["m"]), int(r["p"]), int(r["t"])), axis=1)
    df["cm"] = -df["cm"]   # negate to match standard sign convention
    print("  CFD: {:,} records".format(len(df)))
    return df


def load_xfoil():
    if not os.path.exists(XFOIL_CSV):
        print("  WARNING: XFOIL CSV not found")
        return None
    df = pd.read_csv(XFOIL_CSV, sep=None, engine="python")
    df.columns = [c.strip().lower() for c in df.columns]
    df["aerofoil"] = (df["aerofoil"].str.strip().str.upper()
        .apply(lambda x: x if x.startswith("NACA_")
               else "NACA_" + x.replace("NACA", "").strip()))
    print("  XFOIL: {:,} records".format(len(df)))
    return df


def get_cfd(df, naca, re_val):
    return (df[(df["naca"] == naca) &
               (df["Re"].between(re_val - 200_000, re_val + 200_000)) &
               (df["Alpha"].between(-14, 14))]
            .sort_values("Alpha"))


def get_xfoil(df, naca, re_val):
    if df is None:
        return pd.DataFrame()
    return (df[(df["aerofoil"] == naca) &
               (df["reynolds"].between(re_val - 200_000, re_val + 200_000)) &
               (df["alpha"].between(-14, 14))]
            .sort_values("alpha"))


def plot_cm(df_cfd, df_xfoil, naca, outfile):
    foil_label = naca.replace("NACA_", "NACA ")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    fig.subplots_adjust(left=0.10, right=0.72, top=0.88, bottom=0.11)
    handles, labels = [], []

    for re_val, re_lbl in [
        (3_000_000, r"$Re = 3.0 \times 10^6$"),
        (6_000_000, r"$Re = 6.0 \times 10^6$"),
    ]:
        color = RE_COLORS[re_val]

        # CFD -- solid line
        sub = get_cfd(df_cfd, naca, re_val)
        if not sub.empty:
            line, = ax.plot(sub["Alpha"], sub["cm"],
                            color=color, linewidth=2.2,
                            linestyle="-", alpha=0.90, zorder=4)
            handles.append(line)
            labels.append("{} [CFD]".format(re_lbl))

        # XFOIL -- dotted line, same colour
        xsub = get_xfoil(df_xfoil, naca, re_val)
        if not xsub.empty:
            line, = ax.plot(xsub["alpha"], xsub["cm"],
                            color=color, linewidth=1.8,
                            linestyle=":", alpha=0.85, zorder=3)
            handles.append(line)
            labels.append("{} [XFOIL]".format(re_lbl))

    ax.axhline(0, color="#DDDDDD", linewidth=0.9, zorder=1)
    ax.axvline(0, color="#DDDDDD", linewidth=0.9, zorder=1)
    ax.set_xlim(-13, 13)
    ax.set_xticks([-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12])
    ax.set_xlabel(r"Angle of Attack  $\alpha$  (deg)", fontsize=11, labelpad=6)
    ax.set_ylabel(r"Pitching Moment Coefficient  $C_m$", fontsize=11, labelpad=6)
    ax.set_title(
        r"$C_m$ vs $\alpha$  —  {}"
        "\nSolid = CFD  |  Dotted = XFOIL  |  "
        r"Moment ref: $x/c = 0.25$".format(foil_label),
        fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(labelsize=10)

    loc, bbox = LEGEND_LOC[naca]
    ax.legend(handles, labels,
              loc=loc, bbox_to_anchor=bbox,
              borderaxespad=0, fontsize=9,
              frameon=True, framealpha=0.95,
              edgecolor="#DDDDDD",
              handlelength=2.2, handletextpad=0.7,
              labelspacing=0.65)

    out = os.path.join(OUTPUT_DIR, outfile)
    fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  Saved: {}".format(outfile))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 65)
    print("  Cm vs alpha  --  CFD vs XFOIL")
    print("=" * 65)

    df_cfd   = load_cfd()
    df_xfoil = load_xfoil()
    print()

    for naca, outfile in [
        ("NACA_0012", "Val_Cm_alpha_NACA0012.png"),
        ("NACA_2412", "Val_Cm_alpha_NACA2412.png"),
        ("NACA_4412", "Val_Cm_alpha_NACA4412.png"),
    ]:
        if naca not in df_cfd["naca"].unique():
            print("  SKIP: {}".format(naca))
            continue
        print("Processing {} ...".format(naca))
        plot_cm(df_cfd, df_xfoil, naca, outfile)

    print()
    print("  Done. Saved to: {}".format(OUTPUT_DIR))
    print("=" * 65)


if __name__ == "__main__":
    main()
