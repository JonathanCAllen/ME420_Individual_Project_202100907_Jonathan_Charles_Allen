# -*- coding: utf-8 -*-
"""
CFD Master Dataset Builder
===========================
Crawls CFD_Symmetric_Test/, reads every Residuals_alpha_*.txt,
and writes cfd_master_dataset.csv with the schema:

    m | p | t | Re | Alpha | cl | cd | cm | y+

This exactly matches the schema already used by:
    ml_symmetric_cfd_test.py
    cfd_surrogate_console.py

Directory layout expected
--------------------------
CFD_Symmetric_Test/
    NNN_NACA_MMPT/           e.g. 003_NACA_0012  -> m=0, p=0, t=12
        03_Raw_Results/
            0.5M/
                Residuals_alpha_-18.txt
                Residuals_alpha_-16.txt
                ...
                Residuals_alpha_18.txt
            1.0M/
            1.5M/
            3.0M/
            4.5M/
            6.0M/

Residuals file column order (confirmed from live files):
    iter | continuity | x-velocity | y-velocity | k | omega
    | cm | cl | cd | y+ | time/iter | remaining

Usage
-----
    cd C:\\Users\\Public\\CFD_Symmetric_Test
    python build_cfd_dataset.py
"""

import os
import re
import sys
import time
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG  --  edit BASE_DIR if the script is run from another location
# ---------------------------------------------------------------------------
BASE_DIR   = r"C:\Users\Public\CFD_Symmetric_Test"
RAW_DIR    = "03_Raw_Results"
OUTPUT_CSV = os.path.join(BASE_DIR, "cfd_master_dataset.csv")

RE_MAP = {          # folder name -> numeric Reynolds number
    "0.5M": 500_000,
    "1.0M": 1_000_000,
    "1.5M": 1_500_000,
    "3.0M": 3_000_000,
    "4.5M": 4_500_000,
    "6.0M": 6_000_000,
}

ALPHAS = [-18,-16,-14,-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,14,16,18]


# ---------------------------------------------------------------------------
# NACA 4-DIGIT DECODER
# e.g.  "003_NACA_0012"  ->  m=0, p=0, t=12
#       "017_NACA_2412"  ->  m=2, p=4, t=12
#       "055_NACA_4215"  ->  m=4, p=2, t=15
# ---------------------------------------------------------------------------

def decode_naca(dirname):
    """Return (m, p, t) ints from a directory name, or None if no match."""
    match = re.search(r"NACA_(\d)(\d)(\d{2})$", dirname, re.IGNORECASE)
    if not match:
        return None
    m = int(match.group(1))
    p = int(match.group(2))
    t = int(match.group(3))
    return m, p, t


# ---------------------------------------------------------------------------
# RESIDUAL FILE PARSER
# Reads the Fluent TUI transcript and returns final-iteration values.
#
# Two column formats exist across the aerofoil set depending on Fluent version:
#   Format A:  iter cont x-vel y-vel k omega  cm    cl    cd    y+
#   Format B:  iter cont x-vel y-vel k omega  y+    cm    cl    cd
#
# Format is auto-detected from the header line in each file so the
# correct columns are always extracted regardless of which format was used.
# ---------------------------------------------------------------------------

_ROW = re.compile(
    r"^\s{1,6}(\d+)"              # iter
    r"\s+([\d.eE+\-]+)"           # continuity
    r"\s+([\d.eE+\-]+)"           # x-velocity
    r"\s+([\d.eE+\-]+)"           # y-velocity
    r"\s+([\d.eE+\-]+)"           # k
    r"\s+([\d.eE+\-]+)"           # omega
    r"\s+([+-]?[\d.eE+\-]+)"      # col7
    r"\s+([+-]?[\d.eE+\-]+)"      # col8
    r"\s+([+-]?[\d.eE+\-]+)"      # col9
    r"\s+([\d.eE+\-]+)"           # col10
)

_HEADER_RE = re.compile(r"iter\s+continuity", re.IGNORECASE)


def _detect_format(header_line):
    """
    Detect column order from a Fluent header line.
    Returns 'B' if y+ appears before cm (Format B), else 'A'.
    """
    cols = header_line.lower().split()
    try:
        yp_pos = next(i for i, c in enumerate(cols) if "y+" in c)
        cm_pos = next(i for i, c in enumerate(cols) if c == "cm")
        if yp_pos < cm_pos:
            return "B"   # y+ before cm
    except StopIteration:
        pass
    return "A"            # default: cm cl cd y+


def parse_last_iteration(filepath):
    """
    Return (cl, cd, cm, yplus) from the final data row.
    Auto-detects column format from the header line.

    Format A  (col7=cm, col8=cl, col9=cd, col10=y+)
    Format B  (col7=y+, col8=cm, col9=cl, col10=cd)
    """
    fmt  = "A"
    last = None
    try:
        with open(filepath, "r", errors="ignore") as fh:
            for line in fh:
                if _HEADER_RE.search(line):
                    fmt = _detect_format(line)
                    continue
                m = _ROW.match(line)
                if m:
                    try:
                        c7  = float(m.group(7))
                        c8  = float(m.group(8))
                        c9  = float(m.group(9))
                        c10 = float(m.group(10))
                        if fmt == "A":
                            # cm cl cd y+
                            last = (c8, c9, c7, c10)
                        else:
                            # y+ cm cl cd
                            last = (c9, c10, c8, c7)
                    except ValueError:
                        pass
    except OSError:
        return None
    return last


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def build():
    t0 = time.time()

    # ---- discover aerofoil directories ------------------------------------
    aerofoils = []
    for name in sorted(os.listdir(BASE_DIR)):
        full = os.path.join(BASE_DIR, name)
        if not os.path.isdir(full):
            continue
        decoded = decode_naca(name)
        if decoded is None:
            continue
        aerofoils.append((name, decoded))

    if not aerofoils:
        sys.exit(
            "ERROR: No NACA directories found.\n"
            "Check BASE_DIR = {}\n".format(BASE_DIR))

    total = len(aerofoils) * len(RE_MAP) * len(ALPHAS)

    print("=" * 65)
    print("  CFD Master Dataset Builder")
    print("=" * 65)
    print("  Base dir   : {}".format(BASE_DIR))
    print("  Aerofoils  : {:,}".format(len(aerofoils)))
    print("  Re values  : {}".format(", ".join(RE_MAP.keys())))
    print("  Angles     : {} to {}  ({} per Re)".format(
        ALPHAS[0], ALPHAS[-1], len(ALPHAS)))
    print("  Max files  : {:,}".format(total))
    print()

    rows    = []   # list of dicts -- one per successful parse
    n_miss  = 0   # file not present
    n_fail  = 0   # file present but unparseable / implausible

    for idx, (dir_name, (m, p, t)) in enumerate(aerofoils, 1):

        raw_path = os.path.join(BASE_DIR, dir_name, RAW_DIR)
        if not os.path.isdir(raw_path):
            n_miss += len(RE_MAP) * len(ALPHAS)
            continue

        for re_label, re_val in RE_MAP.items():

            re_path = os.path.join(raw_path, re_label)
            if not os.path.isdir(re_path):
                n_miss += len(ALPHAS)
                continue

            for alpha in ALPHAS:

                fpath = os.path.join(
                    re_path, "Residuals_alpha_{}.txt".format(alpha))

                if not os.path.isfile(fpath):
                    n_miss += 1
                    continue

                result = parse_last_iteration(fpath)

                if result is None:
                    n_fail += 1
                    continue

                cl, cd, cm, yplus = result

                # Basic plausibility gate -- reject clearly bad parses
                if abs(cl) > 4.0 or cd < 0 or cd > 2.0 or yplus < 0:
                    n_fail += 1
                    continue

                rows.append({
                    "m":     m,
                    "p":     p,
                    "t":     t,
                    "Re":    re_val,
                    "Alpha": alpha,
                    "cl":    round(cl,    6),
                    "cd":    round(cd,    6),
                    "cm":    round(cm,    6),
                    "y+":    round(yplus, 6),
                })

        # Progress bar every 10 aerofoils
        if idx % 10 == 0 or idx == len(aerofoils):
            pct = 100.0 * idx / len(aerofoils)
            print("  [{:02d}/{:02d}] {:5.1f}%   records so far: {:,}".format(
                idx, len(aerofoils), pct, len(rows)))

    # ---- build and save dataframe -----------------------------------------
    if not rows:
        sys.exit("\nERROR: No records extracted. "
                 "Check file structure and column format.")

    df = pd.DataFrame(rows, columns=["m","p","t","Re","Alpha",
                                     "cl","cd","cm","y+"])

    # Sort to match the existing CSV row order
    df = df.sort_values(["m","p","t","Re","Alpha"]).reset_index(drop=True)

    df.to_csv(OUTPUT_CSV, index=False)

    elapsed = time.time() - t0

    # ---- summary -----------------------------------------------------------
    print()
    print("=" * 65)
    print("  COMPLETE")
    print("=" * 65)
    print("  Output CSV     : {}".format(OUTPUT_CSV))
    print("  Rows written   : {:,}".format(len(df)))
    print("  Missing files  : {:,}".format(n_miss))
    print("  Failed parses  : {:,}".format(n_fail))
    print("  Time elapsed   : {:.1f} s".format(elapsed))
    print()
    print("  Aerofoils in CSV : {:,}".format(
        df.groupby(["m","p","t"]).ngroups))
    print("  Re values found  : {}".format(
        ", ".join(str(int(r)) for r in sorted(df["Re"].unique()))))
    print("  Alpha range      : {} to {}".format(
        int(df["Alpha"].min()), int(df["Alpha"].max())))
    print()

    # Per-Re record count -- quick sanity check
    print("  Records per Reynolds number:")
    for re_val in sorted(df["Re"].unique()):
        n = (df["Re"] == re_val).sum()
        print("    Re = {:>9,}  ->  {:,} records".format(int(re_val), n))
    print("=" * 65)


if __name__ == "__main__":
    build()
