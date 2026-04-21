# -*- coding: utf-8 -*-
"""
XGBoost XFOIL Surrogate Training -- Cruise Regime
===================================================
Trains three separate XGBoost models (Cl, Cd, Cm) on XFOIL panel
method data for the cruise regime (alpha = -5 to +10 deg).

XFOIL uses natural transition (e^n method) so Cd predictions will
be substantially lower than the CFD surrogate -- closer to
free-transition experimental data (Abbott 1959).

This is a complementary surrogate to the CFD-based cruise models.
The two surrogates together allow a designer to assess sensitivity
of drag predictions to the transition assumption.

Output models saved to: ML_Models_XFOIL/
    xgb_model_xfoil_cl.joblib
    xgb_model_xfoil_cd.joblib
    xgb_model_xfoil_cm.joblib

Usage:
    python train_xfoil_surrogate.py
"""

import os
import re
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

# =============================================================================
# PATHS
# =============================================================================
XFOIL_CSV  = r"C:\Users\Public\ML_Test_Update\xfoil_master_dataset.csv"
MODEL_DIR  = r"C:\Users\Public\ML_Test_Update\ML_Models_XFOIL"
ALPHA_MIN  = -5.0
ALPHA_MAX  = 10.0

# same hyperparameters as the CFD cruise surrogate for fair comparison
PARAMS = {
    "cl": dict(n_estimators=1000, learning_rate=0.05,
               max_depth=5, subsample=0.8,
               colsample_bytree=0.8, random_state=42),
    "cd": dict(n_estimators=1000, learning_rate=0.05,
               max_depth=5, subsample=0.8,
               colsample_bytree=0.8, random_state=42),
    "cm": dict(n_estimators=1000, learning_rate=0.05,
               max_depth=5, subsample=0.8,
               colsample_bytree=0.8, random_state=42),
}


# =============================================================================
# PARSE NACA PARAMETERS FROM AEROFOIL STRING
# e.g. "NACA_2412" -> m=2, p=4, t=12
# =============================================================================

def parse_naca(aerofoil_str):
    """Extract m, p, t from NACA_XXXX string."""
    digits = re.sub(r'[^0-9]', '', aerofoil_str)
    if len(digits) == 4:
        m = int(digits[0])
        p = int(digits[1])
        t = int(digits[2:4])
        return m, p, t
    return None, None, None


# =============================================================================
# LOAD AND PREPARE DATA
# =============================================================================

def load_data():
    print("Loading XFOIL dataset...")
    df = pd.read_csv(XFOIL_CSV, sep=None, engine="python")
    df.columns = [c.strip() for c in df.columns]

    print(f"  Raw records: {len(df):,}")

    # parse geometric parameters from aerofoil string
    parsed = df["aerofoil"].apply(parse_naca)
    df["m"] = parsed.apply(lambda x: x[0])
    df["p"] = parsed.apply(lambda x: x[1])
    df["t"] = parsed.apply(lambda x: x[2])

    # drop any rows where parsing failed
    df = df.dropna(subset=["m", "p", "t"])
    df[["m", "p", "t"]] = df[["m", "p", "t"]].astype(int)

    # filter to cruise regime
    df = df[
        (df["alpha"] >= ALPHA_MIN) &
        (df["alpha"] <= ALPHA_MAX)
    ].copy()

    print(f"  After cruise filter ({ALPHA_MIN} to {ALPHA_MAX} deg): "
          f"{len(df):,} records")
    print(f"  Aerofoils: {df['aerofoil'].nunique()}")
    print(f"  Reynolds numbers: {sorted(df['reynolds'].unique())}")
    print(f"  Alpha range: {df['alpha'].min()} to {df['alpha'].max()}")

    return df


# =============================================================================
# TRAIN AND EVALUATE ONE TARGET
# =============================================================================

def train_target(df, target, params):
    print(f"\n  --- {target.upper()} ---")

    features = ["m", "p", "t", "reynolds", "alpha"]
    X = df[features].values
    y = df[target].values

    # remove any NaN rows
    mask = np.isfinite(y)
    X, y = X[mask], y[mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    model = XGBRegressor(**params, verbosity=0)
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)

    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)

    r2_train  = r2_score(y_train, y_pred_train)
    r2_test   = r2_score(y_test,  y_pred_test)
    mae_test  = mean_absolute_error(y_test, y_pred_test)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
    penalty   = abs(r2_train - r2_test)

    flag = ""
    if penalty > 0.15:
        flag = "  *** WARNING: possible overfitting"
    elif penalty > 0.08:
        flag = "  *** ACCEPTABLE"
    else:
        flag = "  *** EXCELLENT"

    print(f"  Train R2:  {r2_train:.4f}")
    print(f"  Test  R2:  {r2_test:.4f}")
    print(f"  Penalty:   {penalty:.4f}{flag}")
    print(f"  MAE:       {mae_test:.5f}")
    print(f"  RMSE:      {rmse_test:.5f}")

    return model


# =============================================================================
# MAIN
# =============================================================================

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 65)
    print("  XGBoost XFOIL Surrogate Training -- Cruise Regime")
    print("  Natural transition (XFOIL e^n method)")
    print("=" * 65)

    df = load_data()

    print("\nTraining models...")

    for target in ["cl", "cd", "cm"]:
        model = train_target(df, target, PARAMS[target])

        save_path = os.path.join(MODEL_DIR,
                                 f"xgb_model_xfoil_{target}.joblib")
        joblib.dump(model, save_path)
        print(f"  Saved: {save_path}")

    print("\n" + "=" * 65)
    print("  All XFOIL surrogate models saved to:")
    print(f"  {MODEL_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
