# ================================================================
# cruise_analysis_dashboard.py
# Loads from ML_Models_Cruise (train_cruise_models.py output)
# Produces two separate figures:
#   cruise_parity.png
#   cruise_feature_importance.png
# ================================================================

import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def analyze_cruise_models():
    print("=== Generating Cruise XGBoost Analysis Dashboard ===")
    print("    Models: ML_Models_Cruise (cruise regime -5 to +10 deg)")

    data_path  = r"C:\Users\Public\ML_Test_Update\cfd_master_dataset.csv"
    model_dir  = r"C:\Users\Public\ML_Test_Update\ML_Models_Cruise"
    output_dir = r"C:\Users\Public\ML_Test_Update\universal_and_cruise_data"
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    features = ['m', 'p', 't', 'Alpha', 'Re']
    targets  = ['cl', 'cd', 'cm']

    # filter to cruise regime -- must match train_cruise_models.py exactly
    df_cruise = df[
        (df['Alpha'] >= -5.0) & (df['Alpha'] <= 10.0)
    ].copy()

    X = df_cruise[features]
    y = df_cruise[targets]

    # must match train_cruise_models.py split exactly
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"  Cruise records : {len(df_cruise):,}")
    print(f"  Test samples   : {len(X_test):,}\n")

    c_scatter = '#27AE60'
    c_ideal   = '#7F8C8D'
    c_bar     = '#2980B9'

    # ── Parity plots ──────────────────────────────────────────────
    fig1, axes1 = plt.subplots(1, 3, figsize=(18, 6))
    fig1.suptitle(
        r'XGBoost Cruise Surrogate — Parity Plots'
        '\n'
        r'$-5^\circ \leq \alpha \leq +10^\circ$',
        fontsize=16, fontweight='bold', y=1.02, color='#2C3E50'
    )

    # ── Feature importance plots ──────────────────────────────────
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 6))
    fig2.suptitle(
        r'XGBoost Cruise Surrogate — Feature Importance'
        '\n'
        r'$-5^\circ \leq \alpha \leq +10^\circ$',
        fontsize=16, fontweight='bold', y=1.02, color='#2C3E50'
    )

    for idx, target in enumerate(targets):
        print(f"  Analysing {target.upper()}...")

        model_path = os.path.join(
            model_dir, f'xgb_model_cruise_{target}.joblib'
        )
        if not os.path.exists(model_path):
            print(f"  ERROR: Model not found at {model_path}")
            continue

        model = joblib.load(model_path)
        predictions = model.predict(X_test)
        actuals     = y_test[target]

        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        r2   = r2_score(actuals, predictions)
        print(f"    R2 = {r2:.5f}  |  RMSE = {rmse:.5f}")

        # --- Parity plot ---
        ax = axes1[idx]
        min_val = min(actuals.min(), predictions.min())
        max_val = max(actuals.max(), predictions.max())
        buf = (max_val - min_val) * 0.1
        if buf == 0: buf = 0.005
        lim = [min_val - buf, max_val + buf]

        ax.plot(lim, lim, color=c_ideal, linestyle='--',
                linewidth=2, zorder=1)
        ax.scatter(actuals, predictions, color=c_scatter,
                   alpha=0.7, s=40, edgecolors='none', zorder=2)

        textstr = f'$R^2 = {r2:.4f}$\nRMSE = {rmse:.5f}'
        props = dict(boxstyle='square,pad=0.4',
                     facecolor='#F8F9F9', alpha=0.9,
                     edgecolor='#BDC3C7')
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
                fontsize=12, verticalalignment='top',
                bbox=props, color='#333333')
        ax.set_title(f'{target.upper()} Parity',
                     fontsize=14, pad=10, fontweight='bold')
        ax.set_xlabel(f'CFD Actual ${target}$', fontsize=12)
        ax.set_ylabel(f'XGBoost Predicted ${target}$', fontsize=12)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # --- Feature importance ---
        ax2 = axes2[idx]
        importances = model.feature_importances_
        indices     = np.argsort(importances)
        ax2.barh(
            [features[i] for i in indices],
            importances[indices],
            color=c_bar, alpha=0.85
        )
        ax2.set_title(f'{target.upper()} Feature Importance',
                      fontsize=14, pad=10, fontweight='bold')
        ax2.set_xlabel('Relative Importance (F-Score)', fontsize=12)
        ax2.grid(axis='x', linestyle='--', alpha=0.6)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

    fig1.tight_layout()
    fig2.tight_layout()

    parity_path  = os.path.join(output_dir, "cruise_parity.png")
    feature_path = os.path.join(output_dir, "cruise_feature_importance.png")
    fig1.savefig(parity_path,  dpi=300, bbox_inches='tight')
    fig2.savefig(feature_path, dpi=300, bbox_inches='tight')
    print(f"\n  Parity saved to:             {parity_path}")
    print(f"  Feature importance saved to: {feature_path}")
    plt.close('all')

if __name__ == "__main__":
    analyze_cruise_models()