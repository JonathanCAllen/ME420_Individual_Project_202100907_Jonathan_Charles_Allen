# ================================================================
# universal_analysis_dashboard.py
# Loads from ML_Models_Universal (train_universal_models.py output)
# Produces two separate figures:
#   universal_parity.png
#   universal_feature_importance.png
# ================================================================

import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def analyze_universal_models():
    print("=== Generating Universal XGBoost Analysis Dashboard ===")
    print("    Models: ML_Models_Universal (GridSearchCV optimised)")

    data_path  = r"C:\Users\Public\ML_Test_Update\cfd_master_dataset.csv"
    model_dir  = r"C:\Users\Public\ML_Test_Update\ML_Models_Universal"
    output_dir = r"C:\Users\Public\ML_Test_Update\universal_and_cruise_data"
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    features = ['m', 'p', 't', 'Alpha', 'Re']
    targets  = ['cl', 'cd', 'cm']

    X = df[features]
    y = df[targets]

    # must match train_universal_models.py split exactly
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"  Test samples: {len(X_test):,}")
    print(f"  Dataset: full -18 to +18 degrees ({len(df):,} records)\n")

    c_scatter = '#8E44AD'
    c_ideal   = '#7F8C8D'
    c_bar     = '#3498DB'

    # ── Parity plots ──────────────────────────────────────────────
    fig1, axes1 = plt.subplots(1, 3, figsize=(18, 6))
    fig1.suptitle(
        r'XGBoost Universal Surrogate — Parity Plots'
        '\n'
        r'Full Envelope: $-18^\circ \leq \alpha \leq +18^\circ$',
        fontsize=16, fontweight='bold', y=1.02, color='#2C3E50'
    )

    # ── Feature importance plots ──────────────────────────────────
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 6))
    fig2.suptitle(
        r'XGBoost Universal Surrogate — Feature Importance'
        '\n'
        r'Full Envelope: $-18^\circ \leq \alpha \leq +18^\circ$',
        fontsize=16, fontweight='bold', y=1.02, color='#2C3E50'
    )

    for idx, target in enumerate(targets):
        print(f"  Analysing {target.upper()}...")

        model_path = os.path.join(
            model_dir, f'xgb_model_universal_{target}.joblib'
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
        if buf == 0: buf = 0.05
        lim = [min_val - buf, max_val + buf]

        ax.plot(lim, lim, color=c_ideal, linestyle='--',
                linewidth=2, zorder=1)
        ax.scatter(actuals, predictions, color=c_scatter,
                   alpha=0.6, s=30, edgecolors='none', zorder=2)

        textstr = f'$R^2 = {r2:.4f}$\nRMSE = {rmse:.5f}'
        props = dict(boxstyle='square,pad=0.3',
                     facecolor='#F8F9F9', alpha=0.9,
                     edgecolor='none')
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
                fontsize=11, verticalalignment='top',
                bbox=props, color='#333333')
        ax.set_title(f'{target.upper()} Parity',
                     fontsize=14, pad=10, fontweight='bold')
        ax.set_xlabel(f'CFD Actual ${target}$', fontsize=11)
        ax.set_ylabel(f'XGBoost Predicted ${target}$', fontsize=11)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # --- Feature importance ---
        ax2 = axes2[idx]
        importances = model.feature_importances_
        indices     = np.argsort(importances)
        ax2.barh(
            [features[i] for i in indices],
            importances[indices],
            color=c_bar, alpha=0.8
        )
        ax2.set_title(f'{target.upper()} Feature Importance',
                      fontsize=14, pad=10, fontweight='bold')
        ax2.set_xlabel('Relative Importance (F-Score)', fontsize=11)
        ax2.grid(axis='x', linestyle='--', alpha=0.5)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

    fig1.tight_layout()
    fig2.tight_layout()

    parity_path  = os.path.join(output_dir, "universal_parity.png")
    feature_path = os.path.join(output_dir, "universal_feature_importance.png")
    fig1.savefig(parity_path,  dpi=300, bbox_inches='tight')
    fig2.savefig(feature_path, dpi=300, bbox_inches='tight')
    print(f"\n  Parity saved to:             {parity_path}")
    print(f"  Feature importance saved to: {feature_path}")
    plt.close('all')

if __name__ == "__main__":
    analyze_universal_models()