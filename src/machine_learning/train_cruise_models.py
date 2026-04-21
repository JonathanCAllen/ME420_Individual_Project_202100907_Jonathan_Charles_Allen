import os
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def train_cruise_models():
    print("=================================================================")
    print("  PATH A: XGBoost Cruise Models (-5 to +10 deg)")
    print("=================================================================")

    data_path = r"C:\Users\Public\ML_Test_Update\cfd_master_dataset.csv"
    cruise_dir = r"C:\Users\Public\ML_Test_Update\ML_Models_Cruise"
    os.makedirs(cruise_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    features = ['m', 'p', 't', 'Alpha', 'Re']
    targets  = ['cl', 'cd', 'cm']

    # --- Filter to cruise regime ---
    df_cruise = df[(df['Alpha'] >= -5.0) & (df['Alpha'] <= 10.0)].copy()

    X = df_cruise[features]
    y = df_cruise[targets]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"\n  Full dataset records : {len(df):,}")
    print(f"  Cruise regime records: {len(df_cruise):,}")
    print(f"  Training samples     : {len(X_train):,}")
    print(f"  Test samples         : {len(X_test):,}")
    print(f"  Features             : {features}\n")

    xgb_params = {
        'objective':     'reg:squarederror',
        'n_estimators':  1000,
        'learning_rate': 0.05,
        'max_depth':     5,
        'random_state':  42
    }

    print("  XGBoost hyperparameters (from universal grid search):")
    for k, v in xgb_params.items():
        if k != 'objective':
            print(f"    {k}: {v}")
    print()

    # ----------------------------------------------------------------
    # Per-target training + overfitting check
    # ----------------------------------------------------------------
    results = {}

    for target in targets:
        print(f"{'=' * 65}")
        print(f"  Training: {target.upper()}")
        print(f"{'=' * 65}")

        model = xgb.XGBRegressor(**xgb_params)
        model.fit(X_train, y_train[target], verbose=False)

        # --- Test set performance ---
        test_preds = model.predict(X_test)
        test_r2    = r2_score(y_test[target], test_preds)
        test_rmse  = np.sqrt(mean_squared_error(y_test[target], test_preds))
        test_mae   = mean_absolute_error(y_test[target], test_preds)

        # --- Training set performance (overfitting check) ---
        train_preds = model.predict(X_train)
        train_r2    = r2_score(y_train[target], train_preds)
        train_rmse  = np.sqrt(mean_squared_error(y_train[target], train_preds))

        # --- Overfitting penalty ---
        penalty = train_r2 - test_r2

        print(f"\n  {'Metric':<20} {'Train':>10} {'Test':>10}")
        print(f"  {'-' * 42}")
        print(f"  {'R2':<20} {train_r2:>10.5f} {test_r2:>10.5f}")
        print(f"  {'RMSE':<20} {train_rmse:>10.5f} {test_rmse:>10.5f}")
        print(f"  {'MAE':<20} {'---':>10} {test_mae:>10.5f}")
        print()

        if penalty < 0.02:
            flag = "EXCELLENT — negligible overfitting"
        elif penalty < 0.05:
            flag = "GOOD — minor overfitting"
        elif penalty < 0.10:
            flag = "ACCEPTABLE — moderate overfitting"
        else:
            flag = "WARNING — significant overfitting"

        print(f"  Overfitting penalty  : {penalty:.5f}  [{flag}]")

        results[target] = {
            'train_r2':  train_r2,
            'test_r2':   test_r2,
            'test_rmse': test_rmse,
            'test_mae':  test_mae,
            'penalty':   penalty,
        }

        # Save model
        save_path = os.path.join(
            cruise_dir, f'xgb_model_cruise_{target}.joblib'
        )
        joblib.dump(model, save_path)
        print(f"\n  Model saved → {save_path}")

    # ----------------------------------------------------------------
    # Summary table
    # ----------------------------------------------------------------
    print(f"\n{'=' * 65}")
    print("  SUMMARY — Cruise XGBoost Models")
    print(f"  Regime: -5° ≤ α ≤ +10°")
    print(f"{'=' * 65}")
    print(f"  {'Target':<8} {'Train R2':>10} {'Test R2':>10} "
          f"{'Penalty':>10} {'Test RMSE':>12} {'Test MAE':>10}")
    print(f"  {'-' * 63}")
    for target in targets:
        r = results[target]
        print(f"  {target.upper():<8} "
              f"{r['train_r2']:>10.5f} "
              f"{r['test_r2']:>10.5f} "
              f"{r['penalty']:>10.5f} "
              f"{r['test_rmse']:>12.5f} "
              f"{r['test_mae']:>10.5f}")
    print(f"{'=' * 65}")
    print(f"\n  All models saved to {cruise_dir}")

if __name__ == "__main__":
    train_cruise_models()