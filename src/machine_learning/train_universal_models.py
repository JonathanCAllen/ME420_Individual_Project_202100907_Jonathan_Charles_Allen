import os
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score

def train_universal_models():
    print("=================================================================")
    print("  PATH B: Grid Search for Universal Models (Full Alpha Range)")
    print("=================================================================")
    
    data_path = r"C:\Users\Public\ML_Test_Update\cfd_master_dataset.csv"
    univ_dir = r"C:\Users\Public\ML_Test_Update\ML_Models_Universal"
    os.makedirs(univ_dir, exist_ok=True)
    
    df = pd.read_csv(data_path)
    features = ['m', 'p', 't', 'Alpha', 'Re']
    targets = ['cl', 'cd', 'cm']
    
    X = df[features]
    y = df[targets]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"\n  Training samples : {len(X_train):,}")
    print(f"  Test samples     : {len(X_test):,}")
    print(f"  Features         : {features}\n")

    param_grid = {
        'max_depth':     [5, 9, 12],
        'learning_rate': [0.01, 0.05],
        'n_estimators':  [1000, 2000]
    }

    print("  Hyperparameter grid:")
    for k, v in param_grid.items():
        print(f"    {k}: {v}")
    print()

    # ----------------------------------------------------------------
    # Per-target grid search + overfitting check
    # ----------------------------------------------------------------
    results = {}

    for target in targets:
        print(f"{'=' * 65}")
        print(f"  Grid Search: {target.upper()}")
        print(f"{'=' * 65}")

        base_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            random_state=42
        )

        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=3,
            scoring='r2',
            verbose=1,
            n_jobs=4
        )

        grid_search.fit(X_train, y_train[target])
        best_model = grid_search.best_estimator_

        # --- Test set performance ---
        test_preds  = best_model.predict(X_test)
        test_r2     = r2_score(y_test[target], test_preds)
        test_rmse   = np.sqrt(mean_squared_error(y_test[target], test_preds))
        test_mae    = np.mean(np.abs(y_test[target].values - test_preds))

        # --- Training set performance (overfitting check) ---
        train_preds = best_model.predict(X_train)
        train_r2    = r2_score(y_train[target], train_preds)
        train_rmse  = np.sqrt(mean_squared_error(y_train[target], train_preds))

        # --- Overfitting penalty ---
        penalty     = train_r2 - test_r2

        # --- Best CV score from grid search ---
        best_cv_r2  = grid_search.best_score_

        print(f"\n  Best hyperparameters : {grid_search.best_params_}")
        print(f"  Best 3-fold CV R2    : {best_cv_r2:.5f}")
        print()
        print(f"  {'Metric':<20} {'Train':>10} {'Test':>10}")
        print(f"  {'-'*42}")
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

        # Store for summary table
        results[target] = {
            'best_params':  grid_search.best_params_,
            'best_cv_r2':   best_cv_r2,
            'train_r2':     train_r2,
            'test_r2':      test_r2,
            'test_rmse':    test_rmse,
            'test_mae':     test_mae,
            'penalty':      penalty,
        }

        # Save model
        save_path = os.path.join(
            univ_dir, f'xgb_model_universal_{target}.joblib'
        )
        joblib.dump(best_model, save_path)
        print(f"\n  Model saved → {save_path}")

    # ----------------------------------------------------------------
    # Summary table
    # ----------------------------------------------------------------
    print(f"\n{'=' * 65}")
    print("  SUMMARY — Universal XGBoost Models (Optimised)")
    print(f"{'=' * 65}")
    print(f"  {'Target':<8} {'Best CV R2':>12} {'Train R2':>10} "
          f"{'Test R2':>10} {'Penalty':>10} {'Test RMSE':>12}")
    print(f"  {'-' * 63}")
    for target in targets:
        r = results[target]
        print(f"  {target.upper():<8} "
              f"{r['best_cv_r2']:>12.5f} "
              f"{r['train_r2']:>10.5f} "
              f"{r['test_r2']:>10.5f} "
              f"{r['penalty']:>10.5f} "
              f"{r['test_rmse']:>12.5f}")
    print(f"{'=' * 65}")
    print(f"\n  All models saved to {univ_dir}")

if __name__ == "__main__":
    train_universal_models()