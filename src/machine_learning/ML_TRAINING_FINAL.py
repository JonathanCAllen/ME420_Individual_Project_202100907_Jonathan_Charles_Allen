import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# --- Machine Learning Algorithms ---
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
import xgboost as xgb

OUTPUT_DIR = r"C:\Users\Public\ML_Test_Update\ML_MODELS_FINAL"

def evaluate_all_surrogates():
    print("=" * 70)
    print("  CFD Surrogate Model Evaluation Suite")
    print("  Full Dataset: -18 to +18 degrees AoA")
    print("=" * 70)

    # ----------------------------------------------------------------
    # 1. Load dataset
    # ----------------------------------------------------------------
    dataset_path = r'cfd_master_dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"Error: Could not find {dataset_path}")
        return

    df = pd.read_csv(dataset_path)

    features = ['m', 'p', 't', 'Re', 'Alpha']
    targets  = ['cl', 'cd', 'cm']

    missing = [c for c in features + targets if c not in df.columns]
    if missing:
        print(f"Error: Missing columns: {missing}")
        return

    X = df[features]
    y = df[targets]

    # ----------------------------------------------------------------
    # 2. Train / Test split
    # ----------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"\n  Training samples : {len(X_train):,}")
    print(f"  Test samples     : {len(X_test):,}")
    print(f"  Features         : {features}")
    print(f"  Targets          : {targets}\n")

    # ----------------------------------------------------------------
    # 3. Feature scaling  (fit on train only, apply to test)
    # ----------------------------------------------------------------
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'feature_scaler.pkl'))

    # ----------------------------------------------------------------
    # 4. Model definitions
    # ----------------------------------------------------------------
    models = {
        "Linear Regression": LinearRegression(),

        "Poly Ridge (Deg 2)": Pipeline([
            ('poly',  PolynomialFeatures(degree=2, include_bias=False)),
            ('ridge', Ridge(alpha=1.0))
        ]),

        "K-Nearest Neighbours (KNN)": KNeighborsRegressor(
            n_neighbors=5, weights='distance'
        ),

        "Support Vector Regressor (SVR)": MultiOutputRegressor(
            SVR(kernel='rbf', C=100, gamma='scale')
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=42
        ),

        "Artificial Neural Network (ANN)": MLPRegressor(
            hidden_layer_sizes=(64, 64, 32),
            max_iter=2000,
            random_state=42,
            early_stopping=True
        ),

        "XGBoost": MultiOutputRegressor(
            xgb.XGBRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                random_state=42
            )
        ),
    }

    # ----------------------------------------------------------------
    # 5. Train, predict, evaluate
    # ----------------------------------------------------------------
    results = []

    print("  Training models...\n")

    for name, model in models.items():
        print(f"  -> {name}...")

        model.fit(X_train_sc, y_train)
        preds = model.predict(X_test_sc)

        # --- Multi-output (averaged across cl, cd, cm) ---
        mse_all = mean_squared_error(y_test, preds)
        mae_all = mean_absolute_error(y_test, preds)
        r2_all  = r2_score(y_test, preds)

        # --- Per-coefficient ---
        per_coeff = {}
        for i, target in enumerate(targets):
            actual = y_test[target].values
            pred_i = preds[:, i]
            per_coeff[target] = {
                'R2':   r2_score(actual, pred_i),
                'MAE':  mean_absolute_error(actual, pred_i),
                'RMSE': np.sqrt(mean_squared_error(actual, pred_i))
            }

        # Save model
        safe = (name.replace(" ", "_")
                    .replace("(", "")
                    .replace(")", "")
                    .lower())
        joblib.dump(model, os.path.join(OUTPUT_DIR, f'{safe}.pkl'))

        results.append({
            'Model':   name,
            'MSE_all': mse_all,
            'MAE_all': mae_all,
            'R2_all':  r2_all,
            **{f'R2_{t}':   per_coeff[t]['R2']   for t in targets},
            **{f'MAE_{t}':  per_coeff[t]['MAE']  for t in targets},
            **{f'RMSE_{t}': per_coeff[t]['RMSE'] for t in targets},
        })

    # ----------------------------------------------------------------
    # 6. Print results
    # ----------------------------------------------------------------

    results_sorted = sorted(results, key=lambda x: x['R2_all'], reverse=True)

    # --- Multi-output leaderboard ---
    print("\n" + "=" * 70)
    print("  LEADERBOARD  —  Multi-Output (averaged across Cl, Cd, Cm)")
    print("=" * 70)
    print(f"  {'Algorithm':<35} {'R2':>8}  {'MAE':>8}  {'RMSE':>8}")
    print("  " + "-" * 63)
    for r in results_sorted:
        rmse_all = np.sqrt(r['MSE_all'])
        print(f"  {r['Model']:<35} "
              f"{r['R2_all']:>8.4f}  "
              f"{r['MAE_all']:>8.5f}  "
              f"{rmse_all:>8.5f}")
    print("=" * 70)

    # --- Per-coefficient breakdown ---
    for target in targets:
        label = {'cl': 'Cl  (Lift Coefficient)',
                 'cd': 'Cd  (Drag Coefficient)',
                 'cm': 'Cm  (Pitching Moment)'}[target]

        print(f"\n{'=' * 70}")
        print(f"  PER-COEFFICIENT  —  {label}")
        print(f"{'=' * 70}")
        print(f"  {'Algorithm':<35} {'R2':>8}  {'MAE':>8}  {'RMSE':>8}")
        print("  " + "-" * 63)

        sorted_by_target = sorted(
            results_sorted,
            key=lambda x: x[f'R2_{target}'],
            reverse=True
        )
        for r in sorted_by_target:
            print(f"  {r['Model']:<35} "
                  f"{r[f'R2_{target}']:>8.4f}  "
                  f"{r[f'MAE_{target}']:>8.5f}  "
                  f"{r[f'RMSE_{target}']:>8.5f}")

    print(f"\n{'=' * 70}")
    print(f"  All models saved to {OUTPUT_DIR}")
    print("=" * 70)

if __name__ == "__main__":
    evaluate_all_surrogates()
