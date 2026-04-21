import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import xgboost as xgb

def analyze_overfitting():
    print("=== Surrogate Model Overfitting & Generalization Analysis ===\n")
    
    # 1. Load the dataset
    dataset_path = r'cfd_master_dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"Error: Could not find {dataset_path}")
        return

    df = pd.read_csv(dataset_path)
    
    features = ['m', 'p', 't', 'Re', 'Alpha']
    targets = ['cl', 'cd', 'cm']
        
    X = df[features]
    y = df[targets]
    
    # 2. Train-Test Split & Scaling
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_full_scaled = scaler.transform(X) # For Cross-Validation
    
    # 3. Define the top models from your previous leaderboard
    models = {
        "XGBoost": MultiOutputRegressor(xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42)),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Artificial Neural Network": MLPRegressor(hidden_layer_sizes=(64, 64, 32), max_iter=2000, random_state=42, early_stopping=True)
    }
    
    print(f"{'Model':<28} | {'Train R2':<10} | {'Test R2':<10} | {'Drop (Penalty)':<15} | {'5-Fold CV R2'}")
    print("-" * 85)
    
    for name, model in models.items():
        # A. Fit the model on the training data
        model.fit(X_train_scaled, y_train)
        
        # B. Evaluate on Training Data (Did it memorize?)
        train_preds = model.predict(X_train_scaled)
        train_r2 = r2_score(y_train, train_preds)
        
        # C. Evaluate on Testing Data (Did it generalize?)
        test_preds = model.predict(X_test_scaled)
        test_r2 = r2_score(y_test, test_preds)
        
        # D. Calculate the drop in performance
        r2_drop = train_r2 - test_r2
        
        # E. K-Fold Cross Validation (Validates across 5 different slices of data)
        # Using KFold to ensure consistent splitting behavior
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = []
        
        # Cross_val_score doesn't natively support multioutput R2 easily, 
        # so we calculate it by fitting the model 5 times across different folds
        for train_idx, val_idx in kf.split(X_full_scaled):
            X_fold_train, X_fold_val = X_full_scaled[train_idx], X_full_scaled[val_idx]
            y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
            
            model.fit(X_fold_train, y_fold_train)
            fold_preds = model.predict(X_fold_val)
            cv_scores.append(r2_score(y_fold_val, fold_preds))
            
        cv_mean = np.mean(cv_scores)
        cv_std = np.std(cv_scores)
        
        # Format and print the results
        penalty_text = f"-{r2_drop:.4f}"
        cv_text = f"{cv_mean:.4f} (±{cv_std:.4f})"
        
        print(f"{name:<28} | {train_r2:<10.4f} | {test_r2:<10.4f} | {penalty_text:<15} | {cv_text}")

    print("-" * 85)
    print("\nHow to interpret for your thesis:")
    print("1. If 'Train R2' is very high (>0.98) but 'Test R2' drops massively (e.g., Penalty > 0.15), the model is OVERFITTING.")
    print("2. If the Penalty is small (< 0.10), the model is WELL-GENERALIZED.")
    print("3. The '5-Fold CV R2' proves that the Test R2 wasn't just a lucky/unlucky split of the data.")

if __name__ == "__main__":
    analyze_overfitting()
