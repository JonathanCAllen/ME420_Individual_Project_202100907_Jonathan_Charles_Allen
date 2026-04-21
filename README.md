# Aerodynamic Surrogate Modelling Using CFD and Machine Learning

**Author:** Jonathan Allen  
**ID:** 202100907  
**Institution:** University of Strathclyde  
**Module:** ME409/ME420/ME421 — Individual Project  

---

## Overview

This project develops machine learning surrogate models for aerodynamic coefficient prediction (Cl, Cd, Cm) trained on CFD simulation data, with XFOIL integration for aerofoil analysis. Multiple model architectures are compared including XGBoost, ANN, Random Forest, SVR, and polynomial regression across cruise and universal flight conditions.

---

## Repository Structure

```
.
├── src/
│   ├── data_pipeline/
│   │   ├── build_cfd_dataset.py          # Constructs training dataset from CFD outputs
│   │   ├── cfd_cm_validation.py          # Moment coefficient validation against CFD
│   │   ├── cfd_cp_validation.py          # Pressure coefficient validation against CFD
│   │   ├── cfd_convergence_heatmaps.py   # Convergence residual heatmap generation
│   │   ├── cfd_surface_plots.py          # Surface pressure and flow visualisation
│   │   ├── cfd_surface_plots_alpha0.py   # Surface plots at zero angle of attack
│   │   └── y_plus_heatmap.py             # y+ wall distance heatmap generation
│   │
│   ├── machine_learning/
│   │   ├── ML_TRAINING_FINAL.py               # Final model training pipeline
│   │   ├── compare_cfd_vs_xfoil_surrogate.py  # CFD vs XFOIL surrogate comparison
│   │   ├── cruise_analysis_dashboard.py        # Interactive cruise condition dashboard
│   │   ├── evaluate_overfitting.py             # Overfitting diagnostics and validation
│   │   ├── surrogate_console.py                # CLI interface for surrogate model queries
│   │   ├── train_cruise_models.py              # Training pipeline for cruise models
│   │   ├── train_universal_models.py           # Training pipeline for universal models
│   │   ├── train_xfoil_surrogate.py            # XFOIL surrogate training pipeline
│   │   └── universal_analysis_dashboard.py     # Interactive universal condition dashboard
│   │
│   ├── visualisation/
│   │   ├── cfd_convergence_heatmaps.py   # Convergence residual visualisation
│   │   ├── cfd_surface_plots.py          # CFD surface flow plots
│   │   ├── cfd_surface_plots_alpha0.py   # Surface plots at alpha = 0
│   │   └── y_plus_heatmap.py             # y+ distribution visualisation
│   │
│   └── xfoil/
│       └── xfoil_automation.py           # Automated XFOIL aerofoil analysis
│
├── data/                          # Raw and processed CFD/XFOIL datasets
├── results/                       # Model predictions and evaluation outputs
├── figures/                       # Generated plots and illustrations
│
├── ml_models/
│   ├── ML_MODELS_FINAL/           # Final trained models (ANN, RF, SVR, XGBoost, KNN, Linear, Poly Ridge)
│   ├── ML_Models_Cruise/          # XGBoost models for Cl, Cd, Cm at cruise conditions
│   ├── ML_Models_Universal/       # XGBoost models for Cl, Cd, Cm across all conditions
│   └── ML_Models_XFOIL/           # XGBoost surrogate models trained on XFOIL data
│
├── requirements_cfd.txt           # CFD pipeline dependencies
└── requirements_ml.txt            # Machine learning dependencies
```

---

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/YOUR_USERNAME/Individual_Project_202100907_Jonathan_Allen.git
cd Individual_Project_202100907_Jonathan_Allen
```

Install dependencies for each component:

```bash
pip install -r requirements_cfd.txt
pip install -r requirements_ml.txt
```

---

## Usage

### Build CFD Dataset
```bash
python src/data_pipeline/build_cfd_dataset.py
```

### Train Surrogate Models
```bash
python src/machine_learning/ML_TRAINING_FINAL.py
```

### Run Analysis Dashboards
```bash
python src/machine_learning/cruise_analysis_dashboard.py
python src/machine_learning/universal_analysis_dashboard.py
```

### Query Surrogate Model via CLI
```bash
python src/machine_learning/surrogate_console.py
```

### Run XFOIL Analysis
```bash
python src/xfoil/xfoil_automation.py
```

---

## Models

| Directory | Models | Target |
|---|---|---|
| `ML_MODELS_FINAL/` | ANN, RF, SVR, XGBoost, KNN, Linear Regression, Poly Ridge | Cl, Cd, Cm (general) |
| `ML_Models_Cruise/` | XGBoost | Cl, Cd, Cm at cruise conditions |
| `ML_Models_Universal/` | XGBoost | Cl, Cd, Cm across all conditions |
| `ML_Models_XFOIL/` | XGBoost | Cl, Cd, Cm (XFOIL-trained surrogate) |

---

## License

This repository contains work submitted for academic assessment at the University of Strathclyde. All content is the original work of the author.
