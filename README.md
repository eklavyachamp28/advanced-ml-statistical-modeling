# Advanced ML & Statistical Modeling

Independent synthetic-data portfolio project demonstrating **XGBoost**, **Optuna** hyperparameter optimization, **SHAP** explainability, bootstrap confidence intervals, a paired permutation hypothesis test, and **MLflow** tracking.

Run: `pip install -r requirements.txt` then `python train.py`.

The script uses a stratified untouched holdout set, three-fold CV on development data, a logistic-regression baseline, PR-AUC/ROC-AUC, and optional SHAP explanations. Data and results are synthetic; no real-world performance is claimed. Run tests with `python -m pytest`.

## Quick experiment run

Use `python train.py --trials 2 --no-shap --no-mlflow` for a short synthetic-data run without generating SHAP plots or writing to an MLflow tracking store. Check `outputs/metrics.json` for the resulting metrics. Use the default trial count for a more representative comparison.
