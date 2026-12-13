# Advanced ML & Statistical Modeling

Independent synthetic-data portfolio project demonstrating **XGBoost**, **Optuna** hyperparameter optimization, **SHAP** explainability, bootstrap confidence intervals, a paired permutation hypothesis test, and **MLflow** tracking.

Run: `pip install -r requirements.txt` then `python train.py`.

The script uses a stratified untouched holdout set, three-fold CV on development data, a logistic-regression baseline, PR-AUC/ROC-AUC, and optional SHAP explanations. Data and results are synthetic; no real-world performance is claimed. Run tests with `python -m pytest`.

## Quick experiment run

Use `python train.py --trials 2 --no-shap --no-mlflow` for a short synthetic-data run without generating SHAP plots or writing to an MLflow tracking store. Check `outputs/metrics.json` for the resulting metrics. Use the default trial count for a more representative comparison. Pass `--seed 7` to use a different seed for data generation, training, and statistical evaluation. The metrics file is overwritten on each run, so copy it before starting another experiment if you need to compare runs.

## Reading the experiment metrics

`cv_pr_auc` is the tuning score from development folds. Use `pr_auc` and `baseline_pr_auc` to compare the final models on the same untouched holdout. `pr_auc_difference` reports the absolute difference between those two scores, and `pr_auc_ci95` is a bootstrap interval for the XGBoost score itself.

The paired permutation test swaps the two models’ predictions within each holdout example and recomputes the average-precision difference. The two-sided p-value reflects how often the shuffled differences are at least as large in magnitude as the observed difference. Report it alongside the observed effect size, especially when comparing variants on synthetic data.
