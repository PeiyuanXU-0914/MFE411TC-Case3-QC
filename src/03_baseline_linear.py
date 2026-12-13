"""
03_baseline_linear.py
---------------------
Step 3: Leakage-Free Validation Split and Linear Baseline Modeling (Route A)
for Case 3: Dry Etching (SD-ICP) E-SD-Damage dataset.

This script establishes the reference linear baselines (Ridge & Lasso) using:
    1. Stratified 5-Fold Cross-Validation (stratified on `is_ng = Y > 400`)
       for standard in-distribution evaluation.
    2. Leave-One-Equipment-Out (LOEO) Cross-Validation grouped by `EQP_ID`
       to test generalization to an unseen etching machine.

The pruned baselines learn the feature set inside each model's training
split, including the inner cross-validation used to choose alpha.

Usage:
    .venv/Scripts/python.exe src/03_baseline_linear.py
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Memory
from sklearn.linear_model import Lasso, LassoCV, Ridge, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from feature_selection import LASSO_ALPHAS, RIDGE_ALPHAS, model_pipeline, pruned_linear_search

RANDOM_SEED = 42
NG_THRESHOLD = 400.0


def resolve_project_root() -> Path:
    """Return the Case 3 project root directory."""
    return Path(__file__).resolve().parent.parent


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute both regression metrics and NG-detection (Y > 400) classification metrics."""
    y_true_ng = (y_true > NG_THRESHOLD).astype(int)
    y_pred_ng = (y_pred > NG_THRESHOLD).astype(int)

    return {
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "NG_ROC_AUC": round(float(roc_auc_score(y_true_ng, y_pred)), 4),
        "NG_PR_AUC": round(float(average_precision_score(y_true_ng, y_pred)), 4),
        "NG_F1_at_400": round(float(f1_score(y_true_ng, y_pred_ng, zero_division=0)), 4),
    }


def cross_validate_linear_model(
    df: pd.DataFrame,
    model_name: str,
    model_factory: Callable[[], object],
    cv_mode: str,
    pruning_audit: List[Dict[str, object]],
    *,
    record_pruning: bool = False,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Run out-of-fold cross-validation under either 5-Fold Stratified or Leave-One-EQP-Out."""
    X = df.drop(columns=["Y", "is_ng"])
    y = df["Y"].to_numpy(dtype=float)
    is_ng = df["is_ng"].to_numpy(dtype=int)
    groups = df["EQP_ID"].to_numpy()

    if cv_mode == "5-Fold Stratified":
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        splits = list(splitter.split(X, is_ng))
    elif cv_mode == "Leave-One-EQP-Out":
        splitter = LeaveOneGroupOut()
        splits = list(splitter.split(X, y, groups=groups))
    else:
        raise ValueError(f"Unsupported cv_mode: {cv_mode}")

    oof_preds = np.zeros(len(df), dtype=float)
    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train = y[train_idx]

        # For Leave-One-EQP-Out, drop EQP_ID so unseen equipment does not distort linear weights
        if cv_mode == "Leave-One-EQP-Out" and "EQP_ID" in X_train.columns:
            X_train = X_train.drop(columns=["EQP_ID"])
            X_val = X_val.drop(columns=["EQP_ID"])

        model = model_factory()
        model.fit(X_train, y_train)
        oof_preds[val_idx] = model.predict(X_val)

        if record_pruning:
            selector = model.best_estimator_.named_steps["prune"]
            pruning_audit.extend(
                {
                    "Validation_Scheme (验证方式)": cv_mode,
                    "Fold (折号)": fold,
                    "Training_Rows (训练样本数)": len(train_idx),
                    "Validation_Rows (验证样本数)": len(val_idx),
                    "Retained_Features (保留特征数)": len(selector.selected_columns_),
                    **record,
                }
                for record in selector.drop_log_
            )

    metrics = evaluate_predictions(y, oof_preds)
    result = {
        "Model (模型)": model_name.format(n_inputs=X_train.shape[1]),
        "Validation_Scheme (验证方式)": cv_mode,
        "RMSE (均方根误差-越低越好)": metrics["RMSE"],
        "MAE (平均绝对误差-越低越好)": metrics["MAE"],
        "R2 (拟合优度-越高越好)": metrics["R2"],
        "NG_ROC_AUC (不良品区分度)": metrics["NG_ROC_AUC"],
        "NG_PR_AUC (不良品精准召回AUC)": metrics["NG_PR_AUC"],
        "NG_F1_at_400 (阈值400的F1)": metrics["NG_F1_at_400"],
    }
    return result, oof_preds


def extract_standardized_coefficients(df: pd.DataFrame, cache: Memory) -> pd.DataFrame:
    """Summarize a final Ridge model refit on the full dataset for interpretation."""
    X = df.drop(columns=["Y", "is_ng"])
    y = df["Y"].to_numpy(dtype=float)

    search = pruned_linear_search(Ridge(), RIDGE_ALPHAS, seed=RANDOM_SEED, memory=cache)
    search.fit(X, y)
    pipe = search.best_estimator_
    feature_names = pipe.named_steps["prep"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_

    coef_df = pd.DataFrame(
        {
            "Feature (特征名)": [n.replace("num__", "").replace("cat__", "") for n in feature_names],
            "Std_Coefficient (标准化线性权重)": np.round(coefs, 2),
            "Abs_Weight (权重绝对值)": np.round(np.abs(coefs), 2),
            "Effect_Direction (线性影响方向)": [
                "Increases predicted damage (推高损伤预测)"
                if c > 0
                else "Decreases predicted damage (降低损伤预测)"
                for c in coefs
            ],
        }
    ).sort_values("Abs_Weight (权重绝对值)", ascending=False).reset_index(drop=True)
    coef_df.insert(0, "Rank (排名)", range(1, len(coef_df) + 1))
    return coef_df


def plot_baseline_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_label: str,
    fig_dir: Path,
) -> Path:
    """Plot Predicted vs Actual scatter and residual distribution for the linear baseline."""
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    # Panel A: Predicted vs Actual
    axes[0].scatter(y_true, y_pred, alpha=0.45, s=18, color="#2b6cb0", edgecolors="none")
    max_val = max(float(y_true.max()), float(y_pred.max())) * 1.05
    axes[0].plot([0, max_val], [0, max_val], color="#2d3748", linestyle="--", linewidth=1.5, label="Perfect Prediction (y = x)")
    axes[0].axvline(NG_THRESHOLD, color="#e53e3e", linestyle=":", linewidth=1.5, label="NG Threshold (400)")
    axes[0].axhline(NG_THRESHOLD, color="#e53e3e", linestyle=":", linewidth=1.5)
    axes[0].set_title(f"Linear Baseline ({model_label}): Predicted vs Actual", fontweight="bold")
    axes[0].set_xlabel("Actual Damage Count (Y)")
    axes[0].set_ylabel("Predicted Damage Count (Y_hat)")
    axes[0].legend()

    # Panel B: Residuals vs Actual
    residuals = y_pred - y_true
    axes[1].scatter(y_true, residuals, alpha=0.45, s=18, color="#dd6b20", edgecolors="none")
    axes[1].axhline(0, color="#2d3748", linestyle="--", linewidth=1.5)
    axes[1].axvline(NG_THRESHOLD, color="#e53e3e", linestyle=":", linewidth=1.5, label="NG Threshold (400)")
    axes[1].set_title("Linear Baseline Residual Analysis (Y_hat - Y)", fontweight="bold")
    axes[1].set_xlabel("Actual Damage Count (Y)")
    axes[1].set_ylabel("Prediction Error (Residual)")
    axes[1].legend()

    plt.tight_layout()
    out_path = fig_dir / "fig03_baseline_linear_pred_vs_actual.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    """Run all linear baseline experiments and save tables, coefficients, and plots."""
    root = resolve_project_root()
    cleaned_dir = root / "outputs" / "cleaned"
    tables_dir = root / "outputs" / "tables"
    figures_dir = root / "outputs" / "figures"

    df_full = pd.read_csv(cleaned_dir / "etch_cleaned_full.csv")
    results: List[Dict[str, object]] = []
    pruning_audit: List[Dict[str, object]] = []
    best_5fold_r2 = -np.inf
    best_oof = None
    best_label = ""

    with TemporaryDirectory(prefix="case3-linear-") as cache_dir:
        cache = Memory(cache_dir, verbose=0)
        experiments = [
            ("Ridge (Full {n_inputs} features)", lambda: model_pipeline(RidgeCV(alphas=RIDGE_ALPHAS), scale_numeric=True), False),
            ("Ridge (Pruned per fold)", lambda: pruned_linear_search(Ridge(), RIDGE_ALPHAS, seed=RANDOM_SEED, memory=cache), True),
            ("Lasso (Full {n_inputs} features)", lambda: model_pipeline(LassoCV(cv=5, random_state=RANDOM_SEED, max_iter=10000), scale_numeric=True), False),
            ("Lasso (Pruned per fold)", lambda: pruned_linear_search(Lasso(max_iter=10000, selection="random", random_state=RANDOM_SEED), LASSO_ALPHAS, seed=RANDOM_SEED, memory=cache), False),
        ]

        for name, factory, record_pruning in experiments:
            for cv_mode in ("5-Fold Stratified", "Leave-One-EQP-Out"):
                res, oof = cross_validate_linear_model(
                    df_full, name, factory, cv_mode, pruning_audit, record_pruning=record_pruning
                )
                results.append(res)
                if cv_mode == "5-Fold Stratified" and res["R2 (拟合优度-越高越好)"] > best_5fold_r2:
                    best_5fold_r2 = float(res["R2 (拟合优度-越高越好)"])
                    best_oof = oof
                    best_label = res["Model (模型)"]

        coef_df = extract_standardized_coefficients(df_full, cache)

    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(tables_dir / "baseline_linear_metrics.csv", index=False, encoding="utf-8-sig")
    coef_df.head(25).to_csv(
        tables_dir / "baseline_linear_coefficients.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(pruning_audit).to_csv(
        tables_dir / "collinear_dropped_features.csv", index=False, encoding="utf-8-sig"
    )

    fig_path = plot_baseline_diagnostics(
        df_full["Y"].to_numpy(dtype=float), best_oof, best_label, figures_dir
    )

    print("=== Linear Baseline Modeling Completed ===")
    print(metrics_df.to_string(index=False))
    print(f"\nDiagnostic plot saved to: {fig_path}")


if __name__ == "__main__":
    main()
