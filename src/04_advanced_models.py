"""
04_advanced_models.py
---------------------
Step 4: Non-Linear Model Comparison, Ablation Study, and Error Analysis
for Case 3: Dry Etching (SD-ICP) E-SD-Damage dataset.

Models compared against the Linear Baseline (Ridge):
    1. Decision Tree Regressor (simple interpretable non-linear model)
    2. Random Forest Regressor (bagged tree ensemble)
    3. LightGBM Regressor (gradient boosted decision trees)
    4. Ablations:
       - Feature set: Full (90 inputs for stratified CV, 89 for LOEO) vs Collinearity-Pruned (selected in each training fold)
       - Target transform: Raw Y vs log1p(Y) (for right-skewed target)

All models are evaluated using the same outer validation splits:
    - Stratified 5-Fold CV (stratified on `is_ng = Y > 400`)
    - Leave-One-Equipment-Out (LOEO) CV grouped by `EQP_ID`

Usage:
    .venv/Scripts/python.exe src/04_advanced_models.py
"""

from __future__ import annotations

import warnings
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
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.tree import DecisionTreeRegressor
from damage_models import lightgbm_estimator, random_forest_estimator
from feature_selection import RIDGE_ALPHAS, model_pipeline, pruned_linear_search

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_SEED = 42
NG_THRESHOLD = 400.0


def resolve_project_root() -> Path:
    """Return the Case 3 project root directory."""
    return Path(__file__).resolve().parent.parent


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics and NG-detection (Y > 400) classification metrics."""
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


def run_cv_experiment(
    df: pd.DataFrame,
    model_label: str,
    feature_set_label: str,
    estimator_factory: Callable[[], object],
    cv_mode: str,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Execute leakage-free out-of-fold cross-validation for a given model and split scheme."""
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
        raise ValueError(f"Unknown cv_mode: {cv_mode}")

    oof_preds = np.zeros(len(df), dtype=float)
    for train_idx, val_idx in splits:
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train = y[train_idx]

        # Hold out the equipment identifier while retaining Chamber ID and process inputs.
        if cv_mode == "Leave-One-EQP-Out" and "EQP_ID" in X_train.columns:
            X_train = X_train.drop(columns=["EQP_ID"])
            X_val = X_val.drop(columns=["EQP_ID"])

        model = estimator_factory()
        model.fit(X_train, y_train)
        oof_preds[val_idx] = model.predict(X_val)

    m = evaluate_predictions(y, oof_preds)
    if feature_set_label == "Full":
        feature_set_label = f"Full {X_train.shape[1]}"
    row = {
        "Model (模型)": model_label,
        "Feature_Set (特征集)": feature_set_label,
        "Validation_Scheme (验证方式)": cv_mode,
        "RMSE (均方根误差-越低越好)": m["RMSE"],
        "MAE (平均绝对误差-越低越好)": m["MAE"],
        "R2 (拟合优度-越高越好)": m["R2"],
        "NG_ROC_AUC (不良品区分度)": m["NG_ROC_AUC"],
        "NG_PR_AUC (不良品精准召回AUC)": m["NG_PR_AUC"],
        "NG_F1_at_400 (阈值400的F1)": m["NG_F1_at_400"],
    }
    return row, oof_preds


def compute_equipment_error_analysis(
    df: pd.DataFrame, y_pred: np.ndarray
) -> pd.DataFrame:
    """Summarise the observed NG rate and prediction errors by equipment for the best five-fold model."""
    temp = pd.DataFrame(
        {
            "EQP_ID": df["EQP_ID"],
            "Y_true": df["Y"],
            "Y_pred": y_pred,
            "abs_err": np.abs(df["Y"] - y_pred),
            "bias": y_pred - df["Y"],
            "is_ng": df["is_ng"],
            "pred_ng": (y_pred > NG_THRESHOLD).astype(int),
        }
    )

    rows = []
    for eqp, grp in temp.groupby("EQP_ID"):
        rows.append(
            {
                "Equipment_ID (机台编号)": eqp,
                "Sample_Count (样本数)": int(len(grp)),
                "Actual_NG_Rate_Pct (实际不良率%)": round(float(grp["is_ng"].mean() * 100), 2),
                "RMSE (均方根误差)": round(float(root_mean_squared_error(grp["Y_true"], grp["Y_pred"])), 2),
                "MAE (平均绝对误差)": round(float(grp["abs_err"].mean()), 2),
                "Mean_Bias (平均偏差 Y_hat-Y)": round(float(grp["bias"].mean()), 2),
                "R2 (机台内拟合优度)": round(float(r2_score(grp["Y_true"], grp["Y_pred"])), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("RMSE (均方根误差)", ascending=False).reset_index(drop=True)


def plot_model_comparison(metrics_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Create side-by-side comparison bar charts (R2, RMSE, NG ROC-AUC) for 5-Fold CV."""
    df_5f = metrics_df[metrics_df["Validation_Scheme (验证方式)"] == "5-Fold Stratified"].copy()
    df_5f["Label"] = df_5f["Model (模型)"] + "\n(" + df_5f["Feature_Set (特征集)"] + ")"

    sns.set_theme(style="whitegrid", font_scale=0.95)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=300)

    palette = sns.color_palette("viridis", len(df_5f))

    # Panel 1: R2
    sns.barplot(data=df_5f, y="Label", x="R2 (拟合优度-越高越好)", palette=palette, hue="Label", legend=False, ax=axes[0])
    axes[0].set_title("Regression $R^2$ (Higher is Better)", fontweight="bold")
    axes[0].set_xlabel("$R^2$")
    axes[0].set_ylabel("")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)

    # Panel 2: RMSE
    sns.barplot(data=df_5f, y="Label", x="RMSE (均方根误差-越低越好)", palette=palette, hue="Label", legend=False, ax=axes[1])
    axes[1].set_title("Regression RMSE (Lower is Better)", fontweight="bold")
    axes[1].set_xlabel("RMSE (Damage Count)")
    axes[1].set_ylabel("")
    axes[1].set_yticklabels([])
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f", padding=3, fontsize=8.5)

    # Panel 3: NG ROC-AUC
    sns.barplot(data=df_5f, y="Label", x="NG_ROC_AUC (不良品区分度)", palette=palette, hue="Label", legend=False, ax=axes[2])
    axes[2].set_title("NG Detection ROC-AUC (Y > 400)", fontweight="bold")
    axes[2].set_xlabel("ROC-AUC")
    axes[2].set_ylabel("")
    axes[2].set_yticklabels([])
    axes[2].set_xlim(0.5, 1.0)
    for container in axes[2].containers:
        axes[2].bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)

    plt.suptitle("Model Comparison on 5-Fold Stratified Cross-Validation", fontweight="bold", y=1.02, fontsize=13)
    plt.tight_layout()
    out_path = fig_dir / "fig04_model_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_best_model_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    r2_val: float,
    rmse_val: float,
    fig_dir: Path,
) -> Path:
    """Plot Predicted vs Actual and Residuals for the best non-linear model."""
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    # Left: Predicted vs Actual
    axes[0].scatter(y_true, y_pred, alpha=0.45, s=18, color="#2f855a", edgecolors="none")
    max_val = max(float(y_true.max()), float(y_pred.max())) * 1.05
    axes[0].plot([0, max_val], [0, max_val], color="#2d3748", linestyle="--", linewidth=1.5, label="Perfect Prediction (y = x)")
    axes[0].axvline(NG_THRESHOLD, color="#e53e3e", linestyle=":", linewidth=1.5, label="NG Threshold (400)")
    axes[0].axhline(NG_THRESHOLD, color="#e53e3e", linestyle=":", linewidth=1.5)
    axes[0].set_title(
        f"Best Model ({model_name})\n$R^2$ = {r2_val:.4f}, RMSE = {rmse_val:.2f}",
        fontweight="bold",
    )
    axes[0].set_xlabel("Actual Damage Count (Y)")
    axes[0].set_ylabel("Predicted Damage Count (Y_hat)")
    axes[0].legend()

    # Right: Residual plot
    residuals = y_pred - y_true
    axes[1].scatter(y_true, residuals, alpha=0.45, s=18, color="#dd6b20", edgecolors="none")
    axes[1].axhline(0, color="#2d3748", linestyle="--", linewidth=1.5)
    axes[1].axvline(NG_THRESHOLD, color="#e53e3e", linestyle=":", linewidth=1.5, label="NG Threshold (400)")
    axes[1].set_title(f"Residual Analysis ({model_name}: Y_hat - Y)", fontweight="bold")
    axes[1].set_xlabel("Actual Damage Count (Y)")
    axes[1].set_ylabel("Prediction Error (Residual)")
    axes[1].legend()

    plt.tight_layout()
    out_path = fig_dir / "fig05_best_model_diagnostics.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ng_roc_pr_curves(
    y_true_ng: np.ndarray,
    oof_dict: Dict[str, np.ndarray],
    fig_dir: Path,
) -> Path:
    """Plot side-by-side ROC and Precision-Recall curves for NG detection (Y > 400)."""
    sns.set_theme(style="whitegrid", font_scale=0.95)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=300)

    palette = sns.color_palette("tab10", len(oof_dict))
    pos_rate = float(y_true_ng.mean())

    for (label, y_score), color in zip(oof_dict.items(), palette):
        fpr, tpr, _ = roc_curve(y_true_ng, y_score)
        roc_auc = roc_auc_score(y_true_ng, y_score)
        axes[0].plot(fpr, tpr, linewidth=2.0, color=color, label=f"{label} (AUC = {roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true_ng, y_score)
        pr_auc = average_precision_score(y_true_ng, y_score)
        axes[1].plot(rec, prec, linewidth=2.0, color=color, label=f"{label} (AP = {pr_auc:.3f})")

    # Panel A: ROC curve
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#718096", linewidth=1.2, label="Random Classifier")
    axes[0].set_title("NG Detection ROC Curves (5-Fold CV, Y > 400)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel B: Precision-Recall curve
    axes[1].axhline(pos_rate, linestyle="--", color="#718096", linewidth=1.2, label=f"No-Skill Baseline (NG Rate = {pos_rate:.3f})")
    axes[1].set_title("NG Detection Precision-Recall Curves (5-Fold CV)", fontweight="bold")
    axes[1].set_xlabel("Recall (NG Capture Rate)")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    out_path = fig_dir / "fig08_ng_roc_pr_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_loeo_and_equipment_errors(
    metrics_df: pd.DataFrame,
    eqp_err_df: pd.DataFrame,
    best_model_label: str,
    fig_dir: Path,
) -> Path:
    """Plot 5-Fold vs Leave-One-EQP-Out generalization gap and per-equipment error breakdown."""
    sns.set_theme(style="whitegrid", font_scale=0.95)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=300)

    # Panel A: 5-Fold Stratified vs Leave-One-EQP-Out NG ROC-AUC across models
    comp = metrics_df.copy()
    # Keep the two validation bars paired despite their different full input counts.
    feature_labels = comp["Feature_Set (特征集)"].str.replace(r"^Full \d+$", "Full", regex=True)
    comp["Model_Label"] = comp["Model (模型)"] + "\n(" + feature_labels + ")"
    sns.barplot(
        data=comp,
        y="Model_Label",
        x="NG_ROC_AUC (不良品区分度)",
        hue="Validation_Scheme (验证方式)",
        palette={"5-Fold Stratified": "#2b6cb0", "Leave-One-EQP-Out": "#e53e3e"},
        ax=axes[0],
    )
    axes[0].axvline(0.5, color="#718096", linestyle="--", linewidth=1.2)
    axes[0].set_xlim(0.45, 0.92)
    axes[0].set_title("Cross-Equipment Generalization Gap (NG ROC-AUC)", fontweight="bold")
    axes[0].set_xlabel("NG ROC-AUC (Y > 400)")
    axes[0].set_ylabel("")
    axes[0].legend(
        title="Validation Scheme",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        fontsize=8.5,
        title_fontsize=9,
        frameon=True,
    )
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", padding=3, fontsize=8)

    # Panel B: Per-Equipment RMSE & R2 breakdown for the best 5-Fold model
    eqp_sorted = eqp_err_df.sort_values("RMSE (均方根误差)", ascending=False).reset_index(drop=True)
    x_pos = np.arange(len(eqp_sorted))
    bar_colors = ["#c53030" if r >= 15.0 else ("#dd6b20" if r >= 8.0 else "#2f855a")
                  for r in eqp_sorted["Actual_NG_Rate_Pct (实际不良率%)"]]
    bars = axes[1].bar(
        x_pos,
        eqp_sorted["RMSE (均方根误差)"],
        color=bar_colors,
        width=0.58,
        alpha=0.88,
    )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(eqp_sorted["Equipment_ID (机台编号)"], rotation=20, ha="right")
    axes[1].set_title(f"Per-Equipment Error Breakdown ({best_model_label})", fontweight="bold")
    axes[1].set_xlabel("Equipment ID (Color = Risk Tier: Red >=15% NG, Green <8% NG)")
    axes[1].set_ylabel("RMSE (Damage Count)")
    axes[1].set_ylim(0, float(eqp_sorted["RMSE (均方根误差)"].max()) * 1.22)

    for bar, (_, r_row) in zip(bars, eqp_sorted.iterrows()):
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 2.5,
            f"RMSE={h:.1f}\nR²={r_row['R2 (机台内拟合优度)']:.2f}\nNG={r_row['Actual_NG_Rate_Pct (实际不良率%)']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )

    plt.tight_layout()
    out_path = fig_dir / "fig09_loeo_and_equipment_errors.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    """Run model comparisons, ablations, error analysis, and save all artefacts."""
    root = resolve_project_root()
    cleaned_dir = root / "outputs" / "cleaned"
    tables_dir = root / "outputs" / "tables"
    figures_dir = root / "outputs" / "figures"

    df_full = pd.read_csv(cleaned_dir / "etch_cleaned_full.csv")

    all_rows: List[Dict[str, object]] = []
    oof_5fold_map: Dict[str, np.ndarray] = {}
    best_r2 = -np.inf
    best_oof = None
    best_info: Tuple[str, float, float] = ("", 0.0, 0.0)

    with TemporaryDirectory(prefix="case3-ridge-") as cache_dir:
        cache = Memory(cache_dir, verbose=0)
        specs = [
            ("Ridge Baseline", "Pruned per fold", lambda: pruned_linear_search(Ridge(), RIDGE_ALPHAS, seed=RANDOM_SEED, memory=cache)),
            (
                "Decision Tree",
                "Full",
                lambda: model_pipeline(DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=RANDOM_SEED)),
            ),
            (
                "Random Forest",
                "Full",
                lambda: model_pipeline(
                    random_forest_estimator()
                ),
            ),
            ("LightGBM", "Full", lambda: model_pipeline(lightgbm_estimator())),
            ("LightGBM", "Pruned per fold", lambda: model_pipeline(lightgbm_estimator(), prune=True)),
            (
                "LightGBM + log1p(Y)",
                "Full",
                lambda: model_pipeline(
                    TransformedTargetRegressor(
                        regressor=lightgbm_estimator(),
                        func=np.log1p,
                        inverse_func=np.expm1,
                    )
                ),
            ),
        ]

        for model_label, feat_label, factory in specs:
            for cv_mode in ("5-Fold Stratified", "Leave-One-EQP-Out"):
                row, oof = run_cv_experiment(df_full, model_label, feat_label, factory, cv_mode)
                all_rows.append(row)
                if cv_mode == "5-Fold Stratified":
                    display_label = f"{model_label} ({row['Feature_Set (特征集)']})"
                    oof_5fold_map[display_label] = oof
                    if float(row["R2 (拟合优度-越高越好)"]) > best_r2:
                        best_r2 = float(row["R2 (拟合优度-越高越好)"])
                        best_oof = oof
                        best_info = (
                            display_label,
                            best_r2,
                            float(row["RMSE (均方根误差-越低越好)"]),
                        )

    metrics_df = pd.DataFrame(all_rows)
    metrics_df.to_csv(tables_dir / "model_comparison_metrics.csv", index=False, encoding="utf-8-sig")

    # Per-equipment error breakdown for the best 5-Fold model
    eqp_err_df = compute_equipment_error_analysis(df_full, best_oof)
    eqp_err_df.to_csv(tables_dir / "per_equipment_error_analysis.csv", index=False, encoding="utf-8-sig")

    # Save figures
    fig4 = plot_model_comparison(metrics_df, figures_dir)
    fig5 = plot_best_model_diagnostics(
        df_full["Y"].to_numpy(dtype=float),
        best_oof,
        best_info[0],
        best_info[1],
        best_info[2],
        figures_dir,
    )
    fig8 = plot_ng_roc_pr_curves(
        df_full["is_ng"].to_numpy(dtype=int),
        oof_5fold_map,
        figures_dir,
    )
    fig9 = plot_loeo_and_equipment_errors(
        metrics_df,
        eqp_err_df,
        best_info[0],
        figures_dir,
    )

    print("=== Advanced Model Comparison Completed ===")
    print(metrics_df.to_string(index=False))
    print("\n=== Per-Equipment Error Analysis (Best Model) ===")
    print(eqp_err_df.to_string(index=False))
    print(f"\nFigures saved: {fig4.name}, {fig5.name}, {fig8.name}, {fig9.name}")


if __name__ == "__main__":
    main()
