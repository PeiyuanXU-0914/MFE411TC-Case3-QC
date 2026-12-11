"""
05_shap_interpretability.py
---------------------------
Step 5: Model Interpretability, Feature Attribution, and Candidate NG
Screening Rules for Case 3: Dry Etching (SD-ICP) E-SD-Damage.

This script uses SHAP (TreeExplainer) on the LightGBM model to:
    1. Quantify global feature importance (mean |SHAP value|) across all 90
       valid etching process parameters.
    2. Visualize non-linear feature effects and interaction thresholds via a
       SHAP beeswarm summary plot and a 2x2 Top-4 dependence grid.
    3. Compare feature medians between Normal (Y <= 400) and NG (Y > 400)
       batches to identify process variables for further investigation.
    4. Validate a shallow NG classifier with feature screening inside each fold,
       then refit a final tree on all rows to illustrate candidate rules.

Usage:
    .venv/Scripts/python.exe src/05_shap_interpretability.py
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from damage_models import damage_attributions, lightgbm_estimator, make_ng_tree, ng_rule_features
from feature_selection import model_pipeline

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_SEED = 42


def resolve_project_root() -> Path:
    """Return the Case 3 project root directory."""
    return Path(__file__).resolve().parent.parent


def get_sensor_group(col_name: str) -> str:
    """Map raw feature name to a human-readable process module."""
    if col_name.startswith("EQP_ID"):
        return "Equipment ID (机台编号)"
    if col_name.startswith("Chamber ID"):
        return "Chamber ID (腔室编号)"
    if col_name in ("CF4", "O2"):
        return "Process Gas (工艺气体)"
    if col_name == "AT TIMES":
        return "After-Treatment Time (后处理时间)"
    prefix = col_name.split("_")[0]
    mapping = {
        "APC": "Gas Valve Opening (通气阀开度)",
        "RF": "RF Power/Voltage (射频参数)",
        "BTM": "Bottom Sensor (腔室底部传感器)",
        "BC": "Process Parameter BC (制程参数BC)",
    }
    return mapping.get(prefix, "Other Process Parameter (其他制程参数)")


def fit_damage_attributions(X: pd.DataFrame, y: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
    """Refit the scored LightGBM specification with the same preprocessing."""
    model = model_pipeline(lightgbm_estimator()).fit(X, y)
    return damage_attributions(model, X)


def rank_shap_features(X_encoded: pd.DataFrame, shap_values: np.ndarray) -> List[str]:
    """Rank features by their mean absolute contribution to predicted damage."""
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    order = np.argsort(-mean_abs_shap, kind="stable")
    return X_encoded.columns[order].to_list()


def plot_shap_summary(
    shap_values: np.ndarray, X_encoded: pd.DataFrame, fig_dir: Path, max_display: int = 15
) -> Path:
    """Generate a high-resolution SHAP beeswarm summary plot for the Top-K drivers."""
    plt.figure(figsize=(10, 7), dpi=300)
    shap.summary_plot(
        shap_values,
        X_encoded,
        max_display=max_display,
        show=False,
        plot_size=(10, 7),
    )
    plt.title(
        f"SHAP Summary Plot: Top {max_display} Drivers of Etch Damage (LightGBM)",
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    out_path = fig_dir / "fig06_shap_summary.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_top4_dependence(
    shap_values: np.ndarray,
    X_encoded: pd.DataFrame,
    top_numeric_features: List[str],
    fig_dir: Path,
) -> Path:
    """Plot a 2x2 grid of SHAP dependence plots for the Top 4 numeric process parameters."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)
    axes_flat = axes.ravel()

    for ax, feat in zip(axes_flat, top_numeric_features[:4]):
        feat_idx = X_encoded.columns.get_loc(feat)
        x_vals = X_encoded[feat].to_numpy()
        s_vals = shap_values[:, feat_idx]

        sc = ax.scatter(
            x_vals, s_vals, c=s_vals, cmap="coolwarm", alpha=0.55, s=16, edgecolors="none"
        )
        ax.axhline(0.0, color="#2d3748", linestyle="--", linewidth=1.2)
        ax.set_title(f"SHAP Dependence: {feat}", fontweight="bold")
        ax.set_xlabel(f"{feat} (Measured Value)")
        ax.set_ylabel("SHAP Value (Impact on Predicted Damage)")
        ax.grid(True, linestyle=":", alpha=0.6)
        plt.colorbar(sc, ax=ax, shrink=0.85, label="SHAP Impact")

    plt.suptitle(
        "SHAP Dependence of Four High-Ranking Continuous Inputs",
        fontweight="bold",
        fontsize=13,
        y=1.01,
    )
    plt.tight_layout()
    out_path = fig_dir / "fig07_shap_dependence_top4.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate_surrogate_tree_cv(
    X: pd.DataFrame, y: np.ndarray, is_ng: np.ndarray
) -> Tuple[Dict[str, float], List[List[str]]]:
    """Validate the whole LightGBM/SHAP screening and NG classification procedure."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_pred = np.zeros(len(X), dtype=int)
    oof_prob = np.zeros(len(X), dtype=float)
    fold_features = []

    for train_idx, val_idx in skf.split(X, is_ng):
        train = X.iloc[train_idx]
        X_encoded, shap_values = fit_damage_attributions(train, y[train_idx])
        selected = ng_rule_features(X_encoded, shap_values, train)
        fold_features.append(selected)

        clf = make_ng_tree()
        clf.fit(train[selected], is_ng[train_idx])
        validation = X.iloc[val_idx][selected]
        oof_pred[val_idx] = clf.predict(validation)
        oof_prob[val_idx] = clf.predict_proba(validation)[:, 1]

    metrics = {
        "Precision (NG 精确率)": round(float(precision_score(is_ng, oof_pred, zero_division=0)), 4),
        "Recall (NG 召回率)": round(float(recall_score(is_ng, oof_pred, zero_division=0)), 4),
        "F1_Score (NG F1)": round(float(f1_score(is_ng, oof_pred, zero_division=0)), 4),
        "ROC_AUC (不良品区分度)": round(float(roc_auc_score(is_ng, oof_prob)), 4),
        "PR_AUC (精准召回AUC)": round(float(average_precision_score(is_ng, oof_prob)), 4),
        "Alert_Rate_Pct (触发预警占比%)": round(float(oof_pred.mean() * 100.0), 2),
    }
    return metrics, fold_features


def plot_surrogate_tree(
    surrogate: DecisionTreeClassifier,
    feature_names: List[str],
    cv_metrics: Dict[str, float],
    fig_dir: Path,
) -> Path:
    """Render a clean 300-DPI visual of the shallow surrogate NG process control tree."""
    fig, ax = plt.subplots(figsize=(16, 7.5), dpi=300)
    plot_tree(
        surrogate,
        feature_names=feature_names,
        class_names=["Normal (Y<=400)", "NG Risk (Y>400)"],
        filled=True,
        rounded=True,
        proportion=True,
        precision=1,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(
        "Final Shallow NG Classifier: Candidate Screening Rules (Full-Data Fit)\n"
        f"(5-Fold Validation with In-Fold SHAP Screening: Recall = {cv_metrics['Recall (NG 召回率)']:.3f}, "
        f"Precision = {cv_metrics['Precision (NG 精确率)']:.3f}, "
        f"ROC-AUC = {cv_metrics['ROC_AUC (不良品区分度)']:.3f})",
        fontweight="bold",
        fontsize=12,
        pad=12,
    )
    plt.tight_layout()
    out_path = fig_dir / "fig10_surrogate_ng_tree.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    """Run SHAP interpretability, extract NG rules, and persist tables and figures."""
    root = resolve_project_root()
    cleaned_dir = root / "outputs" / "cleaned"
    tables_dir = root / "outputs" / "tables"
    figures_dir = root / "outputs" / "figures"

    df = pd.read_csv(cleaned_dir / "etch_cleaned_full.csv")
    X = df.drop(columns=["Y", "is_ng"])
    y = df["Y"].to_numpy(dtype=float)
    is_ng = df["is_ng"].to_numpy(dtype=int)

    surrogate_cv, fold_features = evaluate_surrogate_tree_cv(X, y, is_ng)
    pd.DataFrame([surrogate_cv]).to_csv(
        tables_dir / "surrogate_ng_validation.csv", index=False, encoding="utf-8-sig"
    )

    # Refit on all rows for the descriptive SHAP figures and final example rules.
    X_encoded, shap_values = fit_damage_attributions(X, y)
    ranked_features = rank_shap_features(X_encoded, shap_values)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    normal_mask = is_ng == 0
    ng_mask = is_ng == 1

    rows: List[Dict[str, object]] = []
    for idx, feat in enumerate(X_encoded.columns):
        x_col = X_encoded[feat].to_numpy()
        s_col = shap_values[:, idx]
        # Direction: Spearman correlation between feature value and its SHAP contribution
        corr_dir = float(pd.Series(x_col).rank().corr(pd.Series(s_col).rank()))
        if np.isnan(corr_dir):
            direction = "Neutral / Categorical (类别或无明显单调方向)"
        elif corr_dir > 0.15:
            direction = "Higher values associated with higher predictions (高值对应较高预测)"
        elif corr_dir < -0.15:
            direction = "Higher values associated with lower predictions (高值对应较低预测)"
        else:
            direction = "No strong monotonic SHAP trend (无明显单调趋势)"

        rows.append(
            {
                "Feature_Name (参数名)": feat,
                "Sensor_Group (所属模块)": get_sensor_group(feat),
                "Mean_Abs_SHAP (平均绝对SHAP贡献度)": round(float(mean_abs_shap[idx]), 2),
                "Normal_Median (正常品中位数 Y<=400)": round(float(np.median(x_col[normal_mask])), 3),
                "NG_Median (不良品中位数 Y>400)": round(float(np.median(x_col[ng_mask])), 3),
                "Impact_Direction (SHAP影响方向)": direction,
            }
        )

    shap_df = (
        pd.DataFrame(rows)
        .set_index("Feature_Name (参数名)")
        .loc[ranked_features]
        .reset_index()
    )
    shap_df.insert(0, "Rank (排名)", range(1, len(shap_df) + 1))
    shap_df.head(20).to_csv(
        tables_dir / "shap_top_factors.csv", index=False, encoding="utf-8-sig"
    )

    # Select Top 4 continuous/numeric process parameters (excluding one-hot EQP_ID) for dependence plots
    top_numeric = [
        f for f in ranked_features
        if not f.startswith(("EQP_ID_", "Chamber ID_")) and X_encoded[f].nunique() > 5
    ][:4]

    fig6 = plot_shap_summary(shap_values, X_encoded, figures_dir, max_display=15)
    fig7 = plot_top4_dependence(shap_values, X_encoded, top_numeric, figures_dir)

    top10_num = ng_rule_features(X_encoded, shap_values, X)
    surrogate = make_ng_tree()
    surrogate.fit(X[top10_num], is_ng)
    fig10 = plot_surrogate_tree(surrogate, top10_num, surrogate_cv, figures_dir)

    rules_text = export_text(surrogate, feature_names=top10_num, show_weights=True)
    rules_path = tables_dir / "surrogate_ng_rules.txt"
    with open(rules_path, "w", encoding="utf-8") as f:
        f.write("=== Candidate Shallow NG Screening Rules (Y > 400) ===\n")
        f.write("Class 0 = Normal (Y <= 400), Class 1 = NG (Y > 400)\n\n")
        f.write("--- 5-Fold Stratified Out-of-Fold Validation ---\n")
        for k, v in surrogate_cv.items():
            f.write(f"  {k}: {v}\n")
        f.write("\n--- Features selected using training rows only ---\n")
        for fold, features in enumerate(fold_features, start=1):
            f.write(f"  Fold {fold}: {', '.join(features)}\n")
        f.write("\n--- Candidate rules from the final fit on all rows ---\n")
        f.write("Cross-validation assesses the screening procedure, not this fitted tree.\n")
        f.write(rules_text)

    print("=== SHAP Interpretability Completed ===")
    print(shap_df.head(12).to_string(index=False))
    print("\n=== Surrogate Tree 5-Fold CV Validation ===")
    for k, v in surrogate_cv.items():
        print(f"  {k}: {v}")
    print(f"\nTop 4 numeric dependence features: {top_numeric}")
    print(f"Saved figures: {fig6.name}, {fig7.name}, {fig10.name}")
    print(f"Saved surrogate NG rules: {rules_path.name} & surrogate_ng_validation.csv")


if __name__ == "__main__":
    main()
