"""
02_data_cleaning.py
-------------------
Data Cleaning, Redundancy Analysis, and Diagnostic Visualization for Case 3:
Dry Etching (SD-ICP) E-SD-Damage dataset (Etch.csv).

Cleaning operations performed:
    1. Integrity checks: verify missing values, duplicate rows, and data types.
    2. Zero-variance removal: drop constant features (e.g., RF_BI_R_MAX_04/05).
    3. Target engineering: derive binary NG label `is_ng = (Y > 400)` while
       retaining continuous target `Y`.
    4. Diagnostic plots: generate publication-ready EDA & cleaning figures
       in `outputs/figures/`.

Note:
    Row-level cleaned CSV files are written to `outputs/cleaned/`, which is
    excluded from version control via `.gitignore` to comply with data
    governance requirements.

Usage:
    .venv/Scripts/python.exe src/02_data_cleaning.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from feature_selection import PRUNE_CORR_THRESHOLD

NG_THRESHOLD = 400.0


def resolve_default_paths() -> Tuple[Path, Path]:
    """Resolve default input CSV and project root relative to this script."""
    project_root = Path(__file__).resolve().parent.parent
    adjacent_data = project_root.parent / "Etch.csv"
    default_data = adjacent_data if adjacent_data.is_file() else (
        project_root.parent
        / "Case_3_Production_Etch"
        / "Case_3_Production_Etch"
        / "Etch.csv"
    )
    return default_data, project_root


def remove_constant_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Drop columns with zero variance (nunique <= 1)."""
    constant_cols = [c for c in df.columns if c != "Y" and df[c].nunique(dropna=True) <= 1]
    cleaned = df.drop(columns=constant_cols)
    return cleaned, constant_cols


def plot_target_and_equipment(df: pd.DataFrame, fig_dir: Path) -> Path:
    """Plot target Y distribution (with NG threshold) and per-equipment NG rates."""
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    # Panel A: Target distribution
    sns.histplot(df["Y"], bins=40, kde=True, color="#2b6cb0", ax=axes[0])
    axes[0].axvline(
        NG_THRESHOLD, color="#e53e3e", linestyle="--", linewidth=2,
        label=f"NG Threshold (Y > {int(NG_THRESHOLD)})"
    )
    axes[0].set_title("Distribution of Etch Damage Count (Y)", fontweight="bold")
    axes[0].set_xlabel("Damage Count (Y)")
    axes[0].set_ylabel("Number of Samples")
    axes[0].legend()

    # Panel B: Equipment-level damage boxplot + NG rate annotation
    eqp_order = (
        df.groupby("EQP_ID")["is_ng"].mean().sort_values(ascending=False).index.tolist()
    )
    sns.boxplot(
        data=df, x="EQP_ID", y="Y", order=eqp_order,
        color="#63b3ed", fliersize=2.5, ax=axes[1]
    )
    axes[1].axhline(NG_THRESHOLD, color="#e53e3e", linestyle="--", linewidth=1.5)
    axes[1].set_title("Damage Count & NG Rate by Equipment (EQP_ID)", fontweight="bold")
    axes[1].set_xlabel("Equipment ID (Sorted by NG Rate)")
    axes[1].set_ylabel("Damage Count (Y)")
    axes[1].tick_params(axis="x", rotation=20)

    # Annotate NG rate above each equipment boxplot
    ng_rates = df.groupby("EQP_ID")["is_ng"].mean() * 100.0
    for idx, eqp in enumerate(eqp_order):
        axes[1].text(
            idx, df["Y"].max() * 1.02, f"NG: {ng_rates[eqp]:.1f}%",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#c53030"
        )
    axes[1].set_ylim(0, df["Y"].max() * 1.12)

    plt.tight_layout()
    out_path = fig_dir / "fig01_target_and_equipment.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_top_correlation_heatmap(df: pd.DataFrame, fig_dir: Path, top_k: int = 15) -> Path:
    """Plot Pearson correlation heatmap of the Top-K features most correlated with Y."""
    num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in ("Y", "is_ng")
    ]
    target_rank = df["Y"].rank()
    ranked = sorted(
        num_cols,
        key=lambda c: abs(float(df[c].rank().corr(target_rank))),
        reverse=True,
    )[:top_k]

    cols = ["Y"] + ranked
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 7.5}, square=True,
        linewidths=0.4, cbar_kws={"shrink": 0.8}, ax=ax
    )
    ax.set_title(f"Correlation Matrix: Target Y & Top {top_k} Features", fontweight="bold", pad=12)
    plt.tight_layout()

    out_path = fig_dir / "fig02_correlation_top_features.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_cleaning(data_path: Path, project_root: Path) -> Dict[str, object]:
    """Execute end-to-end cleaning, save outputs, and generate diagnostic figures."""
    tables_dir = project_root / "outputs" / "tables"
    cleaned_dir = project_root / "outputs" / "cleaned"
    figures_dir = project_root / "outputs" / "figures"
    for d in (tables_dir, cleaned_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(data_path)
    n_rows_raw, n_cols_raw = raw_df.shape

    # Step 1: Drop exact duplicate rows if any exist
    df = raw_df.drop_duplicates().reset_index(drop=True)
    n_duplicates_removed = n_rows_raw - len(df)

    # Step 2: Drop zero-variance (constant) columns
    df, dropped_constants = remove_constant_features(df)

    # Step 3: Add binary NG flag (Y > 400) for downstream classification & stratification
    df["is_ng"] = (df["Y"] > NG_THRESHOLD).astype(int)

    # Preserve the full cleaned features. Supervised pruning happens during model fit.
    df.to_csv(cleaned_dir / "etch_cleaned_full.csv", index=False)

    # Step 4: Generate diagnostic EDA figures
    fig1 = plot_target_and_equipment(df, figures_dir)
    fig2 = plot_top_correlation_heatmap(df, figures_dir, top_k=15)

    report: Dict[str, object] = {
        "raw_shape": [int(n_rows_raw), int(n_cols_raw)],
        "duplicates_removed": int(n_duplicates_removed),
        "missing_values_found": int(raw_df.isna().sum().sum()),
        "constant_columns_dropped": dropped_constants,
        "cleaned_full_shape": [int(df.shape[0]), int(df.shape[1])],
        "cleaned_full_feature_count": int(df.shape[1] - 2),  # excluding Y and is_ng
        "collinearity_threshold": PRUNE_CORR_THRESHOLD,
        "collinearity_pruning_scope": "Training folds only (see collinear_dropped_features.csv)",
        "ng_count": int(df["is_ng"].sum()),
        "ng_rate_pct": round(float(df["is_ng"].mean() * 100.0), 2),
        "figures_generated": [fig1.name, fig2.name],
    }

    with open(tables_dir / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    report_cn = {
        "原始数据规模（行, 列）": report["raw_shape"],
        "删除的重复行数": report["duplicates_removed"],
        "发现的缺失值总数": report["missing_values_found"],
        "删除的无效常量列（全为0，无信息量）": report["constant_columns_dropped"],
        "全量清洗版规模（含目标Y和不良标签is_ng）": report["cleaned_full_shape"],
        "全量清洗版有效特征数": report["cleaned_full_feature_count"],
        "去冗余相关性阈值（皮尔逊|r| >= 该值视为高度重复）": report["collinearity_threshold"],
        "有监督去冗余范围": "仅在各训练折拟合。各折删减记录见 collinear_dropped_features.csv。",
        "不良品样本数（损伤 Y > 400）": report["ng_count"],
        "整体不良率（%）": report["ng_rate_pct"],
        "已生成的诊断图表": [
            "fig01_target_and_equipment.png（损伤分布与6台机台不良率对比图）",
            "fig02_correlation_top_features.png（前15个高相关参数热力图）",
        ],
    }
    with open(tables_dir / "cleaning_report_CN.json", "w", encoding="utf-8") as f:
        json.dump(report_cn, f, indent=2, ensure_ascii=False)

    return report


def main() -> None:
    """CLI entry point for Case 3 data cleaning."""
    default_data, project_root = resolve_default_paths()
    parser = argparse.ArgumentParser(description="Clean Case 3 Etch dataset and generate EDA figures.")
    parser.add_argument("--data", type=Path, default=default_data, help="Path to raw Etch.csv")
    args = parser.parse_args()

    report = run_cleaning(args.data, project_root)
    print("=== Case 3 Data Cleaning Completed ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
