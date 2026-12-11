"""
01_eda_audit.py
---------------
Automated Data Audit and Exploratory Data Analysis (EDA) for Case 3:
Dry Etching (SD-ICP) E-SD-Damage dataset (Etch.csv).

Outputs human-readable, Excel-compatible (UTF-8 with BOM) audit tables and a
JSON summary to `outputs/tables/`.

Usage:
    .venv/Scripts/python.exe src/01_eda_audit.py
    .venv/Scripts/python.exe src/01_eda_audit.py --data path/to/Etch.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

NG_THRESHOLD = 400.0
COLLINEARITY_THRESHOLD = 0.90


def resolve_default_paths() -> Tuple[Path, Path]:
    """Resolve default input dataset and output directory relative to this script."""
    project_root = Path(__file__).resolve().parent.parent
    adjacent_data = project_root.parent / "Etch.csv"
    default_data = adjacent_data if adjacent_data.is_file() else (
        project_root.parent
        / "Case_3_Production_Etch"
        / "Case_3_Production_Etch"
        / "Etch.csv"
    )
    default_out = project_root / "outputs" / "tables"
    return default_data, default_out


def get_sensor_group(col_name: str) -> str:
    """Map raw column names to human-readable sensor/process categories."""
    if col_name == "Y":
        return "Target: Damage Count (目标:损伤点数)"
    if col_name == "EQP_ID":
        return "Equipment ID (机台编号)"
    if col_name == "Chamber ID":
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


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load the Etch CSV dataset and verify that the target column exists."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'. "
            "Pass --data <path_to_Etch.csv> to specify its location."
        )
    df = pd.read_csv(data_path)
    if "Y" not in df.columns:
        raise ValueError("Expected target column 'Y' not found in dataset.")
    return df


def audit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute human-readable per-column quality, distribution, and correlation metrics."""
    records: List[Dict[str, object]] = []
    target = df["Y"]
    target_rank = target.rank()

    for col in df.columns:
        series = df[col]
        is_numeric = pd.api.types.is_numeric_dtype(series)
        n_missing = int(series.isna().sum())
        n_unique = int(series.nunique(dropna=True))
        is_constant = n_unique <= 1

        if col == "Y":
            status = "Target Variable (预测目标)"
        elif is_constant:
            status = "DROP: Constant / Zero Variance (无效常量列-需删除)"
        elif not is_numeric:
            status = "OK: Categorical Feature (有效类别特征)"
        else:
            status = "OK: Numeric Feature (有效数值特征)"

        row: Dict[str, object] = {
            "Feature_Name (列名)": col,
            "Sensor_Group (所属模块)": get_sensor_group(col),
            "Data_Type (数据类型)": str(series.dtype),
            "Missing_Count (缺失数)": n_missing,
            "Unique_Values (不同取值数)": n_unique,
            "Audit_Status (体检结论)": status,
        }

        if is_numeric:
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            if iqr > 0:
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                n_outliers = int(((series < lower) | (series > upper)).sum())
            else:
                n_outliers = 0

            pearson_r = np.nan if is_constant or col == "Y" else float(series.corr(target))
            spearman_r = (
                np.nan if is_constant or col == "Y" else float(series.rank().corr(target_rank))
            )

            row.update(
                {
                    "Min (最小值)": round(float(series.min()), 4),
                    "Median (中位数)": round(float(series.median()), 4),
                    "Mean (平均值)": round(float(series.mean()), 4),
                    "Max (最大值)": round(float(series.max()), 4),
                    "Std (标准差)": round(float(series.std()), 4),
                    "Skewness (偏度)": round(float(series.skew()), 3) if not is_constant else 0.0,
                    "IQR_Outlier_Pct (异常值占比%)": round(n_outliers / len(df) * 100.0, 2),
                    "Pearson_with_Y (与Y线性相关)": round(pearson_r, 4) if not np.isnan(pearson_r) else np.nan,
                    "Spearman_with_Y (与Y单调相关)": round(spearman_r, 4) if not np.isnan(spearman_r) else np.nan,
                }
            )
        records.append(row)

    return pd.DataFrame(records)


def audit_equipment_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize sample counts, damage distribution, and NG rate (Y > 400) per equipment."""
    if "EQP_ID" not in df.columns:
        return pd.DataFrame()

    temp = df[["EQP_ID", "Y"]].copy()
    temp["is_ng"] = (temp["Y"] > NG_THRESHOLD).astype(int)

    summary = (
        temp.groupby("EQP_ID", as_index=False)
        .agg(
            n_samples=("Y", "count"),
            y_mean=("Y", "mean"),
            y_median=("Y", "median"),
            y_std=("Y", "std"),
            y_max=("Y", "max"),
            ng_count=("is_ng", "sum"),
            ng_rate_pct=("is_ng", lambda s: round(s.mean() * 100.0, 2)),
        )
        .sort_values("ng_rate_pct", ascending=False)
        .reset_index(drop=True)
    )

    def classify_risk(rate: float) -> str:
        if rate >= 15.0:
            return "High Risk (高风险 >=15%)"
        if rate >= 8.0:
            return "Medium Risk (中风险 8%-15%)"
        return "Low Risk (低风险 <8%)"

    summary["y_mean"] = summary["y_mean"].round(2)
    summary["y_std"] = summary["y_std"].round(2)
    summary["Risk_Level (风险等级)"] = summary["ng_rate_pct"].apply(classify_risk)

    summary = summary.rename(
        columns={
            "EQP_ID": "Equipment_ID (机台编号)",
            "n_samples": "Sample_Count (样本数)",
            "y_mean": "Mean_Damage_Y (平均损伤)",
            "y_median": "Median_Damage_Y (损伤中位数)",
            "y_std": "Std_Damage_Y (波动标准差)",
            "y_max": "Max_Damage_Y (最大损伤)",
            "ng_count": "NG_Count_Y_gt_400 (不良品数)",
            "ng_rate_pct": "NG_Rate_Pct (不良率%)",
        }
    )
    return summary


def find_high_collinearity_pairs(
    df: pd.DataFrame, threshold: float = COLLINEARITY_THRESHOLD
) -> pd.DataFrame:
    """Identify numeric feature pairs whose absolute Pearson correlation meets threshold."""
    num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c != "Y" and df[c].nunique() > 1
    ]
    corr_matrix = df[num_cols].corr().abs()

    upper_mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    pairs = (
        corr_matrix.where(upper_mask)
        .stack()
        .reset_index()
        .rename(columns={"level_0": "f1", "level_1": "f2", 0: "r"})
    )
    high_pairs = pairs[pairs["r"] >= threshold].sort_values("r", ascending=False).reset_index(drop=True)

    def describe_redundancy(r_val: float) -> str:
        if r_val >= 0.99:
            return "Nearly Identical (几乎完全重复)"
        if r_val >= 0.95:
            return "Very High Redundancy (极高冗余-建议精简)"
        return "High Collinearity (高度相关)"

    out = pd.DataFrame(
        {
            "Feature_1 (参数1)": high_pairs["f1"],
            "Group_1 (参数1模块)": high_pairs["f1"].map(get_sensor_group),
            "Feature_2 (参数2)": high_pairs["f2"],
            "Group_2 (参数2模块)": high_pairs["f2"].map(get_sensor_group),
            "Abs_Pearson_Corr (相关度绝对值)": high_pairs["r"].round(4),
            "Redundancy_Note (冗余说明)": high_pairs["r"].map(describe_redundancy),
        }
    )
    return out


def run_audit(data_path: Path, output_dir: Path) -> Dict[str, object]:
    """Execute the full data audit workflow and persist human-readable tables and JSON summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(data_path)

    feature_audit = audit_features(df)
    eqp_summary = audit_equipment_groups(df)
    collinear_pairs = find_high_collinearity_pairs(df, threshold=COLLINEARITY_THRESHOLD)

    # Top 20 features ranked by absolute Spearman correlation with target Y
    top_corr_raw = (
        feature_audit[feature_audit["Feature_Name (列名)"] != "Y"]
        .dropna(subset=["Spearman_with_Y (与Y单调相关)"])
        .assign(abs_s=lambda d: d["Spearman_with_Y (与Y单调相关)"].abs())
        .sort_values("abs_s", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    top_corr_raw.insert(0, "Rank (排名)", range(1, len(top_corr_raw) + 1))
    top_corr_raw["Direction (影响方向)"] = top_corr_raw["Spearman_with_Y (与Y单调相关)"].apply(
        lambda v: "Positive: Higher value -> Higher damage (值越大损伤越高)"
        if v > 0
        else "Negative: Higher value -> Lower damage (值越大损伤越低)"
    )
    top_corr = top_corr_raw[
        [
            "Rank (排名)",
            "Feature_Name (列名)",
            "Sensor_Group (所属模块)",
            "Pearson_with_Y (与Y线性相关)",
            "Spearman_with_Y (与Y单调相关)",
            "Direction (影响方向)",
            "IQR_Outlier_Pct (异常值占比%)",
        ]
    ]

    constant_cols = feature_audit.loc[
        feature_audit["Audit_Status (体检结论)"].str.startswith("DROP"), "Feature_Name (列名)"
    ].tolist()
    ng_count = int((df["Y"] > NG_THRESHOLD).sum())

    summary: Dict[str, object] = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_features": int(df.shape[1] - 1),
        "total_missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_columns": constant_cols,
        "target_summary": {
            "min": float(df["Y"].min()),
            "median": float(df["Y"].median()),
            "mean": round(float(df["Y"].mean()), 2),
            "std": round(float(df["Y"].std()), 2),
            "max": float(df["Y"].max()),
            "skewness": round(float(df["Y"].skew()), 3),
            "ng_threshold": NG_THRESHOLD,
            "ng_count": ng_count,
            "ng_rate_pct": round(ng_count / len(df) * 100.0, 2),
        },
        "n_equipment_ids": int(df["EQP_ID"].nunique()) if "EQP_ID" in df.columns else 0,
        "high_collinearity_pairs_ge_0_90": int(len(collinear_pairs)),
    }

    # Save CSVs with UTF-8 BOM (utf-8-sig) so Excel on Windows renders bilingual headers cleanly
    feature_audit.to_csv(output_dir / "feature_audit_table.csv", index=False, encoding="utf-8-sig")
    eqp_summary.to_csv(output_dir / "equipment_summary.csv", index=False, encoding="utf-8-sig")
    collinear_pairs.to_csv(output_dir / "high_collinearity_pairs.csv", index=False, encoding="utf-8-sig")
    top_corr.to_csv(output_dir / "top_target_correlations.csv", index=False, encoding="utf-8-sig")
    with open(output_dir / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    t = summary["target_summary"]
    summary_cn = {
        "原始样本总数（生产批次）": summary["n_rows"],
        "原始总列数（含目标列Y）": summary["n_cols"],
        "原始特征列数（不含Y）": summary["n_features"],
        "缺失值总单元格数": summary["total_missing_cells"],
        "完全重复行数": summary["duplicate_rows"],
        "无效常量列（全为0，需剔除）": summary["constant_columns"],
        "目标变量Y（损伤点数）统计摘要": {
            "最小值": t["min"],
            "中位数": t["median"],
            "平均值": t["mean"],
            "标准差": t["std"],
            "最大值": t["max"],
            "偏度（>0表示右偏，存在高损伤长尾）": t["skewness"],
            "不良品判定阈值（Y > 该值判为NG）": t["ng_threshold"],
            "不良品样本数": t["ng_count"],
            "不良率（%）": t["ng_rate_pct"],
        },
        "机台数量（EQP_ID）": summary["n_equipment_ids"],
        "高度共线性特征对数量（皮尔逊|r| >= 0.90）": summary["high_collinearity_pairs_ge_0_90"],
    }
    with open(output_dir / "audit_summary_CN.json", "w", encoding="utf-8") as f:
        json.dump(summary_cn, f, indent=2, ensure_ascii=False)

    return summary


def main() -> None:
    """CLI entry point for the Case 3 data audit script."""
    default_data, default_out = resolve_default_paths()
    parser = argparse.ArgumentParser(description="Run data audit on Case 3 Etch dataset.")
    parser.add_argument("--data", type=Path, default=default_data, help="Path to Etch.csv")
    parser.add_argument("--out", type=Path, default=default_out, help="Output directory for audit tables")
    args = parser.parse_args()

    summary = run_audit(args.data, args.out)
    print("=== Case 3 Etch Data Audit Completed ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
