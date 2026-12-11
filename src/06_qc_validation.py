"""Controlled cross-machine validation and equal-budget quality inspection."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

from damage_models import (
    SEED, damage_attributions, lightgbm_estimator, make_ng_tree,
    ng_rule_features, random_forest_estimator,
)
from feature_selection import RIDGE_ALPHAS, model_pipeline


warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)
STRATIFIED = "Stratified five-fold"
LEAVE_OUT = "Leave one machine out"
BUDGET_FRACTIONS = (0.05, 0.10, 0.20)


def regression_metrics(record, y, ng, pred):
    """Summarise held-out count predictions and NG ranking."""
    return {
        **record, "N": len(y), "NG": int(ng.sum()),
        "RMSE": round(root_mean_squared_error(y, pred), 2),
        "R2": round(r2_score(y, pred), 4),
        "NG_ROC_AUC": round(roc_auc_score(ng, pred), 4),
        "NG_AP": round(average_precision_score(ng, pred), 4),
    }


def capacity_allocations(folds, total_budget):
    """Allocate an exact total K proportionally across the held-out queues."""
    sizes = np.asarray([len(fold) for fold in folds])
    quotas = sizes * total_budget / sizes.sum()
    allocation = np.floor(quotas).astype(int)
    extra = total_budget - int(allocation.sum())
    allocation[np.argsort(-(quotas - allocation), kind="stable")[:extra]] += 1
    assert allocation.sum() == total_budget and np.all(allocation <= sizes)
    return allocation


def matched_capacity(scores, ng, folds):
    """Rank within each held-out fold using the same K and label-blind tie break."""
    tie_priority = np.random.default_rng(SEED).permutation(len(ng))
    positive_count = int(ng.sum())
    rows = []
    for fraction in BUDGET_FRACTIONS:
        total_budget = round(fraction * len(ng))
        allocation = capacity_allocations(folds, total_budget)
        random_expected = sum(k * ng[idx].mean() for idx, k in zip(folds, allocation))
        for label, values in scores.items():
            caught = 0
            for idx, k in zip(folds, allocation):
                rank = np.lexsort((tie_priority[idx], -values[idx]))
                caught += int(ng[idx[rank[:k]]].sum())
            rows.append({
                "Offline budget (%)": round(fraction * 100),
                "Reviewed K": total_budget,
                "Method": label,
                "NG caught": caught,
                "NG missed": positive_count - caught,
                "Other records reviewed": total_budget - caught,
                "NG recall (%)": round(100 * caught / positive_count, 2),
                "Review precision (%)": round(100 * caught / total_budget, 2),
                "Random expected NG caught": round(float(random_expected), 2),
            })
    return pd.DataFrame(rows)


def grouped_contributions(encoded, values, index):
    """Sum signed SHAP values within feature families before taking magnitudes."""
    names = encoded.columns
    masks = {
        "O2 and CF4 (joint)": names.isin(["O2", "CF4"]),
        "APC_POS family (joint)": names.str.startswith("APC_POS_"),
        "Chamber ID (joint one-hot)": names.str.startswith("Chamber ID_"),
    }
    assert all(mask.any() for mask in masks.values())
    return pd.DataFrame({key: values[:, mask].sum(axis=1) for key, mask in masks.items()}, index=index)


def main():
    """Generate the two decision tables and a matched-model SHAP diagnostic."""
    root = Path(__file__).resolve().parent.parent
    output = root / "outputs"
    df = pd.read_csv(output / "cleaned" / "etch_cleaned_full.csv")
    y = df["Y"].to_numpy(dtype=float)
    ng = df["is_ng"].to_numpy(dtype=int)
    machines = df["EQP_ID"].to_numpy()
    X = df.drop(columns=["Y", "is_ng", "EQP_ID"])
    assert X.shape[1] == 89
    protocols = {
        STRATIFIED: list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, ng)),
        LEAVE_OUT: list(LeaveOneGroupOut().split(X, y, groups=machines)),
    }
    names = {machine: f"Machine {i}" for i, machine in enumerate(sorted(set(machines)), 1)}

    transfer = []
    inspection_scores = {}
    attributions = []
    for protocol, splits in protocols.items():
        base_specs = {"Random forest": random_forest_estimator, "LightGBM": lightgbm_estimator}
        if protocol == STRATIFIED:
            base_specs["Ridge"] = lambda: RidgeCV(alphas=RIDGE_ALPHAS)
            inspection_scores["Shallow NG tree"] = np.full(len(X), np.nan)
        for label, factory in base_specs.items():
            pred = np.full(len(X), np.nan)
            for train_idx, val_idx in splits:
                train, held = X.iloc[train_idx], X.iloc[val_idx]
                estimator = model_pipeline(factory(), scale_numeric=(label == "Ridge"))
                estimator.fit(train, y[train_idx])
                pred[val_idx] = estimator.predict(held)
                if protocol == STRATIFIED and label == "LightGBM":
                    enc, values = damage_attributions(estimator, held)
                    attributions.append(grouped_contributions(enc, values, held.index))
                    enc_train, train_values = damage_attributions(estimator, train)
                    shortlist = ng_rule_features(enc_train, train_values, train)
                    clf = make_ng_tree()
                    clf.fit(train[shortlist], ng[train_idx])
                    pos_index = np.flatnonzero(clf.classes_ == 1).item()
                    inspection_scores["Shallow NG tree"][val_idx] = clf.predict_proba(held[shortlist])[:, pos_index]
                if protocol == LEAVE_OUT:
                    key = np.unique(machines[val_idx]).item()
                    transfer.append(regression_metrics(
                        {"Validation": protocol, "Row": names[key], "Model": label},
                        y[val_idx], ng[val_idx], pred[val_idx],
                    ))
            assert np.isfinite(pred).all()
            if label != "Ridge":
                transfer.append(regression_metrics(
                    {"Validation": protocol, "Row": "Pooled", "Model": label}, y, ng, pred
                ))
            if protocol == STRATIFIED:
                inspection_scores[label] = pred
    assert all(np.isfinite(values).all() for values in inspection_scores.values())

    tables = output / "tables"
    pd.DataFrame(transfer).to_csv(tables / "qc_transfer_no_equipment_id.csv", index=False, encoding="utf-8-sig")
    inspection_scores = {k: inspection_scores[k] for k in ("Ridge", "Random forest", "LightGBM", "Shallow NG tree")}
    matched_capacity(inspection_scores, ng, [idx for _, idx in protocols[STRATIFIED]]).to_csv(
        tables / "qc_matched_inspection_budget.csv", index=False, encoding="utf-8-sig"
    )
    held_out_shap = pd.concat(attributions, verify_integrity=True)
    assert sorted(held_out_shap.index) == list(range(len(X)))
    values = held_out_shap.abs().mean().rename("Mean absolute joint SHAP")
    summary = values.rename_axis("Held-out feature group").reset_index().sort_values(values.name, ascending=False)
    summary["Mean absolute joint SHAP"] = summary["Mean absolute joint SHAP"].round(4)
    summary["O2 vs CF4 Pearson r"] = round(float(X["O2"].corr(X["CF4"])), 12)
    summary.to_csv(tables / "qc_matched_lightgbm_shap.csv", index=False, encoding="utf-8-sig")
    print("Wrote controlled transfer, matched-capacity and scored-model SHAP summaries.")


if __name__ == "__main__":
    main()
