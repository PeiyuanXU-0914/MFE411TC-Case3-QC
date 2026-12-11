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


def top_k_ng(scores, ng, tie_priority, k):
    """Count observed NG in the K highest scores, with label-blind ties."""
    ranking = np.lexsort((tie_priority, -scores))
    return int(ng[ranking[:k]].sum())


def matched_capacity(scores, ng, folds, tie_priority):
    """Rank within each held-out fold using the same K and label-blind tie break."""
    positive_count = int(ng.sum())
    rows = []
    for fraction in BUDGET_FRACTIONS:
        total_budget = round(fraction * len(ng))
        allocation = capacity_allocations(folds, total_budget)
        random_expected = sum(k * ng[idx].mean() for idx, k in zip(folds, allocation))
        for label, values in scores.items():
            caught = sum(top_k_ng(values[idx], ng[idx], tie_priority[idx], k) for idx, k in zip(folds, allocation))
            rows.append({
                "Offline budget (%)": round(fraction * 100),
                "Reviewed K": total_budget,
                "Method": label,
                "NG caught": caught,
                "NG not prioritised": positive_count - caught,
                "Other records reviewed": total_budget - caught,
                "NG recall (%)": round(100 * caught / positive_count, 2),
                "Review precision (%)": round(100 * caught / total_budget, 2),
                "Random expected NG caught": round(float(random_expected), 2),
            })
    return pd.DataFrame(rows)


def fold_comparison(scores, ng, folds, tie_priority):
    """Compare LightGBM with the forest at the principal budget on each fold."""
    allocation = capacity_allocations(folds, round(0.10 * len(ng)))
    rows = []
    for fold, (idx, k) in enumerate(zip(folds, allocation), start=1):
        rf = top_k_ng(scores["Random forest"][idx], ng[idx], tie_priority[idx], k)
        lgbm = top_k_ng(scores["LightGBM"][idx], ng[idx], tie_priority[idx], k)
        rows.append({
            "Fold": fold, "N": len(idx), "NG": int(ng[idx].sum()), "Reviewed K": k,
            "Forest NG caught": rf, "LightGBM NG caught": lgbm, "LightGBM minus forest": lgbm - rf,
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
    """Generate transfer, budget and matched-model SHAP evidence."""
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
    machine_budget = []
    tie_priority = np.random.default_rng(SEED).permutation(len(ng))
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
                    # Each held-out machine has its own queue and cannot exceed 10%.
                    k = len(val_idx) // 10
                    count_ng = int(ng[val_idx].sum())
                    caught = top_k_ng(pred[val_idx], ng[val_idx], tie_priority[val_idx], k)
                    machine_budget.append({
                        "Held-out machine": names[key], "Model": label, "N": len(val_idx), "NG": count_ng,
                        "Reviewed K": k, "NG caught": caught, "NG not prioritised": count_ng - caught,
                        "Other records reviewed": k - caught,
                        "NG recall (%)": round(100 * caught / count_ng, 2) if count_ng else np.nan,
                    })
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
    stratified_queues = [idx for _, idx in protocols[STRATIFIED]]
    matched_capacity(inspection_scores, ng, stratified_queues, tie_priority).to_csv(
        tables / "qc_matched_inspection_budget.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(machine_budget).to_csv(
        tables / "qc_heldout_machine_budget.csv", index=False, encoding="utf-8-sig"
    )
    fold_comparison(inspection_scores, ng, stratified_queues, tie_priority).to_csv(
        tables / "qc_fold_comparison_k10.csv", index=False, encoding="utf-8-sig"
    )
    held_out_shap = pd.concat(attributions, verify_integrity=True)
    assert sorted(held_out_shap.index) == list(range(len(X)))
    values = held_out_shap.abs().mean().rename("Mean absolute joint SHAP")
    summary = values.rename_axis("Held-out feature group").reset_index().sort_values(values.name, ascending=False)
    summary["Mean absolute joint SHAP"] = summary["Mean absolute joint SHAP"].round(4)
    summary["O2 vs CF4 Pearson r"] = round(float(X["O2"].corr(X["CF4"])), 12)
    summary.to_csv(tables / "qc_matched_lightgbm_shap.csv", index=False, encoding="utf-8-sig")
    print("Wrote machine transfer, held-out budgets, fold comparisons and the scored-model SHAP summary.")


if __name__ == "__main__":
    main()
