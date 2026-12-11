"""Shared damage estimators and SHAP transforms for the scored model."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier

from feature_selection import CATEGORICAL_COLUMNS


SEED = 42


def lightgbm_estimator():
    """Return the damage regressor used for scoring and explanation."""
    return lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=SEED,
        verbose=-1,
        n_jobs=-1,
    )


def random_forest_estimator():
    """Return the random forest specification used for damage regression."""
    return RandomForestRegressor(
        n_estimators=300, max_depth=14, min_samples_leaf=3, random_state=SEED, n_jobs=-1
    )


def damage_attributions(fitted_pipeline, X: pd.DataFrame):
    """Explain exact pipeline predictions through the fitted preprocessing."""
    import shap

    preprocessor = fitted_pipeline.named_steps["prep"]
    model = fitted_pipeline.named_steps["model"]
    encoded = preprocessor.transform(X)
    feature_names = [name.split("__", 1)[1] for name in preprocessor.get_feature_names_out()]
    features = pd.DataFrame(encoded, index=X.index, columns=feature_names)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(encoded)
    np.testing.assert_allclose(
        values.sum(axis=1) + float(np.asarray(explainer.expected_value).item()),
        fitted_pipeline.predict(X),
        rtol=1e-6,
        atol=1e-5,
        err_msg="SHAP attributions differ from the scored pipeline",
    )
    return features, values


def ng_rule_features(encoded: pd.DataFrame, attribution_values, X: pd.DataFrame) -> list[str]:
    """Rank eligible process fields by mean absolute SHAP on training rows."""
    numeric = set(X.select_dtypes(include=[np.number]).columns) - set(CATEGORICAL_COLUMNS)
    importance = np.abs(attribution_values).mean(axis=0)
    return [encoded.columns[i] for i in np.argsort(-importance, kind="stable") if encoded.columns[i] in numeric][:10]


def make_ng_tree():
    """Create the depth-three screening tree for actual NG labels."""
    return DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=30, class_weight="balanced", random_state=SEED
    )
