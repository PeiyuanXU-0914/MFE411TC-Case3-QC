"""Fit supervised collinearity pruning and model preprocessing on training rows."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


RIDGE_ALPHAS = np.logspace(-2, 4, 25)
LASSO_ALPHAS = np.geomspace(0.25, 100.0, 25)
PRUNE_CORR_THRESHOLD = 0.95
CATEGORICAL_COLUMNS = ("EQP_ID", "Chamber ID")


class CollinearityPruner(TransformerMixin, BaseEstimator):
    """Learn which redundant features to drop using the training features and target."""

    def __init__(self, threshold=PRUNE_CORR_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y):
        numeric = X.select_dtypes(include=[np.number]).drop(
            columns=list(CATEGORICAL_COLUMNS), errors="ignore"
        )
        names = numeric.columns.to_list()
        correlations = numeric.corr().abs().to_numpy()
        target_rank = pd.Series(np.asarray(y), index=X.index).rank()
        target_corr = numeric.rank().corrwith(target_rank).abs().fillna(0.0).to_numpy()

        dropped = set()
        self.drop_log_ = []
        for i, left in enumerate(names):
            if left in dropped:
                continue
            for j in range(i + 1, len(names)):
                right = names[j]
                correlation = correlations[i, j]
                if right in dropped or not correlation >= self.threshold:
                    continue

                weaker, stronger = (right, left) if target_corr[i] >= target_corr[j] else (left, right)
                dropped.add(weaker)
                self.drop_log_.append(
                    {
                        "Dropped_Feature (被删参数)": weaker,
                        "Kept_Representative (比较中保留参数)": stronger,
                        "Abs_Pearson_Corr (两者相关度)": round(float(correlation), 4),
                    }
                )
                if weaker == left:
                    break

        self.selected_columns_ = [column for column in X.columns if column not in dropped]
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_columns_")
        return X.loc[:, self.selected_columns_]


def categorical_columns(X):
    """Find the identifiers present in the current training features."""
    return [column for column in CATEGORICAL_COLUMNS if column in X.columns]


def numeric_columns(X):
    """Select the remaining model inputs after pruning."""
    return [column for column in X.columns if column not in CATEGORICAL_COLUMNS]


def model_pipeline(estimator, *, scale_numeric=False, prune=False, memory=None):
    """Build a pipeline that learns feature selection, encoding, and scaling during fit."""
    preprocessing = ColumnTransformer(
        [
            ("num", StandardScaler() if scale_numeric else "passthrough", numeric_columns),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns),
        ]
    )
    steps = []
    if prune:
        steps.append(("prune", CollinearityPruner()))
    steps.extend([("prep", preprocessing), ("model", estimator)])
    return Pipeline(steps, memory=memory)


def pruned_linear_search(estimator, alphas, *, seed, memory):
    """Refit the selector on each inner training split while tuning alpha."""
    return GridSearchCV(
        model_pipeline(estimator, scale_numeric=True, prune=True, memory=memory),
        {"model__alpha": alphas},
        scoring="neg_mean_squared_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=seed),
        error_score="raise",
    )
