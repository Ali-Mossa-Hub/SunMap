"""Model factories and the NextDayForecaster bundle (shared by training, evaluation and inference)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.core.config import (HGB_DEFAULT_PARAMS, NEXT_DAY_QUANTILE_PARAMS, QUANTILES, RANGE_QUANTILE_PARAMS,
                             RF_PARAMS, RIDGE_ALPHA, SEED, SPATIAL_GB_PARAMS)


def make_hgb(params: dict | None = None) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(random_state=SEED, **(HGB_DEFAULT_PARAMS if params is None else params))


def make_random_forest():
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(random_state=SEED, **RF_PARAMS))


def make_models() -> dict:
    """Exploration models: Ridge (scaled, median-imputed), RandomForest (median-imputed), HistGB (native NaN)."""
    return {"Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=RIDGE_ALPHA)),
            "RandomForest": make_random_forest(), "HistGB": make_hgb()}


def make_spatial_gb() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(random_state=SEED, **SPATIAL_GB_PARAMS)


def make_range_quantile(q: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=SEED, **RANGE_QUANTILE_PARAMS)


class NextDayForecaster:
    """HistGB (+ optional RF average), anomaly or direct target, + P10/P50/P90 quantile models."""

    def __init__(self, feats, params, anomaly, ensemble):
        self.feats, self.params, self.anomaly, self.ensemble = list(feats), params, anomaly, ensemble

    def fit(self, X: pd.DataFrame, y, clim_next) -> "NextDayForecaster":
        t = y - (clim_next if self.anomaly else 0)
        Xf = X[self.feats]
        self.m1 = make_hgb(self.params).fit(Xf, t)
        self.m2 = make_random_forest().fit(Xf, t) if self.ensemble else None
        self.q = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=SEED,
                                                   **NEXT_DAY_QUANTILE_PARAMS).fit(Xf, t) for q in QUANTILES}
        return self

    def _post(self, p, X):
        return np.clip(p + (X["clim_next"].to_numpy() if self.anomaly else 0), 0, None)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.feats]
        p = self.m1.predict(Xf)
        if self.m2 is not None:
            p = 0.5 * p + 0.5 * self.m2.predict(Xf)
        return self._post(p, X)

    def predict_range(self, X: pd.DataFrame):
        Xf = X[self.feats]
        lo, md, hi = (self._post(self.q[q].predict(Xf), X) for q in QUANTILES)
        return np.minimum(lo, md), md, np.maximum(hi, md)
