"""Metrics, chronological CV, model comparison, ensemble, spatial (LOGO) and quantile-range evaluation."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.core.config import DEFAULT_TRAINING, QUANTILES, SPATIAL_FEATS, TARGET_COL, TrainingConfig
from app.ml.forecaster import NextDayForecaster, make_random_forest, make_range_quantile, make_spatial_gb
from app.ml.preprocessing.feature_engineering import build_feature_frame, daily_range_frame
from app.utils.helpers import DAYS_PER_MONTH, haversine_km, idw_monthly

Fold = tuple[int, pd.DataFrame, pd.DataFrame]


def regression_metrics(y, p) -> dict:
    return {"MAE": mean_absolute_error(y, p), "RMSE": math.sqrt(mean_squared_error(y, p)), "R2": r2_score(y, p)}


def add_skill(tbl: pd.DataFrame, ref: str = "Persistence", col: str = "skill_vs_persistence_%") -> pd.DataFrame:
    tbl[col] = 100 * (1 - tbl["MAE"] / tbl.loc[ref, "MAE"])
    return tbl


# ------------------------------------------------------------------ chronological CV
def make_cv_folds(data: pd.DataFrame, full_history: pd.DataFrame,
                  cfg: TrainingConfig = DEFAULT_TRAINING) -> list[Fold]:
    """Year-blocked expanding-window folds; climatology is re-fitted on years < k inside every fold."""
    folds = []
    for vy in cfg.cv_val_years:
        Xf, _ = build_feature_frame(data, full_history, pd.Timestamp(f"{vy-1}-12-31"), cfg.clim_half_window)
        folds.append((vy, Xf[Xf.tgt_year < vy], Xf[Xf.tgt_year == vy]))
    return folds


def model_target(a: pd.DataFrame, anomaly: bool):
    return a["target_next_day_pv"] - (a["clim_next"] if anomaly else 0)


def cv_score(make_model: Callable, feats: list[str], folds: list[Fold], anomaly: bool = False):
    maes = []
    for _, a, b in folds:
        mdl = make_model().fit(a[feats], model_target(a, anomaly))
        p = mdl.predict(b[feats]) + (b["clim_next"].to_numpy() if anomaly else 0)
        maes.append(mean_absolute_error(b["target_next_day_pv"], np.clip(p, 0, None)))
    return float(np.mean(maes)), maes


def cv_baselines(folds: list[Fold]) -> tuple[list[float], list[float]]:
    """Persistence and climatology MAE per fold."""
    pers = [mean_absolute_error(b["target_next_day_pv"], b[TARGET_COL]) for _, _, b in folds]
    clim = [mean_absolute_error(b["target_next_day_pv"], b["clim_next"]) for _, _, b in folds]
    return pers, clim


def cv_ensemble(make_best: Callable, feats: list[str], anomaly: bool, folds: list[Fold]) -> float:
    """Average of tuned HistGB and RandomForest on the same CV folds."""
    maes = []
    for _, a, b in folds:
        ya = model_target(a, anomaly)
        m1 = make_best().fit(a[feats], ya)
        m2 = make_random_forest().fit(a[feats], ya)
        p = 0.5 * m1.predict(b[feats]) + 0.5 * m2.predict(b[feats]) + (b["clim_next"].to_numpy() if anomaly else 0)
        maes.append(mean_absolute_error(b["target_next_day_pv"], np.clip(p, 0, None)))
    return float(np.mean(maes))


# ------------------------------------------------------------------ final test evaluation
def evaluate_test(forecaster: NextDayForecaster, te: pd.DataFrame) -> dict:
    """Single final evaluation: model vs persistence vs climatology, quantile coverage, per governorate/season."""
    te = te.copy()
    te["pred"] = forecaster.predict(te)
    te["p10"], te["p50"], te["p90"] = forecaster.predict_range(te)
    y = te["target_next_day_pv"]
    tbl = pd.DataFrame([{"model": "Persistence", **regression_metrics(y, te[TARGET_COL])},
                        {"model": "Climatology", **regression_metrics(y, te["clim_next"])},
                        {"model": "Final model", **regression_metrics(y, te["pred"])}]).set_index("model")
    add_skill(tbl, "Persistence", "skill_vs_persistence_%")
    add_skill(tbl, "Climatology", "skill_vs_climatology_%")

    def per(group):
        return te.groupby(group).apply(lambda d: pd.Series({
            "MAE_model": mean_absolute_error(d.target_next_day_pv, d.pred),
            "MAE_persistence": mean_absolute_error(d.target_next_day_pv, d[TARGET_COL]),
            "MAE_climatology": mean_absolute_error(d.target_next_day_pv, d.clim_next)}))

    return {"table": tbl, "per_governorate": per("governorate"),
            "per_season": per("season") if "season" in te.columns else None,
            "coverage_p10_p90": float(((y >= te.p10) & (y <= te.p90)).mean()),
            "mean_band_width": float((te.p90 - te.p10).mean()), "rows": len(te)}


# ------------------------------------------------------------------ spatial validation (LOGO)
def logo_spatial_validation(mclim: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-one-group-out on monthly climatology: national mean, nearest centre, IDW, GB, IDW+GB.

    Groups already merge identical-series governorates (Damascus + Rif Dimashq) so the twin cannot leak.
    """
    logo = []
    for g_out in mclim.sgroup.unique():
        trn, tst = mclim[mclim.sgroup != g_out], mclim[mclim.sgroup == g_out].sort_values("month")
        q = tst.iloc[0]
        trn_c = trn.drop_duplicates("sgroup")
        nat = trn.groupby("month")[TARGET_COL].mean().reindex(tst.month).to_numpy()
        nn_g = trn_c.iloc[int(np.argmin(haversine_km(q.lat, q.lon, trn_c.lat.to_numpy(), trn_c.lon.to_numpy())))].sgroup
        nn = trn[trn.sgroup == nn_g].sort_values("month")[TARGET_COL].to_numpy()
        idw_all = idw_monthly(trn, q.lat, q.lon)
        idw = np.array([idw_all[m] for m in tst.month])
        gb = make_spatial_gb().fit(trn[SPATIAL_FEATS], trn[TARGET_COL]).predict(tst[SPATIAL_FEATS])
        y = tst[TARGET_COL].to_numpy()
        for name, p in [("National mean", nat), ("Nearest centre", nn), ("IDW", idw), ("GradBoost", gb),
                        ("IDW+GB", 0.5 * idw + 0.5 * gb)]:
            logo.append({"left_out": g_out, "method": name, "monthly_MAE": np.abs(p - y).mean(),
                         "annual_abs_err_kWh_kWp": abs((p * DAYS_PER_MONTH).sum() - (y * DAYS_PER_MONTH).sum())})
    logo = pd.DataFrame(logo)
    summary = logo.groupby("method")[["monthly_MAE", "annual_abs_err_kWh_kWp"]].mean().sort_values("monthly_MAE")
    return logo, summary


def range_evaluation(dd: pd.DataFrame, cfg: TrainingConfig = DEFAULT_TRAINING) -> pd.DataFrame:
    """Daily P10/P50/P90: train on other groups (<= train_end), test on the left-out group (>= test_start)."""
    rows = []
    for g_out in dd.sgroup.unique():
        trn = dd[(dd.sgroup != g_out) & (dd.year <= cfg.train_end)]
        tst = dd[(dd.sgroup == g_out) & (dd.year >= cfg.test_start)]
        Xt, Xs, y = daily_range_frame(trn), daily_range_frame(tst), tst[TARGET_COL].to_numpy()
        qs = {q: make_range_quantile(q).fit(Xt, trn[TARGET_COL]).predict(Xs) for q in QUANTILES}
        nat_med = trn.groupby("month")[TARGET_COL].median().reindex(tst.month).to_numpy()
        rows.append({"left_out": g_out, "coverage_P10_P90": float(((y >= qs[0.1]) & (y <= qs[0.9])).mean()),
                     "band_width": float((qs[0.9] - qs[0.1]).mean()), "MAE_P50": float(np.abs(qs[0.5] - y).mean()),
                     "MAE_national_monthly_median": float(np.abs(nat_med - y).mean())})
    return pd.DataFrame(rows).set_index("left_out")
