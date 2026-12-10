"""Training workflow (run offline; the API never trains).

    python -m app.ml.training.train [--data PATH] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.model_selection import ParameterSampler

from app.core import config as C
from app.core.config import DEFAULT_TRAINING, TrainingConfig
from app.core.logging import get_logger
from app.ml.forecaster import NextDayForecaster, make_hgb, make_models, make_range_quantile, make_spatial_gb
from app.ml.preprocessing import data_cleaning as dc
from app.ml.preprocessing import feature_engineering as fe
from app.ml.training import evaluation as ev

log = get_logger(__name__)
TARGET_COL = C.TARGET_COL


def explore_models(Xall: pd.DataFrame, cfg: TrainingConfig) -> pd.DataFrame:
    """Baselines (persistence, climatology) + Ridge/RF/HistGB on feature sets A and B, validated on the val year."""
    m_tr, m_va, _ = fe.chronological_masks(Xall, cfg)
    tr, va = Xall[m_tr], Xall[m_va]
    y_tr, y_va = tr["target_next_day_pv"], va["target_next_day_pv"]
    rows = [{"model": "Persistence", **ev.regression_metrics(y_va, va[TARGET_COL])},
            {"model": "Climatology", **ev.regression_metrics(y_va, va["clim_next"])}]
    for fs_name, fs in [("A: file columns", C.FEATS_A), ("B: engineered", C.FEATS_B)]:
        for name, mdl in make_models().items():
            t0 = time.time()
            mdl.fit(tr[fs], y_tr)
            p = np.clip(mdl.predict(va[fs]), 0, None)
            rows.append({"model": f"{name} [{fs_name}]", **ev.regression_metrics(y_va, p)})
            log.info("%-13s %-16s val MAE=%.4f (%.0fs)", name, fs_name, rows[-1]["MAE"], time.time() - t0)
    explore = pd.DataFrame(rows).set_index("model").sort_values("MAE")
    return ev.add_skill(explore)


def _normalise_params(row: pd.Series) -> dict:
    return {k: (None if pd.isna(v) else (int(v) if k in C.INT_PARAMS else float(v))) for k, v in row.items()}


def tune_hyperparameters(folds, use_anomaly: bool, cfg: TrainingConfig) -> tuple[dict, pd.DataFrame]:
    """Random search over HistGB parameters scored by chronological CV MAE."""
    search = []
    for i, prm in enumerate(ParameterSampler(C.TUNING_SPACE, n_iter=cfg.n_tune_iter, random_state=C.SEED)):
        t0 = time.time()
        s, _ = ev.cv_score(lambda prm=prm: make_hgb(prm), C.FEATS_B, folds, anomaly=use_anomaly)
        search.append({**prm, "cv_MAE": s})
        log.info("[%d/%d] cv_MAE=%.4f (%.0fs) %s", i + 1, cfg.n_tune_iter, s, time.time() - t0, prm)
    search = pd.DataFrame(search).sort_values("cv_MAE").reset_index(drop=True)
    return _normalise_params(search.iloc[0].drop("cv_MAE")), search


def select_features(folds, best_params: dict, use_anomaly: bool, cfg: TrainingConfig):
    """Permutation importance on the last fold's validation year; keep selection only if CV MAE does not worsen."""
    _, a, b = folds[-1]
    ya = ev.model_target(a, use_anomaly)
    model = make_hgb(best_params).fit(a[C.FEATS_B], ya)
    sub = b.sample(min(cfg.permutation_sample, len(b)), random_state=C.SEED)
    ysub = ev.model_target(sub, use_anomaly)
    pi = permutation_importance(model, sub[C.FEATS_B], ysub, scoring="neg_mean_absolute_error",
                                n_repeats=cfg.permutation_repeats, random_state=C.SEED)
    imp = pd.Series(pi.importances_mean, index=C.FEATS_B).sort_values(ascending=False)
    selected = [f for f in C.FEATS_B if imp[f] > cfg.importance_threshold]
    mk = lambda: make_hgb(best_params)
    cv_sel, _ = ev.cv_score(mk, selected, folds, anomaly=use_anomaly)
    cv_full, _ = ev.cv_score(mk, C.FEATS_B, folds, anomaly=use_anomaly)
    log.info("features kept %d/%d | CV MAE selected=%.4f vs all=%.4f", len(selected), len(C.FEATS_B), cv_sel, cv_full)
    return (selected if cv_sel <= cv_full else list(C.FEATS_B)), cv_sel, imp


def run_training(data_path: Path = C.DATA_PATH, out_dir: Path = C.ARTIFACT_DIR,
                 cfg: TrainingConfig = DEFAULT_TRAINING) -> dict:
    """Full pipeline: data -> exploration -> refinement -> test evaluation -> spatial/range -> artifacts."""
    out_dir = Path(out_dir)
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    # 1-2. data, integrity, target
    df = dc.load_dataset(data_path)
    dc.validate_integrity(df)
    sig, twins = dc.find_identical_series(df)
    data = fe.add_target_year(dc.build_next_day_target(df))

    # 3-5. exploration (climatology fitted on years <= train_end only)
    Xall, _ = fe.build_feature_frame(data, df, pd.Timestamp(f"{cfg.train_end}-12-31"), cfg.clim_half_window)
    explore = explore_models(Xall, cfg)
    log.info("Validation (%d):\n%s", cfg.val_year, explore.round(4).to_string())
    del Xall

    # 6. refinement
    folds = ev.make_cv_folds(data, df, cfg)
    pers, clim = ev.cv_baselines(folds)
    hgb_default = lambda: make_hgb()
    cv_direct, _ = ev.cv_score(hgb_default, C.FEATS_B, folds, anomaly=False)
    cv_anom, _ = ev.cv_score(hgb_default, C.FEATS_B, folds, anomaly=True)
    use_anomaly = bool(cv_anom < cv_direct)
    log.info("CV MAE persistence=%.4f climatology=%.4f | HistGB direct=%.4f anomaly=%.4f",
             np.mean(pers), np.mean(clim), cv_direct, cv_anom)
    best_params, search = tune_hyperparameters(folds, use_anomaly, cfg)
    final_feats, cv_sel, imp = select_features(folds, best_params, use_anomaly, cfg)
    mk_best = lambda: make_hgb(best_params)
    cv_ens = ev.cv_ensemble(mk_best, final_feats, use_anomaly, folds)
    cv_single, _ = ev.cv_score(mk_best, final_feats, folds, anomaly=use_anomaly)
    use_ensemble = bool(cv_ens < cv_single)
    log.info("CV MAE single=%.4f ensemble=%.4f -> ensemble used: %s", cv_single, cv_ens, use_ensemble)
    refine = pd.DataFrame({
        "step": ["Persistence", "Climatology", "HistGB default, direct", "HistGB default, anomaly target",
                 "HistGB tuned (+selected target mode)", "+ feature selection", "+ ensemble (HistGB+RF)"],
        "cv_MAE": [np.mean(pers), np.mean(clim), cv_direct, cv_anom, search.loc[0, "cv_MAE"], cv_sel, cv_ens]})
    del folds

    # 7. single final test evaluation: refit on train+val, predict test years once
    Xfin, _ = fe.build_feature_frame(data, df, pd.Timestamp(f"{cfg.val_year}-12-31"), cfg.clim_half_window)
    trv, te = Xfin[Xfin.tgt_year <= cfg.val_year], Xfin[Xfin.tgt_year >= cfg.test_start]
    fc_eval = NextDayForecaster(final_feats, best_params, use_anomaly, use_ensemble).fit(
        trv, trv["target_next_day_pv"], trv["clim_next"])
    test = ev.evaluate_test(fc_eval, te)
    log.info("TEST:\n%s\nP10-P90 coverage %.3f (nominal 0.80)", test["table"].round(4).to_string(), test["coverage_p10_p90"])
    del Xfin, trv, te

    # 8-9. spatial potential + daily range
    centres, dd, mclim, centres_gov = fe.build_spatial_tables(df, sig)
    logo, logo_sum = ev.logo_spatial_validation(mclim)
    range_eval = ev.range_evaluation(dd, cfg)
    log.info("LOGO:\n%s\nmean range coverage %.3f", logo_sum.round(4).to_string(), range_eval.coverage_P10_P90.mean())

    # deployment models (refit on ALL years, as in the notebook's REFIT_ALL=True)
    spatial_gb = make_spatial_gb().fit(mclim[C.SPATIAL_FEATS], mclim[TARGET_COL])
    Xr = fe.daily_range_frame(dd)
    range_models = {q: make_range_quantile(q).fit(Xr, dd[TARGET_COL]) for q in C.QUANTILES}
    X_all, clim_all = fe.build_feature_frame(data, df, pd.Timestamp(data.date.max()), cfg.clim_half_window)
    forecaster = NextDayForecaster(final_feats, best_params, use_anomaly, use_ensemble).fit(
        X_all, X_all["target_next_day_pv"], X_all["clim_next"])
    del X_all

    # 11. artifacts
    greenhouse = fe.build_greenhouse_climate(df)
    recent = df.groupby("governorate", group_keys=False).tail(C.INFERENCE_HISTORY_ROWS).copy()
    metadata = {"artifact_version": C.ARTIFACT_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
                "sklearn_version": sklearn.__version__, "pandas_version": pd.__version__, "seed": C.SEED,
                "data_period": [str(df.date.min().date()), str(df.date.max().date())],
                "governorates": sorted(df.governorate.unique()), "feature_names": final_feats,
                "split": {"train_end": cfg.train_end, "val": cfg.val_year, "test_start": cfg.test_start}}
    artifact = {"forecaster": forecaster, "climatology": clim_all, "range_models": range_models,
                "spatial_gb": spatial_gb, "mclim": mclim, "centres_gov": centres_gov, "feats": final_feats,
                "best_params": best_params, "use_anomaly": use_anomaly, "use_ensemble": use_ensemble,
                "extrapolation_km": C.EXTRAPOLATION_KM, "recent_history": recent, "greenhouse_climate": greenhouse,
                "metadata": metadata}
    path = out_dir / C.ARTIFACT_PATH.name
    joblib.dump(artifact, path)

    explore.round(4).to_csv(reports / "val_model_exploration.csv")
    refine.round(4).to_csv(reports / "refinement_cv_summary.csv", index=False)
    test["table"].round(4).to_csv(reports / "test_metrics.csv")
    test["per_governorate"].round(4).to_csv(reports / "test_mae_by_governorate.csv")
    logo_sum.round(4).to_csv(reports / "spatial_logo_summary.csv")
    range_eval.round(4).to_csv(reports / "daily_range_eval.csv")
    greenhouse.to_csv(reports / "climate_monthly_by_governorate.csv", index=False)
    imp.round(5).to_csv(reports / "permutation_importance.csv", header=["importance"])
    with open(reports / "run_config.json", "w") as f:
        json.dump({"best_params": best_params, "use_anomaly": use_anomaly, "use_ensemble": use_ensemble,
                   "final_features": final_feats, "twins": twins, **{k: v for k, v in metadata.items()
                   if k in ("split", "created_utc", "sklearn_version")}}, f, indent=2)
    log.info("Artifacts saved to %s", path)
    return {"artifact_path": path, "test": test, "explore": explore, "refine": refine, "logo": logo_sum,
            "range_eval": range_eval, "metadata": metadata}


def main() -> None:
    p = argparse.ArgumentParser(description="Train SunMap Syria models and save artifacts.")
    p.add_argument("--data", type=Path, default=C.DATA_PATH)
    p.add_argument("--out", type=Path, default=C.ARTIFACT_DIR)
    a = p.parse_args()
    run_training(a.data, a.out)


if __name__ == "__main__":
    main()
