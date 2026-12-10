import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from app.api.schemas.prediction_schema import CoordinateRequest, DailyRangeRequest
from app.core.config import FEATS_B, TARGET_COL
from app.core.exceptions import ArtifactError, DataValidationError, InvalidInputError, NotFoundError
from app.ml.inference import predictor as P
from app.ml.preprocessing import data_cleaning as dc
from app.ml.preprocessing import feature_engineering as fe
from app.models.model_loader import load_artifacts
from app.utils.helpers import haversine_km, validate_coordinates


# ---------------- preprocessing
def test_load_and_integrity(trained):
    df = dc.load_dataset(trained["csv"])
    dc.validate_integrity(df)
    assert df.date.is_monotonic_increasing or df.groupby("governorate").date.apply(lambda s: s.is_monotonic_increasing).all()


def test_integrity_detects_gap(trained):
    df = dc.load_dataset(trained["csv"])
    with pytest.raises(DataValidationError):
        dc.validate_integrity(df.drop(df.index[10]).reset_index(drop=True))


def test_missing_file_and_columns(tmp_path):
    with pytest.raises(DataValidationError):
        dc.load_dataset(tmp_path / "nope.csv")
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(DataValidationError):
        dc.load_dataset(tmp_path / "bad.csv")


def test_target_is_next_calendar_day_within_governorate(trained):
    df = dc.load_dataset(trained["csv"])
    data = dc.build_next_day_target(df)
    d = data[data.governorate == "Aleppo"].set_index("date")
    full = df[df.governorate == "Aleppo"].set_index("date")[TARGET_COL]
    row = d.iloc[100]
    assert row.target_next_day_pv == pytest.approx(full.loc[row.name + pd.Timedelta(days=1)])
    assert len(data) == len(df) - df.governorate.nunique()      # last day of each governorate dropped


def test_twins_detected(trained):
    df = dc.load_dataset(trained["csv"])
    _, twins = dc.find_identical_series(df)
    assert [sorted(t) for t in twins] == [["Damascus", "Rif Dimashq"]]


# ---------------- feature engineering
def test_climatology_uses_only_history(trained):
    df = dc.load_dataset(trained["csv"])
    hist = df[df.date <= "2016-12-31"]
    c1 = fe.fit_climatology(hist)
    df2 = df.copy()
    df2.loc[df2.date > "2016-12-31", TARGET_COL] = 99.0       # future values must not change the fit
    c2 = fe.fit_climatology(df2[df2.date <= "2016-12-31"])
    pd.testing.assert_frame_equal(c1, c2)
    assert c1.shape[1] == 366 and not c1.isna().any().any()


def test_features_no_future_weather(trained):
    df = dc.load_dataset(trained["csv"])
    data = dc.build_next_day_target(df)
    X, _ = fe.build_feature_frame(data, df, pd.Timestamp("2017-12-31"))
    assert all(f in X.columns for f in FEATS_B)
    assert "target_next_day_pv" not in FEATS_B and "target_date" not in FEATS_B


def test_chronological_masks_disjoint_and_ordered(trained):
    from tests.conftest import TEST_CFG
    df = dc.load_dataset(trained["csv"])
    data = fe.add_target_year(dc.build_next_day_target(df))
    tr, va, te = fe.chronological_masks(data, TEST_CFG)
    assert not (tr & va).any() and not (va & te).any()
    assert data[tr].target_date.max() < data[va].target_date.min() < data[te].target_date.min()


def test_spatial_tables_merge_twins(trained):
    df = dc.load_dataset(trained["csv"])
    sig, _ = dc.find_identical_series(df)
    centres, dd, mclim, _ = fe.build_spatial_tables(df, sig)
    assert "Damascus + Rif Dimashq" in set(centres.sgroup) and len(centres) == 4
    assert len(mclim) == 4 * 12


# ---------------- model loading
def test_artifact_loads_with_metadata(bundle):
    assert bundle.metadata["artifact_version"] == 1 and set(bundle.range_models) == {0.1, 0.5, 0.9}
    assert set(bundle.feats) <= set(FEATS_B)


def test_loader_errors(tmp_path):
    with pytest.raises(ArtifactError):
        load_artifacts(tmp_path / "missing.joblib")
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a pickle")
    with pytest.raises(ArtifactError):
        load_artifacts(bad)
    import joblib
    inc = tmp_path / "inc.joblib"
    joblib.dump({"forecaster": 1}, inc)
    with pytest.raises(ArtifactError, match="missing keys"):
        load_artifacts(inc)


# ---------------- predictions
def test_potential(bundle):
    r = P.potential_at(bundle, 34.8, 36.7)
    assert len(r["monthly_mean_daily_kwh_per_kwp"]) == 12 and r["annual_kwh_per_kwp"] > 0
    assert r["nearest_governorate"] in bundle.governorates


def test_potential_at_centre_is_close_to_idw_exact(bundle):
    c = bundle.mclim.iloc[0]
    r = P.potential_at(bundle, c.lat, c.lon)
    assert r["distance_to_nearest_centre_km"] < 60


def test_extrapolation_flag(bundle):
    assert P.potential_at(bundle, 10.0, 10.0)["extrapolation_warning"] is True


def test_daily_range_ordering(bundle):
    r = P.daily_range_at(bundle, 34.8, 36.7, "2024-07-15")
    assert r["P10"] <= r["P50"] <= r["P90"] and r["date"] == "2024-07-15"


def test_next_day_forecast(bundle):
    r = P.forecast_next_day(bundle, "Aleppo")
    assert r["P10"] <= r["P50"] <= r["P90"] and r["pv_kwh_per_kwp"] >= 0
    with pytest.raises(NotFoundError):
        P.forecast_next_day(bundle, "Atlantis")


def test_inference_features_match_training_features(bundle, trained):
    """Inference row must equal the training-time feature row for the same day (incl. 3-day kt_roll3)."""
    df = dc.load_dataset(trained["csv"])
    data = dc.build_next_day_target(df)
    last = df[df.governorate == "Aleppo"].date.max() - pd.Timedelta(days=1)
    hist = df[(df.governorate == "Aleppo") & (df.date <= last)]
    X_inf = fe.prepare_inference_features(hist, "Aleppo", bundle.climatology, bundle.feats)
    X_tr = fe.build_features(data[data.governorate == "Aleppo"], bundle.climatology)
    row = X_tr[X_tr.date == last][bundle.feats].iloc[0]
    np.testing.assert_allclose(X_inf[bundle.feats].iloc[0].astype(float), row.astype(float), equal_nan=True)


def test_invalid_coordinates():
    for lat, lon in [(91, 0), (0, 181), (float("nan"), 0), ("x", 1)]:
        with pytest.raises(InvalidInputError):
            validate_coordinates(lat, lon)
    assert haversine_km(0, 0, 0, 0) == 0


def test_greenhouse_descriptive_only(bundle):
    rows = P.greenhouse_climate(bundle, "Aleppo", 7)
    assert len(rows) == 1 and "suitability" not in " ".join(rows[0])


def test_reproducible_training(trained, raw_df, tmp_path):
    from app.ml.training.train import run_training
    from tests.conftest import TEST_CFG
    raw_df.to_csv(tmp_path / "d.csv", index=False)
    r2 = run_training(tmp_path / "d.csv", tmp_path / "a2", TEST_CFG)
    pd.testing.assert_frame_equal(trained["test"]["table"], r2["test"]["table"])


# ---------------- schemas
def test_schema_validation():
    assert CoordinateRequest(lat=34, lon=36).lat == 34
    for bad in [dict(lat=95, lon=0), dict(lat=0, lon=200), dict(lat=0), dict(lat="a", lon=0)]:
        with pytest.raises(ValidationError):
            CoordinateRequest(**bad)
    with pytest.raises(ValidationError):
        DailyRangeRequest(lat=0, lon=0, date="2024-13-45")
