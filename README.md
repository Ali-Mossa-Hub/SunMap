# SunMap Syria — ML backend

Refactor of `SunMap Syria Pipeline.ipynb` into a modular backend. ML methodology is unchanged
(see "Differences vs notebook" below).

## Architecture
```
app/
  core/         config.py (all paths/seeds/hyper-params/splits), logging.py, exceptions.py
  utils/        helpers.py (haversine, IDW, cyclic frames, coordinate validation)
  ml/
    forecaster.py              model factories + NextDayForecaster (shared train/inference)
    preprocessing/             data_cleaning.py (load, integrity, target) · feature_engineering.py (climatology, features, spatial tables)
    training/                  train.py (workflow, tuning, selection, artifacts) · evaluation.py (metrics, CV, LOGO, range eval)
    inference/predictor.py     potential_at, daily_range_at, forecast_next_day, app_response, greenhouse_climate
  models/       model_loader.py (validated, cached loading) · trained/ (artifacts)
  services/     prediction_service.py
  api/          routes/prediction.py · schemas/prediction_schema.py
  main.py       FastAPI app
tests/          pytest suite (synthetic fixture; never used for real training)
```
Training and API are independent: the API only loads `app/models/trained/sunmap_models.joblib` once.

## Setup
```
pip install -r requirements.txt
```
Dataset: `datasets/processed/final_data.csv` (override with `SUNMAP_DATA_PATH`). Required columns are listed in
`app/core/config.py::REQUIRED_COLUMNS`; daily rows, no gaps, `pv_lag1` = yesterday's PV.

## Train
```
python -m app.ml.training.train [--data PATH] [--out DIR]
```
Writes `sunmap_models.joblib` (models, climatology, spatial tables, recent history, greenhouse table, metadata with
versions/features) and `reports/*.csv|json` (validation, CV, test, LOGO, range, importance) to `app/models/trained/`.

## Run API
```
uvicorn app.main:app --reload      # docs at /docs
pytest -q
```

## Endpoints (`/api/v1`)
| Method | Path | Body / query |
|---|---|---|
| GET | `/health`, `/governorates` | |
| POST | `/predict/potential` | `{"lat","lon"}` |
| POST | `/predict/daily-range` | `{"lat","lon","date"}` |
| POST | `/predict/next-day` | `{"governorate"}` |
| POST | `/predict/location` | `{"lat","lon","date"?}` combined |
| GET | `/greenhouse/climate` | `?governorate=&month=` (descriptive only) |

```
POST /api/v1/predict/daily-range  {"lat":34.8,"lon":36.7,"date":"2024-07-15"}
-> {"date":"2024-07-15","P10":..,"P50":..,"P90":..}
POST /api/v1/predict/potential {"lat":95,"lon":0}
-> 422 {"error":{"code":"invalid_input","message":"lat: Input should be less than or equal to 90"}}
```
Errors: 422 invalid input, 404 unknown governorate, 503 model/prediction unavailable, 500 generic (no internals).

## Differences vs notebook
1. **Next-day inference uses the last 3 rows** of a governorate (notebook used 1), so the 3-day rolling `kt_roll3` matches training.
   Only changes output if `kt_roll3` is among the selected features.
2. Plots/figures removed (no matplotlib/seaborn dependency); `assert`s became `DataValidationError`.
3. Artifact additionally stores `recent_history` (last 3 rows/governorate), `greenhouse_climate`, `metadata`.
   Legacy notebook artifacts are rejected/unusable (class was pickled as `__main__.NextDayForecaster`) — retrain.
4. Speed-only changes with identical results: IDW computed once per left-out group; spatial GB predicted in one batch.

## Recommendations (NOT implemented)
- Climatology for the train split is fitted on dates ≤ 31 Dec of the train end year, so the first target day (1 Jan) of the next year
  uses a climatology that has seen up to its previous day — harmless but worth documenting.
- Next-day forecasts use stored observations, not live data; wire a NASA POWER/ERA5 feed through `forecast_next_day(history=...)`.
- Quantile coverage is below the nominal 80% on synthetic data; check real-data coverage and consider calibration.
- `hash()`-based twin detection could be replaced by a byte-level digest for clarity.
