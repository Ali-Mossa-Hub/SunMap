"""Synthetic stand-in for final_data.csv — TEST FIXTURE ONLY (never used for real training)."""
import numpy as np
import pandas as pd

from app.core.config import TARGET_COL

GOVS = {"Damascus": (33.51, 36.29, 700.0), "Rif Dimashq": (33.60, 36.50, np.nan),
        "Aleppo": (36.20, 37.16, 380.0), "Latakia": (35.52, 35.79, 10.0), "Homs": (34.73, 36.72, 500.0)}


def make_dataset(start="2014-01-01", end="2019-12-31", seed=0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    dates = pd.date_range(start, end)
    frames, cache = [], {}
    for g, (lat, lon, elev) in GOVS.items():
        if g == "Rif Dimashq":
            f = cache["Damascus"].copy()          # identical PV series (twin), same days
            f["governorate"], f["lat"], f["lon"], f["elevation_m"] = g, lat, lon, elev
            frames.append(f)
            continue
        doy = dates.dayofyear.to_numpy()
        ghi = 5.5 + 2.5 * np.sin(2 * np.pi * (doy - 80) / 365.25) - (lat - 34) * 0.3 + rng.normal(0, .6, len(dates))
        ghi = np.clip(ghi, 0.5, None)
        temp = 18 + 12 * np.sin(2 * np.pi * (doy - 110) / 365.25) + rng.normal(0, 2, len(dates))
        pv = np.clip(ghi * (0.832 - 0.0032 * temp), 0, None)
        f = pd.DataFrame({"governorate": g, "date": dates, "lat": lat, "lon": lon, "elevation_m": elev,
                          "global_horizontal_irradiance_kwh_m2": ghi, "clear_sky_irradiance_kwh_m2": ghi + 1,
                          "air_temperature_celsius": temp,
                          "relative_humidity_percent": 50 + rng.normal(0, 8, len(dates)),
                          "wind_speed_meters_per_second": np.abs(rng.normal(3, 1, len(dates))),
                          "precipitation_millimeters": np.clip(rng.normal(0, 2, len(dates)), 0, None),
                          "atmospheric_clearness_index": np.clip(ghi / (ghi + 1), 0, 1), TARGET_COL: pv})
        f["has_precipitation"] = (f.precipitation_millimeters > 0).astype(int)
        for k in (1, 2, 3, 7):
            f[f"pv_lag{k}"] = f[TARGET_COL].shift(k)
        f["ghi_roll7"] = f.global_horizontal_irradiance_kwh_m2.rolling(7, min_periods=1).mean()
        f["temp_roll7"] = f.air_temperature_celsius.rolling(7, min_periods=1).mean()
        cache[g] = f
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out["year"], out["month"], out["day"] = out.date.dt.year, out.date.dt.month, out.date.dt.day
    out["DOY"] = out.date.dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * out.DOY / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out.DOY / 365.25)
    out["season"] = ((out.month % 12) // 3).map({0: "winter", 1: "spring", 2: "summer", 3: "autumn"})
    return out.drop(columns="date")
