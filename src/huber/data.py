"""Load the data and build leak-free features (reuses the Part 1 modules)."""
import numpy as np
import pandas as pd

from src.preprocessing import load_and_clean_data
from src.features import create_temporal_features
from src.huber import config as C

WEATHER_SAT = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v",
               "NO2", "CO", "O3", "AOD"]
GASES = ["NO2", "CO", "O3"]                     # Sentinel-5P, section 5.3.1
CALENDAR = ["day_of_year_sin", "day_of_year_cos"]


def _lag(df, col, k):
    """Value of `col` exactly k calendar days earlier at the same sensor id.
    Returns NaN across gaps, so lags never jump over missing days."""
    past = df[["id", "date", col]].copy()
    past["date"] += pd.Timedelta(days=k)
    return df[["id", "date"]].merge(past, on=["id", "date"], how="left")[col].to_numpy()


def load_data(scenario=C.SCENARIO):
    """Return (dataframe ordered by row_id, list of input features)."""
    # Same cleaning as Part 1, so row_id matches the saved fold files
    df = create_temporal_features(load_and_clean_data())
    df = df.sort_values("row_id").reset_index(drop=True)
    assert (df["row_id"].to_numpy() == np.arange(len(df))).all(), "row_id mismatch"

    if scenario == "forecast":
        for col in WEATHER_SAT:
            df[f"{col}_lag_1"] = _lag(df, col, 1)
        df["AOD_change_lag_1"] = df["AOD_lag_1"] - _lag(df, "AOD", 2)
        features = (["pm25_lag_1", "pm25_rolling_mean_3", "pm25_rolling_mean_7"]
                    + [f"{c}_lag_1" for c in WEATHER_SAT]
                    + ["AOD_change_lag_1", "AOD_rolling_mean_3", "AOD_rolling_mean_7"]
                    + CALENDAR)
        gas_cols = [f"{c}_lag_1" for c in GASES]
    elif scenario == "nowcast":
        features = (WEATHER_SAT
                    + ["AOD_lag_1", "NO2_lag_1", "temperature_celsius_lag_1",
                       "AOD_difference_1", "AOD_rolling_mean_3", "AOD_rolling_mean_7"]
                    + CALENDAR)
        gas_cols = GASES
    else:
        raise ValueError("scenario must be 'forecast' or 'nowcast'")

    # Missingness indicators: a row-wise flag, nothing is learned, so no leakage
    for col in gas_cols:
        df[f"{col}_missing"] = df[col].isna().astype(int)
        features.append(f"{col}_missing")

    # id, sensor_name, latitude, longitude are deliberately NOT features (6.4.3)
    return df, features
