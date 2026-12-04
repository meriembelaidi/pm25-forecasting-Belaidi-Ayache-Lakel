# features.py
import numpy as np
import pandas as pd


def _assign_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step 8: Create temporal, cyclical, past-only lag, and past-only rolling features
    per station without using any future information (no data leakage).
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).copy()
    out = out.sort_values(["sensor_name", "date"]).reset_index(drop=True)

    # 1. Calendar features
    out["month"] = out["date"].dt.month
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_year"] = out["date"].dt.dayofyear
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["season"] = out["month"].apply(_assign_season)

    # 2. Cyclical encodings (preserve circular continuity Dec->Jan and day 365->1)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    out["day_of_year_sin"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25)
    out["day_of_year_cos"] = np.cos(2 * np.pi * out["day_of_year"] / 365.25)

    # 3. Past-only 1-day lag features (masked across multi-day gaps)
    prev_date = out.groupby("sensor_name")["date"].shift(1)
    day_gap = (out["date"] - prev_date).dt.days

    for col in ["pm25", "AOD", "NO2", "temperature_celsius"]:
        if col in out.columns:
            lag_col = f"{col}_lag_1"
            out[lag_col] = out.groupby("sensor_name")[col].shift(1)
            out.loc[day_gap != 1, lag_col] = np.nan

    if "AOD" in out.columns:
        out["AOD_difference_1"] = out.groupby("sensor_name")["AOD"].diff()
        out.loc[day_gap != 1, "AOD_difference_1"] = np.nan

    # 4. Past-only rolling means computed on true daily calendar per station
    #    using shift(1) so day t only sees [t-w, ..., t-1] and never day t or > t.
    rolling_frames = []
    for sensor, grp in out.groupby("sensor_name", sort=False):
        grp_daily = grp.set_index("date")[["pm25", "AOD"]].asfreq("D")
        roll = pd.DataFrame(index=grp_daily.index)
        roll["sensor_name"] = sensor
        if "pm25" in grp_daily.columns:
            roll["pm25_rolling_mean_3"] = grp_daily["pm25"].shift(1).rolling(window=3, min_periods=2).mean()
            roll["pm25_rolling_mean_7"] = grp_daily["pm25"].shift(1).rolling(window=7, min_periods=3).mean()
        if "AOD" in grp_daily.columns:
            roll["AOD_rolling_mean_3"] = grp_daily["AOD"].shift(1).rolling(window=3, min_periods=2).mean()
            roll["AOD_rolling_mean_7"] = grp_daily["AOD"].shift(1).rolling(window=7, min_periods=3).mean()
        rolling_frames.append(roll.reset_index())

    roll_all = pd.concat(rolling_frames, ignore_index=True)
    out = out.merge(roll_all, on=["sensor_name", "date"], how="left")

    return out