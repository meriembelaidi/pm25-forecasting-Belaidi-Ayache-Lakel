# config.py

# Reproducibility
SEED = 42

# Project paths
file_names = ["combined_gee_pm25.csv", "gee_features_daily.csv", "pm25.csv"]


# target
target = "pm25"

# Predictor variables
predictors = [
    "temperature_celsius",
    "pressure_mb",
    "wind_u",
    "wind_v",
    "NO2",
    "CO",
    "O3",
    "AOD"
]

# Engineered temporal, lag, rolling, and cyclical features (from src/features.py)
engineered_predictors = [
    "AOD_lag_1",
    "NO2_lag_1",
    "AOD_difference_1",
    "AOD_rolling_mean_3",
    "AOD_rolling_mean_7",
    "day_of_year_sin",
    "day_of_year_cos",
]

all_predictors = predictors + engineered_predictors

# Variables used for EDA visualizations
variables = [
    "temperature_celsius",
    "pressure_mb",
    "wind_u",
    "wind_v",
    "NO2",
    "CO",
    "O3",
    "AOD",
    "pm25"
]

# Numerical columns
numerical_cols = [
    "latitude",
    "longitude",
    "temperature_celsius",
    "pressure_mb",
    "wind_u",
    "wind_v",
    "NO2",
    "CO",
    "O3",
    "AOD",
    "pm25"
]

# Variables for missingness indicators
sentinel_col = ["NO2", "CO", "O3"]

# Cleaning & splitting thresholds
MIN_STATION_OBS = 10
TEMPORAL_GAP_DAYS = 1
MEDITERRANEAN_LAT_BOUNDS = (30.0, 48.0)
MEDITERRANEAN_LON_BOUNDS = (-10.0, 38.0)
