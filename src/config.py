# config.py
from pathlib import Path

# Reproducibility
SEED = 42

# Project metadata
MODEL_ID = "huber_pm25"
MODEL_GROUP = "G3"

# Directory paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "Figures"
FOLDS_DIR = PROJECT_ROOT / "folds"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SHARED_DATA_DIR = DATA_DIR / "shared"

# Key file paths
RAW_DATA_PATH = RAW_DATA_DIR / "combined_gee_pm25.csv"
PM25_RAW_PATH = RAW_DATA_DIR / "pm25.csv"
CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "data_cleaned.csv"
EXPLORATORY_DATA_CSV = RESULTS_DIR / "Exploratory_Data.csv"
EXPLORATORY_TEMPORAL_CSV = RESULTS_DIR / "Exploratory_temporal.csv"


SHARED_DATASET_PATH = SHARED_DATA_DIR / "shared_cleaned_dataset.csv"
SHARED_FOLD_PATHS = {
    "standard": FOLDS_DIR / "folds_standard.json",   # shuffled 5-fold on the development set
    "temporal": FOLDS_DIR / "folds_temporal.json",   # expanding window, 1-day gap
    "spatial": FOLDS_DIR / "folds_spatial.json",     # grouped by sensor `id`
}
SHARED_TARGET_COL = "target"
FOLD_SUMMARY_CSV = RESULTS_DIR / "fold_summary.csv"

# Cleaning rules that reproduce the shared dataset from the raw file
MIN_OBS_PER_STATION = 100 

# Raw files list (gee_features_daily.csv is optional if too large for repo)
file_names = ["combined_gee_pm25.csv", "gee_features_daily.csv", "pm25.csv"]

# Target variable (never imputed)
target = "pm25"

# Identifiers & spatiotemporal metadata (excluded from predictors, kept for splits/traceability)
id_cols = ["id", "sensor_name", "date", "datetime_utc"]
spatial_cols = ["latitude", "longitude"]

# Base predictor variables
predictors = [
    "temperature_celsius",
    "pressure_mb",
    "wind_u",
    "wind_v",
    "NO2",
    "CO",
    "O3",
    "AOD",
]

# Engineered temporal, lag, rolling, and cyclical features (from src/features.py)
engineered_predictors = [
    "pm25_lag_1",
    "pm25_rolling_mean_3",
    "pm25_rolling_mean_7",
    "AOD_lag_1",
    "NO2_lag_1",
    "temperature_celsius_lag_1",
    "AOD_difference_1",
    "AOD_rolling_mean_3",
    "AOD_rolling_mean_7",
    "month_sin",
    "month_cos",
    "day_of_year_sin",
    "day_of_year_cos",
]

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
    "pm25",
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
    "pm25",
]

# Variables with notable missingness for missingness indicator flags
sentinel_col = ["NO2", "CO", "O3"]



