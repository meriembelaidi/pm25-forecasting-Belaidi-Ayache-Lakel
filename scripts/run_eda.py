# scripts/run_eda.py

import sys
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config import (
    RAW_DATA_PATH,
    CLEANED_DATA_PATH,
    RESULTS_DIR,
    EXPLORATORY_DATA_CSV,
    EXPLORATORY_TEMPORAL_CSV,
    FOLDS_DIR,
    predictors,
)
from src.preprocessing import (
    audit_raw_data,
    investigate_coordinate_changes,
    analyze_missing_values,
    check_temporal_spatial_coherence,
    load_and_clean_data,
    chronological_split,
)
from src.features import create_temporal_features
from src.splits import create_validation_splits
from src.eda import (
    generate_exploratory_data_csv,
    generate_exploratory_temporal_csv,
    generate_outlier_comparison,
)


def main():
    print("Starting PM2.5 exploratory analysis & preprocessing pipeline...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Raw Data Audit & Coordinate Change Investigation
    raw_df = pd.read_csv(RAW_DATA_PATH)
    audit = audit_raw_data(raw_df)
    print(
        f"Raw dataset: {audit['n_rows']} rows x {audit['n_cols']} cols | "
        f"Stations: {audit['n_unique_sensors']} | "
        f"(sensor_name, date) duplicates: {audit['n_sensor_date_duplicates']} | "
        f"Stations with multiple coords: {audit['n_stations_multiple_coords']} "
        f"(max shift={audit['max_coord_shift_km']} km)"
    )

    coord_df = investigate_coordinate_changes(raw_df)
    coord_df.to_csv(RESULTS_DIR / "coordinate_changes.csv", index=False)
    print(f"Saved coordinate change investigation to {RESULTS_DIR / 'coordinate_changes.csv'}")

    # 2. Cleaning (drop missing/invalid PM2.5, median-merge (sensor_name, date) duplicates)
    clean_df = load_and_clean_data(RAW_DATA_PATH, save_cleaned=True)
    print(f"Cleaned dataset saved to {CLEANED_DATA_PATH}: {clean_df.shape}")


    # 3. Exploratory Summary CSVs (including calendar-aligned ACF/PACF)
    ed_df = generate_exploratory_data_csv(clean_df, EXPLORATORY_DATA_CSV)
    et_df = generate_exploratory_temporal_csv(clean_df, EXPLORATORY_TEMPORAL_CSV)
    print(f"Generated {EXPLORATORY_DATA_CSV} ({len(ed_df)} variables)")
    print(f"Generated {EXPLORATORY_TEMPORAL_CSV} ({len(et_df)} stations)")

    # 4. Feature Engineering & Chronological Split (1-day gap)
    feat_df = create_temporal_features(clean_df)
    print(f"Engineered features shape: {feat_df.shape}")

    train_df, val_df, test_df = chronological_split(feat_df, gap_days=1)
    print(
        f"Chronological split (1-day gap): train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )

    # 5. Validation Splits (Date-blocked Temporal CV with >=1-day gap, Spatial CV, Random CV)
    create_validation_splits(
        train_df, val_df, predictors, output_dir=FOLDS_DIR, gap_days=1
    )
    print(f"Saved CV fold metadata in {FOLDS_DIR}")


if __name__ == "__main__":
    main()
