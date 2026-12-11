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
    PROCESSED_DATA_DIR,
)
from src.preprocessing import (
    audit_raw_data,
    investigate_coordinate_changes,
    analyze_missing_values,
    check_temporal_spatial_coherence,
    load_and_clean_data,
)
from src.features import create_temporal_features
from src.splits import (
    load_shared_dataset,
    check_cleaning_matches_shared,
    split_by_set,
    validate_shared_folds,
    save_fold_summary,
)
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

    # 2. Cleaning (same rules as the professor's shared dataset) + consistency check
    clean_df = load_and_clean_data(RAW_DATA_PATH, save_cleaned=True)
    print(f"Cleaned dataset saved to {CLEANED_DATA_PATH}: {clean_df.shape}")

    shared_df = load_shared_dataset()
    check_cleaning_matches_shared(clean_df, shared_df)  # raises if different
    print(
        f"OK: our cleaning of the raw file reproduces the professor's shared dataset "
        f"({len(shared_df)} rows, {shared_df['sensor_name'].nunique()} stations, "
        f"{shared_df['id'].nunique()} sensor ids)."
    )

    # 3. Exploratory Summary CSVs
    ed_df = generate_exploratory_data_csv(clean_df, EXPLORATORY_DATA_CSV)
    et_df = generate_exploratory_temporal_csv(clean_df, EXPLORATORY_TEMPORAL_CSV)
    print(f"Generated {EXPLORATORY_DATA_CSV} ({len(ed_df)} variables)")
    print(f"Generated {EXPLORATORY_TEMPORAL_CSV} ({len(et_df)} stations)")

    # 4. Feature engineering on the shared rows 
    feat_df = create_temporal_features(shared_df)
    print(f"Engineered features shape: {feat_df.shape}")

    # 5. development (training + validation) vs independent test
    dev_df, test_df = split_by_set(feat_df)
    print(
        f"Shared split: development={len(dev_df)} "
        f"(training={int((feat_df['set'] == 'training').sum())}, "
        f"validation={int((feat_df['set'] == 'validation').sum())}), "
        f"test={len(test_df)} ({test_df['date'].min().date()} to {test_df['date'].max().date()})"
    )
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dev_df.sort_values("row_id").to_csv(PROCESSED_DATA_DIR / "dev.csv", index=False)
    test_df.sort_values("row_id").to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)
    feat_df.sort_values("row_id").to_csv(PROCESSED_DATA_DIR / "features_all.csv", index=False)

    summary = validate_shared_folds(feat_df)
    out = save_fold_summary(summary)
    print(f"Saved fold summary to {out}")


if __name__ == "__main__":
    main()
