# splits.py
import json
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from sklearn.model_selection import TimeSeriesSplit, GroupKFold, KFold
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from src.config import SEED, FOLDS_DIR


def _fallback_timeseries_split(n_samples: int, n_splits: int = 5, gap: int = 0):
    fold_size = n_samples // (n_splits + 1)
    splits = []
    for k in range(1, n_splits + 1):
        val_start = k * fold_size
        val_end = (k + 1) * fold_size if k < n_splits else n_samples
        train_end = max(0, val_start - gap)
        splits.append((np.arange(0, train_end), np.arange(val_start, val_end)))
    return splits


def _fallback_group_kfold(groups: pd.Series, n_splits: int = 5):
    unique_groups = np.array(sorted(groups.unique()))
    buckets = np.array_split(unique_groups, n_splits)
    splits = []
    for b in buckets:
        val_mask = groups.isin(b).to_numpy()
        splits.append((np.where(~val_mask)[0], np.where(val_mask)[0]))
    return splits


def _fallback_kfold(n_samples: int, n_splits: int = 5, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_samples)
    buckets = np.array_split(idx, n_splits)
    splits = []
    for i in range(n_splits):
        val_idx = buckets[i]
        train_idx = np.concatenate([buckets[j] for j in range(n_splits) if j != i])
        splits.append((train_idx, val_idx))
    return splits


def create_validation_splits(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    predictors,
    output_dir=None,
    n_splits: int = 5,
    gap_days: int = 1,
):
    
    out_path = Path(output_dir) if output_dir is not None else FOLDS_DIR
    out_path.mkdir(parents=True, exist_ok=True)

    development_df = pd.concat([train_df, validation_df], ignore_index=True)
    development_df["date"] = pd.to_datetime(development_df["date"], errors="coerce")
    development_df = development_df.dropna(subset=["date"]).sort_values(["date", "sensor_name"]).reset_index(drop=True)

    X_development = development_df[predictors]

    # 1. Temporal cross-validation (split on unique sorted dates, never row indices)
    unique_dates = np.array(sorted(development_df["date"].unique()))
    if SKLEARN_AVAILABLE:
        tscv = TimeSeriesSplit(n_splits=n_splits, gap=0)
        date_folds = list(tscv.split(unique_dates))
    else:
        date_folds = _fallback_timeseries_split(len(unique_dates), n_splits=n_splits, gap=0)

    temporal_folds = []
    temporal_summary = []
    for i, (tr_date_idx, va_date_idx) in enumerate(date_folds, start=1):
        val_dates = unique_dates[va_date_idx]
        val_start_date = pd.Timestamp(val_dates[0])
        # Enforce at least `gap_days` full calendar days skipped between train_max and val_min
        train_cutoff_date = val_start_date - pd.Timedelta(days=gap_days + 1)

        candidate_train_dates = pd.to_datetime(unique_dates[tr_date_idx])
        train_dates = candidate_train_dates[candidate_train_dates <= train_cutoff_date]

        tr_idx = np.where(development_df["date"].isin(train_dates))[0]
        va_idx = np.where(development_df["date"].isin(val_dates))[0]
        temporal_folds.append((tr_idx, va_idx))

        tr_sub = development_df.iloc[tr_idx]
        va_sub = development_df.iloc[va_idx]
        actual_gap_days = int((va_sub["date"].min() - tr_sub["date"].max()).days - 1)

        temporal_summary.append({
            "fold": i,
            "strategy": "DateBlocked_TimeSeriesSplit",
            "gap_days_requested": int(gap_days),
            "actual_gap_days": actual_gap_days,
            "train_size": int(len(tr_idx)),
            "validation_size": int(len(va_idx)),
            "train_date_min": str(tr_sub["date"].min().date()),
            "train_date_max": str(tr_sub["date"].max().date()),
            "val_date_min": str(va_sub["date"].min().date()),
            "val_date_max": str(va_sub["date"].max().date()),
            "n_train_stations": int(tr_sub["sensor_name"].nunique()),
            "n_val_stations": int(va_sub["sensor_name"].nunique()),
        })

    with open(out_path / "temporal_cv.json", "w", encoding="utf-8") as f:
        json.dump(temporal_summary, f, indent=4)

    # 2. Spatial cross-validation
    groups = development_df["sensor_name"]
    if SKLEARN_AVAILABLE:
        gkf = GroupKFold(n_splits=n_splits)
        spatial_folds = list(gkf.split(X_development, groups=groups))
    else:
        spatial_folds = _fallback_group_kfold(groups, n_splits=n_splits)

    spatial_summary = []
    for i, (tr_idx, va_idx) in enumerate(spatial_folds, start=1):
        tr_sub = development_df.iloc[tr_idx]
        va_sub = development_df.iloc[va_idx]
        spatial_summary.append({
            "fold": i,
            "strategy": "GroupKFold_by_sensor_name",
            "train_size": int(len(tr_idx)),
            "validation_size": int(len(va_idx)),
            "n_train_stations": int(tr_sub["sensor_name"].nunique()),
            "n_val_stations": int(va_sub["sensor_name"].nunique()),
            "val_stations": sorted(va_sub["sensor_name"].unique().tolist()),
        })

    with open(out_path / "spatial_cv.json", "w", encoding="utf-8") as f:
        json.dump(spatial_summary, f, indent=4)

    # 3. Random cross-validation
    if SKLEARN_AVAILABLE:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        random_folds = list(kf.split(X_development))
    else:
        random_folds = _fallback_kfold(len(X_development), n_splits=n_splits, seed=SEED)

    random_summary = []
    for i, (tr_idx, va_idx) in enumerate(random_folds, start=1):
        random_summary.append({
            "fold": i,
            "strategy": "RandomKFold_leakage_benchmark_only",
            "train_size": int(len(tr_idx)),
            "validation_size": int(len(va_idx)),
        })

    with open(out_path / "random_cv.json", "w", encoding="utf-8") as f:
        json.dump(random_summary, f, indent=4)

    return temporal_folds, spatial_folds, random_folds