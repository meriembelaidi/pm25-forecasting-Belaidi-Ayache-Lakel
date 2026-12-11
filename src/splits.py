# splits.py

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    SHARED_DATASET_PATH,
    SHARED_FOLD_PATHS,
    SHARED_TARGET_COL,
    FOLD_SUMMARY_CSV,
    target,
)

FOLD_KINDS = ("standard", "temporal", "spatial")


# loading
def load_shared_dataset(path=None, rename_target: bool = True) -> pd.DataFrame:
    """Load the professor's dataset. The target column ``target`` is renamed to
    the project's internal name (``pm25``) unless ``rename_target=False``"""
    p = Path(path) if path is not None else SHARED_DATASET_PATH
    df = pd.read_csv(p)
    df["date"] = pd.to_datetime(df["date"])
    if not (df["row_id"].to_numpy() == np.arange(len(df))).all():
        raise ValueError("row_id must be 0..N-1 in file order")
    if rename_target and SHARED_TARGET_COL in df.columns and target != SHARED_TARGET_COL:
        df = df.rename(columns={SHARED_TARGET_COL: target})
    return df


def load_shared_folds(kind: str, path=None):
    """Return a list of ``(train_row_ids, validation_row_ids)`` numpy arrays"""
    if kind not in FOLD_KINDS:
        raise ValueError(f"kind must be one of {FOLD_KINDS}")
    p = Path(path) if path is not None else SHARED_FOLD_PATHS[kind]
    with open(p, encoding="utf-8") as f:
        raw = json.load(f)
    raw = sorted(raw, key=lambda d: d["fold"])
    return [
        (np.asarray(d["train_indices"], dtype=int),
         np.asarray(d["validation_indices"], dtype=int))
        for d in raw
    ]


def select_rows(df: pd.DataFrame, row_ids) -> pd.DataFrame:
    """Rows of ``df`` whose ``row_id`` is in ``row_ids`` (order of ``row_ids``)"""
    return df.set_index("row_id", drop=False).loc[np.asarray(row_ids)].reset_index(drop=True)


def split_by_set(df: pd.DataFrame):
    """Return ``(development_df, test_df)`` using the professor's ``set`` column
    development = training + validation, test = independent final test period"""
    development_df = df[df["set"].isin(["training", "validation"])].copy()
    test_df = df[df["set"] == "test"].copy()
    return development_df, test_df


# --------------------------------------------------------------- validation
def check_cleaning_matches_shared(clean_df: pd.DataFrame, shared_df: pd.DataFrame,
                                  raise_on_error: bool = True) -> dict:
    """Check that our own cleaning of the raw file gives the shared dataset"""
    problems = []
    if len(clean_df) != len(shared_df):
        problems.append(f"row count differs: ours={len(clean_df)} shared={len(shared_df)}")
    else:
        a = clean_df.reset_index(drop=True)
        b = shared_df.reset_index(drop=True)
        for col in ["id", "sensor_name"]:
            if not (a[col].to_numpy() == b[col].to_numpy()).all():
                problems.append(f"column {col} differs (or row order differs)")
        if not (pd.to_datetime(a["date"]).to_numpy() == b["date"].to_numpy()).all():
            problems.append("column date differs (or row order differs)")
        for col in ["latitude", "longitude", "temperature_celsius", "pressure_mb",
                    "wind_u", "wind_v", "NO2", "CO", "O3", "AOD", target]:
            if not np.allclose(a[col].to_numpy(float), b[col].to_numpy(float),
                               rtol=0, atol=1e-9, equal_nan=True):
                problems.append(f"column {col} differs")
    report = {"ok": not problems, "n_ours": int(len(clean_df)),
              "n_shared": int(len(shared_df)), "problems": problems}
    if problems and raise_on_error:
        raise AssertionError("Cleaned data does not match the shared dataset: " + "; ".join(problems))
    return report


def validate_shared_folds(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:

    dev_ids = set(df.loc[df["set"].isin(["training", "validation"]), "row_id"])
    by_id = df.set_index("row_id")
    rows, errors = [], []

    for kind in FOLD_KINDS:
        folds = load_shared_folds(kind)
        all_val = []
        for i, (tr, va) in enumerate(folds):
            tr_set, va_set = set(tr.tolist()), set(va.tolist())
            if tr_set & va_set:
                errors.append(f"{kind} fold {i}: train/validation overlap")
            if not (tr_set | va_set) <= dev_ids:
                errors.append(f"{kind} fold {i}: uses rows outside the development set")
            tr_df, va_df = by_id.loc[tr], by_id.loc[va]
            gap = np.nan
            if kind == "temporal":
                gap = (va_df["date"].min() - tr_df["date"].max()).days - 1
                if tr_df["date"].max() >= va_df["date"].min():
                    errors.append(f"temporal fold {i}: train not strictly before validation")
            if kind == "spatial" and set(tr_df["id"]) & set(va_df["id"]):
                errors.append(f"spatial fold {i}: a sensor id is in train and validation")
            all_val.extend(va.tolist())
            rows.append({
                "scheme": kind, "fold": i,
                "n_train": len(tr), "n_validation": len(va),
                "train_start": tr_df["date"].min().date(), "train_end": tr_df["date"].max().date(),
                "val_start": va_df["date"].min().date(), "val_end": va_df["date"].max().date(),
                "gap_days": gap,
                "n_train_ids": tr_df["id"].nunique(), "n_val_ids": va_df["id"].nunique(),
                "n_ids_in_both": len(set(tr_df["id"]) & set(va_df["id"])),
            })
        if len(all_val) != len(set(all_val)):
            errors.append(f"{kind}: a row is in the validation part of two folds")
        if kind in ("standard", "spatial") and set(all_val) != dev_ids:
            errors.append(f"{kind}: validation folds do not cover the development set")
        if kind == "temporal" and not set(all_val) <= dev_ids:
            errors.append("temporal: validation folds leave the development set")

    summary = pd.DataFrame(rows)
    if verbose:
        print(summary.to_string(index=False))
    if errors:
        raise AssertionError("Fold validation failed:\n- " + "\n- ".join(errors))
    if verbose:
        print("All shared folds are valid.")
    return summary


def save_fold_summary(summary: pd.DataFrame, path=None) -> Path:
    p = Path(path) if path is not None else FOLD_SUMMARY_CSV
    p.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(p, index=False)
    return p
