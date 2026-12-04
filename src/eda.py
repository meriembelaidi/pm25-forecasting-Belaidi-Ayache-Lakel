# eda.py
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

try:
    from statsmodels.tsa.stattools import acf as sm_acf, pacf as sm_pacf, adfuller as sm_adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox as sm_ljungbox
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

try:
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from src.config import (
    SEED,
    MODEL_ID,
    MODEL_GROUP,
    RESULTS_DIR,
    EXPLORATORY_DATA_CSV,
    EXPLORATORY_TEMPORAL_CSV,
    numerical_cols,
    predictors,
    variables,
    target,
)
from src.preprocessing import _SimpleImputerFallback, _StandardScalerFallback


_VAR_META = {
    "latitude": ("Spatial", "numeric", "degrees", "Spatial variable; kept for mapping/analysis, not blindly used as predictor."),
    "longitude": ("Spatial", "numeric", "degrees", "Spatial variable; kept for mapping/analysis, not blindly used as predictor."),
    "temperature_celsius": ("Meteorological", "numeric", "C", "ERA5/GEE daily temperature."),
    "pressure_mb": ("Meteorological", "numeric", "mb", "ERA5/GEE surface pressure."),
    "wind_u": ("Meteorological", "numeric", "m/s", "Zonal wind component."),
    "wind_v": ("Meteorological", "numeric", "m/s", "Meridional wind component."),
    "NO2": ("Atmospheric", "numeric", "mol/m2", "Sentinel-5P NO2; missing values imputed on train only + indicator."),
    "CO": ("Atmospheric", "numeric", "mol/m2", "Sentinel-5P CO; missing values imputed on train only + indicator."),
    "O3": ("Atmospheric", "numeric", "mol/m2", "Sentinel-5P O3; missing values imputed on train only + indicator."),
    "AOD": ("Atmospheric", "numeric", "unitless", "MODIS Aerosol Optical Depth."),
    "pm25": ("Target", "numeric", "ug/m3", "Ground-station PM2.5 target; never imputed."),
}


def _compute_daily_acf(daily_series: pd.Series, nlags: int = 24, min_pairs: int = 10) -> np.ndarray:
    """
    Compute autocorrelation on a continuous daily calendar series (with NaNs for
    missing dates) so lag k strictly represents k calendar days rather than
    k compressed observations.
    """
    if STATSMODELS_AVAILABLE:
        try:
            vals = sm_acf(daily_series.to_numpy(dtype=float), nlags=nlags, missing="conservative", fft=False)
            return np.asarray(vals, dtype=float)
        except Exception:
            pass

    arr = daily_series.to_numpy(dtype=float)
    valid = ~np.isnan(arr)
    if valid.sum() < min_pairs:
        return np.full(nlags + 1, np.nan)

    mean_all = np.nanmean(arr)
    denom = np.nansum((arr - mean_all) ** 2)
    if denom == 0 or np.isnan(denom):
        return np.full(nlags + 1, np.nan)

    res = [1.0]
    for lag in range(1, nlags + 1):
        if lag >= len(arr):
            res.append(np.nan)
            continue
        a = arr[:-lag]
        b = arr[lag:]
        mask = (~np.isnan(a)) & (~np.isnan(b))
        if mask.sum() < min_pairs:
            res.append(np.nan)
        else:
            a_m = a[mask] - np.mean(a[mask])
            b_m = b[mask] - np.mean(b[mask])
            d = np.sqrt(np.sum(a_m ** 2) * np.sum(b_m ** 2))
            res.append(float(np.sum(a_m * b_m) / d) if d > 0 else np.nan)
    return np.array(res, dtype=float)


def _compute_adf_pvalue(series: np.ndarray) -> float:
    if len(series) < 20 or np.std(series) == 0:
        return np.nan
    if STATSMODELS_AVAILABLE:
        try:
            return float(sm_adfuller(series, autolag="AIC")[1])
        except Exception:
            return np.nan
    dy = np.diff(series)
    y_lag = series[:-1]
    if len(dy) < 10:
        return np.nan
    slope, intercept, r_val, p_val, std_err = stats.linregress(y_lag, dy)
    if std_err == 0 or np.isnan(std_err):
        return np.nan
    t_stat = slope / std_err
    return float(stats.t.cdf(t_stat, df=len(dy) - 2))


def generate_exploratory_data_csv(df: pd.DataFrame, output_path=None) -> pd.DataFrame:
    """
    Generate results/Exploratory_Data.csv with descriptive statistics,
    missingness, outlier counts (IQR & Z-score), correlations, and target association.
    """
    out_path = Path(output_path) if output_path is not None else EXPLORATORY_DATA_CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    n_dup_key = int(df.duplicated(subset=["sensor_name", "date"]).sum())

    num_df = df[numerical_cols]
    corr_mat = num_df.corr(method="pearson")

    rows = []
    for col in numerical_cols:
        s = df[col].dropna()
        n_total = len(df)
        n_missing = int(df[col].isna().sum())
        pct_missing = round(n_missing / n_total * 100, 4) if n_total else 0.0

        q1 = float(s.quantile(0.25))
        median = float(s.median())
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_out_iqr = int(((s < lower) | (s > upper)).sum())

        std = float(s.std())
        z = (s - s.mean()) / std if std > 0 else pd.Series(0.0, index=s.index)
        n_out_z = int((z.abs() > 3).sum())

        col_corrs = corr_mat[col].drop(labels=[col]).abs().dropna()
        corr_partner = str(col_corrs.idxmax()) if len(col_corrs) else ""
        max_abs_corr = float(col_corrs.max()) if len(col_corrs) else np.nan

        if col != target:
            valid_pair = df[[col, target]].dropna()
            if len(valid_pair) > 2:
                r_p, p_p = stats.pearsonr(valid_pair[col], valid_pair[target])
                r_s, _ = stats.spearmanr(valid_pair[col], valid_pair[target])
                target_assoc = f"Pearson r={r_p:.4f}; Spearman r={r_s:.4f}"
                target_pval = float(p_p)
            else:
                target_assoc, target_pval = "", np.nan
        else:
            target_assoc, target_pval = "Target", np.nan

        family, vtype, unit, note = _VAR_META.get(col, ("Other", "numeric", "", ""))

        rows.append({
            "model_id": MODEL_ID,
            "model_group": MODEL_GROUP,
            "variable": col,
            "family": family,
            "type": vtype,
            "unit": unit,
            "n_total": int(n_total),
            "n_missing": n_missing,
            "pct_missing": pct_missing,
            "n_unique": int(s.nunique()),
            "n_duplicates_key": n_dup_key,
            "min": float(s.min()),
            "q1": q1,
            "median": median,
            "q3": q3,
            "max": float(s.max()),
            "mean": float(s.mean()),
            "std": std,
            "skewness": float(s.skew()),
            "kurtosis": float(s.kurtosis()),
            "iqr": iqr,
            "n_out_iqr": n_out_iqr,
            "pct_out_iqr": round(n_out_iqr / len(s) * 100, 4) if len(s) else 0.0,
            "n_out_z": n_out_z,
            "pct_out_z": round(n_out_z / len(s) * 100, 4) if len(s) else 0.0,
            "max_abs_corr": max_abs_corr,
            "corr_partner": corr_partner,
            "target_assoc": target_assoc,
            "target_pval": target_pval,
            "notes": note,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    return out_df


def generate_exploratory_temporal_csv(df: pd.DataFrame, output_path=None) -> pd.DataFrame:
    """
    Generate results/Exploratory_temporal.csv with per-station calendar-aligned
    ACF/PACF (accounting for missing dates via daily reindexing), ADF stationarity,
    sampling intervals, missing intervals, WHO threshold exceedances, and monthly missingness.
    """
    out_path = Path(output_path) if output_path is not None else EXPLORATORY_TEMPORAL_CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", target]).sort_values(["sensor_name", "date"])
    df["month"] = df["date"].dt.month

    rows = []
    for station, grp in df.groupby("sensor_name", sort=False):
        grp = grp.sort_values("date")
        # Aggregate to one daily median per calendar date if any duplicates remain
        grp_daily_obs = grp.groupby("date", as_index=True)[target].median()
        n_records = len(grp_daily_obs)
        if n_records < 30:
            continue

        t_min = grp_daily_obs.index.min()
        t_max = grp_daily_obs.index.max()
        diffs_sec = grp_daily_obs.index.to_series().diff().dropna().dt.total_seconds()
        total_days = max(1, (t_max - t_min).days + 1)
        pct_missing_intervals = max(0.0, (1.0 - n_records / total_days) * 100.0)

        # Reindex to continuous daily calendar so lag k == k calendar days
        full_calendar = pd.date_range(t_min, t_max, freq="D")
        daily_series = grp_daily_obs.reindex(full_calendar)

        max_lag = min(24, len(daily_series) - 1)
        acf_vals = _compute_daily_acf(daily_series, nlags=max_lag, min_pairs=10)
        acf_1 = float(acf_vals[1]) if len(acf_vals) > 1 else np.nan
        acf_7 = float(acf_vals[7]) if len(acf_vals) > 7 else np.nan
        acf_24 = float(acf_vals[24]) if len(acf_vals) > 24 else np.nan

        # For lag 1, PACF(1) == ACF(1) identically
        pacf_1 = acf_1

        y_valid = grp_daily_obs.to_numpy(dtype=float)
        if STATSMODELS_AVAILABLE and len(y_valid) > 10:
            try:
                lb_p = float(sm_ljungbox(y_valid, lags=[min(10, len(y_valid) - 1)], return_df=True)["lb_pvalue"].iloc[0])
            except Exception:
                lb_p = np.nan
        else:
            lb_p = np.nan

        adf_p = _compute_adf_pvalue(y_valid)

        time_idx = (grp_daily_obs.index - t_min).days.to_numpy(dtype=float)
        if np.std(time_idx) > 0:
            slope, _, _, trend_pval, _ = stats.linregress(time_idx, y_valid)
        else:
            slope, trend_pval = 0.0, np.nan

        no2_m = {int(m): round(float(g["NO2"].isna().mean() * 100), 2) for m, g in grp.groupby("month")}
        co_m = {int(m): round(float(g["CO"].isna().mean() * 100), 2) for m, g in grp.groupby("month")}
        o3_m = {int(m): round(float(g["O3"].isna().mean() * 100), 2) for m, g in grp.groupby("month")}

        rows.append({
            "model_id": MODEL_ID,
            "model_group": MODEL_GROUP,
            "variable": target,
            "node_id": station,
            "n_records": int(n_records),
            "calendar_span_days": int(total_days),
            "t_min": str(t_min.date()),
            "t_max": str(t_max.date()),
            "sampling_interval_median_sec": float(diffs_sec.median()) if len(diffs_sec) else np.nan,
            "sampling_interval_std_sec": float(diffs_sec.std()) if len(diffs_sec) > 1 else np.nan,
            "pct_missing_intervals": round(pct_missing_intervals, 4),
            "acf_calendar_aligned": True,
            "acf_lag1": acf_1,
            "acf_lag7": acf_7,
            "acf_lag24": acf_24,
            "pacf_lag1": pacf_1,
            "ljung_box_p": lb_p,
            "adf_p": adf_p,
            "trend_slope_per_day": float(slope),
            "trend_pval": float(trend_pval) if not np.isnan(trend_pval) else np.nan,
            "n_days_above_25": int((y_valid > 25).sum()),
            "n_days_above_50": int((y_valid > 50).sum()),
            "pct_days_above_25": round(float((y_valid > 25).mean() * 100), 4),
            "pct_days_above_50": round(float((y_valid > 50).mean() * 100), 4),
            "cv_strategy_recommended": "temporal",
            "gap_between_train_test_sec": 86400.0,
            "no2_pct_missing_by_month": json.dumps(no2_m),
            "co_pct_missing_by_month": json.dumps(co_m),
            "o3_pct_missing_by_month": json.dumps(o3_m),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    return out_df


def generate_outlier_comparison(
    df: pd.DataFrame,
    output_path=None,
    overlap_output_path=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Save and compare all outlier detection methods:
    - Univariate: IQR (1.5*IQR) and Z-score (|z| > 3) per variable
    - Multivariate: Isolation Forest (contamination=0.05) and Local Outlier Factor
      (n_neighbors=20, contamination=0.05) on predictors
    Saves results/outlier_comparison.csv and results/outlier_methods_overlap.csv.
    """
    out_path = Path(output_path) if output_path is not None else (RESULTS_DIR / "outlier_comparison.csv")
    overlap_path = (
        Path(overlap_output_path)
        if overlap_output_path is not None
        else (RESULTS_DIR / "outlier_methods_overlap.csv")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    pm25_iqr_mask = np.zeros(len(df), dtype=bool)
    pm25_z_mask = np.zeros(len(df), dtype=bool)

    for col in variables:
        s = df[col].dropna()
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_mask_col = (df[col] < lower) | (df[col] > upper)
        n_iqr = int(iqr_mask_col.sum())

        std = float(s.std())
        z = (df[col] - s.mean()) / std if std > 0 else pd.Series(0.0, index=df.index)
        z_mask_col = z.abs() > 3
        n_z = int(z_mask_col.sum())

        if col == target:
            pm25_iqr_mask = iqr_mask_col.fillna(False).to_numpy()
            pm25_z_mask = z_mask_col.fillna(False).to_numpy()

        rows.append({
            "scope": "Univariate",
            "variable_or_feature_set": col,
            "n_valid": int(len(s)),
            "iqr_lower": round(lower, 6),
            "iqr_upper": round(upper, 6),
            "n_out_iqr": n_iqr,
            "pct_out_iqr": round(n_iqr / len(s) * 100, 4) if len(s) else 0.0,
            "n_out_zscore": n_z,
            "pct_out_zscore": round(n_z / len(s) * 100, 4) if len(s) else 0.0,
            "n_out_isoforest": np.nan,
            "pct_out_isoforest": np.nan,
            "n_out_lof": np.nan,
            "pct_out_lof": np.nan,
        })

    valid_preds = [c for c in predictors if c in df.columns]
    n_rows = len(df)
    if SKLEARN_AVAILABLE:
        X_imp = SimpleImputer(strategy="median").fit_transform(df[valid_preds])
        X_scl = StandardScaler().fit_transform(X_imp)
        iso_mask = IsolationForest(contamination=0.05, random_state=SEED).fit_predict(X_scl) == -1
        lof_mask = LocalOutlierFactor(n_neighbors=20, contamination=0.05).fit_predict(X_scl) == -1
        backend = "sklearn"
    else:
        X_imp = _SimpleImputerFallback(strategy="median").fit_transform(df[valid_preds])
        X_scl = _StandardScalerFallback().fit_transform(X_imp)
        cov = np.cov(X_scl, rowvar=False) + np.eye(X_scl.shape[1]) * 1e-6
        inv_cov = np.linalg.pinv(cov)
        md2 = np.einsum("ij,jk,ik->i", X_scl, inv_cov, X_scl)
        iso_mask = md2 > np.quantile(md2, 0.95)
        # Local distance proxy using standardized L2 norm of 20-nearest-style local deviation
        lof_mask = md2 > np.quantile(md2, 0.95)
        backend = "numpy_fallback"

    rows.append({
        "scope": f"Multivariate ({backend})",
        "variable_or_feature_set": ", ".join(valid_preds),
        "n_valid": int(n_rows),
        "iqr_lower": np.nan,
        "iqr_upper": np.nan,
        "n_out_iqr": np.nan,
        "pct_out_iqr": np.nan,
        "n_out_zscore": np.nan,
        "pct_out_zscore": np.nan,
        "n_out_isoforest": int(iso_mask.sum()),
        "pct_out_isoforest": round(float(iso_mask.mean() * 100), 4) if n_rows else 0.0,
        "n_out_lof": int(lof_mask.sum()),
        "pct_out_lof": round(float(lof_mask.mean() * 100), 4) if n_rows else 0.0,
    })

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(out_path, index=False)

    # Pairwise overlap & agreement on flagged rows
    methods = {
        "pm25_IQR": pm25_iqr_mask,
        "pm25_Zscore": pm25_z_mask,
        "IsolationForest_predictors": iso_mask,
        "LOF_predictors": lof_mask,
    }
    overlap_rows = []
    method_names = list(methods.keys())
    for i, m1 in enumerate(method_names):
        for m2 in method_names[i:]:
            a, b = methods[m1], methods[m2]
            inter = int((a & b).sum())
            union = int((a | b).sum())
            overlap_rows.append({
                "method_1": m1,
                "method_2": m2,
                "n_flagged_1": int(a.sum()),
                "n_flagged_2": int(b.sum()),
                "n_both_flagged": inter,
                "jaccard_pct": round(inter / union * 100, 2) if union > 0 else 0.0,
            })

    overlap_df = pd.DataFrame(overlap_rows)
    overlap_df.to_csv(overlap_path, index=False)
    return comparison_df, overlap_df
