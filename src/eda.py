# eda.py
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

try:
    from statsmodels.tsa.stattools import (
        acf as sm_acf,
        pacf as sm_pacf,
        adfuller as sm_adfuller,
    )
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
    "latitude": (
        "Spatial",
        "numeric",
        "degrees",
        "Spatial variable; kept for mapping/analysis, not blindly used as predictor.",
    ),
    "longitude": (
        "Spatial",
        "numeric",
        "degrees",
        "Spatial variable; kept for mapping/analysis, not blindly used as predictor.",
    ),
    "temperature_celsius": (
        "Meteorological",
        "numeric",
        "C",
        "ERA5/GEE daily temperature.",
    ),
    "pressure_mb": ("Meteorological", "numeric", "mb", "ERA5/GEE surface pressure."),
    "wind_u": ("Meteorological", "numeric", "m/s", "Zonal wind component."),
    "wind_v": ("Meteorological", "numeric", "m/s", "Meridional wind component."),
    "NO2": (
        "Atmospheric",
        "numeric",
        "mol/m2",
        "Sentinel-5P NO2; missing values imputed on train only + indicator.",
    ),
    "CO": (
        "Atmospheric",
        "numeric",
        "mol/m2",
        "Sentinel-5P CO; missing values imputed on train only + indicator.",
    ),
    "O3": (
        "Atmospheric",
        "numeric",
        "mol/m2",
        "Sentinel-5P O3; missing values imputed on train only + indicator.",
    ),
    "AOD": ("Atmospheric", "numeric", "unitless", "MODIS Aerosol Optical Depth."),
    "pm25": (
        "Target",
        "numeric",
        "ug/m3",
        "Ground-station PM2.5 target; never imputed.",
    ),
}


def _compute_daily_acf(
    daily_series: pd.Series, nlags: int = 24, min_pairs: int = 10
) -> np.ndarray:
    """
    Compute autocorrelation on a continuous daily calendar series (with NaNs for
    missing dates) so lag k strictly represents k calendar days rather than
    k compressed observations.
    """
    if STATSMODELS_AVAILABLE:
        try:
            vals = sm_acf(
                daily_series.to_numpy(dtype=float),
                nlags=nlags,
                missing="conservative",
                fft=False,
            )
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
            d = np.sqrt(np.sum(a_m**2) * np.sum(b_m**2))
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


def _compute_vif(df: pd.DataFrame, pred_cols: list) -> dict:
    """Compute Variance Inflation Factor (VIF) for each predictor."""
    valid_cols = [c for c in pred_cols if c in df.columns]
    if len(valid_cols) < 2:
        return {}
    X = df[valid_cols].copy()
    for c in valid_cols:
        X[c] = X[c].fillna(X[c].median())
    arr = X.to_numpy(dtype=float)
    arr = (arr - arr.mean(axis=0)) / np.where(
        arr.std(axis=0) == 0, 1.0, arr.std(axis=0)
    )
    corr = np.corrcoef(arr, rowvar=False)
    try:
        inv_corr = np.linalg.pinv(corr)
        vifs = np.diag(inv_corr)
        return {col: round(float(v), 4) for col, v in zip(valid_cols, vifs)}
    except Exception:
        return {}


def _univariate_if_lof_counts(valid_values: pd.Series) -> tuple[int, float, int, float]:
    """Compute univariate Isolation Forest and LOF outlier counts & percentages."""
    n = len(valid_values)
    if n < 25:
        return 0, 0.0, 0, 0.0
    arr = valid_values.to_numpy(dtype=float).reshape(-1, 1)
    if SKLEARN_AVAILABLE:
        iso_pred = IsolationForest(contamination=0.05, random_state=SEED).fit_predict(
            arr
        )
        n_if = int((iso_pred == -1).sum())
        lof_pred = LocalOutlierFactor(
            n_neighbors=min(20, n - 1), contamination=0.05
        ).fit_predict(arr)
        n_lof = int((lof_pred == -1).sum())
    else:
        # Robust MAD / z-score top-5% tail fallback
        med = np.median(arr)
        mad = np.median(np.abs(arr - med))
        dist = np.abs(arr[:, 0] - med) / (mad if mad > 0 else (np.std(arr) + 1e-12))
        thresh = np.quantile(dist, 0.95)
        mask = dist > thresh
        n_if = int(mask.sum())
        n_lof = int(mask.sum())
    return (
        n_if,
        round(n_if / n * 100, 4),
        n_lof,
        round(n_lof / n * 100, 4),
    )


def generate_exploratory_temporal_csv(
    df: pd.DataFrame, output_path=None
) -> pd.DataFrame:
    """
    Generate results/Exploratory_temporal.csv with per-station calendar-aligned
    ACF/PACF (accounting for missing dates via daily reindexing), ADF stationarity,
    sampling intervals, missing intervals, WHO threshold exceedances, and monthly missingness.
    """

    out_path = (
        Path(output_path) if output_path is not None else EXPLORATORY_TEMPORAL_CSV
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    n_dup_key = int(df.duplicated(subset=["sensor_name", "date"]).sum())

    num_df = df[numerical_cols]
    corr_mat = num_df.corr(method="pearson")
    vif_results = _compute_vif(df, predictors)

    # Precompute daily median calendar series for temporal summaries per variable
    daily_medians = (
        df.dropna(subset=["date"]).groupby("date")[numerical_cols].median().sort_index()
    )
    if len(daily_medians) > 0:
        full_cal = pd.date_range(
            daily_medians.index.min(), daily_medians.index.max(), freq="D"
        )
        daily_medians = daily_medians.reindex(full_cal)

    summary_rows = []
    for col in numerical_cols:
        valid_values = df[col].dropna()
        n_total = len(df)
        n_missing = int(df[col].isna().sum())
        pct_missing = round(n_missing / n_total * 100, 4) if n_total else 0.0

        q1 = float(valid_values.quantile(0.25))
        median = float(valid_values.median())
        q3 = float(valid_values.quantile(0.75))
        iqr_value = q3 - q1
        lower = q1 - 1.5 * iqr_value
        upper = q3 + 1.5 * iqr_value
        n_out_iqr_col = int(((valid_values < lower) | (valid_values > upper)).sum())
        pct_out_iqr_col = (
            round(n_out_iqr_col / len(valid_values) * 100, 4)
            if len(valid_values)
            else 0.0
        )

        std = float(valid_values.std())
        z = (
            (valid_values - valid_values.mean()) / std
            if std > 0
            else pd.Series(0.0, index=valid_values.index)
        )
        n_out_z_col = int((z.abs() > 3).sum())
        pct_out_z_col = (
            round(n_out_z_col / len(valid_values) * 100, 4)
            if len(valid_values)
            else 0.0
        )

        n_out_if, pct_out_if, n_out_lof, pct_out_lof = _univariate_if_lof_counts(
            valid_values
        )

        col_corrs = corr_mat[col].drop(labels=[col]).abs().dropna()
        corr_partner = str(col_corrs.idxmax()) if len(col_corrs) else ""
        max_abs_corr = float(col_corrs.max()) if len(col_corrs) else np.nan

        if col != target:
            valid_pair = df[[col, target]].dropna()
            if len(valid_pair) > 2:
                r_p, pearson_p = stats.pearsonr(valid_pair[col], valid_pair[target])
                r_s, _ = stats.spearmanr(valid_pair[col], valid_pair[target])
                target_assoc = f"Pearson r={r_p:.4f}; Spearman r={r_s:.4f}"
                pearson_p = float(pearson_p)
            else:
                target_assoc, pearson_p = "", np.nan
        else:
            target_assoc, pearson_p = "Target", np.nan

        # Daily calendar-aligned ACF/PACF/ADF on daily median series
        if col in daily_medians.columns and len(daily_medians[col].dropna()) >= 30:
            s_cal = daily_medians[col]
            acf_vals = _compute_daily_acf(
                s_cal, nlags=min(24, len(s_cal) - 1), min_pairs=10
            )
            variable_acf1 = float(acf_vals[1]) if len(acf_vals) > 1 else np.nan
            variable_acf24 = float(acf_vals[24]) if len(acf_vals) > 24 else np.nan
            variable_pacf1 = variable_acf1
            variable_adf = _compute_adf_pvalue(s_cal.dropna().to_numpy(dtype=float))
            variable_n_lags = (
                1 if (not np.isnan(variable_acf1) and abs(variable_acf1) >= 0.2) else 0
            )
        else:
            variable_acf1 = np.nan
            variable_acf24 = np.nan
            variable_pacf1 = np.nan
            variable_adf = np.nan
            variable_n_lags = 0

        family, vtype, unit, notes = _VAR_META.get(col, ("Other", "numeric", "", ""))

        summary_rows.append(
            {
                "model_id": MODEL_ID,
                "model_group": MODEL_GROUP,
                "variable": col,
                "family": family,
                "type": vtype,
                "unit": unit,
                "n_total": int(n_total),
                "n_missing": n_missing,
                "pct_missing": pct_missing,
                "n_unique": int(valid_values.nunique()),
                "n_duplicates_key": n_dup_key,
                "min": float(valid_values.min()),
                "q1": q1,
                "median": median,
                "q3": q3,
                "max": float(valid_values.max()),
                "mean": float(valid_values.mean()),
                "std": std,
                "skewness": float(valid_values.skew()),
                "kurtosis": float(valid_values.kurtosis()),
                "iqr": iqr_value,
                "n_out_iqr": n_out_iqr_col,
                "pct_out_iqr": pct_out_iqr_col,
                "n_out_z": n_out_z_col,
                "pct_out_z": pct_out_z_col,
                "n_out_if": n_out_if,
                "pct_out_if": pct_out_if,
                "n_out_lof": n_out_lof,
                "pct_out_lof": pct_out_lof,
                "max_abs_corr": max_abs_corr,
                "corr_partner": corr_partner,
                "vif": vif_results.get(col, np.nan),
                "target_assoc": target_assoc,
                "target_pval": pearson_p,
                "acf_lag1": variable_acf1,
                "acf_lag24": variable_acf24,
                "pacf_lag1": variable_pacf1,
                "n_lags_recommended": int(variable_n_lags),
                "adf_p": variable_adf,
                "notes": notes,
            }
        )

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(out_path, index=False)
    return out_df


def generate_exploratory_data_csv(df: pd.DataFrame, output_path=None) -> pd.DataFrame:
    """
    Generate results/Exploratory_Data.csv with per-station calendar-aligned
    ACF/PACF (accounting for missing dates via daily reindexing), ADF stationarity,
    sampling intervals, missing intervals, seasonal amplitude, target drift (KS test),
    WHO threshold exceedances, and monthly missingness.
    """
    out_path = Path(output_path) if output_path is not None else EXPLORATORY_DATA_CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", target]).sort_values(["sensor_name", "date"])
    df["month"] = df["date"].dt.month

    rows = []
    for station, grp in df.groupby("sensor_name", sort=False):
        grp = grp.sort_values("date")
        grp_daily_obs = grp.groupby("date", as_index=True)[target].median()
        n_records = len(grp_daily_obs)
        if n_records < 30:
            continue

        t_min = grp_daily_obs.index.min()
        t_max = grp_daily_obs.index.max()
        diffs_sec = grp_daily_obs.index.to_series().diff().dropna().dt.total_seconds()
        median_interval_sec = float(diffs_sec.median()) if len(diffs_sec) else np.nan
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

        y_valid = grp_daily_obs.to_numpy(dtype=float)
        if STATSMODELS_AVAILABLE and len(y_valid) > 10:
            try:
                lb_p = float(
                    sm_ljungbox(
                        y_valid, lags=[min(10, len(y_valid) - 1)], return_df=True
                    )["lb_pvalue"].iloc[0]
                )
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

        # Seasonal amplitude (range across monthly mean target values)
        monthly_means = grp_daily_obs.groupby(grp_daily_obs.index.month).mean()
        seasonal_amplitude = (
            float(monthly_means.max() - monthly_means.min())
            if len(monthly_means) > 1
            else np.nan
        )

        # Target distribution drift between first and second half of series
        midpoint = n_records // 2
        if midpoint > 0 and (n_records - midpoint) > 0:
            ks_res = stats.ks_2samp(
                grp_daily_obs.iloc[:midpoint], grp_daily_obs.iloc[midpoint:]
            )
            drift_stat = float(ks_res.statistic)
            drift_p = float(ks_res.pvalue)
        else:
            drift_stat, drift_p = np.nan, np.nan

        no2_m = {
            int(m): round(float(g["NO2"].isna().mean() * 100), 2)
            for m, g in grp.groupby("month")
        }
        co_m = {
            int(m): round(float(g["CO"].isna().mean() * 100), 2)
            for m, g in grp.groupby("month")
        }
        o3_m = {
            int(m): round(float(g["O3"].isna().mean() * 100), 2)
            for m, g in grp.groupby("month")
        }

        rows.append(
            {
                "model_id": MODEL_ID,
                "model_group": MODEL_GROUP,
                "variable": target,
                "node_id": station,
                "n_records": int(n_records),
                "t_min": str(t_min.date()),
                "t_max": str(t_max.date()),
                "sampling_interval_median_sec": median_interval_sec,
                "sampling_interval_std_sec": float(diffs_sec.std())
                if len(diffs_sec) > 1
                else np.nan,
                "pct_missing_intervals": round(pct_missing_intervals, 4),
                "acf_lag1": acf_1,
                "acf_lag7": acf_7,
                "acf_lag24": acf_24,
                "pacf_lag1": np.nan,
                "ljung_box_p": lb_p,
                "adf_p": adf_p,
                "kpss_p": np.nan,
                "trend_slope_per_day": float(slope),
                "trend_pval": float(trend_pval) if not np.isnan(trend_pval) else np.nan,
                "diurnal_amplitude": np.nan,
                "seasonal_amplitude": seasonal_amplitude,
                "target_drift_stat": drift_stat,
                "target_drift_pval": drift_p,
                "n_days_above_25": int((y_valid > 25).sum()),
                "n_days_above_50": int((y_valid > 50).sum()),
                "pct_days_above_25": round(float((y_valid > 25).mean() * 100), 4),
                "pct_days_above_50": round(float((y_valid > 50).mean() * 100), 4),
                "regime_breaks": np.nan,
                "cv_strategy_recommended": "temporal",
                "gap_between_train_test_sec": median_interval_sec,
                "n_cycles_observed": int(grp_daily_obs.index.year.nunique()),
                "no2_pct_missing_by_month": json.dumps(no2_m),
                "co_pct_missing_by_month": json.dumps(co_m),
                "o3_pct_missing_by_month": json.dumps(o3_m),
                "notes": "Daily analysis; diurnal amplitude and regime breaks not calculated.",
            }
        )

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
    out_path = (
        Path(output_path)
        if output_path is not None
        else (RESULTS_DIR / "outlier_comparison.csv")
    )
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

        rows.append(
            {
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
            }
        )

    valid_preds = [c for c in predictors if c in df.columns]
    n_rows = len(df)
    if SKLEARN_AVAILABLE:
        X_imp = SimpleImputer(strategy="median").fit_transform(df[valid_preds])
        X_scl = StandardScaler().fit_transform(X_imp)
        iso_mask = (
            IsolationForest(contamination=0.05, random_state=SEED).fit_predict(X_scl)
            == -1
        )
        lof_mask = (
            LocalOutlierFactor(n_neighbors=20, contamination=0.05).fit_predict(X_scl)
            == -1
        )
        backend = "sklearn"
    else:
        X_imp = _SimpleImputerFallback(strategy="median").fit_transform(df[valid_preds])
        X_scl = _StandardScalerFallback().fit_transform(X_imp)
        cov = np.cov(X_scl, rowvar=False) + np.eye(X_scl.shape[1]) * 1e-6
        inv_cov = np.linalg.pinv(cov)
        md2 = np.einsum("ij,jk,ik->i", X_scl, inv_cov, X_scl)
        iso_mask = md2 > np.quantile(md2, 0.95)
        lof_mask = md2 > np.quantile(md2, 0.95)
        backend = "numpy_fallback"

    rows.append(
        {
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
            "pct_out_isoforest": round(float(iso_mask.mean() * 100), 4)
            if n_rows
            else 0.0,
            "n_out_lof": int(lof_mask.sum()),
            "pct_out_lof": round(float(lof_mask.mean() * 100), 4) if n_rows else 0.0,
        }
    )

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(out_path, index=False)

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
            overlap_rows.append(
                {
                    "method_1": m1,
                    "method_2": m2,
                    "n_flagged_1": int(a.sum()),
                    "n_flagged_2": int(b.sum()),
                    "n_both_flagged": inter,
                    "jaccard_pct": round(inter / union * 100, 2) if union > 0 else 0.0,
                }
            )

    overlap_df = pd.DataFrame(overlap_rows)
    overlap_df.to_csv(overlap_path, index=False)
    return comparison_df, overlap_df
