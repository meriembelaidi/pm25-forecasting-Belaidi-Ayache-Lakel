# evaluation.py
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

try:
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import HuberRegressor
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from src.config import (
    RESULTS_DIR,
    target,
    predictors,
    sentinel_col,
)
from src.preprocessing import (
    _SimpleImputerFallback,
    _StandardScalerFallback,
    _HuberRegressorFallback,
    _PipelineFallback,
)


def _build_huber_model_pipeline(epsilon: float = 1.35, alpha: float = 1e-4, max_iter: int = 100):
    if SKLEARN_AVAILABLE:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=max_iter)),
        ])
    return _PipelineFallback([
        ("imputer", _SimpleImputerFallback(strategy="median")),
        ("scaler", _StandardScalerFallback()),
        ("model", _HuberRegressorFallback(epsilon=epsilon, alpha=alpha, max_iter=max_iter)),
    ])


def compute_regression_metrics(y_true, y_pred) -> dict:
    """
    Compute overall MAE, RMSE, R2 and episode-specific metrics for PM2.5 > 25
    and PM2.5 > 50 ug/m3 (matching report Section 6.6).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp

    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    m25 = yt > 25.0
    m50 = yt > 50.0

    return {
        "n_samples": int(len(yt)),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "n_gt25": int(m25.sum()),
        "MAE_gt25": round(float(np.mean(np.abs(err[m25]))), 4) if m25.any() else np.nan,
        "RMSE_gt25": round(float(np.sqrt(np.mean(err[m25] ** 2))), 4) if m25.any() else np.nan,
        "n_gt50": int(m50.sum()),
        "MAE_gt50": round(float(np.mean(np.abs(err[m50]))), 4) if m50.any() else np.nan,
        "RMSE_gt50": round(float(np.sqrt(np.mean(err[m50] ** 2))), 4) if m50.any() else np.nan,
    }


def add_missingness_indicators(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    out = df.copy()
    check_cols = cols if cols is not None else sentinel_col
    for col in check_cols:
        if col in out.columns:
            out[f"{col}_missing"] = out[col].isna().astype(int)
    return out


def _evaluate_folds(
    dev_df: pd.DataFrame,
    feature_cols: list,
    folds: list,
    epsilon: float,
    alpha: float,
    apply_iqr_clip: bool = False,
) -> tuple[list, np.ndarray]:
    fold_metrics = []
    all_abs_errors = []

    X_all = dev_df[feature_cols]
    y_all = dev_df[target].to_numpy(dtype=float)

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        X_tr = X_all.iloc[tr_idx].copy()
        y_tr = y_all[tr_idx]
        X_va = X_all.iloc[va_idx].copy()
        y_va = y_all[va_idx]

        if apply_iqr_clip:
            q1 = X_tr.quantile(0.25)
            q3 = X_tr.quantile(0.75)
            iqr = q3 - q1
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            X_tr = X_tr.clip(lower=low, upper=high, axis=1)
            X_va = X_va.clip(lower=low, upper=high, axis=1)

        pipe = _build_huber_model_pipeline(epsilon=epsilon, alpha=alpha, max_iter=100)
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_va)

        m = compute_regression_metrics(y_va, y_pred)
        m["fold"] = fold_idx
        fold_metrics.append(m)
        all_abs_errors.append(np.abs(y_va - y_pred))

    return fold_metrics, np.concatenate(all_abs_errors)


def tune_huber_temporal_cv(
    dev_df: pd.DataFrame,
    feature_cols: list,
    temporal_folds: list,
    epsilon_grid=(1.1, 1.35, 1.5, 2.0),
    alpha_grid=(1e-5, 1e-4, 1e-3, 1e-2),
    output_path=None,
) -> tuple[pd.DataFrame, float, float]:
    """
    Step 9: Exhaustive 4x4 grid search over HuberRegressor hyperparameters
    (Table 1 of report) on Temporal CV folds, fitting all transforms inside each fold.
    """
    rows = []
    for eps in epsilon_grid:
        for alp in alpha_grid:
            fold_metrics, _ = _evaluate_folds(
                dev_df, feature_cols, temporal_folds, epsilon=eps, alpha=alp
            )
            fm_df = pd.DataFrame(fold_metrics)
            rows.append({
                "epsilon": float(eps),
                "alpha": float(alp),
                "mean_MAE": round(float(fm_df["MAE"].mean()), 4),
                "std_MAE": round(float(fm_df["MAE"].std()), 4),
                "mean_RMSE": round(float(fm_df["RMSE"].mean()), 4),
                "std_RMSE": round(float(fm_df["RMSE"].std()), 4),
                "mean_R2": round(float(fm_df["R2"].mean()), 4),
                "mean_MAE_gt25": round(float(fm_df["MAE_gt25"].mean()), 4),
            })

    tuning_df = pd.DataFrame(rows).sort_values(["mean_RMSE", "mean_MAE"]).reset_index(drop=True)
    best_eps = float(tuning_df.loc[0, "epsilon"])
    best_alpha = float(tuning_df.loc[0, "alpha"])

    out_path = Path(output_path) if output_path is not None else (RESULTS_DIR / "huber_tuning_cv.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tuning_df.to_csv(out_path, index=False)

    return tuning_df, best_eps, best_alpha


def evaluate_cv_schemes(
    dev_df: pd.DataFrame,
    feature_cols: list,
    temporal_folds: list,
    spatial_folds: list,
    random_folds: list,
    epsilon: float,
    alpha: float,
    output_path=None,
) -> pd.DataFrame:
    """
    Compare HuberRegressor performance across Temporal CV, Spatial CV, and Random CV
    to quantify the optimism gap (RQ2).
    """
    scheme_map = {
        "Temporal CV (1-day gap)": temporal_folds,
        "Spatial CV (GroupKFold)": spatial_folds,
        "Random CV (Diagnostic)": random_folds,
    }
    rows = []
    for name, folds in scheme_map.items():
        fold_metrics, _ = _evaluate_folds(dev_df, feature_cols, folds, epsilon=epsilon, alpha=alpha)
        fm = pd.DataFrame(fold_metrics)
        rows.append({
            "cv_scheme": name,
            "n_folds": len(folds),
            "mean_MAE": round(float(fm["MAE"].mean()), 4),
            "std_MAE": round(float(fm["MAE"].std()), 4),
            "mean_RMSE": round(float(fm["RMSE"].mean()), 4),
            "std_RMSE": round(float(fm["RMSE"].std()), 4),
            "mean_R2": round(float(fm["R2"].mean()), 4),
            "mean_MAE_gt25": round(float(fm["MAE_gt25"].mean()), 4),
        })

    cmp_df = pd.DataFrame(rows)
    out_path = Path(output_path) if output_path is not None else (RESULTS_DIR / "cv_schemes_comparison.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmp_df.to_csv(out_path, index=False)
    return cmp_df


def evaluate_final_test(
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list,
    epsilon: float,
    alpha: float,
    output_path=None,
    coef_output_path=None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Step 10: Fit final tuned HuberRegressor on the development set (train + val)
    and evaluate once on the untouched test set alongside simple baselines.
    """
    X_dev = dev_df[feature_cols].copy()
    y_dev = dev_df[target].to_numpy(dtype=float)
    X_test = test_df[feature_cols].copy()
    y_test = test_df[target].to_numpy(dtype=float)

    pipe = _build_huber_model_pipeline(epsilon=epsilon, alpha=alpha, max_iter=100)
    pipe.fit(X_dev, y_dev)
    y_pred_huber = pipe.predict(X_test)

    # Baselines
    y_pred_mean = np.full_like(y_test, fill_value=float(np.mean(y_dev)))
    y_pred_median = np.full_like(y_test, fill_value=float(np.median(y_dev)))

    rows = []
    for model_name, y_p in [
        (f"HuberRegressor (eps={epsilon}, alpha={alpha})", y_pred_huber),
        ("Baseline: Train Mean", y_pred_mean),
        ("Baseline: Train Median", y_pred_median),
    ]:
        m = compute_regression_metrics(y_test, y_p)
        m["model"] = model_name
        rows.append(m)

    if "pm25_lag_1" in test_df.columns:
        valid_lag = test_df["pm25_lag_1"].notna().to_numpy()
        if valid_lag.any():
            m_pers = compute_regression_metrics(
                y_test[valid_lag], test_df.loc[valid_lag, "pm25_lag_1"].to_numpy(dtype=float)
            )
            m_pers["model"] = "Baseline: Persistence (pm25_lag_1, consecutive days)"
            rows.append(m_pers)

    eval_df = pd.DataFrame(rows)
    cols_order = ["model"] + [c for c in eval_df.columns if c != "model"]
    eval_df = eval_df[cols_order]

    out_path = Path(output_path) if output_path is not None else (RESULTS_DIR / "final_test_evaluation.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(out_path, index=False)

    # Standardized coefficients for interpretability
    coefs = pipe.named_steps["model"].coef_
    coef_df = pd.DataFrame({
        "feature": feature_cols,
        "standardized_coef": np.round(coefs, 6),
        "abs_coef": np.round(np.abs(coefs), 6),
    }).sort_values("abs_coef", ascending=False).reset_index(drop=True)

    c_path = Path(coef_output_path) if coef_output_path is not None else (RESULTS_DIR / "huber_coefficients.csv")
    coef_df.to_csv(c_path, index=False)

    return eval_df, coef_df, y_pred_huber


def run_ablation_study(
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    temporal_folds: list,
    epsilon: float = 1.35,
    alpha: float = 1e-4,
    ablation_output_path=None,
    stats_output_path=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Step 11: Systematic ablation study across feature families and outlier clipping,
    evaluated on Temporal CV and Final Test, with paired statistical tests (Wilcoxon
    signed-rank and paired t-test) on test absolute errors vs. Base predictors.
    """
    dev_aug = add_missingness_indicators(dev_df)
    test_aug = add_missingness_indicators(test_df)

    base_cols = [c for c in predictors if c in dev_aug.columns]
    miss_cols = [f"{c}_missing" for c in sentinel_col if f"{c}_missing" in dev_aug.columns]
    cyclical_cols = [c for c in ["month_sin", "month_cos", "day_of_year_sin", "day_of_year_cos"] if c in dev_aug.columns]
    gee_lag_cols = [
        c for c in [
            "AOD_lag_1", "NO2_lag_1", "temperature_celsius_lag_1",
            "AOD_difference_1", "AOD_rolling_mean_3", "AOD_rolling_mean_7",
        ]
        if c in dev_aug.columns
    ]
    pm25_lag_cols = [c for c in ["pm25_lag_1", "pm25_rolling_mean_3", "pm25_rolling_mean_7"] if c in dev_aug.columns]

    configs = [
        ("1. Base (8 GEE predictors)", base_cols, False),
        ("2. Base + Missingness indicators", base_cols + miss_cols, False),
        ("3. Base + Cyclical calendar", base_cols + cyclical_cols, False),
        ("4. Base + Past-only GEE lags/rolling", base_cols + gee_lag_cols, False),
        ("5. Full Engineered (incl. PM2.5 1-day-ahead lags)", base_cols + miss_cols + cyclical_cols + gee_lag_cols + pm25_lag_cols, False),
        ("6. Base + Train-fitted IQR clipping", base_cols, True),
    ]

    ablation_rows = []
    test_abs_errors = {}
    y_test = test_aug[target].to_numpy(dtype=float)

    for label, cols, clip_iqr in configs:
        # Temporal CV
        fold_metrics, _ = _evaluate_folds(
            dev_aug, cols, temporal_folds, epsilon=epsilon, alpha=alpha, apply_iqr_clip=clip_iqr
        )
        fm = pd.DataFrame(fold_metrics)

        # Final Test
        X_dev = dev_aug[cols].copy()
        y_dev = dev_aug[target].to_numpy(dtype=float)
        X_te = test_aug[cols].copy()
        if clip_iqr:
            q1 = X_dev.quantile(0.25)
            q3 = X_dev.quantile(0.75)
            iqr = q3 - q1
            X_dev = X_dev.clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr, axis=1)
            X_te = X_te.clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr, axis=1)

        pipe = _build_huber_model_pipeline(epsilon=epsilon, alpha=alpha, max_iter=100)
        pipe.fit(X_dev, y_dev)
        y_pred_te = pipe.predict(X_te)
        tm = compute_regression_metrics(y_test, y_pred_te)

        test_abs_errors[label] = np.abs(y_test - y_pred_te)

        ablation_rows.append({
            "variant": label,
            "n_features": len(cols),
            "cv_MAE": round(float(fm["MAE"].mean()), 4),
            "cv_RMSE": round(float(fm["RMSE"].mean()), 4),
            "cv_R2": round(float(fm["R2"].mean()), 4),
            "test_MAE": tm["MAE"],
            "test_RMSE": tm["RMSE"],
            "test_R2": tm["R2"],
            "test_MAE_gt25": tm["MAE_gt25"],
            "test_MAE_gt50": tm["MAE_gt50"],
        })

    ablation_df = pd.DataFrame(ablation_rows)
    ab_path = Path(ablation_output_path) if ablation_output_path is not None else (RESULTS_DIR / "ablation_study.csv")
    ab_path.parent.mkdir(parents=True, exist_ok=True)
    ablation_df.to_csv(ab_path, index=False)

    # Paired statistical tests against Base
    base_label = "1. Base (8 GEE predictors)"
    base_err = test_abs_errors[base_label]
    stat_rows = []
    for label, _, _ in configs[1:]:
        cand_err = test_abs_errors[label]
        diff = cand_err - base_err  # negative means candidate has lower error
        t_stat, t_pval = stats.ttest_rel(cand_err, base_err)
        try:
            w_stat, w_pval = stats.wilcoxon(cand_err, base_err)
        except Exception:
            w_stat, w_pval = np.nan, np.nan

        stat_rows.append({
            "comparison_vs_base": label,
            "mean_abs_err_diff": round(float(np.mean(diff)), 5),
            "median_abs_err_diff": round(float(np.median(diff)), 5),
            "paired_t_stat": round(float(t_stat), 4),
            "paired_t_pval": float(t_pval),
            "wilcoxon_stat": float(w_stat) if not np.isnan(w_stat) else np.nan,
            "wilcoxon_pval": float(w_pval) if not np.isnan(w_pval) else np.nan,
            "significant_at_0_05": bool(w_pval < 0.05) if not np.isnan(w_pval) else bool(t_pval < 0.05),
        })

    stats_df = pd.DataFrame(stat_rows)
    st_path = Path(stats_output_path) if stats_output_path is not None else (RESULTS_DIR / "statistical_tests.csv")
    stats_df.to_csv(st_path, index=False)

    return ablation_df, stats_df
