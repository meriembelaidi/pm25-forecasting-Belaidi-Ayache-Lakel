# preprocessing.py

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize

try:
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import HuberRegressor
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from src.config import (
    SEED,
    RAW_DATA_PATH,
    CLEANED_DATA_PATH,
    target,
    predictors,
    variables,
    numerical_cols,
    sentinel_col,
)


# ==============================================================================
# Fallback transformers/estimator when scikit-learn is unavailable
# ==============================================================================
class _SimpleImputerFallback:
    def __init__(self, strategy="median"):
        self.strategy = strategy
        self.statistics_ = None

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        if self.strategy == "median":
            self.statistics_ = np.nanmedian(arr, axis=0)
        else:
            self.statistics_ = np.nanmean(arr, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        inds = np.where(np.isnan(arr))
        arr[inds] = np.take(self.statistics_, inds[1])
        return arr

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class _StandardScalerFallback:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.mean_ = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        self.scale_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return (arr - self.mean_) / self.scale_

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class _SelectKBestFallback:
    def __init__(self, k=8):
        self.k = k
        self.scores_ = None
        self.support_ = None

    def fit(self, X, y):
        arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        scores = []
        for j in range(arr.shape[1]):
            col = arr[:, j]
            if np.std(col) == 0:
                scores.append(0.0)
            else:
                r, _ = stats.pearsonr(col, y_arr)
                r2 = r * r
                f_stat = (r2 / max(1e-12, 1.0 - r2)) * (len(y_arr) - 2)
                scores.append(float(f_stat))
        self.scores_ = np.array(scores)
        k_eff = min(self.k, arr.shape[1]) if self.k is not None else arr.shape[1]
        top_idx = np.argsort(self.scores_)[::-1][:k_eff]
        mask = np.zeros(arr.shape[1], dtype=bool)
        mask[top_idx] = True
        self.support_ = mask
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return arr[:, self.support_]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def get_support(self, indices=False):
        if indices:
            return np.where(self.support_)[0]
        return self.support_


class _HuberRegressorFallback:
   
    def __init__(self, epsilon=1.35, alpha=1e-4, max_iter=100):
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.coef_ = None
        self.intercept_ = 0.0
        self.scale_ = 1.0

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        n, p = X_arr.shape
        eps = self.epsilon
        alpha = self.alpha

        def loss_and_grad(params):
            w = params[:p]
            b = params[p]
            sigma = np.exp(params[p + 1]) 
            res = y_arr - (X_arr @ w + b)
            z = res / sigma
            abs_z = np.abs(z)
            quad = abs_z <= eps

            h = np.where(quad, 0.5 * z ** 2, eps * abs_z - 0.5 * eps ** 2)
            # sklearn Huber objective: sum(sigma + sigma * h * 2?) -> standard: sum(sigma * (1 + 2*h)?)
            # Using Huber loss: sum(sigma + sigma * h) + alpha * ||w||^2
            # Wait: at quad, sigma * 0.5 * (res/sigma)^2 = 0.5 * res^2 / sigma.
            # d/d(w) = -X^T (psi(z)), where psi(z) = z if |z|<=eps else eps*sign(z)
            # For exact Huber loss sum(sigma * (0.5 + h)) + 0.5*alpha*||w||^2:
            val = np.sum(sigma * (0.5 + h)) + 0.5 * alpha * np.dot(w, w)

            psi = np.where(quad, z, eps * np.sign(z))
            grad_w = -(X_arr.T @ psi) + alpha * w
            grad_b = -np.sum(psi)
            # d/d(log_sigma) = sigma * d/d(sigma)
            # d/d(sigma) [sigma * (0.5 + h(res/sigma))] = 0.5 + h - z * psi
            # Notice for quad: 0.5 + 0.5 z^2 - z^2 = 0.5 * (1 - z^2); for linear: 0.5 - 0.5*eps^2
            d_sigma = np.sum(0.5 + h - z * psi)
            grad_log_sigma = sigma * d_sigma
            return float(val), np.concatenate([grad_w, [grad_b, grad_log_sigma]])

        w0 = np.zeros(p)
        b0 = float(np.median(y_arr))
        s0 = float(np.log(max(1e-3, np.std(y_arr - b0))))
        x0 = np.concatenate([w0, [b0, s0]])
        res = optimize.minimize(
            loss_and_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max(200, self.max_iter * 2)},
        )
        self.coef_ = res.x[:p]
        self.intercept_ = float(res.x[p])
        self.scale_ = float(np.exp(res.x[p + 1]))
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        return X_arr @ self.coef_ + self.intercept_


class _PipelineFallback:
    def __init__(self, steps):
        self.steps = steps
        self.named_steps = dict(steps)

    def fit(self, X, y=None):
        Xt = X
        for _, step in self.steps[:-1]:
            Xt = step.fit_transform(Xt, y)
        last = self.steps[-1][1]
        last.fit(Xt, y)
        return self

    def fit_transform(self, X, y=None):
        Xt = X
        for _, step in self.steps:
            Xt = step.fit_transform(Xt, y)
        return Xt

    def transform(self, X):
        Xt = X
        for _, step in self.steps:
            Xt = step.transform(Xt)
        return Xt

    def predict(self, X):
        Xt = X
        for _, step in self.steps[:-1]:
            Xt = step.transform(Xt)
        return self.steps[-1][1].predict(Xt)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two (lat, lon) points."""
    r = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return float(2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a)))


# ==============================================================================
# STEP 1: Data Verification & Understanding
# ==============================================================================
def investigate_coordinate_changes(df: pd.DataFrame) -> pd.DataFrame:
    
    work = df.copy()
    work["date_dt"] = pd.to_datetime(work["date"], errors="coerce")
    station_coords = work.groupby("sensor_name")[["latitude", "longitude"]].nunique()
    multi_stations = station_coords[station_coords.max(axis=1) > 1].index.tolist()

    rows = []
    for station in sorted(multi_stations):
        sub = work[work["sensor_name"] == station].copy()
        coord_pairs = sub[["latitude", "longitude"]].drop_duplicates().to_numpy()
        max_shift_km = 0.0
        for i in range(len(coord_pairs)):
            for j in range(i + 1, len(coord_pairs)):
                dist = _haversine_km(
                    coord_pairs[i][0], coord_pairs[i][1],
                    coord_pairs[j][0], coord_pairs[j][1],
                )
                if dist > max_shift_km:
                    max_shift_km = dist

        id_list = sorted(sub["id"].dropna().unique().tolist())
        coord_summary = []
        for (lat, lon, gid), grp in sub.groupby(["latitude", "longitude", "id"]):
            coord_summary.append(
                f"id={gid} ({lat:.6f}, {lon:.6f}): {len(grp)} rows "
                f"[{grp['date_dt'].min().date()} to {grp['date_dt'].max().date()}]"
            )

        interpretation = (
            "Minor metadata/precision update (< 0.2 km; same physical station)"
            if max_shift_km < 0.5
            else "Potential station relocation (>= 0.5 km)"
        )

        rows.append({
            "sensor_name": station,
            "n_rows_total": int(len(sub)),
            "n_distinct_coords": int(len(coord_pairs)),
            "n_distinct_ids": int(len(id_list)),
            "ids": ", ".join(str(x) for x in id_list),
            "max_shift_km": round(max_shift_km, 4),
            "date_min": str(sub["date_dt"].min().date()),
            "date_max": str(sub["date_dt"].max().date()),
            "details": " | ".join(coord_summary),
            "interpretation": interpretation,
        })

    return pd.DataFrame(rows)


def audit_raw_data(df: pd.DataFrame) -> dict:

    df = df.copy()
    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")

    coord_inv = investigate_coordinate_changes(df)
    multi_coord_stations = coord_inv["sensor_name"].tolist() if len(coord_inv) else []
    max_coord_shift_km = float(coord_inv["max_shift_km"].max()) if len(coord_inv) else 0.0

    audit = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.drop(columns=["date_dt"]).dtypes.items()},
        "n_unique_sensors": int(df["sensor_name"].nunique()),
        "n_unique_ids": int(df["id"].nunique()),
        "n_null_dates": int(df["date_dt"].isna().sum()),
        "date_min": str(df["date_dt"].min().date()),
        "date_max": str(df["date_dt"].max().date()),
        "n_exact_duplicates": int(df.drop(columns=["date_dt"]).duplicated().sum()),
        "n_sensor_date_duplicates": int(df.duplicated(subset=["sensor_name", "date_dt"]).sum()),
        "lat_min": float(df["latitude"].min()),
        "lat_max": float(df["latitude"].max()),
        "lon_min": float(df["longitude"].min()),
        "lon_max": float(df["longitude"].max()),
        "n_stations_multiple_coords": int(len(multi_coord_stations)),
        "stations_multiple_coords": multi_coord_stations,
        "max_coord_shift_km": round(max_coord_shift_km, 4),
    }
    return audit


# ==============================================================================
# STEP 2: Missing Values Analysis (Never impute target PM2.5)
# ==============================================================================
def analyze_missing_values(df: pd.DataFrame) -> dict:
    
    df = df.copy()
    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
    df["month"] = df["date_dt"].dt.month
    df["year"] = df["date_dt"].dt.year

    global_missing = pd.DataFrame({
        "n_missing": df.drop(columns=["date_dt", "month", "year"]).isna().sum(),
        "pct_missing": (df.drop(columns=["date_dt", "month", "year"]).isna().mean() * 100).round(4),
    })

    cols_with_na = [c for c in sentinel_col if c in df.columns]
    by_station = (
        df.groupby("sensor_name")[cols_with_na]
        .apply(lambda g: g.isna().mean() * 100)
        .round(2)
    )
    by_month = (
        df.groupby("month")[cols_with_na]
        .apply(lambda g: g.isna().mean() * 100)
        .round(2)
    )
    by_year = (
        df.groupby("year")[cols_with_na]
        .apply(lambda g: g.isna().mean() * 100)
        .round(2)
    )

    return {
        "global": global_missing,
        "by_station": by_station,
        "by_month": by_month,
        "by_year": by_year,
    }


# ==============================================================================
# STEP 3: Outlier Detection & Analysis (Do NOT auto-delete all outliers)
# ==============================================================================
def detect_outliers(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    
    if cols is None:
        cols = variables

    rows = []
    for col in cols:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_iqr = int(((s < lower) | (s > upper)).sum())

        std = s.std()
        z = (s - s.mean()) / std if std > 0 else pd.Series(0.0, index=s.index)
        n_z = int((z.abs() > 3).sum())

        rows.append({
            "variable": col,
            "n_valid": int(len(s)),
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "n_out_iqr": n_iqr,
            "pct_out_iqr": round(n_iqr / len(s) * 100, 2) if len(s) else 0.0,
            "n_out_zscore": n_z,
            "pct_out_zscore": round(n_z / len(s) * 100, 2) if len(s) else 0.0,
        })

    summary = pd.DataFrame(rows)

    valid_preds = [c for c in predictors if c in df.columns]
    if SKLEARN_AVAILABLE:
        X_imp = SimpleImputer(strategy="median").fit_transform(df[valid_preds])
        X_scl = StandardScaler().fit_transform(X_imp)

        iso = IsolationForest(contamination=0.05, random_state=SEED)
        iso_pred = iso.fit_predict(X_scl)
        summary.attrs["isolation_forest_outliers"] = int((iso_pred == -1).sum())

        lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
        lof_pred = lof.fit_predict(X_scl)
        summary.attrs["lof_outliers"] = int((lof_pred == -1).sum())
    else:
        X_imp = _SimpleImputerFallback(strategy="median").fit_transform(df[valid_preds])
        X_scl = _StandardScalerFallback().fit_transform(X_imp)
        # Multivariate robust distance fallback (top 5% squared Euclidean / Mahalanobis proxy)
        cov = np.cov(X_scl, rowvar=False) + np.eye(X_scl.shape[1]) * 1e-6
        inv_cov = np.linalg.pinv(cov)
        md2 = np.einsum("ij,jk,ik->i", X_scl, inv_cov, X_scl)
        thresh = np.quantile(md2, 0.95)
        summary.attrs["isolation_forest_outliers"] = int((md2 > thresh).sum())
        summary.attrs["lof_outliers"] = int((md2 > thresh).sum())

    return summary


# ==============================================================================
# STEP 4: Temporal & Spatial Coherence + Justified Cleaning
# ==============================================================================
def check_temporal_spatial_coherence(df: pd.DataFrame) -> pd.DataFrame:
   
    df = df.copy()
    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")

    station_summary = (
        df.groupby("sensor_name")
        .agg(
            n_obs=(target, "count"),
            t_min=("date_dt", "min"),
            t_max=("date_dt", "max"),
            pm25_min=(target, "min"),
            pm25_median=(target, "median"),
            pm25_mean=(target, "mean"),
            pm25_max=(target, "max"),
            pm25_std=(target, "std"),
            n_negative_or_zero=(target, lambda x: int((x <= 0).sum())),
            n_extreme_500=(target, lambda x: int((x >= 500).sum())),
        )
        .reset_index()
        .sort_values("n_obs", ascending=False)
    )
    return station_summary


def load_and_clean_data(file_path=None, save_cleaned: bool = False) -> pd.DataFrame:
   
    path = Path(file_path) if file_path is not None else RAW_DATA_PATH
    df = pd.read_csv(path)
    orig_cols = df.columns.tolist()

    # Ensure valid timestamp
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()

    # Never impute target PM2.5: drop rows with missing target
    df = df.dropna(subset=[target]).copy()

    # Remove physically invalid PM2.5 sensor errors (keep real pollution episodes < 500)
    invalid_pm25 = (df[target] <= 0) | (df[target] >= 500)
    df = df.loc[~invalid_pm25].copy()

    # Deterministic sort and median-merge on (sensor_name, date)
    df = df.sort_values(["sensor_name", "date", "id"]).reset_index(drop=True)
    if df.duplicated(subset=["sensor_name", "date"]).any():
        numeric_agg_cols = [c for c in predictors + [target] if c in df.columns]
        agg_dict = {col: "first" for col in orig_cols if col not in ("sensor_name", "date")}
        for col in numeric_agg_cols:
            agg_dict[col] = "median"
        df = (
            df.groupby(["sensor_name", "date"], as_index=False, sort=False)
            .agg(agg_dict)
        )
        df = df[orig_cols].sort_values(["sensor_name", "date", "id"]).reset_index(drop=True)

    if save_cleaned:
        CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLEANED_DATA_PATH, index=False)

    return df


# ==============================================================================
# STEP 6: Chronological Split with Temporal Gap (Zero Data Leakage)
# ==============================================================================
def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    gap_days: int = 1,
):

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["date", "sensor_name"]).reset_index(drop=True)

    unique_dates = np.array(sorted(df["date"].unique()))
    n_dates = len(unique_dates)

    train_cut_idx = int(n_dates * train_frac)
    val_cut_idx = int(n_dates * (train_frac + val_frac))

    train_end_date = pd.Timestamp(unique_dates[train_cut_idx - 1])
    val_start_date = train_end_date + pd.Timedelta(days=gap_days + 1)

    val_end_date = pd.Timestamp(unique_dates[val_cut_idx - 1])
    if val_end_date < val_start_date:
        val_end_date = val_start_date
    test_start_date = val_end_date + pd.Timedelta(days=gap_days + 1)

    train_df = df[df["date"] <= train_end_date].copy().reset_index(drop=True)
    validation_df = df[(df["date"] >= val_start_date) & (df["date"] <= val_end_date)].copy().reset_index(drop=True)
    test_df = df[df["date"] >= test_start_date].copy().reset_index(drop=True)

    return train_df, validation_df, test_df


# ==============================================================================
# STEP 7: Leak-Free Imputation, Scaling & Pipeline
# ==============================================================================
def build_preprocessing_pipeline(k=None):
    
    if SKLEARN_AVAILABLE:
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
        if k is not None:
            steps.append(("selector", SelectKBest(score_func=f_regression, k=k)))
        return Pipeline(steps)

    steps = [
        ("imputer", _SimpleImputerFallback(strategy="median")),
        ("scaler", _StandardScalerFallback()),
    ]
    if k is not None:
        steps.append(("selector", _SelectKBestFallback(k=k)))
    return _PipelineFallback(steps)


def prepare_features(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols=None,
    use_missing_indicators: bool = True,
    k: int = 8,
):
   
    cols = list(feature_cols) if feature_cols is not None else list(predictors)

    X_train = train_df[cols].copy()
    y_train = train_df[target].copy()

    X_validation = validation_df[cols].copy()
    y_validation = validation_df[target].copy()

    X_test = test_df[cols].copy()
    y_test = test_df[target].copy()

    if use_missing_indicators:
        for col in sentinel_col:
            if col in X_train.columns:
                X_train[f"{col}_missing"] = X_train[col].isna().astype(int)
                X_validation[f"{col}_missing"] = X_validation[col].isna().astype(int)
                X_test[f"{col}_missing"] = X_test[col].isna().astype(int)

    k_effective = min(k, X_train.shape[1]) if k is not None else None
    pipeline = build_preprocessing_pipeline(k=k_effective)

    X_train_selected = pipeline.fit_transform(X_train, y_train)
    X_validation_selected = pipeline.transform(X_validation)
    X_test_selected = pipeline.transform(X_test)

    feature_names = X_train.columns.tolist()
    if "selector" in pipeline.named_steps:
        selected_features = [
            feature_names[i]
            for i in pipeline.named_steps["selector"].get_support(indices=True)
        ]
    else:
        selected_features = feature_names

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_validation": X_validation,
        "y_validation": y_validation,
        "X_test": X_test,
        "y_test": y_test,
        "X_train_selected": X_train_selected,
        "X_validation_selected": X_validation_selected,
        "X_test_selected": X_test_selected,
        "selected_features": selected_features,
        "pipeline": pipeline,
        "imputer": pipeline.named_steps["imputer"],
        "scaler": pipeline.named_steps["scaler"],
        "selector": pipeline.named_steps.get("selector"),
    }


def _make_huber_pipeline(k_eff: int, epsilon: float = 1.35, alpha: float = 1e-4):
    if SKLEARN_AVAILABLE:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=f_regression, k=k_eff)),
            ("model", HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=100)),
        ])
    return _PipelineFallback([
        ("imputer", _SimpleImputerFallback(strategy="median")),
        ("scaler", _StandardScalerFallback()),
        ("selector", _SelectKBestFallback(k=k_eff)),
        ("model", _HuberRegressorFallback(epsilon=epsilon, alpha=alpha, max_iter=100)),
    ])


def compare_outlier_treatment(X_train, y_train, X_test, y_test):
    
    Q1 = X_train.quantile(0.25)
    Q3 = X_train.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    X_train_treated = X_train.clip(lower=lower_bound, upper=upper_bound, axis=1)
    X_test_treated = X_test.clip(lower=lower_bound, upper=upper_bound, axis=1)

    k_eff = min(8, X_train.shape[1])

    model_original = _make_huber_pipeline(k_eff)
    model_original.fit(X_train, y_train)
    y_pred_original = model_original.predict(X_test)

    model_treated = _make_huber_pipeline(k_eff)
    model_treated.fit(X_train_treated, y_train)
    y_pred_treated = model_treated.predict(X_test_treated)

    def _metrics(y_true, y_pred):
        err = np.asarray(y_true) - np.asarray(y_pred)
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((np.asarray(y_true) - np.mean(y_true)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return [mae, rmse, r2]

    comparison = pd.DataFrame({
        "Metric": ["MAE", "RMSE", "R2"],
        "Without outlier treatment": _metrics(y_test, y_pred_original),
        "With outlier treatment": _metrics(y_test, y_pred_treated),
    })
    return comparison
