"""Section 6.7: local explanations on held-out temporal validation rows."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.huber.explain import local_cases
from .common import COLOR, INK, MODELS, MUTED, save, save_figure

LEVELS = [("low (<10)", 0, 10), ("medium (10-25)", 10, 25),
          ("high (25-50)", 25, 50), ("extreme (>50)", 50, np.inf)]


def select_cases(ctx, temporal):
    """Same rule as Part 2 (median-error row of each level + largest error of the
    tuned Huber), then the largest-error row of the other models if different."""
    old_fitted = {("temporal", f): (ctx["fitted"][("Huber", "temporal", f)],) for f in range(5)}
    huber = temporal[temporal.model == "Huber"]
    picked = local_cases(ctx["df"], ctx["features"], old_fitted, huber)
    cases = {c: int(r) for c, r in picked.groupby("case", sort=False)["row_id"].first().items()}
    for model in MODELS[1:]:
        g = temporal[temporal.model == model]
        worst = int(g.loc[(g.y_true - g.y_pred).abs().idxmax(), "row_id"])
        if worst not in [cases["largest error"]]:
            cases[f"largest error of {model}"] = worst
    return cases


def explain_cases(ctx, cases, temporal):
    df, features = ctx["df"], ctx["features"]
    rows = []
    for case, row_id in cases.items():
        x = df.iloc[row_id]
        for model in MODELS:
            p = temporal[(temporal.model == model) & (temporal.row_id == row_id)].iloc[0]
            fold = int(p.fold)
            base = {"case": case, "model": model, "row_id": row_id, "fold": fold,
                    "date": x["date"].date(), "sensor_name": x["sensor_name"],
                    "actual_pm25": p.y_true, "predicted_pm25": p.y_pred,
                    "error_pred_minus_actual": p.y_pred - p.y_true,
                    "absolute_error": abs(p.y_pred - p.y_true)}
            if model == "Persistence":
                missing = pd.isna(x["pm25_lag_1"])
                rows.append({**base, "influence_rank": 1, "feature": "pm25_lag_1",
                             "feature_value": x["pm25_lag_1"], "shap_value": np.nan,
                             "base_value": np.nan,
                             "description": "previous day missing: training median used" if missing
                             else "prediction equals the previous day's PM2.5"})
                continue
            pipe = ctx["fitted"][(model, "temporal", fold)]
            z = pipe[:-1].transform(df[features].iloc[[row_id]])[0]
            phi = z * pipe.named_steps["model"].coef_        # training mean of z is 0
            base_value = pipe.named_steps["model"].intercept_
            for rank, j in enumerate(np.argsort(-np.abs(phi))[:5], start=1):
                value = x[features[j]]
                text = (f"{features[j]} {'raises' if phi[j] > 0 else 'lowers'} this model's "
                        f"output by {abs(phi[j]):.2f} ug/m3 relative to an average training row")
                if pd.isna(value):
                    text += " (value missing, training median imputed)"
                rows.append({**base, "influence_rank": rank, "feature": features[j],
                             "feature_value": value, "shap_value": phi[j],
                             "base_value": base_value, "description": text})
    return pd.DataFrame(rows)


def error_by_level(temporal):
    rows = []
    for model in MODELS:
        g = temporal[temporal.model == model]
        for name, lo, hi in LEVELS:
            s = g[(g.y_true >= lo) & (g.y_true < hi)]
            err = s.y_pred - s.y_true
            rows.append({"model": model, "level": name, "n": len(s),
                         "RMSE": np.sqrt(np.mean(err ** 2)), "MAE": err.abs().mean(),
                         "mean_bias_pred_minus_actual": err.mean()})
    return pd.DataFrame(rows)


def figures(table):
    cases = list(table.case.unique())
    fig, axes = plt.subplots(len(cases), 2, figsize=(11, 2.3 * len(cases)), squeeze=False)
    for row, case in zip(axes, cases):
        for ax, model in zip(row, ["Huber", "Huber_default"]):
            g = table[(table.case == case) & (table.model == model)]
            r = g.iloc[0]
            ax.barh(g.influence_rank, g.shap_value, 0.6,
                    color=np.where(g.shap_value > 0, "#dc3c3d", "#257de0"))
            ax.set_yticks(g.influence_rank, g.feature, fontsize=7)
            ax.invert_yaxis()
            ax.axvline(0, color=MUTED, lw=1)
            ax.grid(axis="x")
            pers = table[(table.case == case) & (table.model == "Persistence")].iloc[0]
            ax.set_title(f"{case} · {model}\nactual {r.actual_pm25:.1f}, predicted "
                         f"{r.predicted_pm25:.1f} (persistence {pers.predicted_pm25:.1f})",
                         loc="left", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Contribution (µg/m³): red raises, blue lowers")
    fig.tight_layout()
    save_figure(fig, "explainability", "local_explanations.png")


def run(ctx):
    preds = ctx["preds"]
    temporal = preds[preds.scheme == "temporal"].reset_index(drop=True)
    table = explain_cases(ctx, select_cases(ctx, temporal), temporal)
    save(table, "local_explanations.csv")
    save(error_by_level(temporal), "error_by_concentration.csv")
    figures(table)
