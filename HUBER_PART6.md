# Part 6: Huber Regressor

## Run

From the project root, with `combined_gee_pm25.csv` in `data/raw/`:

```bash
pip install -r requirements.txt
python scripts/run_huber.py                # development data only
python scripts/run_huber.py --final-test   # once, after all choices are frozen
```

Set `GROUP_ID` and `SCENARIO` in `src/huber/config.py` first.

## Where each requirement is handled

| Section | Requirement | Code | Output |
|---|---|---|---|
| 6.1 | Seed 42, versions, hardware, config hash | `run_huber.py` | `experiments.csv`, `requirements_huber.txt` |
| 6.1 | Preprocessing fitted on training rows only | `model.make_pipeline` | |
| 6.2 | Temporal, spatial, random CV on saved folds | `train.run_cv` | `results.csv` |
| 6.3 | RMSE, MAE, R2, MAPE, mean, std, 95% CI | `train.summarise` | `results_summary.csv` |
| 6.3 | Runtime, model size, parameter count | `train.run_cv` | `results.csv` |
| 6.4.1 | CV %, optimism gaps, paired differences | `train.summarise` | `optimism_gaps.csv`, `paired_differences.csv` |
| 6.4.2 | 10/25/50/75/100 % of training data | `robustness.learning_curve` | `learning_curve.csv` and figure |
| 6.4.3 | Station errors, 2025 monthly RMSE | `robustness` | `station_errors.csv`, `test_monthly.csv` |
| 6.4.3 | CI inside each spatial fold | `robustness.spatial_fold_ci` | `spatial_fold_ci.csv` |
| 6.5 | Nested grid search, top 3, neighbour test | `train`, `model.grid_search` | `hyperparameters.csv` |
| 6.6 | Starting configuration (reference) | `config.DEFAULT_PARAMS` | `Huber_default` rows |
| 6.7.1 | Permutation importance, coefficients with CI | `explain` | `feature_importance.csv`, `coefficients_ci.csv` |
| 6.7.2 | Spearman and Jaccard | `explain.ranking_stability` | `ranking_stability.csv` |
| 6.7.3 | Local explanations | `explain.local_cases` | `local_explanations.csv` |
| 6.7.4 | Cost information | | timing columns in `results.csv` |

## Choices to state in the report

- Scenario `forecast`: weather and satellite inputs are from day t-1 or earlier.
- Grid search (16 combinations) instead of random or Bayesian search: the space is small.
- `max_iter` raised from 100 to 1000 so the solver can converge (`n_iter` is logged).
- Robustness verdict: "stable" if one-step neighbours change RMSE by less than 5 %.
- Learning curve keeps the most recent part of each temporal training window and reuses
  that fold's tuned parameters.
- No feature selection and no outlier clipping.
- SHAP (optional) is not used. For a linear model, coefficient x scaled value gives each
  feature's contribution directly.

## Limitations found

- Temporal fold 3 (numbering from 0) has a 114-day gap, not 1 day.
- Spatial folds group by sensor `id`; a few station names have two ids and appear on both sides.
- In the spatial experiment, lagged PM2.5 means the unseen station still has its own history.
