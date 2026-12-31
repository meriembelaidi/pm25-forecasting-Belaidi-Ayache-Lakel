## Part 3: Statistical Testing, Ablation, and Explainability

This module covers Part III  of the daily $\text{PM}_{2.5}$ forecasting project using the Group G3 Huber regression pipeline, built on the saved folds and 19-feature one-day-ahead setup from Part 2. It evaluates statistical significance across models and validation schemes, measures feature-family contributions under temporal and spatial ablation, diagnoses residual and representative-case errors, and checks linear SHAP/feature-rank and gas-predictor correlation stability.

From the project root, after running Part 2 (`python scripts/run_huber.py`):

```
pip install -r requirements_huber.txt
python scripts/run_part3.py
python scripts/part3_extra_analysis.py

```

* **Outputs**: Written to `results/G3/part3/` 

* **Report**: `reports/G3_Huber_Part3_Report.pdf` 

* **Reproducibility**: Random seed is `42`.