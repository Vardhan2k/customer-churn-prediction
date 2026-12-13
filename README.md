# Customer Churn Prediction and Retention Drivers

An end-to-end binary classification pipeline that predicts customer churn risk and highlights key retention drivers using Polars for fast data preparation and Scikit-learn for modeling and evaluation.

## What This Project Does

* **Loads or simulates customer data:** Reads `data/raw/telco_churn.csv` if present, or generates a reproducible synthetic telecom dataset locally so the pipeline can run out of the box.
* **Engineers behavioral features in Polars:** Cleans target and core fields, casts types explicitly, writes processed data to Parquet (`data/processed/churn_features.parquet`), and creates features such as `estimated_ltv`, `tickets_per_month`, and `high_bill_flag`.
* **Compares baseline and tuned models:** Evaluates a `LogisticRegression` baseline with 5-fold stratified cross-validation alongside a `GradientBoostingClassifier` tuned via `RandomizedSearchCV` on ROC-AUC and F1 score.
* **Surfaces top churn drivers:** Extracts standardized feature weights from the logistic regression model to show which factors push churn risk up or down.
* **Includes smoke and unit tests:** Validates sample data generation, feature creation, and full training execution with `pytest`.

## Project Structure

```text
customer-churn-prediction/
├── data/
│   ├── raw/            # Input CSV (ignored by git if placed locally)
│   └── processed/      # Engineered Parquet output
├── notebooks/          # Exploratory analysis notebooks
├── src/
│   ├── __init__.py
│   ├── config.py       # Paths, target column, split ratio, random seed
│   ├── data.py         # Data loading and fallback generator
│   ├── features.py     # Polars feature engineering pipeline
│   └── train.py        # Preprocessing pipeline, CV, tuning, and evaluation
├── tests/
│   └── test_pipeline.py
├── pyproject.toml
└── README.md