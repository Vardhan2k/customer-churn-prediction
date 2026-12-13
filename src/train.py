import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE, TARGET_COL, TEST_SIZE
from src.data import load_raw_data
from src.features import build_features


def train_and_evaluate() -> None:
    raw_df = load_raw_data()
    featured_df = build_features(raw_df)

    # Convert from Polars to Pandas for Scikit-learn
    pdf: pd.DataFrame = featured_df.drop("customer_id").to_pandas()

    y = pdf[TARGET_COL]
    X = pdf.drop(columns=[TARGET_COL])

    numeric_cols = [
        "tenure_months",
        "monthly_charges",
        "support_tickets",
        "auto_pay",
        "estimated_ltv",
        "tickets_per_month",
        "high_bill_flag",
    ]
    categorical_cols = ["contract_type"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    # 1. Baseline model + 5-fold CV
    log_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    cv_auc = cross_val_score(log_pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    log_pipe.fit(X_train, y_train)
    log_probs = log_pipe.predict_proba(X_test)[:, 1]
    log_preds = log_pipe.predict(X_test)

    print(f"Logistic Regression 5-fold CV ROC-AUC: {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f})")
    print(f"Logistic Regression Test ROC-AUC: {roc_auc_score(y_test, log_probs):.4f} | F1: {f1_score(y_test, log_preds):.4f}")

    # 2. Tuned Gradient Boosting via RandomizedSearchCV
    gb_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )
    param_distributions = {
        "model__n_estimators": [100, 150, 200],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
    }

    search = RandomizedSearchCV(
        estimator=gb_pipe,
        param_distributions=param_distributions,
        n_iter=6,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    best_probs = best_model.predict_proba(X_test)[:, 1]
    best_preds = best_model.predict(X_test)

    print(f"\nBest GB params: {search.best_params_}")
    print(f"Tuned GB CV ROC-AUC: {search.best_score_:.4f}")
    print(f"Tuned GB Test ROC-AUC: {roc_auc_score(y_test, best_probs):.4f} | F1: {f1_score(y_test, best_preds):.4f}")

    # 3. Top churn drivers from logistic regression
    feature_names = log_pipe.named_steps["prep"].get_feature_names_out()
    coefs = log_pipe.named_steps["model"].coef_[0]
    top_drivers = (
        pd.DataFrame({"feature": feature_names, "weight": coefs})
        .assign(abs_weight=lambda d: d["weight"].abs())
        .sort_values(by="abs_weight", ascending=False)
        .drop(columns=["abs_weight"])
        .head(5)
    )
    print("\nTop churn drivers (standardized log-odds):")
    print(top_drivers.to_string(index=False))


if __name__ == "__main__":
    train_and_evaluate()