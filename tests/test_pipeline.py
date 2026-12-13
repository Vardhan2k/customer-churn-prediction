from src.data import generate_sample_data
from src.features import build_features
from src.train import train_and_evaluate

def test_sample_data_shape_and_columns() -> None:
    df = generate_sample_data(n_rows=100, seed=42)
    assert df.height == 100
    assert {"tenure_months", "monthly_charges", "churn"}.issubset(set(df.columns))
    
    
def test_build_features_creates_expected_columns() -> None:
    raw_df = generate_sample_data(n_rows=120, seed=42)
    feat_df = build_features(raw_df)
    assert feat_df.height == 120
    assert {"estimated_ltv", "tickets_per_month", "high_bill_flag"}.issubset(set(feat_df.columns))
    assert feat_df["churn"].null_count() == 0


def test_training_runs_cleanly() -> None:
    train_and_evaluate()