import numpy as np
import polars as pl

from src.config import RAW_DATA_PATH, RANDOM_STATE

def generate_sample_data(n_rows: int = 2500, seed: int = RANDOM_STATE) -> pl.DataFrame:
    """Create a realistic telecom customer dataset for quick local testing."""
    rng = np.random.default_rng(seed)
    tenure_months = rng.integers(1, 72, size=n_rows)
    monthly_charges = np.round(rng.uniform(20.0, 120.0, size=n_rows), 2)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.25, 0.20],
    )
    support_tickets = rng.poisson(lam=1.2, size=n_rows)
    auto_pay = rng.choice([1, 0], size=n_rows, p=[0.6, 0.4])

    # Higher churn probability for short tenure, month-to-month contracts, and more tickets
    logit = (
        -1.4
        - 0.035 * tenure_months
        + 0.015 * monthly_charges
        + np.where(contract_type == "Month-to-month", 0.9, -0.6)
        + 0.35 * support_tickets
        - 0.35 * auto_pay
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(size=n_rows) < prob).astype(int)

    return pl.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(n_rows)],
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "contract_type": contract_type,
            "support_tickets": support_tickets,
            "auto_pay": auto_pay,
            "churn": churn,
        }
    )


def load_raw_data() -> pl.DataFrame:
    """Load CSV from disk if available, otherwise generate sample data."""
    if RAW_DATA_PATH.exists():
        df = pl.read_csv(RAW_DATA_PATH)
    else:
        df = generate_sample_data()

    # Standardize column names to snake_case
    df = df.rename({col: col.strip().lower().replace(" ", "_") for col in df.columns})
    return df