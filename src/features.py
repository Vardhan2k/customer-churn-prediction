import polars as pl

from src.config import PROCESSED_DATA_PATH


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """Create clean model features using Polars expressions."""
    features_df = (
        df.drop_nulls(subset=["tenure_months", "monthly_charges", "churn"])
        .with_columns(
            [
                pl.col("tenure_months").cast(pl.Float64),
                pl.col("monthly_charges").cast(pl.Float64),
                pl.col("support_tickets").cast(pl.Int64),
                pl.col("auto_pay").cast(pl.Int64),
                pl.col("churn").cast(pl.Int64),
                (pl.col("tenure_months") * pl.col("monthly_charges")).alias("estimated_ltv"),
                (pl.col("support_tickets") / pl.col("tenure_months").clip(lower_bound=1.0)).alias(
                    "tickets_per_month"
                ),
                (pl.col("monthly_charges") > 75.0).cast(pl.Int64).alias("high_bill_flag"),
            ]
        )
    )

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    features_df.write_parquet(PROCESSED_DATA_PATH)
    return features_df