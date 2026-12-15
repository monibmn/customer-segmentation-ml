"""RFM feature engineering and cluster profiling."""
import pandas as pd

from src.config import RFM_FEATURES


def build_rfm(transactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Aggregate transaction lines into one RFM row per customer.

    Frequency is the number of unique invoices (orders), not the number of
    transaction/product rows. Monetary is total positive line revenue in GBP.
    The reference date is one day after the last transaction timestamp.
    """
    required = {"CustomerID", "InvoiceNo", "InvoiceDate", "Revenue"}
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    if transactions.empty:
        raise ValueError("Cannot build RFM features from an empty dataframe.")

    snapshot_date = pd.Timestamp(transactions["InvoiceDate"].max()) + pd.Timedelta(days=1)

    rfm = (
        transactions.groupby("CustomerID", dropna=True)
        .agg(
            Recency=("InvoiceDate", lambda values: (snapshot_date - values.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        .loc[:, RFM_FEATURES]
        .astype(float)
    )
    rfm.index.name = "CustomerID"
    rfm = rfm.replace([float("inf"), float("-inf")], pd.NA).dropna()
    rfm = rfm.loc[
        rfm["Recency"].ge(0)
        & rfm["Frequency"].gt(0)
        & rfm["Monetary"].gt(0)
    ].copy()

    if rfm.empty:
        raise ValueError("RFM aggregation produced no valid customers.")

    return rfm, snapshot_date


def summarize_clusters(customers: pd.DataFrame) -> pd.DataFrame:
    """Create interpretable mean/median summaries without guessing labels."""
    required = {"Cluster", *RFM_FEATURES}
    missing = required.difference(customers.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    profiles = customers.groupby("Cluster").agg(
        Customer_Count=("Cluster", "size"),
        Recency_Mean_Days=("Recency", "mean"),
        Recency_Median_Days=("Recency", "median"),
        Frequency_Mean_Orders=("Frequency", "mean"),
        Frequency_Median_Orders=("Frequency", "median"),
        Monetary_Mean_GBP=("Monetary", "mean"),
        Monetary_Median_GBP=("Monetary", "median"),
    )
    profiles["Customer_Share_Percent"] = (
        profiles["Customer_Count"] / len(customers) * 100
    )
    profiles.index.name = "Cluster"
    return profiles.reset_index().sort_values("Cluster").reset_index(drop=True)
