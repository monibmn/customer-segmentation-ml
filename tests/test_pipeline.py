import numpy as np
import pandas as pd
import pytest

from src.clustering import choose_best_k, evaluate_kmeans_range, fit_kmeans
from src.model_io import predict_segments, save_model
from src.preprocessing import clean_transactions
from src.rfm_analysis import build_rfm, summarize_clusters


def sample_transactions():
    return pd.DataFrame(
        {
            "InvoiceNo": ["10001", "10001", "10002", "10003", "C10004", "10005", "10006"],
            "CustomerID": ["10", "10", "10", "20", "20", None, "30"],
            "InvoiceDate": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-01-01",
                    "2011-01-10",
                    "2011-02-01",
                    "2011-02-02",
                    "2011-02-03",
                    "2011-03-01",
                ]
            ),
            "Quantity": [1, 2, 1, 3, -1, 2, 1],
            "UnitPrice": [10, 5, 20, 7, 5, 6, 9],
        }
    )


def test_cleaning_removes_cancellations_invalid_rows_and_missing_customer():
    clean, report = clean_transactions(sample_transactions())
    assert len(clean) == 5
    assert report["cancelled_invoice_rows"] == 1
    assert report["rows_missing_customer_id"] == 1
    assert (clean["Revenue"] > 0).all()


def test_frequency_counts_unique_invoices_not_line_items():
    clean, _ = clean_transactions(sample_transactions())
    rfm, snapshot = build_rfm(clean)
    assert rfm.loc["10", "Frequency"] == 2
    assert rfm.loc["10", "Monetary"] == 40
    assert snapshot == pd.Timestamp("2011-03-02")


def test_evaluation_and_final_pipeline_work_on_synthetic_customers():
    rng = np.random.default_rng(42)
    n = 60
    features = pd.DataFrame(
        {
            "Recency": np.r_[rng.integers(1, 10, 20), rng.integers(30, 60, 20), rng.integers(100, 200, 20)],
            "Frequency": np.r_[rng.integers(10, 20, 20), rng.integers(3, 8, 20), rng.integers(1, 3, 20)],
            "Monetary": np.r_[rng.integers(500, 1000, 20), rng.integers(100, 300, 20), rng.integers(10, 80, 20)],
        },
        index=[f"C{i}" for i in range(n)],
    )
    metrics, _ = evaluate_kmeans_range(features, 2, 4)
    best_k = choose_best_k(metrics)
    assert 2 <= best_k <= 4
    pipeline, labels, scaled = fit_kmeans(features, best_k)
    assert len(labels) == n
    assert scaled.shape == (n, 3)
    assert pipeline.named_steps["kmeans"].n_clusters == best_k


def test_saved_pipeline_can_be_reloaded_and_used(tmp_path):
    features = pd.DataFrame(
        {
            "Recency": [1, 2, 3, 50, 60, 70],
            "Frequency": [12, 10, 9, 2, 1, 2],
            "Monetary": [500, 450, 400, 30, 20, 25],
        },
        index=["a", "b", "c", "d", "e", "f"],
    )
    pipeline, labels, _ = fit_kmeans(features, 2)
    model_path = tmp_path / "model.joblib"
    save_model(pipeline, model_path, pd.Timestamp("2020-01-01"), 2)
    predicted = predict_segments(model_path, features)
    assert np.array_equal(predicted.to_numpy(), labels)


def test_cluster_profiles_include_customer_share():
    customers = pd.DataFrame(
        {
            "Cluster": [0, 0, 1],
            "Recency": [1, 2, 20],
            "Frequency": [5, 4, 1],
            "Monetary": [100, 80, 10],
        }
    )
    profiles = summarize_clusters(customers)
    assert profiles["Customer_Count"].sum() == 3
    assert profiles["Customer_Share_Percent"].sum() == pytest.approx(100.0)


def test_cleaning_parses_iso_and_day_first_dates():
    raw = pd.DataFrame(
        {
            "InvoiceNo": ["20001", "20002"],
            "CustomerID": ["101", "102"],
            "InvoiceDate": ["2011-04-15", "09/12/2011"],
            "Quantity": [1, 1],
            "UnitPrice": [10, 20],
        }
    )
    clean, _ = clean_transactions(raw)
    assert len(clean) == 2
    assert clean["InvoiceDate"].min() == pd.Timestamp("2011-04-15")
    assert clean["InvoiceDate"].max() == pd.Timestamp("2011-12-09")


def test_prediction_rejects_negative_rfm_values(tmp_path):
    features = pd.DataFrame(
        {"Recency": [1, 2, 50, 60], "Frequency": [5, 6, 1, 2], "Monetary": [100, 120, 10, 20]}
    )
    pipeline, _, _ = fit_kmeans(features, 2)
    model_path = tmp_path / "model.joblib"
    save_model(pipeline, model_path, pd.Timestamp("2020-01-01"), 2)
    invalid = pd.DataFrame({"Recency": [-1], "Frequency": [1], "Monetary": [5]})
    with pytest.raises(ValueError, match="non-negative"):
        predict_segments(model_path, invalid)
