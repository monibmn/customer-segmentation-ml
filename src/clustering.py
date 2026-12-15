"""Feature transformation, K-Means model selection, and hierarchical clustering."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import DEFAULT_N_INIT, RANDOM_STATE, RFM_FEATURES


def validate_rfm(rfm: pd.DataFrame) -> None:
    missing = set(RFM_FEATURES).difference(rfm.columns)
    if missing:
        raise ValueError(f"Missing RFM features: {', '.join(sorted(missing))}")
    values = rfm[RFM_FEATURES].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("RFM values must be finite numbers.")
    if (values < 0).any():
        raise ValueError("RFM values must be non-negative before log1p.")


def make_kmeans_pipeline(
    n_clusters: int,
    random_state: int = RANDOM_STATE,
    n_init: int = DEFAULT_N_INIT,
) -> Pipeline:
    """Build a reproducible log1p -> StandardScaler -> KMeans pipeline."""
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2.")
    return Pipeline(
        steps=[
            ("log_transform", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
            (
                "kmeans",
                KMeans(
                    n_clusters=n_clusters,
                    random_state=random_state,
                    n_init=n_init,
                    max_iter=500,
                ),
            ),
        ]
    )


def transform_rfm(rfm: pd.DataFrame) -> np.ndarray:
    """Return the log-transformed and standardized RFM matrix."""
    validate_rfm(rfm)
    values = np.log1p(rfm[RFM_FEATURES].to_numpy(dtype=float))
    return StandardScaler().fit_transform(values)


def evaluate_kmeans_range(
    rfm: pd.DataFrame,
    k_min: int = 2,
    k_max: int = 8,
    random_state: int = RANDOM_STATE,
    n_init: int = DEFAULT_N_INIT,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fit K-Means for each candidate k and calculate internal metrics."""
    validate_rfm(rfm)
    n_samples = len(rfm)
    if n_samples < 3:
        raise ValueError("At least 3 customers are required for clustering evaluation.")
    if k_min < 2 or k_max < k_min:
        raise ValueError("Require 2 <= k_min <= k_max.")
    if k_max >= n_samples:
        raise ValueError(
            f"k_max ({k_max}) must be smaller than the number of customers ({n_samples})."
        )

    X_scaled = transform_rfm(rfm)
    rows = []
    for k in range(k_min, k_max + 1):
        estimator = KMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=n_init,
            max_iter=500,
        )
        labels = estimator.fit_predict(X_scaled)
        rows.append(
            {
                "Algorithm": "K-Means",
                "K": k,
                "Inertia": float(estimator.inertia_),
                "Silhouette_Score": float(silhouette_score(X_scaled, labels)),
                "Davies_Bouldin_Index": float(davies_bouldin_score(X_scaled, labels)),
                "Calinski_Harabasz_Score": float(calinski_harabasz_score(X_scaled, labels)),
            }
        )
    return pd.DataFrame(rows), X_scaled


def choose_best_k(metrics: pd.DataFrame) -> int:
    """Choose the candidate with the highest silhouette score.

    This is a technical starting point, not a substitute for checking business
    interpretability and cluster stability.
    """
    if metrics.empty or "Silhouette_Score" not in metrics:
        raise ValueError("A non-empty evaluation table is required.")
    ranked = metrics.sort_values(
        ["Silhouette_Score", "Davies_Bouldin_Index"],
        ascending=[False, True],
    )
    return int(ranked.iloc[0]["K"])


def fit_kmeans(rfm: pd.DataFrame, n_clusters: int) -> tuple[Pipeline, np.ndarray, np.ndarray]:
    """Fit the final pipeline and return pipeline, labels, and scaled features."""
    validate_rfm(rfm)
    if n_clusters >= len(rfm):
        raise ValueError("n_clusters must be smaller than the number of customers.")
    pipeline = make_kmeans_pipeline(n_clusters=n_clusters)
    labels = pipeline.fit_predict(rfm[RFM_FEATURES])
    X_scaled = pipeline[:-1].transform(rfm[RFM_FEATURES])
    return pipeline, labels, X_scaled


def evaluate_hierarchical(
    X_scaled: np.ndarray,
    n_clusters: int,
) -> tuple[np.ndarray, dict]:
    """Fit Ward hierarchical clustering and evaluate its labels."""
    if len(X_scaled) < 3 or not 2 <= n_clusters < len(X_scaled):
        raise ValueError("Invalid number of samples or clusters for hierarchical clustering.")
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = model.fit_predict(X_scaled)
    metrics = {
        "Algorithm": "Hierarchical (Ward)",
        "K": int(n_clusters),
        "Inertia": np.nan,
        "Silhouette_Score": float(silhouette_score(X_scaled, labels)),
        "Davies_Bouldin_Index": float(davies_bouldin_score(X_scaled, labels)),
        "Calinski_Harabasz_Score": float(calinski_harabasz_score(X_scaled, labels)),
    }
    return labels, metrics
