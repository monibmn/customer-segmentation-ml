"""Save, load, and apply the fitted segmentation pipeline."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.config import RFM_FEATURES


def save_model(
    pipeline,
    model_path: str | Path,
    snapshot_date,
    n_clusters: int,
) -> Path:
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "feature_columns": list(RFM_FEATURES),
        "snapshot_date": pd.Timestamp(snapshot_date).isoformat(),
        "n_clusters": int(n_clusters),
        "model_type": "KMeans",
        "transformation": "log1p + StandardScaler",
    }
    joblib.dump(bundle, path)
    return path


def load_model(model_path: str | Path) -> dict:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model not found: {path}")
    bundle = joblib.load(path)
    required = {"pipeline", "feature_columns", "n_clusters"}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"Invalid model bundle; missing keys: {', '.join(sorted(missing))}")
    return bundle


def predict_segments(model_path: str | Path, rfm: pd.DataFrame) -> pd.Series:
    """Reload the serialized pipeline and assign clusters to new RFM rows."""
    bundle = load_model(model_path)
    feature_columns = bundle["feature_columns"]
    missing = set(feature_columns).difference(rfm.columns)
    if missing:
        raise ValueError(f"Input is missing RFM features: {', '.join(sorted(missing))}")
    features = rfm[feature_columns].apply(pd.to_numeric, errors="coerce")
    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("RFM input must contain finite numeric values only.")
    if (values < 0).any():
        raise ValueError("RFM input values must be non-negative.")
    labels = bundle["pipeline"].predict(features)
    return pd.Series(labels, index=rfm.index, name="Cluster")
