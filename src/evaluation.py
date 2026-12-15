"""Evaluation helpers and persistence of experiment metrics."""
from pathlib import Path
import pandas as pd


def save_metrics(metrics: pd.DataFrame, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(path, index=False, float_format="%.6f")
