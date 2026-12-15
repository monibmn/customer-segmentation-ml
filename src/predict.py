"""Assign clusters to a CSV file containing precomputed RFM features."""
import argparse
from pathlib import Path
import pandas as pd

from src.model_io import predict_segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict customer segments from an RFM CSV file.")
    parser.add_argument("--model", type=Path, default=Path("models/segmentation_pipeline.joblib"))
    parser.add_argument("--input", type=Path, required=True, help="CSV containing CustomerID, Recency, Frequency, Monetary.")
    parser.add_argument("--output", type=Path, default=Path("outputs/new_customer_segments.csv"))
    args = parser.parse_args()

    rfm = pd.read_csv(args.input)
    labels = predict_segments(args.model, rfm)
    result = rfm.copy()
    result["Cluster"] = labels.to_numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Predictions saved to: {args.output}")


if __name__ == "__main__":
    main()
