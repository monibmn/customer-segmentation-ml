"""Run the complete customer segmentation workflow from the command line."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.clustering import (
    choose_best_k,
    evaluate_hierarchical,
    evaluate_kmeans_range,
    fit_kmeans,
)
from src.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_K_MAX,
    DEFAULT_K_MIN,
    DEFAULT_MODEL_DIR,
    DEFAULT_OUTPUT_DIR,
    RFM_FEATURES,
)
from src.data_loader import load_transactions
from src.evaluation import save_metrics
from src.model_io import save_model
from src.preprocessing import clean_transactions
from src.rfm_analysis import build_rfm, summarize_clusters
from src.visualization import (
    plot_cluster_distribution,
    plot_evaluation,
    plot_pca,
    plot_profile_heatmap,
    plot_rfm_distributions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Customer segmentation with RFM, K-Means, and hierarchical clustering."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the UCI Excel or CSV file.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for CSV reports and plots.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory for the serialized model.")
    parser.add_argument("--k-min", type=int, default=DEFAULT_K_MIN, help="Smallest k to evaluate (minimum 2).")
    parser.add_argument("--k-max", type=int, default=DEFAULT_K_MAX, help="Largest k to evaluate.")
    parser.add_argument("--n-clusters", type=int, default=None, help="Override automatic selection for the final K-Means model.")
    parser.add_argument("--skip-hierarchical", action="store_true", help="Skip the Ward hierarchical comparison.")
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading transactions...")
    raw = load_transactions(args.data)
    print(f"      Loaded {len(raw):,} transaction lines.")

    print("[2/7] Cleaning transactions...")
    clean, quality_report = clean_transactions(raw)
    with (output_dir / "data_quality_report.json").open("w", encoding="utf-8") as file:
        json.dump(quality_report, file, indent=2, ensure_ascii=False)
    print(f"      Retained {len(clean):,} rows and {clean['CustomerID'].nunique():,} customers.")

    print("[3/7] Building RFM features...")
    rfm, snapshot_date = build_rfm(clean)
    rfm.reset_index().to_csv(output_dir / "rfm_customers.csv", index=False, float_format="%.4f")
    print(f"      Created RFM features for {len(rfm):,} customers.")

    print("[4/7] Evaluating K-Means candidates...")
    if args.k_max >= len(rfm):
        raise ValueError(
            f"--k-max must be smaller than customer count ({len(rfm)}); received {args.k_max}."
        )
    kmeans_metrics, X_scaled = evaluate_kmeans_range(rfm, args.k_min, args.k_max)
    selected_k = args.n_clusters if args.n_clusters is not None else choose_best_k(kmeans_metrics)
    if not 2 <= selected_k < len(rfm):
        raise ValueError("--n-clusters must be at least 2 and smaller than customer count.")

    print(f"      Silhouette-based candidate: k={choose_best_k(kmeans_metrics)}; final k={selected_k}.")
    metrics_parts = [kmeans_metrics]

    hierarchical_customers = None
    if not args.skip_hierarchical:
        print("[5/7] Comparing Ward hierarchical clustering...")
        hierarchical_labels, hierarchical_metrics = evaluate_hierarchical(X_scaled, selected_k)
        metrics_parts.append(pd.DataFrame([hierarchical_metrics]))
        hierarchical_customers = rfm.reset_index().copy()
        hierarchical_customers["Cluster"] = hierarchical_labels.astype(int)
        hierarchical_customers.to_csv(
            output_dir / "hierarchical_customer_segments.csv",
            index=False,
            float_format="%.4f",
        )
        hierarchical_profiles = summarize_clusters(hierarchical_customers)
        hierarchical_profiles.to_csv(
            output_dir / "hierarchical_cluster_profiles.csv",
            index=False,
            float_format="%.4f",
        )
    else:
        print("[5/7] Hierarchical comparison skipped.")

    metrics = pd.concat(metrics_parts, ignore_index=True)
    save_metrics(metrics, output_dir / "evaluation_metrics.csv")

    print("[6/7] Fitting final model and generating reports...")
    pipeline, labels, final_scaled = fit_kmeans(rfm, selected_k)
    customers = rfm.copy().reset_index()
    customers["Cluster"] = labels.astype(int)
    customers.to_csv(output_dir / "customer_segments.csv", index=False, float_format="%.4f")

    profiles = summarize_clusters(customers)
    profiles.to_csv(output_dir / "cluster_profiles.csv", index=False, float_format="%.4f")

    plot_cluster_distribution(customers, output_dir / "cluster_distribution.png")
    plot_evaluation(metrics, output_dir / "k_selection_and_evaluation.png")
    pca_variance = plot_pca(final_scaled, labels, output_dir / "pca_clusters.png")
    if hierarchical_customers is not None:
        plot_cluster_distribution(
            hierarchical_customers,
            output_dir / "hierarchical_cluster_distribution.png",
        )
        plot_pca(
            final_scaled,
            hierarchical_customers["Cluster"].to_numpy(),
            output_dir / "hierarchical_pca_clusters.png",
        )
    plot_rfm_distributions(customers, output_dir / "rfm_distributions.png")
    plot_profile_heatmap(customers, output_dir / "cluster_profile_heatmap.png")

    model_path = save_model(
        pipeline,
        model_dir / "segmentation_pipeline.joblib",
        snapshot_date,
        selected_k,
    )
    metadata = {
        "selected_k": int(selected_k),
        "selection_method": "Highest K-Means silhouette score unless --n-clusters is supplied",
        "snapshot_date": snapshot_date.isoformat(),
        "features": RFM_FEATURES,
        "preprocessing": "log1p followed by StandardScaler",
        "random_state": 42,
        "pca_explained_variance_percent": [round(value, 4) for value in pca_variance],
        "dataset_rows_loaded": int(len(raw)),
        "dataset_rows_retained": int(len(clean)),
        "customers_segmented": int(len(customers)),
        "model_file": str(model_path.name),
    }
    with (model_dir / "model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print("[7/7] Complete.")
    print(f"      Model: {model_path}")
    print(f"      Reports: {output_dir.resolve()}")
    print("      Review cluster_profiles.csv before assigning business labels.")
    return {"customers": customers, "profiles": profiles, "metrics": metrics, "metadata": metadata}


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
