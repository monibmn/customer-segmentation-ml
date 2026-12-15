"""Publication-ready plots for segmentation analysis."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import RFM_FEATURES

sns.set_theme(style="whitegrid", context="notebook")


def _save_figure(fig, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_distribution(customers: pd.DataFrame, output_path: str | Path) -> None:
    counts = customers["Cluster"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(counts.index.astype(str), counts.values)
    ax.set(title="Customer Distribution by Cluster", xlabel="Cluster", ylabel="Number of customers")
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=3)
    _save_figure(fig, output_path)


def plot_evaluation(metrics: pd.DataFrame, output_path: str | Path) -> None:
    kmeans = metrics.loc[metrics["Algorithm"].eq("K-Means")].sort_values("K")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(kmeans["K"], kmeans["Inertia"], marker="o")
    axes[0].set(title="K-Means Elbow Curve", xlabel="Number of clusters (k)", ylabel="Inertia")
    axes[1].plot(kmeans["K"], kmeans["Silhouette_Score"], marker="o", label="Silhouette")
    axes[1].set(
        title="Silhouette Score by k",
        xlabel="Number of clusters (k)",
        ylabel="Silhouette score",
    )
    axes[1].set_xticks(kmeans["K"])
    fig.tight_layout()
    _save_figure(fig, output_path)


def plot_pca(X_scaled, labels, output_path: str | Path) -> tuple[float, float]:
    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(X_scaled)
    visual = pd.DataFrame(
        {"PC1": coordinates[:, 0], "PC2": coordinates[:, 1], "Cluster": labels.astype(str)}
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(
        data=visual,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="tab10",
        s=38,
        alpha=0.72,
        linewidth=0,
        ax=ax,
    )
    explained = pca.explained_variance_ratio_ * 100
    ax.set(
        title="Customer Segments in PCA Space",
        xlabel=f"Principal Component 1 ({explained[0]:.1f}% variance)",
        ylabel=f"Principal Component 2 ({explained[1]:.1f}% variance)",
    )
    ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_figure(fig, output_path)
    return float(explained[0]), float(explained[1])


def plot_rfm_distributions(customers: pd.DataFrame, output_path: str | Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    titles = {
        "Recency": "Recency (days)",
        "Frequency": "Frequency (unique orders)",
        "Monetary": "Monetary (GBP)",
    }
    for feature, ax in zip(RFM_FEATURES, axes):
        sns.histplot(data=customers, x=feature, hue="Cluster", bins=35, element="step", ax=ax)
        ax.set_title(titles[feature])
    fig.tight_layout()
    _save_figure(fig, output_path)


def plot_profile_heatmap(customers: pd.DataFrame, output_path: str | Path) -> None:
    medians = customers.groupby("Cluster")[RFM_FEATURES].median()
    normalized = pd.DataFrame(
        StandardScaler().fit_transform(medians),
        index=medians.index,
        columns=medians.columns,
    )
    fig, ax = plt.subplots(figsize=(8, max(4, len(medians) * 0.8)))
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".2f",
        center=0,
        cmap="vlag",
        linewidths=0.5,
        ax=ax,
    )
    ax.set(title="Median RFM Profile (standardized across clusters)", xlabel="RFM feature", ylabel="Cluster")
    _save_figure(fig, output_path)
