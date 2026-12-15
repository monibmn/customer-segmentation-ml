# Customer Segmentation with RFM and Clustering

A reproducible, modular machine-learning project that segments retail customers from transaction history using **RFM feature engineering**, **K-Means**, and **Ward hierarchical clustering**. It includes data validation, model-selection metrics, PCA visualizations, cluster profiles, model serialization, and a small prediction utility.

> **Dataset note:** UCI Online Retail is historical data covering December 2010 to December 2011. This is a portfolio and learning project, not a real-time customer segmentation service.

## Project overview

The goal is to discover groups of customers with similar purchasing behaviour without pre-existing customer labels. The project creates three customer-level features:

| Feature | Meaning | Calculation |
|---|---|---|
| **Recency** | How recently a customer purchased | Days between the reference date and the customer's latest invoice date |
| **Frequency** | How often a customer purchased | Number of distinct invoice numbers |
| **Monetary** | How much a customer spent | Sum of positive line-item revenue (`Quantity × UnitPrice`), in GBP |

The reference date is one day after the latest valid transaction timestamp. Lower Recency is generally more recent; higher Frequency and Monetary indicate more purchasing activity and value.

## Dataset

**UCI Online Retail** contains 541,909 transaction lines from a UK-based, non-store online retailer. The company mainly sold unique gifts and many of its customers were wholesalers.

- Official dataset page: <https://archive.ics.uci.edu/dataset/352/online+retail>
- Dataset DOI: <https://doi.org/10.24432/C5BW33>
- Dataset period: 2010-12-01 to 2011-12-09
- Dataset licence: Creative Commons Attribution 4.0 (CC BY 4.0)

The project does not commit the workbook to Git. Download it from UCI or run the included downloader.

### Download the data

```bash
python -m src.download_data
```

The file will be saved as:

```text
data/raw/Online Retail.xlsx
```

Manual alternative: download `Online Retail.xlsx` from the official UCI dataset page and place it in `data/raw/`.

## Pipeline architecture

```text
UCI Online Retail transactions
            |
            v
   Validation and cleaning
            |
            v
     Customer-level RFM
            |
            v
  log1p + StandardScaler
            |
       +----+----+
       |         |
       v         v
    K-Means   Ward linkage
       |         |
       +----+----+
            |
            v
 Metrics, profiles, PCA plots, CSV reports
            |
            v
 Saved K-Means pipeline for new RFM records
```

## Methodology

### 1. Data validation and cleaning

- Check that the columns required by the pipeline are present.
- Normalize invoice identifiers and customer identifiers.
- Parse invoice timestamps and numeric quantity/price fields.
- Exclude rows without a customer ID.
- Exclude cancelled invoices. UCI documents that an invoice number beginning with `C` indicates a cancellation.
- Exclude invalid dates, non-positive quantities, and non-positive unit prices.
- Calculate line-item revenue as `Quantity × UnitPrice`.

The quality report records the number of rows removed by each rule. Individual exclusion counts can overlap, so they must not be summed to calculate the total number of removed rows.

### 2. RFM feature engineering

Transactions are aggregated by customer. **Frequency uses `InvoiceNo.nunique()`**, not the number of product rows. This prevents a single order containing several products from being incorrectly counted as several orders.

### 3. Feature transformation

RFM values are typically right-skewed. The pipeline applies:

1. `log1p` to each non-negative RFM feature.
2. `StandardScaler` to put the transformed features on a comparable scale.

The transformation and K-Means estimator are saved together in one scikit-learn `Pipeline`, so inference uses the same preprocessing as training.

### 4. Clustering and model selection

- Fit K-Means over a configurable range of cluster counts (`k`, default 2–8).
- Compare **Inertia**, **Silhouette Score**, **Davies–Bouldin Index**, and **Calinski–Harabasz Score**.
- By default, choose the K-Means candidate with the highest Silhouette Score. If scores tie, the lower Davies–Bouldin Index is preferred.
- Fit a Ward hierarchical clustering model using the selected `k` as a comparison.

Metric guidance:

| Metric | Preferred direction | Interpretation |
|---|---|---|
| Inertia | Lower | Within-cluster sum of squared distances; usually decreases as `k` increases |
| Silhouette Score | Higher | Separation and cohesion; ranges from -1 to 1 |
| Davies–Bouldin Index | Lower | Average similarity between each cluster and its most similar alternative |
| Calinski–Harabasz Score | Higher | Between-cluster dispersion relative to within-cluster dispersion |

No single metric proves that a segmentation is commercially useful. Inspect the cluster profiles, test stability, and check whether the groups are actionable before assigning business names.

### 5. PCA and visual analysis

PCA reduces the standardized three-dimensional RFM matrix to two dimensions for visualization. The PCA chart is a projection; apparent overlap or separation in two dimensions does not replace evaluation in the original feature space.

### 6. Model persistence

The fitted preprocessing and K-Means pipeline is saved with `joblib`. The model bundle also stores the feature names, training reference date, and selected cluster count.

## Repository structure

```text
customer-segmentation-ml/
├── .github/
│   └── workflows/
│       └── tests.yml
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
├── notebooks/
│   └── customer_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── rfm_analysis.py
│   ├── clustering.py
│   ├── evaluation.py
│   ├── visualization.py
│   ├── model_io.py
│   ├── download_data.py
│   ├── predict.py
│   └── main.py
├── models/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
└── requirements.txt
```

## Installation

Recommended: Python 3.10 or newer.

### Windows (PowerShell)

```powershell
git clone https://github.com/YOUR_USERNAME/customer-segmentation-ml.git
cd customer-segmentation-ml

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
git clone https://github.com/YOUR_USERNAME/customer-segmentation-ml.git
cd customer-segmentation-ml

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the complete pipeline

After downloading the dataset:

```bash
python -m src.main
```

The default command evaluates `k=2` through `k=8`, selects a K-Means candidate using the Silhouette Score, runs Ward hierarchical clustering with the selected cluster count, fits the final K-Means pipeline, and writes the outputs below.

### Useful options

```bash
# Use a custom input file
python -m src.main --data "data/raw/Online Retail.xlsx"

# Evaluate a wider range of cluster counts
python -m src.main --k-min 2 --k-max 10

# Force the final model to use k=4 (candidate evaluation is still reported)
python -m src.main --n-clusters 4

# Skip hierarchical clustering when you only need the K-Means workflow
python -m src.main --skip-hierarchical

# Choose custom output/model directories
python -m src.main --output-dir outputs --model-dir models
```

## Generated artifacts

### Tables and reports

| File | Description |
|---|---|
| `outputs/data_quality_report.json` | Cleaning counts and dataset summary |
| `outputs/rfm_customers.csv` | One RFM row per customer |
| `outputs/evaluation_metrics.csv` | K-Means metrics for each candidate `k` and optional hierarchical metrics |
| `outputs/customer_segments.csv` | Customer identifiers, RFM features, and assigned cluster |
| `outputs/cluster_profiles.csv` | Customer count/share and mean/median RFM values for each K-Means cluster |
| `outputs/hierarchical_customer_segments.csv` | Customer-level labels from Ward hierarchical clustering (unless skipped) |
| `outputs/hierarchical_cluster_profiles.csv` | RFM summaries of Ward hierarchical clusters (unless skipped) |
| `models/segmentation_pipeline.joblib` | Reloadable preprocessing + K-Means pipeline |
| `models/model_metadata.json` | Selected `k`, training date, features, and metadata |

### Figures

| File | Description |
|---|---|
| `outputs/cluster_distribution.png` | Number of customers in each cluster |
| `outputs/k_selection_and_evaluation.png` | Elbow curve and Silhouette Score by `k` |
| `outputs/pca_clusters.png` | Two-dimensional PCA projection coloured by cluster |
| `outputs/rfm_distributions.png` | RFM feature distributions by cluster |
| `outputs/cluster_profile_heatmap.png` | Standardized median RFM profile comparison |
| `outputs/hierarchical_cluster_distribution.png` | Customer counts for Ward clusters (unless skipped) |
| `outputs/hierarchical_pca_clusters.png` | PCA projection coloured by Ward cluster (unless skipped) |

## Reuse the saved model

The `predict` utility expects a CSV file with the same RFM features used during training (`Recency`, `Frequency`, `Monetary`). A customer identifier column is optional and is preserved in the output.

```bash
python -m src.predict \
  --model models/segmentation_pipeline.joblib \
  --input data/new_customers_rfm.csv \
  --output outputs/new_customer_segments.csv
```

The saved pipeline applies `log1p` and the fitted scaler before predicting cluster IDs.

## Run tests

```bash
pytest -q
```

The tests use small synthetic examples and do not require downloading the UCI workbook. GitHub Actions also runs the test suite on Python 3.10, 3.11, and 3.12 for pushes and pull requests.

## Important interpretation notes

- Cluster IDs (`0`, `1`, `2`, ...) are arbitrary identifiers. They are **not** customer-value rankings.
- Do not automatically call a cluster "loyal", "high value", or "at risk" based only on its ID. Inspect its Recency, Frequency, and Monetary profile first.
- RFM values describe the dataset's observation window. Because this dataset ends in December 2011, its Recency values are relative to that historical window, not the current date.
- Monetary values are calculated from the provided positive purchase lines and are denominated in GBP. The cleaning step excludes cancellation invoices rather than netting returns against purchases.
- K-Means and hierarchical clustering optimize different objectives. Their metrics are useful comparisons, not a guarantee of business impact.
- A strong next step is a temporal validation design: calculate RFM on an earlier window, then evaluate future purchasing behaviour in a later window.

## Dataset attribution

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5BW33>. Licensed under **CC BY 4.0**. Please retain this attribution when redistributing or adapting the dataset.

The source code in this repository is licensed under the MIT License. The dataset has its own separate licence.

## GitHub repository details

**Repository name**

```text
customer-segmentation-ml
```

**Description**

```text
Customer Segmentation using RFM Analysis, K-Means and Hierarchical Clustering with Python and Scikit-learn.
```

**Suggested topics**

```text
machine-learning clustering kmeans hierarchical-clustering unsupervised-learning
customer-segmentation rfm-analysis python scikit-learn pca data-science
```

**Suggested initial commit**

```text
Initial commit: Customer Segmentation with RFM and clustering
```
