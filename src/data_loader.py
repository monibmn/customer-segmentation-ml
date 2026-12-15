"""Read the UCI Online Retail data from Excel or CSV."""
from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {
    "InvoiceNo",
    "InvoiceDate",
    "Quantity",
    "UnitPrice",
    "CustomerID",
}


def load_transactions(file_path: str | Path) -> pd.DataFrame:
    """Load transactions and validate the columns required by the pipeline.

    Parameters
    ----------
    file_path:
        Path to ``Online Retail.xlsx`` or a CSV export.

    Returns
    -------
    pandas.DataFrame
        Raw transaction rows. Cleaning is performed separately.
    """
    path = Path(file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download it from the UCI page or run: python -m src.download_data"
        )

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        data = pd.read_excel(path)
    elif suffix == ".csv":
        data = pd.read_csv(path, low_memory=False)
    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Use .xlsx, .xls, or .csv."
        )

    data.columns = [str(column).strip() for column in data.columns]
    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("The dataset contains no rows.")

    return data
