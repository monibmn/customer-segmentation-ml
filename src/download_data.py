"""Download the official UCI Online Retail archive."""
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from src.config import PROJECT_ROOT

DATA_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"


def download_dataset(output_path: str | Path = OUTPUT_PATH) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(DATA_URL, headers={"User-Agent": "customer-segmentation-ml/1.0"})
    try:
        with urlopen(request, timeout=90) as response:
            archive_bytes = response.read()
        with ZipFile(BytesIO(archive_bytes)) as archive:
            candidates = [name for name in archive.namelist() if name.lower().endswith(".xlsx")]
            if not candidates:
                raise RuntimeError("The UCI archive did not contain an .xlsx file.")
            # Use the first Excel file in the official archive.
            path.write_bytes(archive.read(candidates[0]))
    except Exception as exc:
        raise RuntimeError(
            "Dataset download failed. Download Online Retail.xlsx manually from "
            "https://archive.ics.uci.edu/dataset/352/online+retail and place it in data/raw/."
        ) from exc
    return path


if __name__ == "__main__":
    destination = download_dataset()
    print(f"Dataset saved to: {destination}")
