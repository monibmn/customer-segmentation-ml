"""Transaction cleaning and quality reporting."""
import pandas as pd


def clean_transactions(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean transaction rows used to calculate positive-purchase RFM values.

    Cancellation invoices (InvoiceNo starting with C), rows without a customer
    identifier, invalid dates, and non-positive quantity/unit price are removed.
    The returned report contains overlapping exclusion counts; they should not
    be added together to calculate the total number of removed rows.
    """
    required = {"InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "CustomerID"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    frame = data.copy()
    input_rows = int(len(frame))

    frame["InvoiceNo"] = frame["InvoiceNo"].astype("string").str.strip().str.upper()
    frame["CustomerID"] = frame["CustomerID"].astype("string").str.strip()
    frame["CustomerID"] = frame["CustomerID"].str.replace(r"\.0$", "", regex=True)
    frame["InvoiceDate"] = pd.to_datetime(
        frame["InvoiceDate"], errors="coerce", dayfirst=True, format="mixed"
    )
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    frame["UnitPrice"] = pd.to_numeric(frame["UnitPrice"], errors="coerce")

    missing_customer = frame["CustomerID"].isna() | frame["CustomerID"].eq("")
    cancelled_invoice = frame["InvoiceNo"].str.startswith("C", na=False)
    invalid_date = frame["InvoiceDate"].isna()
    invalid_quantity = frame["Quantity"].isna() | frame["Quantity"].le(0)
    invalid_unit_price = frame["UnitPrice"].isna() | frame["UnitPrice"].le(0)

    valid_rows = ~(
        missing_customer
        | cancelled_invoice
        | invalid_date
        | invalid_quantity
        | invalid_unit_price
    )
    cleaned = frame.loc[valid_rows].copy()
    cleaned["Revenue"] = cleaned["Quantity"] * cleaned["UnitPrice"]
    cleaned = cleaned.loc[cleaned["Revenue"].gt(0)].copy()

    report = {
        "input_rows": input_rows,
        "rows_missing_customer_id": int(missing_customer.sum()),
        "cancelled_invoice_rows": int(cancelled_invoice.sum()),
        "rows_with_invalid_date": int(invalid_date.sum()),
        "rows_with_non_positive_or_invalid_quantity": int(invalid_quantity.sum()),
        "rows_with_non_positive_or_invalid_unit_price": int(invalid_unit_price.sum()),
        "retained_rows": int(len(cleaned)),
        "removed_rows": int(input_rows - len(cleaned)),
        "unique_customers": int(cleaned["CustomerID"].nunique()),
        "unique_invoices": int(cleaned["InvoiceNo"].nunique()),
        "revenue_currency": "GBP",
        "exclusion_counts_note": (
            "Individual exclusion counts can overlap and are not additive."
        ),
    }

    if cleaned.empty:
        raise ValueError("No valid transaction rows remain after cleaning.")

    return cleaned, report
