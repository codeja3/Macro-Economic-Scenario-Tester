"""Script to download and parse historical macroeconomic data.

This script fetches Robert Shiller's U.S. Stock Markets historical dataset,
extracts and calculates the S&P 500 total return (monthly), CPI monthly change
(inflation), and 10-Year Treasury yield, and saves them to a CSV file.
"""

import io
from pathlib import Path

from loguru import logger
import pandas as pd
import requests


def float_to_date_str(val: float) -> str:
    """Converts a Shiller YYYY.MM float (e.g. 1928.01 or 1928.1) to 'YYYY-MM-01'.

    Args:
        val: Shiller date encoded as a float where two decimal digits denote the month.

    Returns:
        ISO date string formatted as 'YYYY-MM-01'.

    Raises:
        ValueError: If the encoded month is outside 1..12.
    """
    val_str = f"{val:.2f}"
    year_str, month_str = val_str.split(".")
    month_int = int(month_str)
    if month_int < 1 or month_int > 12:
        raise ValueError(f"Invalid Shiller date month in {val!r}: got month {month_int:02d}")
    return f"{year_str}-{month_int:02d}-01"


def download_and_parse_shiller_data(url: str) -> pd.DataFrame:
    """Downloads Robert Shiller's Excel spreadsheet and reads it into a DataFrame.

    Args:
        url: The HTTPS URL of the Shiller Excel dataset.

    Returns:
        A pandas DataFrame containing the raw data sheet.
    """
    logger.info("Downloading Shiller data from {}...", url)
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    logger.info("Parsing Excel workbook sheet 'Data'...")
    # Skip the first 7 rows as they contain title information and metadata notes.
    return pd.read_excel(io.BytesIO(response.content), sheet_name="Data", skiprows=7)


def process_historical_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans, converts, and formats the historical economic data.

    Args:
        df: Raw pandas DataFrame parsed from the Shiller spreadsheet.

    Returns:
        A cleaned DataFrame containing date, sp500_tr_return, cpi_index,
        and treasury_10yr_yield.
    """
    working = df.copy()
    working = working.dropna(subset=["Date"])
    working["Date"] = pd.to_numeric(working["Date"], errors="coerce")
    working = working.dropna(subset=["Date"])

    # Coerce only the required columns (do not depend on unused Earnings 'E')
    cols_to_coerce = ["P", "D", "CPI", "Rate GS10"]
    for col in cols_to_coerce:
        working[col] = pd.to_numeric(working[col], errors="coerce")

    working = working.dropna(subset=cols_to_coerce)
    working = working.sort_values("Date").reset_index(drop=True)

    working["date"] = working["Date"].apply(float_to_date_str)

    # Calculate S&P 500 Total Return (monthly rate): R_t = (P_t + D_t/12) / P_{t-1} - 1
    working["sp500_tr_return"] = (
        (working["P"] + working["D"] / 12.0) / working["P"].shift(1) - 1.0
    )

    # Calculate CPI monthly inflation change: (CPI_t - CPI_{t-1}) / CPI_{t-1}
    working["cpi_index"] = (working["CPI"] - working["CPI"].shift(1)) / working["CPI"].shift(1)

    # Convert 10-Yr Treasury yield from percentage to decimal fraction
    working["treasury_10yr_yield"] = working["Rate GS10"] / 100.0

    df_clean = working.dropna(subset=["sp500_tr_return", "cpi_index"])
    return df_clean[["date", "sp500_tr_return", "cpi_index", "treasury_10yr_yield"]]


def main() -> None:
    """Main execution function for the script."""
    shiller_url = "https://www.econ.yale.edu/~shiller/data/ie_data.xls"
    output_path = Path(__file__).resolve().parents[1] / "data" / "historical_regimes.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        raw_df = download_and_parse_shiller_data(shiller_url)
        clean_df = process_historical_data(raw_df)

        logger.info("Processed {} monthly economic records.", len(clean_df))
        logger.info("Date range: {} to {}", clean_df["date"].min(), clean_df["date"].max())

        clean_df.to_csv(output_path, index=False)
        logger.info("Successfully saved clean dataset to {}", output_path)
    except Exception:
        logger.exception("Error executing historical data generation")
        raise


if __name__ == "__main__":
    main()
