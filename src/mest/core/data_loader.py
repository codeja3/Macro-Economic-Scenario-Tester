"""Data ingestion loader for historical macroeconomic regimes.

This module provides clean, type-safe data loading for the S&P 500 total return,
CPI change, and 10-Yr Treasury yield historical datasets using Polars.
"""

from datetime import date
from pathlib import Path

import polars as pl


class DataLoaderError(Exception):
    """Custom exception raised when data loading or validation fails."""


def _validate_dates(df: pl.DataFrame) -> None:
    """Validates date column type, ISO YYYY-MM-DD format, uniqueness, and order."""
    if df.schema["date"] != pl.String:
        raise DataLoaderError(
            f"Invalid data types: 'date' column must be String, got {df.schema['date']}"
        )
    if df["date"].null_count() > 0:
        raise DataLoaderError("Null values found in 'date' column.")

    parsed_dates: list[date] = []
    for raw_date in df["date"].to_list():
        if not isinstance(raw_date, str) or len(raw_date) != 10:
            raise DataLoaderError(
                f"Invalid date format (expected YYYY-MM-DD): {raw_date!r}"
            )
        try:
            parsed_dates.append(date.fromisoformat(raw_date))
        except ValueError as err:
            raise DataLoaderError(
                f"Invalid date format (expected YYYY-MM-DD): {raw_date!r}"
            ) from err

    if len(set(parsed_dates)) != len(parsed_dates):
        raise DataLoaderError("Duplicate dates detected in historical CSV.")
    if parsed_dates != sorted(parsed_dates):
        raise DataLoaderError("Dates must be chronologically sorted in ascending order.")


def _coerce_and_validate_numerics(df: pl.DataFrame, numeric_cols: list[str]) -> pl.DataFrame:
    """Coerces numeric columns to Float64 and rejects nulls, non-finite values, or <= -1.0."""
    cast_exprs: list[pl.Expr] = []
    for col in numeric_cols:
        dtype = df.schema[col]
        if not dtype.is_numeric():
            raise DataLoaderError(
                f"Invalid data types: Column '{col}' must be numeric, got {dtype}"
            )
        cast_exprs.append(pl.col(col).cast(pl.Float64))

    coerced = df.with_columns(cast_exprs)
    for col in numeric_cols:
        series = coerced[col]
        if series.null_count() > 0:
            raise DataLoaderError(f"Null values found in column '{col}'.")
        if not bool(series.is_finite().all()):
            raise DataLoaderError(
                f"Non-finite values (NaN or Inf) found in column '{col}'."
            )
        if not bool((series > -1.0).all()):
            raise DataLoaderError(
                f"Invalid values in column '{col}': all values must be > -1.0."
            )
    return coerced


def load_historical_data(file_path: Path) -> pl.DataFrame:
    """Loads and validates historical economic regime data from a CSV file.

    Args:
        file_path: Path to the CSV file to load.

    Returns:
        A Polars DataFrame containing columns: date (String),
        sp500_tr_return (Float64), cpi_index (Float64), and
        treasury_10yr_yield (Float64).

    Raises:
        DataLoaderError: If the file does not exist, is empty, required columns
            are missing, data types are invalid, dates are malformed/unsorted/
            duplicated, or numeric values are null, non-finite, or <= -1.0.
    """
    if not file_path.exists():
        raise DataLoaderError(f"File not found: {file_path}")

    try:
        df = pl.read_csv(file_path)
    except (OSError, pl.exceptions.PolarsError) as err:
        raise DataLoaderError(f"Error reading CSV file: {err}") from err

    required_cols = {"date", "sp500_tr_return", "cpi_index", "treasury_10yr_yield"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise DataLoaderError(f"Missing columns in CSV: {missing_cols}")

    if df.height == 0:
        raise DataLoaderError("CSV file is empty: contains no data rows.")

    _validate_dates(df)
    return _coerce_and_validate_numerics(
        df, ["sp500_tr_return", "cpi_index", "treasury_10yr_yield"]
    )
