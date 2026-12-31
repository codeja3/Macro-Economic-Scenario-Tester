"""Unit tests for scripts/download_historical_data.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import download_historical_data as dhd  # noqa: E402


def test_download_script_uses_https_and_no_unused_os() -> None:
    """Verifies script uses HTTPS for Shiller download and has no unused os import."""
    source = (SCRIPTS_DIR / "download_historical_data.py").read_text(encoding="utf-8")
    assert "http://" not in source
    assert "https://" in source
    assert "import os" not in source


def test_float_to_date_str_valid_and_invalid_months() -> None:
    """Verifies Shiller YYYY.MM float conversion rejects invalid months like .00 or .13."""
    assert dhd.float_to_date_str(1928.01) == "1928-01-01"
    assert dhd.float_to_date_str(1928.1) == "1928-10-01"
    assert dhd.float_to_date_str(1928.12) == "1928-12-01"

    for bad_val in (1928.0, 1928.13, 1928.99):
        with pytest.raises(ValueError, match="month"):
            dhd.float_to_date_str(bad_val)


def test_process_historical_data_without_unused_earnings_column() -> None:
    """Verifies process_historical_data succeeds without 'E' column and computes exact math."""
    raw_df = pd.DataFrame(
        {
            "Date": [1928.01, 1928.02, 1928.03],
            "P": [100.0, 110.0, 121.0],
            "D": [12.0, 12.0, 12.0],
            "CPI": [100.0, 101.0, 102.01],
            "Rate GS10": [3.5, 4.0, 4.5],
        }
    )
    clean_df = dhd.process_historical_data(raw_df)
    assert list(clean_df.columns) == [
        "date",
        "sp500_tr_return",
        "cpi_index",
        "treasury_10yr_yield",
    ]
    assert len(clean_df) == 2
    assert clean_df.iloc[0]["date"] == "1928-02-01"
    # (110 + 12/12) / 100 - 1 = 0.11
    assert clean_df.iloc[0]["sp500_tr_return"] == pytest.approx(0.11, rel=1e-9)
    # (101 - 100) / 100 = 0.01
    assert clean_df.iloc[0]["cpi_index"] == pytest.approx(0.01, rel=1e-9)
    # 4.0 / 100 = 0.04
    assert clean_df.iloc[0]["treasury_10yr_yield"] == pytest.approx(0.04, rel=1e-9)


def test_extract_shiller_xls_url_handles_protocol_relative_and_https_links() -> None:
    """Verifies shillerdata.com HTML parser extracts HTTPS ie_data.xls URLs cleanly."""
    proto_rel_html = (
        '<a href="//img1.wsimg.com/blobby/go/abc/downloads/123/ie_data.xls?ver=999">Data</a>'
    )
    assert (
        dhd.extract_shiller_xls_url(proto_rel_html)
        == "https://img1.wsimg.com/blobby/go/abc/downloads/123/ie_data.xls?ver=999"
    )

    https_html = '<a href="https://example.org/data/ie_data.xls">Data</a>'
    assert dhd.extract_shiller_xls_url(https_html) == "https://example.org/data/ie_data.xls"

    with pytest.raises(ValueError, match=r"ie_data\.xls"):
        dhd.extract_shiller_xls_url("<html><body>No spreadsheet here</body></html>")
