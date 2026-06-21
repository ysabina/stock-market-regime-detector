"""Data access helpers."""

from __future__ import annotations

import pandas as pd
import yfinance as yf


def download_ohlcv(ticker: str, start: str, end: str | None = None, interval: str = "1d") -> pd.DataFrame:
    """Download OHLCV data and return a clean dataframe."""
    data = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No data returned for ticker={ticker}, start={start}, end={end}, interval={interval}")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.rename(columns=str.lower)
    required = ["open", "high", "low", "close", "adj close", "volume"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    clean = data[required].copy()
    clean.index = pd.to_datetime(clean.index)
    clean = clean.sort_index()
    clean = clean.dropna()
    return clean

