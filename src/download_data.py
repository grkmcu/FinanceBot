"""Download daily OHLCV bars for the ETF basket and save one Parquet file per ticker."""

from pathlib import Path

import yfinance as yf

TICKERS = ["SPY", "QQQ", "TLT", "GLD", "EEM"]
START = "2005-01-01"  # GLD launched Nov 2004, so every ticker has full history from here

# Project root = the folder above src/, so the script works from any directory
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download_ticker(ticker: str, start: str = START):
    """Download adjusted daily bars for one ticker."""
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    df.columns = df.columns.get_level_values(0)  # yfinance returns (field, ticker) columns
    df.index.name = "Date"
    return df


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for ticker in TICKERS:
        df = download_ticker(ticker)
        df.to_parquet(DATA_DIR / f"{ticker}.parquet")
        print(f"{ticker}: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")


if __name__ == "__main__":
    main()
