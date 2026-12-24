"""Data-quality checks for the daily OHLCV files in data/."""

import sys

import exchange_calendars as xcals
import pandas as pd

from download_data import DATA_DIR, TICKERS

PRICE_COLS = ["Open", "High", "Low", "Close"]
MAX_ABS_RETURN = 0.25  # flag close-to-close moves above 25% for a human look
TOLERANCE = 1e-6       # allow tiny float rounding from price adjustment

# Large moves and zero volume can be real, so they are warnings, not errors
WARNING_CHECKS = {"large_moves", "zero_volume"}


def nyse_sessions(start, end) -> pd.DatetimeIndex:
    """All NYSE trading days between start and end, inclusive."""
    # By default the calendar only covers ~20 years back, so ask for it to start earlier
    calendar = xcals.get_calendar("XNYS", start="1990-01-01")
    return calendar.sessions_in_range(start, end)


def missing_days(df, sessions):
    """Trading days in the calendar that have no row in the data."""
    return sessions.difference(df.index)


def unexpected_days(df, sessions):
    """Rows dated on a day NYSE was closed (weekend or holiday)."""
    return df.index.difference(sessions)


def duplicate_days(df):
    return df.index[df.index.duplicated()]


def rows_with_nans(df):
    return df.index[df.isna().any(axis=1)]


def non_positive_prices(df):
    return df.index[(df[PRICE_COLS] <= 0).any(axis=1)]


def inconsistent_ohlc(df):
    """High must be the day's highest price and Low the lowest."""
    others_max = df[["Open", "Close", "Low"]].max(axis=1)
    others_min = df[["Open", "Close", "High"]].min(axis=1)
    high_bad = df["High"] * (1 + TOLERANCE) < others_max
    low_bad = df["Low"] * (1 - TOLERANCE) > others_min
    return df.index[high_bad | low_bad]


def large_moves(df, threshold=MAX_ABS_RETURN):
    """Days where the close moved more than `threshold` from the previous close."""
    returns = df["Close"].pct_change()
    return df.index[returns.abs() > threshold]


def zero_volume(df):
    return df.index[df["Volume"] == 0]


def run_checks(df, sessions=None) -> dict[str, pd.DatetimeIndex]:
    """Run every check; each entry lists the offending dates (empty = OK)."""
    if sessions is None:
        sessions = nyse_sessions(df.index.min(), df.index.max())
    return {
        "missing_days": missing_days(df, sessions),
        "unexpected_days": unexpected_days(df, sessions),
        "duplicate_days": duplicate_days(df),
        "nans": rows_with_nans(df),
        "non_positive_prices": non_positive_prices(df),
        "inconsistent_ohlc": inconsistent_ohlc(df),
        "large_moves": large_moves(df),
        "zero_volume": zero_volume(df),
    }


def main() -> int:
    errors = 0
    for ticker in TICKERS:
        df = pd.read_parquet(DATA_DIR / f"{ticker}.parquet")
        print(f"\n{ticker}: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")
        for name, dates in run_checks(df).items():
            if len(dates) == 0:
                continue
            level = "WARN " if name in WARNING_CHECKS else "ERROR"
            errors += name not in WARNING_CHECKS
            shown = ", ".join(str(d.date()) for d in dates[:5])
            more = f" (+{len(dates) - 5} more)" if len(dates) > 5 else ""
            print(f"  {level} {name}: {len(dates)} -> {shown}{more}")
    print("\nAll checks passed." if errors == 0 else f"\n{errors} check(s) failed.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
