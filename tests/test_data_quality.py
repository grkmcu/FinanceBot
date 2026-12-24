import numpy as np
import pandas as pd

import data_quality as dq

# 4 July 2024 was a holiday, so it is skipped
SESSIONS = pd.DatetimeIndex(["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-05", "2024-07-08"])
DAY = pd.Timestamp("2024-07-03")


def make_bars(dates):
    """Clean synthetic bars: close rises 1% a day, OHLC internally consistent."""
    idx = pd.DatetimeIndex(dates, name="Date")
    close = 100 * 1.01 ** np.arange(len(idx))
    return pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1_000_000},
        index=idx,
    )


def test_clean_data_passes_every_check():
    issues = dq.run_checks(make_bars(SESSIONS), SESSIONS)
    assert all(len(dates) == 0 for dates in issues.values())


def test_missing_day_is_detected():
    df = make_bars(SESSIONS.drop(DAY))
    assert list(dq.missing_days(df, SESSIONS)) == [DAY]


def test_row_on_holiday_is_flagged():
    holiday = pd.Timestamp("2024-07-04")
    df = make_bars(SESSIONS.union([holiday]))
    assert list(dq.unexpected_days(df, SESSIONS)) == [holiday]


def test_duplicate_date_is_detected():
    df = make_bars(SESSIONS)
    df = pd.concat([df, df.loc[[DAY]]]).sort_index()
    assert list(dq.duplicate_days(df)) == [DAY]


def test_nan_is_detected():
    df = make_bars(SESSIONS)
    df.loc[DAY, "Close"] = np.nan
    assert list(dq.rows_with_nans(df)) == [DAY]


def test_zero_price_is_detected():
    df = make_bars(SESSIONS)
    df.loc[DAY, "Low"] = 0.0
    assert list(dq.non_positive_prices(df)) == [DAY]


def test_high_below_close_is_detected():
    df = make_bars(SESSIONS)
    df.loc[DAY, "High"] = df.loc[DAY, "Close"] * 0.9
    assert list(dq.inconsistent_ohlc(df)) == [DAY]


def test_large_move_is_flagged_only_on_the_jump_day():
    df = make_bars(SESSIONS)
    df.loc[DAY:, dq.PRICE_COLS] *= 1.5  # a 50% jump that persists
    assert list(dq.large_moves(df)) == [DAY]


def test_zero_volume_is_flagged():
    df = make_bars(SESSIONS)
    df.loc[DAY, "Volume"] = 0
    assert list(dq.zero_volume(df)) == [DAY]


def test_nyse_calendar_skips_good_friday_and_july_4th():
    sessions = dq.nyse_sessions("2024-03-27", "2024-07-08")
    assert pd.Timestamp("2024-03-29") not in sessions  # Good Friday: not a federal holiday
    assert pd.Timestamp("2024-07-04") not in sessions
    assert pd.Timestamp("2024-07-05") in sessions


def test_nyse_calendar_covers_our_full_history():
    # Our data starts in 2005; the library's default calendar starts ~20 years ago
    sessions = dq.nyse_sessions("2005-01-03", "2005-01-07")
    assert len(sessions) == 5
