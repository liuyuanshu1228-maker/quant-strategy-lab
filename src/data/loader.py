"""Market data loading and validation.

Responsible for turning a (ticker, start, end) request into a clean
OHLCV DataFrame in the exact shape backtesting.py expects:
columns ``Open, High, Low, Close, Volume`` and a DatetimeIndex.

Design notes
------------
- Errors are never swallowed: every failure mode raises ``DataLoadError``
  with a message safe to show directly in the Streamlit UI.
- No look-ahead is introduced here: this module only fetches and cleans
  historical data, it does not touch anything related to signal timing.
"""

from __future__ import annotations

import datetime as dt
import re

import pandas as pd
import yfinance as yf

SUPPORTED_TICKERS = ("SPY", "QQQ", "AAPL", "MSFT")

# Most strategies here use rolling windows; require enough bars that a
# lookback of up to ~60 days still leaves data to actually trade on.
MIN_TRADING_DAYS = 90

_TICKER_RE = re.compile(r"^[A-Z.\-]{1,10}$")


class DataLoadError(Exception):
    """Raised for any problem retrieving or validating market data.

    The message is written to be shown as-is in the Streamlit UI.
    """


