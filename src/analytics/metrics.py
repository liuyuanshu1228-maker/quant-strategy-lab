"""Performance metrics computed from an equity curve and trade log.

These are implemented independently of backtesting.py (which reports
its own version of most of these numbers) so that:
1. the math is transparent and testable with synthetic data, and
2. the formulas can be explained precisely in an interview.

All functions are defensive about edge cases (flat/constant equity,
too few data points, zero trades) — they return a sane default (0.0)
rather than raising or returning NaN/inf, since these are meant to be
rendered directly on a dashboard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252

# Below this many periods, extrapolating to an annual rate is not
# statistically meaningful (a two-day return "annualized" via a
# geometric formula explodes to an absurd number) — fall back to the
# unannualized total return instead of reporting a misleading figure.
MIN_PERIODS_FOR_ANNUALIZATION = 5


def returns_from_equity(equity: pd.Series) -> pd.Series:
    """Simple period-over-period returns implied by an equity curve."""
    return equity.pct_change().dropna()


def total_return(equity: pd.Series) -> float:
    """Total return over the full equity curve, e.g. 0.234 = +23.4%."""
    if len(equity) < 2:
        return 0.0
    return float(equity.iloc[-1] / equity.iloc[0] - 1)


