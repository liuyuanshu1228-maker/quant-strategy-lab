"""Tests for src/analytics/metrics.py.

All data here is deterministic and synthetic — no network access, no
randomness — so these tests are reproducible and fast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.metrics import (
    annualized_return,
    annualized_volatility,
    max_drawdown,
    num_trades,
    sharpe_ratio,
    summarize,
    total_return,
    win_rate,
)


def _equity(values, periods="D"):
    idx = pd.date_range("2023-01-01", periods=len(values), freq=periods)
    return pd.Series(values, index=idx, dtype=float)


