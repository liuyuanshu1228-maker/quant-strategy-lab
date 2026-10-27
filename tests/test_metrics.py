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


class TestTotalReturn:
    def test_basic_gain(self):
        eq = _equity([100.0, 110.0, 121.0])
        assert total_return(eq) == pytest.approx(0.21)

    def test_basic_loss(self):
        eq = _equity([100.0, 90.0, 81.0])
        assert total_return(eq) == pytest.approx(-0.19)

    def test_flat_equity_is_zero(self):
        eq = _equity([100.0] * 50)
        assert total_return(eq) == 0.0

    def test_single_point_is_zero(self):
        eq = _equity([100.0])
        assert total_return(eq) == 0.0


class TestAnnualizedReturn:
    def test_doubles_in_one_year(self):
        # 252 trading days, price doubles -> annualized return ~= 100%.
        eq = _equity(np.linspace(100.0, 200.0, 253))
        assert annualized_return(eq, periods_per_year=252) == pytest.approx(
            1.0, rel=1e-6
        )

    def test_total_wipeout_is_negative_one(self):
        eq = _equity(np.linspace(100.0, 0.0, 100))
        assert annualized_return(eq) == -1.0

    def test_too_few_periods_falls_back_to_total_return(self):
        # Only 2 data points (1 period) -- annualizing would explode;
        # should fall back to the plain total return instead.
        eq = _equity([100.0, 150.0])
        result = annualized_return(eq)
        assert result == pytest.approx(total_return(eq))
        assert abs(result) < 10  # sanity: not an astronomical number


