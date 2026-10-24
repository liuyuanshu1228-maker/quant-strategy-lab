"""Tests for the strategy layer (src/strategies/).

Expected signals below are worked out by hand in the test comments,
independently of the implementation, rather than by re-deriving them
with the same pandas calls the implementation uses — this is what
actually catches sign errors, off-by-one bugs, and hysteresis bugs in
the mean-reversion state machine.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.strategies.base import FLAT, LONG
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.momentum import MomentumStrategy


def _prices(values):
    idx = pd.date_range("2023-01-01", periods=len(values), freq="D")
    return pd.DataFrame({"Close": values}, index=idx)


class TestMomentumStrategy:
    def test_invalid_lookback_raises(self):
        with pytest.raises(ValueError):
            MomentumStrategy(lookback=1)

