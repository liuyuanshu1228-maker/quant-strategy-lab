"""Backtest execution, built on top of backtesting.py.

Execution assumption (this is the part that matters for avoiding
look-ahead bias): a strategy's signal for bar t is computed using only
data available up to and including bar t's close (see
``src/strategies/base.py``). backtesting.py's default order semantics
(``trade_on_close=False``) fill an order placed while processing bar t
at bar **t+1's open** — so the earliest a signal can affect the
portfolio is the bar after it became known. This module relies on that
default rather than overriding it, and relies on backtesting.py for
all order/position/cash accounting rather than reimplementing a
trading engine from scratch.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from backtesting import Backtest, Strategy

from src.strategies.base import LONG, SignalStrategy


@dataclass
class BacktestConfig:
    """User-configurable backtest parameters."""

    initial_capital: float = 100_000.0
    commission: float = 0.001  # fraction per trade, e.g. 0.001 = 0.1%


@dataclass
class BacktestResult:
    """Everything the dashboard needs, pulled out of backtesting.py's
    stats object into a small, stable shape.
    """

    equity_curve: pd.Series  # portfolio value indexed by date
    trades: pd.DataFrame  # one row per closed trade
    raw_stats: pd.Series  # backtesting.py's own summary (for reference)


def _make_signal_adapter(signal: pd.Series) -> type[Strategy]:
    """Build a backtesting.py ``Strategy`` that just follows a
    precomputed signal.

    The signal is computed once, vectorized, by the ``SignalStrategy``
    (see strategies/); this adapter's only job is to translate
    "signal == LONG" into buy/close calls one bar at a time, the way
    backtesting.py expects. Wrapping it with ``self.I`` keeps it
    aligned with backtesting.py's internal bar-by-bar indexing.
    """

    class _SignalAdapter(Strategy):
        def init(self):
            self.signal_line = self.I(
                lambda: signal.to_numpy(), name="signal", plot=False
            )

        def next(self):
            current = self.signal_line[-1]
            if current == LONG and not self.position:
                self.buy()
            elif current != LONG and self.position:
                self.position.close()

    return _SignalAdapter


