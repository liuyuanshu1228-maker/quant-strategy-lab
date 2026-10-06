"""Abstract interface for trading strategies.

Strategies here are pure signal generators: given historical OHLCV
data, they compute a target position (0 = flat, 1 = long) for every
bar, using only information available up to and including that bar.
They know nothing about order execution, cash, or commissions — that
is the backtest engine's job (see ``src/backtest/engine.py``).

This separation is the same interface / abstract-class pattern used
for polymorphic dispatch generally: swapping strategies means passing
a different ``SignalStrategy`` subclass to the backtest engine, with
no changes to the engine itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

FLAT = 0
LONG = 1


