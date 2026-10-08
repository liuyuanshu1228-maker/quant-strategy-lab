"""Mean-reversion strategy based on a rolling Z-score.

Rule: go long when price is sufficiently below its rolling mean (a
statistically cheap dip, by this measure) and exit once price has
reverted back toward the mean.

    z = (price - rolling_mean) / rolling_std
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategies.base import FLAT, LONG, SignalStrategy


class MeanReversionStrategy(SignalStrategy):
    """Long below `entry_z`, flat again once z recovers to `exit_z`."""

    def __init__(
        self,
        lookback: int = 20,
        entry_z: float = -1.0,
        exit_z: float = 0.0,
    ):
        if lookback < 2:
            raise ValueError("lookback must be at least 2")
        if entry_z >= exit_z:
            raise ValueError(
                "entry_z must be below exit_z (enter on a dip, "
                "exit once price has reverted)"
            )
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.name = (
            f"MeanReversion(lookback={lookback}, "
            f"entry_z={entry_z}, exit_z={exit_z})"
        )

