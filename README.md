# Quant Strategy Lab

A small, self-contained platform for researching and backtesting systematic
trading strategies on daily equity data — built to demonstrate software
engineering, applied statistics, and an understanding of backtesting
methodology, not to claim a profitable trading system.

## Demo

![Quant Strategy Lab — SPY, Momentum strategy, live Yahoo Finance data](docs/screenshot.jpg)

*Momentum strategy on SPY (live Yahoo Finance data, 3-year window), run locally.*

## Features

- Pick a ticker (SPY, QQQ, AAPL, MSFT), a strategy, a date range, starting
  capital, transaction cost, and strategy parameters from a sidebar.
- Two long-only strategies: **Momentum** and **Mean Reversion**.
- A real backtest engine ([backtesting.py](https://kernc.github.io/backtesting.py/))
  handling order fills, cash, and positions — not a hand-rolled simulation.
- Headline metrics: Total Return, Annualized Return, Annualized Volatility,
  Sharpe Ratio, Max Drawdown, Win Rate, Number of Trades.
- Interactive equity curve vs. a Buy & Hold benchmark, plus a trade log.
- A documented execution assumption that avoids look-ahead bias (see
  "Avoiding Backtesting Bias" below).
- Unit-tested metrics and signal logic, with a CI pipeline that runs on
  every push.

## Architecture

```mermaid
flowchart TD
    A[Market Data<br/>yfinance] --> B[Strategy<br/>Momentum / Mean Reversion]
    B --> C[Backtest Engine<br/>backtesting.py]
    C --> D[Analytics<br/>return, vol, Sharpe, drawdown]
    D --> E[Streamlit Dashboard]
    C --> E
```

```
Market Data  →  Strategy  →  Backtest Engine  →  Analytics  →  Dashboard
```

Strategies only compute a target position (long/flat) from price history —
they never touch orders, cash, or commissions. The backtest engine (a thin
wrapper around backtesting.py) is the only place that executes trades. This
split means adding a new strategy never requires touching execution code,
and vice versa.

## Strategies

### Momentum

Go long when the trailing *N*-day return is positive, flat otherwise:

```
signal[t] = LONG   if  Close[t] / Close[t - N] - 1 > 0
            FLAT   otherwise
```

`N` (lookback) is configurable in the sidebar. This is a simple trend
filter — it does not try to predict returns, only to follow a trend that
has already started.

### Mean Reversion

Go long when price is far enough below its rolling mean, and exit once it
has reverted:

```
z[t] = (Close[t] - rolling_mean(Close, N)) / rolling_std(Close, N)

enter long when z <= entry_z
exit to flat  when z >= exit_z
```

Lookback `N`, `entry_z`, and `exit_z` are all configurable. Entry/exit uses
hysteresis (two different thresholds) so a position isn't opened and closed
on every tick once triggered — it's held until price has genuinely reverted.

Both strategies are long-only (no shorting) and deliberately simple enough
to be explained, line by line, in an interview.

## Metrics

All metrics are implemented from scratch in `src/analytics/metrics.py`
(rather than only reading backtesting.py's own summary) so the formulas are
transparent and unit-tested.

| Metric | Formula |
|---|---|
| Total Return | `Equity[-1] / Equity[0] - 1` |
| Annualized Return | `(1 + TotalReturn)^(252 / n_periods) - 1` |
| Annualized Volatility | `std(period_returns) * sqrt(252)` |
| Sharpe Ratio | `mean(excess_returns) / std(excess_returns) * sqrt(252)` |
| Max Drawdown | `min(Equity[t] / running_max(Equity)[t] - 1)` |
| Win Rate | `fraction of closed trades with PnL > 0` |

**Note on Sharpe Ratio:** this project uses the standard textbook
definition (arithmetic mean of period excess returns, divided by their
standard deviation, annualized). backtesting.py's own built-in Sharpe
number uses a different formula — annualized *CAGR* divided by annualized
volatility — so the two numbers will generally **not** match exactly. Both
are legitimate; they answer slightly different questions. This is
documented rather than "fixed" because it is a real difference in
definitions, not a bug.

