# QuantForge architecture

QuantForge is an auditable systematic-trading research workbench. The current empirical strategy uses daily closes; the Level-1 execution module is a separate educational simulator.

```text
Historical price files
        |
        v
Data contract -> signal generation -> position sizing / costs -> walk-forward evaluation
                                                       |
                                                       v
                                                research metrics
                                                       |
                                                       v
                                             FastAPI -> React UI

Timestamped L1 quote snapshots -> latency-aware market-order replay -> fill report
```

## Core modules

- `quantforge.data.validation`: strict price panel contract; it rejects missing, duplicate, non-finite, and non-positive observations.
- `quantforge.strategies.pairs_trading`: rolling hedge ratio, spread z-score, regime features, and delayed target positions.
- `quantforge.backtest.engine`: daily-bar return, turnover, transaction-cost, equity, and drawdown calculations.
- `quantforge.research.multi_pair`: training-window pair selection and subsequent out-of-sample evaluation.
- `quantforge.analytics.metrics`: explicitly annualized portfolio metrics.
- `quantforge.execution.market_simulator`: top-of-book marketable-order fills under simple latency, staleness, displayed-size, and fee assumptions.
- `quantforge.api`: local research endpoints; `frontend`: dashboard.

## Design rules

1. Feature and pair selection use the training window; report performance on a later untouched window.
2. Signal timing, position timing, and the return interval must be explicit.
3. Report gross and net results with cost assumptions visible.
4. Persist the data source, frequency, dates, parameters, and code revision with any result intended for a resume or report.
5. Keep simulator outputs distinct from live or broker-connected execution.
