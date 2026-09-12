# QuantForge ML

QuantForge ML is a research-grade learning project for developing, testing, and evaluating market-neutral trading strategies. This first phase implements a transparent pairs-trading baseline before any machine-learning model is introduced.

## What Phase 1 does

- Aligns two historical price series.
- Builds a hedge-adjusted log-price spread.
- Generates mean-reversion signals from the spread z-score.
- Simulates long/short positions, transaction costs, and portfolio equity.
- Reports total return, annualized Sharpe ratio, maximum drawdown, and turnover.

The included demo uses synthetic, correlated prices only to confirm the system works end-to-end. Replace this with properly licensed historical data before making research claims.

## Setup

```bash
cd /Users/lokeshsrirangam/Documents/Codex/2026-09-13/res/outputs/quantforge-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python scripts/run_demo.py
pytest
```

## Data contract

Use a CSV with `date`, `asset_a`, and `asset_b` columns. Prices must be positive and each row must represent one completed bar. The next phase will add a data downloader, quality checks, walk-forward validation, and a database-backed research history.

## Project milestones

1. **Current:** baseline pairs strategy and fee-aware backtest.
2. Historical-data ingestion and data validation.
3. Walk-forward research and parameter selection.
4. ML trade-quality filter with time-safe training data.
5. Execution simulation, API, dashboard, tests, and deployment.

## Important research rule

Never select parameters using the same time period on which you report final performance. Keep an untouched out-of-sample period for the final evaluation.
