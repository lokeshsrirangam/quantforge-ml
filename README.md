# QuantForge — Systematic Trading Research Platform

QuantForge is a portfolio project for **quantitative research**, not a broker-connected trading system. It combines a daily-bar pairs strategy, chronological walk-forward evaluation, portfolio risk metrics, a research API/dashboard, and a small Level-1 quote execution simulator.

## What it does

- Validates historical two-asset price panels before strategy calculations.
- Builds rolling hedge ratios, spreads, z-scores, and delayed pairs positions.
- Backtests long/short positions with explicit fees, spread, slippage, turnover, and equity drawdown.
- Selects candidate pairs on training windows and reports results on later out-of-sample windows.
- Reports total return, CAGR, Sharpe, Sortino, Calmar, max drawdown, volatility, profit factor, win rate, and turnover.
- Serves model-assisted signal review, backtest summaries, and a Level-1 market-order replay endpoint through FastAPI.
- Provides a React dashboard for exploring those research results.

## Important scope

The included historical prices are **daily bars**. The statistical-arbitrage backtest is therefore not an HFT backtest. The execution simulator consumes timestamped best-bid/best-ask snapshots and models a configured order latency, quote staleness limit, displayed top-level size, and fee. It does not model order-book depth, queue position, cancellations, market impact, hidden liquidity, exchange matching behavior, or real network latency. Its synthetic browser example is only a software demonstration.

For HFT research, supply licensed event-level data with exchange and receive timestamps, sequence numbers, venue identifiers, and documented book reconstruction. Calibrate fees, latency distributions, and fill assumptions against the venue. The included daily bars and yfinance downloader cannot support those claims.

## Quick start in VS Code (macOS)

1. Open the project folder in VS Code.
2. In the integrated terminal, install the Python and JavaScript dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e '.[all]'
   cd frontend && npm install && cd ..
   ```

3. Press **Cmd+Shift+P**, select **Tasks: Run Task**, and run **QuantForge: Run app**.
4. Open the dashboard URL printed in the Vite terminal, usually `http://127.0.0.1:5173`. FastAPI docs are at `http://127.0.0.1:8000/docs`.

You can run the walk-forward analysis separately with:

```bash
quantforge-walk-forward
```

## Level-1 execution simulation

The Python interface is `quantforge.execution.market_simulator`. The API route `POST /execution/simulate-market-order` accepts an order, timestamped quote snapshots, latency, fee basis points, and a maximum quote age. Quotes must be chronological. A fill uses the best ask for buys or best bid for sells and cannot exceed displayed size.

The dashboard's execution page submits a synthetic quote example, clearly labeled as synthetic. Use the endpoint with historical quote data for research experiments; record the data and assumptions with the result.

## Research workflow

1. Define the hypothesis, universe, data source, bar frequency, timezone, and adjustment policy.
2. Validate the input data and preserve its provenance and license.
3. Fit/choose parameters using only the training window.
4. Evaluate on chronological windows that were not used for selection.
5. Include transaction, financing, borrow, spread, and execution costs that match the instruments and venue.
6. Save the data identity, parameters, code revision, validation windows, and metrics before quoting results.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md), and [docs/RESUME_PROJECT.md](docs/RESUME_PROJECT.md).

## Project structure

- `src/quantforge/data`: market-data contracts and input validation.
- `src/quantforge/strategies`: daily-bar strategy signals.
- `src/quantforge/backtest`: portfolio return and cost simulation.
- `src/quantforge/research`: walk-forward multi-pair workflow.
- `src/quantforge/analytics`: risk and performance metrics.
- `src/quantforge/execution`: Level-1 market-order simulation.
- `src/quantforge/api`: FastAPI research endpoints.
- `frontend`: React research dashboard.
- `scripts`: data and experiment utilities.
- `data`: local historical files and derived research outputs.
- `models`: persisted model artifacts and metadata.

## Resume use

A concise, evidence-based project summary and suggested bullets are in [docs/RESUME_PROJECT.md](docs/RESUME_PROJECT.md). Reproduce any claimed performance figures before adding them to a resume; do not describe the current daily-bar application as production HFT.
