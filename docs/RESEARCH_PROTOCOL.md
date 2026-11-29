# Research protocol

Use this checklist before reporting a strategy result.

## Data

- Record the vendor, instrument universe, timezone, bar construction, adjustment policy, and license.
- Validate timestamp uniqueness/order, missing bars, non-finite values, corporate actions, and survivorship bias.
- Do not use the included yfinance-derived daily files as HFT data.

## Experiment design

- State the hypothesis before tuning parameters.
- Separate training, validation, and final test periods chronologically.
- Select pairs and parameters using training data only.
- Keep the final evaluation window untouched; log every attempted configuration to reduce selection bias.
- Include fees, spread, slippage, borrow/financing, and turnover assumptions.

## Reporting

Report total return, CAGR, Sharpe, Sortino, Calmar, maximum drawdown, volatility, profit factor, win rate, trade count, turnover, and the annualization convention. Include per-window results and the exact cost model.

Do not describe historical simulated results as expected future returns. Do not claim production or HFT readiness without licensed timestamped event data and validated execution assumptions.
