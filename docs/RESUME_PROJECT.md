# Resume project summary

## Project title

**QuantForge — Systematic Trading Research Platform**

## Portfolio description

A Python and React research platform for testing market-neutral pairs strategies with rolling features, transaction costs, walk-forward evaluation, risk-aware reporting, and a local FastAPI dashboard. Includes a deterministic Level-1 market-order replay primitive for studying latency, quote staleness, displayed liquidity, and fee effects.

## Resume bullets (use only after independently reproducing results)

- Built a modular quantitative research pipeline in Python using NumPy and pandas for pairs-signal generation, portfolio backtesting, and risk/performance analysis.
- Implemented chronological walk-forward pair selection to separate training and out-of-sample evaluation, with transaction costs and turnover reflected in returns.
- Developed a Level-1 market-order replay model with configurable latency, quote-staleness limits, displayed-size partial fills, and fees.
- Exposed research workflows through FastAPI and a React dashboard; packaged the research modules for reproducible local development.

## Claims to avoid

- Do not call the current daily-bar strategy an HFT strategy.
- Do not state that the model has predictive alpha unless you have a validated out-of-sample study with a defensible benchmark.
- Do not include performance figures until you can reproduce them from recorded data, parameters, and code revision.
