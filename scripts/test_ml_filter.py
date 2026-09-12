import matplotlib.pyplot as plt
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quantforge.analytics.metrics import summarize_backtest
from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)

FEATURES = [
    "z_score",
    "spread_volatility",
    "asset_a_return_5d",
    "asset_b_return_5d",
    "position",
]

CONFIDENCE_THRESHOLD = 0.60

prices = pd.read_csv(
    "data/processed/ko_pep_daily.csv",
    parse_dates=["date"],
    index_col="date",
)

dataset = pd.read_csv(
    "data/features/pairs_ml_dataset.csv",
    parse_dates=["date"],
    index_col="date",
)

split_number = int(len(dataset) * 0.80)

practice_data = dataset.iloc[:split_number]
exam_data = dataset.iloc[split_number:]

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)

model.fit(
    practice_data[FEATURES],
    practice_data["good_trade"],
)

exam_probabilities = model.predict_proba(exam_data[FEATURES])[:, 1]

probability_by_date = pd.Series(
    exam_probabilities,
    index=exam_data.index,
)

config = PairsTradingConfig(
    lookback=20,
    entry_z=2.0,
    exit_z=0.5,
)

all_signals = create_pairs_signals(prices, config)

exam_signals = all_signals.loc[exam_data.index].copy()

normal_results = run_pairs_backtest(
    exam_signals,
    fee_bps=5,
)

ml_signals = exam_signals.copy()

ml_signals["ml_probability"] = ml_signals.index.map(probability_by_date)
ml_signals["ml_probability"] = ml_signals["ml_probability"].fillna(0)

ml_signals["target_position"] = ml_signals["target_position"].where(
    ml_signals["ml_probability"] >= CONFIDENCE_THRESHOLD,
    0,
)

ml_results = run_pairs_backtest(
    ml_signals,
    fee_bps=5,
)

normal_metrics = summarize_backtest(normal_results)
ml_metrics = summarize_backtest(ml_results)

print("NORMAL STRATEGY")
print(f"Return: {normal_metrics['total_return'] * 100:.2f}%")
print(f"Sharpe ratio: {normal_metrics['annualized_sharpe']:.2f}")
print()

print("ML-FILTERED STRATEGY")
print(f"Return: {ml_metrics['total_return'] * 100:.2f}%")
print(f"Sharpe ratio: {ml_metrics['annualized_sharpe']:.2f}")
print()

plt.figure(figsize=(12, 5))

plt.plot(
    normal_results.index,
    normal_results["equity"],
    label="Normal strategy",
    color="blue",
)

plt.plot(
    ml_results.index,
    ml_results["equity"],
    label="ML-filtered strategy",
    color="green",
)

plt.axhline(1.0, color="black", linestyle="--")

plt.title("Normal Strategy vs ML-Filtered Strategy")
plt.xlabel("Date")
plt.ylabel("Portfolio value")
plt.legend()
plt.grid()

plt.savefig("ml_comparison.png", dpi=150, bbox_inches="tight")

print("Chart saved as: ml_comparison.png")