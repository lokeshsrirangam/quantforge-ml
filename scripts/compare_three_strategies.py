import matplotlib.pyplot as plt
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from quantforge.analytics.metrics import summarize_backtest
from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)

FEATURES = [
    "z_score",
    "absolute_z_score",
    "z_score_change_1d",
    "spread_volatility",
    "spread_change_1d",
    "asset_a_return_1d",
    "asset_b_return_1d",
    "asset_a_return_5d",
    "asset_b_return_5d",
    "pair_return_5d",
    "position",
]

CONFIDENCE_THRESHOLD = 0.60

prices = pd.read_csv(
    "data/processed/ko_pep_daily.csv",
    parse_dates=["date"],
    index_col="date",
)

dataset = pd.read_csv(
    "data/features/pairs_ml_dataset_v2.csv",
    parse_dates=["date"],
    index_col="date",
)

split_number = int(len(dataset) * 0.80)

practice_data = dataset.iloc[:split_number]
exam_data = dataset.iloc[split_number:]

X_practice = practice_data[FEATURES]
y_practice = practice_data["good_trade"]

X_exam = exam_data[FEATURES]

logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)

xgboost_model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    n_estimators=100,
    max_depth=2,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    tree_method="hist",
)

logistic_model.fit(X_practice, y_practice)
xgboost_model.fit(X_practice, y_practice)

logistic_probabilities = logistic_model.predict_proba(X_exam)[:, 1]
xgboost_probabilities = xgboost_model.predict_proba(X_exam)[:, 1]

config = PairsTradingConfig(
    lookback=20,
    entry_z=2.0,
    exit_z=0.5,
)

all_signals = create_pairs_signals(prices, config)
exam_signals = all_signals.loc[exam_data.index].copy()


def filter_signals_with_ml(probabilities):
    ml_signals = exam_signals.copy()

    probability_by_date = pd.Series(
        probabilities,
        index=exam_data.index,
    )

    ml_signals["ml_probability"] = ml_signals.index.map(
        probability_by_date
    ).fillna(0)

    ml_signals["target_position"] = ml_signals[
        "target_position"
    ].where(
        ml_signals["ml_probability"] >= CONFIDENCE_THRESHOLD,
        0,
    )

    return ml_signals


normal_results = run_pairs_backtest(exam_signals, fee_bps=5)

logistic_signals = filter_signals_with_ml(
    logistic_probabilities
)
logistic_results = run_pairs_backtest(
    logistic_signals,
    fee_bps=5,
)

xgboost_signals = filter_signals_with_ml(
    xgboost_probabilities
)
xgboost_results = run_pairs_backtest(
    xgboost_signals,
    fee_bps=5,
)

normal_metrics = summarize_backtest(normal_results)
logistic_metrics = summarize_backtest(logistic_results)
xgboost_metrics = summarize_backtest(xgboost_results)

report = pd.DataFrame(
    {
        "Normal strategy": normal_metrics,
        "Logistic Regression": logistic_metrics,
        "XGBoost": xgboost_metrics,
    }
).T

print("FINAL EXAM: STRATEGY COMPARISON")
print("--------------------------------")
print(
    report[
        [
            "total_return",
            "annualized_sharpe",
            "max_drawdown",
            "turnover",
        ]
    ]
)

plt.figure(figsize=(12, 5))

plt.plot(
    normal_results.index,
    normal_results["equity"],
    label="Normal strategy",
)

plt.plot(
    logistic_results.index,
    logistic_results["equity"],
    label="Logistic Regression filter",
)

plt.plot(
    xgboost_results.index,
    xgboost_results["equity"],
    label="XGBoost filter",
)

plt.axhline(1.0, color="black", linestyle="--")

plt.title("Normal Strategy vs ML-Filtered Strategies")
plt.xlabel("Date")
plt.ylabel("Portfolio value")
plt.legend()
plt.grid()

plt.savefig(
    "three_strategy_comparison.png",
    dpi=150,
    bbox_inches="tight",
)

print()
print("Chart saved as: three_strategy_comparison.png")
