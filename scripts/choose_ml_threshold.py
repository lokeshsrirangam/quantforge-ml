import matplotlib.pyplot as plt
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "z_score",
    "spread_volatility",
    "asset_a_return_5d",
    "asset_b_return_5d",
    "position",
]

MINIMUM_TRADES = 5

dataset = pd.read_csv(
    "data/features/pairs_ml_dataset.csv",
    parse_dates=["date"],
    index_col="date",
)

first_split = int(len(dataset) * 0.60)
second_split = int(len(dataset) * 0.80)

learning_data = dataset.iloc[:first_split]
practice_test_data = dataset.iloc[first_split:second_split]
final_exam_data = dataset.iloc[second_split:]

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)

model.fit(
    learning_data[FEATURES],
    learning_data["good_trade"],
)

practice_probabilities = model.predict_proba(
    practice_test_data[FEATURES]
)[:, 1]

thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

rows = []

for threshold in thresholds:
    selected_trades = practice_test_data[
        practice_probabilities >= threshold
    ]

    if len(selected_trades) < MINIMUM_TRADES:
        continue

    rows.append(
        {
            "threshold": threshold,
            "trades_selected": len(selected_trades),
            "win_rate": selected_trades["good_trade"].mean(),
            "average_future_return": selected_trades[
                "future_pair_return"
            ].mean(),
        }
    )

threshold_table = pd.DataFrame(rows)

if threshold_table.empty:
    raise ValueError("Not enough trades. Try using more historical data.")

best_row = threshold_table.sort_values(
    "average_future_return",
    ascending=False,
).iloc[0]

best_threshold = best_row["threshold"]

print("PRACTICE TEST: THRESHOLD CHOICES")
print(threshold_table.to_string(index=False))
print()
print(f"Chosen threshold: {best_threshold:.2f}")
print("This choice used only the practice-test period.")
print()

final_probabilities = model.predict_proba(
    final_exam_data[FEATURES]
)[:, 1]

final_selected_trades = final_exam_data[
    final_probabilities >= best_threshold
]

print("FINAL EXAM RESULT")
print(f"Trades selected: {len(final_selected_trades)}")
print(
    f"Win rate: "
    f"{final_selected_trades['good_trade'].mean() * 100:.2f}%"
)
print(
    f"Average future return: "
    f"{final_selected_trades['future_pair_return'].mean() * 100:.2f}%"
)

plt.figure(figsize=(10, 5))

plt.plot(
    threshold_table["threshold"],
    threshold_table["average_future_return"] * 100,
    marker="o",
)

plt.title("Practice-Test Results for Each ML Confidence Rule")
plt.xlabel("ML confidence threshold")
plt.ylabel("Average future return (%)")
plt.grid()

plt.savefig("threshold_selection.png", dpi=150, bbox_inches="tight")

print("Chart saved as: threshold_selection.png")