import matplotlib.pyplot as plt
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASELINE_FEATURES = [
    "z_score",
    "spread_volatility",
    "asset_a_return_5d",
    "asset_b_return_5d",
    "position",
]

BETTER_FEATURES = [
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

dataset = pd.read_csv(
    "data/features/pairs_ml_dataset_v2.csv",
    parse_dates=["date"],
    index_col="date",
)

split_number = int(len(dataset) * 0.80)

practice_data = dataset.iloc[:split_number]
exam_data = dataset.iloc[split_number:]


def test_model(feature_columns):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )

    model.fit(
        practice_data[feature_columns],
        practice_data["good_trade"],
    )

    predictions = model.predict(exam_data[feature_columns])

    accuracy = accuracy_score(
        exam_data["good_trade"],
        predictions,
    )

    precision = precision_score(
        exam_data["good_trade"],
        predictions,
        zero_division=0,
    )

    return accuracy, precision


baseline_accuracy, baseline_precision = test_model(
    BASELINE_FEATURES
)

better_accuracy, better_precision = test_model(
    BETTER_FEATURES
)

print("ML MODEL COMPARISON")
print("-------------------")
print("First model")
print(f"Accuracy: {baseline_accuracy * 100:.2f}%")
print(f"Precision: {baseline_precision * 100:.2f}%")
print()

print("Improved-feature model")
print(f"Accuracy: {better_accuracy * 100:.2f}%")
print(f"Precision: {better_precision * 100:.2f}%")

model_names = ["First model", "Better-feature model"]

plt.figure(figsize=(10, 5))

plt.bar(
    model_names,
    [baseline_accuracy * 100, better_accuracy * 100],
    label="Accuracy",
)

plt.bar(
    model_names,
    [baseline_precision * 100, better_precision * 100],
    bottom=[baseline_accuracy * 100, better_accuracy * 100],
    label="Precision",
)

plt.title("ML Model Comparison")
plt.ylabel("Score (%)")
plt.legend()
plt.grid(axis="y")

plt.savefig("ml_model_comparison.png", dpi=150, bbox_inches="tight")

print("Chart saved as: ml_model_comparison.png")
