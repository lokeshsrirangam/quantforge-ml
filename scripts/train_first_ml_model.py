import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "z_score",
    "spread_volatility",
    "asset_a_return_5d",
    "asset_b_return_5d",
    "position",
]

dataset = pd.read_csv(
    "data/features/pairs_ml_dataset.csv",
    parse_dates=["date"],
    index_col="date",
)

split_number = int(len(dataset) * 0.80)

practice_data = dataset.iloc[:split_number]
exam_data = dataset.iloc[split_number:]

X_practice = practice_data[FEATURES]
y_practice = practice_data["good_trade"]

X_exam = exam_data[FEATURES]
y_exam = exam_data["good_trade"]

if y_practice.nunique() < 2:
    raise ValueError("Not enough different examples to teach the ML model.")

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)

model.fit(X_practice, y_practice)

exam_predictions = model.predict(X_exam)
exam_probabilities = model.predict_proba(X_exam)[:, 1]

accuracy = accuracy_score(y_exam, exam_predictions)

print("ML FINAL EXAM RESULT")
print("--------------------")
print(f"Number of practice examples: {len(practice_data)}")
print(f"Number of exam examples: {len(exam_data)}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print()

results_table = exam_data.copy()
results_table["ml_probability_good_trade"] = exam_probabilities
results_table["ml_prediction"] = exam_predictions

print("First 10 ML predictions:")
print(
    results_table[
        [
            "z_score",
            "position",
            "good_trade",
            "ml_probability_good_trade",
            "ml_prediction",
        ]
    ].head(10)
)
