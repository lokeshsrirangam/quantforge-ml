import matplotlib.pyplot as plt
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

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
y_exam = exam_data["good_trade"]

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

logistic_predictions = logistic_model.predict(X_exam)
xgboost_predictions = xgboost_model.predict(X_exam)

logistic_accuracy = accuracy_score(y_exam, logistic_predictions)
xgboost_accuracy = accuracy_score(y_exam, xgboost_predictions)

logistic_precision = precision_score(
    y_exam,
    logistic_predictions,
    zero_division=0,
)

xgboost_precision = precision_score(
    y_exam,
    xgboost_predictions,
    zero_division=0,
)

print("MODEL COMPARISON")
print("----------------")
print("Logistic Regression")
print(f"Accuracy: {logistic_accuracy * 100:.2f}%")
print(f"Precision: {logistic_precision * 100:.2f}%")
print()

print("XGBoost")
print(f"Accuracy: {xgboost_accuracy * 100:.2f}%")
print(f"Precision: {xgboost_precision * 100:.2f}%")

importance = pd.Series(
    xgboost_model.feature_importances_,
    index=FEATURES,
).sort_values()

plt.figure(figsize=(10, 6))

plt.barh(
    importance.index,
    importance.values,
    color="purple",
)

plt.title("Which Clues Matter Most to XGBoost?")
plt.xlabel("Feature importance")
plt.grid(axis="x")

plt.savefig("xgboost_feature_importance.png", dpi=150, bbox_inches="tight")

print()
print("Chart saved as: xgboost_feature_importance.png")