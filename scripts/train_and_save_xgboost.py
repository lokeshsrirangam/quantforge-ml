import json
from pathlib import Path

import pandas as pd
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

CONFIDENCE_THRESHOLD = 0.60

dataset = pd.read_csv(
    "data/features/pairs_ml_dataset_v2.csv",
    parse_dates=["date"],
    index_col="date",
)

split_number = int(len(dataset) * 0.80)

training_data = dataset.iloc[:split_number]
exam_data = dataset.iloc[split_number:]

X_training = training_data[FEATURES]
y_training = training_data["good_trade"]

model = XGBClassifier(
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

model.fit(X_training, y_training)

models_folder = Path("models")
models_folder.mkdir(exist_ok=True)

model_file = models_folder / "xgboost_pairs_model.json"
model.save_model(model_file)

metadata = {
    "model_name": "XGBoost pairs-trading classifier",
    "features": FEATURES,
    "confidence_threshold": CONFIDENCE_THRESHOLD,
    "training_start_date": str(training_data.index.min().date()),
    "training_end_date": str(training_data.index.max().date()),
    "exam_start_date": str(exam_data.index.min().date()),
    "exam_end_date": str(exam_data.index.max().date()),
}

metadata_file = models_folder / "xgboost_pairs_model_metadata.json"

metadata_file.write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8",
)

print("Model trained and saved successfully.")
print(f"Model file: {model_file}")
print(f"Information file: {metadata_file}")