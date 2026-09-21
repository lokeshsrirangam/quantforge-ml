import json
from pathlib import Path

import pandas as pd

from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_FOLDER = Path(__file__).resolve().parents[1]

DATASET_FILE = (
    PROJECT_FOLDER
    / "data"
    / "features"
    / "pairs_ml_dataset.csv"
)

MODELS_FOLDER = (
    PROJECT_FOLDER
    / "models"
)

MODEL_FILE = (
    MODELS_FOLDER
    / "xgboost_pairs_model.json"
)

METADATA_FILE = (
    PROJECT_FOLDER
    / "pairs_model_metadata.json"
)


# ============================================================
# FEATURES
# ============================================================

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

TARGET = "good_trade"

CONFIDENCE_THRESHOLD = 0.60


# ============================================================
# CROSS-VALIDATION SETTINGS
# ============================================================

N_SPLITS = 3

# Five observations correspond approximately to the
# five-day prediction horizon.
GAP = 5


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("=" * 70)
print("QuantForge XGBoost Time-Series Training")
print("=" * 70)

print()
print("Loading dataset:")
print(DATASET_FILE)


if not DATASET_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_FILE}"
    )


dataset = pd.read_csv(
    DATASET_FILE,
)

dataset["date"] = pd.to_datetime(
    dataset["date"],
    utc=True,
)

dataset = (
    dataset
    .sort_values("date")
    .reset_index(drop=True)
)


# ============================================================
# VALIDATE DATASET
# ============================================================

missing_features = [
    feature
    for feature in FEATURES
    if feature not in dataset.columns
]

if missing_features:
    raise ValueError(
        f"Missing features: {missing_features}"
    )


if TARGET not in dataset.columns:
    raise ValueError(
        f"Missing target column: {TARGET}"
    )


dataset = dataset.dropna(
    subset=FEATURES + [TARGET]
).reset_index(drop=True)


if len(dataset) < 100:
    raise ValueError(
        f"Only {len(dataset)} samples available. "
        "More data is required."
    )


# ============================================================
# DATASET INFORMATION
# ============================================================

print()
print("=" * 70)
print("DATASET INFORMATION")
print("=" * 70)

print(
    f"Total examples : {len(dataset)}"
)

print(
    f"Start date     : "
    f"{dataset['date'].min().date()}"
)

print(
    f"End date       : "
    f"{dataset['date'].max().date()}"
)

print()
print("Target distribution:")

print(
    dataset[TARGET].value_counts()
)

print()
print("Target percentages:")

print(
    dataset[TARGET]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ============================================================
# PREPARE FEATURES
# ============================================================

X = dataset[FEATURES]

y = dataset[TARGET]


# ============================================================
# TIME-SERIES CROSS VALIDATION
# ============================================================

time_split = TimeSeriesSplit(
    n_splits=N_SPLITS,
    gap=GAP,
)


fold_results = []

all_test_predictions = []
all_test_probabilities = []
all_test_targets = []


print()
print("=" * 70)
print("TIME-SERIES CROSS-VALIDATION")
print("=" * 70)

print()
print(
    f"Splits: {N_SPLITS}"
)

print(
    f"Gap: {GAP} observations"
)


# ============================================================
# TRAIN EACH FOLD
# ============================================================

for fold_number, (
    train_indices,
    test_indices,
) in enumerate(
    time_split.split(X),
    start=1,
):

    X_train = X.iloc[
        train_indices
    ]

    y_train = y.iloc[
        train_indices
    ]

    X_test = X.iloc[
        test_indices
    ]

    y_test = y.iloc[
        test_indices
    ]


    train_dates = dataset.iloc[
        train_indices
    ]["date"]

    test_dates = dataset.iloc[
        test_indices
    ]["date"]


    print()
    print("-" * 70)
    print(
        f"FOLD {fold_number}"
    )
    print("-" * 70)

    print(
        f"Training samples: {len(X_train)}"
    )

    print(
        f"Testing samples : {len(X_test)}"
    )

    print(
        f"Training period : "
        f"{train_dates.min().date()} "
        f"-> "
        f"{train_dates.max().date()}"
    )

    print(
        f"Testing period  : "
        f"{test_dates.min().date()} "
        f"-> "
        f"{test_dates.max().date()}"
    )


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method="hist",
    )


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train,
    )


    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions,
    )


    try:

        auc = roc_auc_score(
            y_test,
            probabilities,
        )

    except ValueError:

        auc = None


    print()

    print(
        f"Accuracy: "
        f"{accuracy:.4f}"
    )


    if auc is not None:

        print(
            f"ROC-AUC : "
            f"{auc:.4f}"
        )

    else:

        print(
            "ROC-AUC : N/A"
        )


    fold_results.append(
        {
            "fold": fold_number,
            "accuracy": float(
                accuracy
            ),
            "roc_auc": (
                float(auc)
                if auc is not None
                else None
            ),
            "train_samples": int(
                len(X_train)
            ),
            "test_samples": int(
                len(X_test)
            ),
        }
    )


    all_test_predictions.extend(
        predictions.tolist()
    )

    all_test_probabilities.extend(
        probabilities.tolist()
    )

    all_test_targets.extend(
        y_test.tolist()
    )


# ============================================================
# CROSS-VALIDATION SUMMARY
# ============================================================

print()
print("=" * 70)
print("CROSS-VALIDATION SUMMARY")
print("=" * 70)


accuracy_values = [
    result["accuracy"]
    for result in fold_results
]


auc_values = [
    result["roc_auc"]
    for result in fold_results
    if result["roc_auc"] is not None
]


mean_accuracy = (
    sum(accuracy_values)
    / len(accuracy_values)
)


mean_auc = (
    sum(auc_values)
    / len(auc_values)
    if auc_values
    else None
)


print()

for result in fold_results:

    print(
        f"Fold {result['fold']}: "
        f"Accuracy={result['accuracy']:.4f}, "
        f"ROC-AUC="
        f"{result['roc_auc']:.4f}"
        if result["roc_auc"] is not None
        else
        f"Fold {result['fold']}: "
        f"Accuracy={result['accuracy']:.4f}, "
        f"ROC-AUC=N/A"
    )


print()
print(
    f"Mean Accuracy: "
    f"{mean_accuracy:.4f}"
)


if mean_auc is not None:

    print(
        f"Mean ROC-AUC : "
        f"{mean_auc:.4f}"
    )


# ============================================================
# OUT-OF-FOLD RESULTS
# ============================================================

overall_accuracy = accuracy_score(
    all_test_targets,
    all_test_predictions,
)


try:

    overall_auc = roc_auc_score(
        all_test_targets,
        all_test_probabilities,
    )

except ValueError:

    overall_auc = None


print()
print("=" * 70)
print("OVERALL OUT-OF-FOLD RESULTS")
print("=" * 70)

print()
print(
    f"Accuracy: "
    f"{overall_accuracy:.4f}"
)


if overall_auc is not None:

    print(
        f"ROC-AUC : "
        f"{overall_auc:.4f}"
    )


# ============================================================
# TRAIN FINAL MODEL ON ALL DATA
# ============================================================

print()
print("=" * 70)
print("TRAINING FINAL MODEL")
print("=" * 70)


final_model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    tree_method="hist",
)


final_model.fit(
    X,
    y,
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = pd.Series(
    final_model.feature_importances_,
    index=FEATURES,
).sort_values(
    ascending=False
)


print()
print("=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)

for feature, value in importance.items():

    print(
        f"{feature:25s} "
        f"{value:.4f}"
    )


# ============================================================
# SAVE MODEL
# ============================================================

MODELS_FOLDER.mkdir(
    parents=True,
    exist_ok=True,
)


final_model.save_model(
    MODEL_FILE
)


print()
print(
    "Model saved to:"
)

print(
    MODEL_FILE
)


# ============================================================
# SAVE METADATA
# ============================================================

metadata = {

    "model_name":
        "XGBoost Pairs Trading Model",

    "features":
        FEATURES,

    "target":
        TARGET,

    "confidence_threshold":
        CONFIDENCE_THRESHOLD,

    "dataset_examples":
        int(len(dataset)),

    "dataset_start_date":
        str(
            dataset["date"]
            .min()
            .date()
        ),

    "dataset_end_date":
        str(
            dataset["date"]
            .max()
            .date()
        ),

    "validation":
        {
            "method":
                "TimeSeriesSplit",

            "n_splits":
                N_SPLITS,

            "gap":
                GAP,

            "mean_accuracy":
                float(
                    mean_accuracy
                ),

            "mean_roc_auc":
                (
                    float(mean_auc)
                    if mean_auc is not None
                    else None
                ),

            "overall_accuracy":
                float(
                    overall_accuracy
                ),

            "overall_roc_auc":
                (
                    float(overall_auc)
                    if overall_auc is not None
                    else None
                ),
        },

    "xgboost_parameters":
        {
            "objective":
                "binary:logistic",

            "eval_metric":
                "logloss",

            "n_estimators":
                100,

            "max_depth":
                3,

            "learning_rate":
                0.05,

            "subsample":
                0.8,

            "colsample_bytree":
                0.8,

            "random_state":
                42,

            "tree_method":
                "hist",
        },
}


METADATA_FILE.write_text(
    json.dumps(
        metadata,
        indent=4,
    ),
    encoding="utf-8",
)


print()
print(
    "Metadata saved to:"
)

print(
    METADATA_FILE
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print()
print(
    "The final model was trained "
    "on the complete dataset."
)

print()