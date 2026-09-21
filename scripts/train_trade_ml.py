"""
QuantForge — Trade-Level ML Experiment

Goal:
    Test whether ML can filter the existing pairs-trading strategy.

Dataset:
    Actual completed trades from pairs_ml_dataset.csv

Chronological split:
    2020-2022 -> TRAIN
    2023      -> VALIDATION
    2024      -> FINAL TEST

Important:
    No random train/test split.
    No future information is used.

The ML model predicts:
    good_trade = 1 if actual completed trade return > 0
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from xgboost import XGBClassifier


# ============================================================
# SETTINGS
# ============================================================

DATA_PATH = Path(
    "data/features/pairs_ml_dataset.csv"
)

RANDOM_STATE = 42

# Probability threshold for accepting a trade
THRESHOLD = 0.50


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


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset() -> pd.DataFrame:

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=[
            "entry_date",
            "exit_date",
        ],
    )

    df = df.sort_values(
        "entry_date"
    ).reset_index(drop=True)

    return df


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> XGBClassifier:

    model = XGBClassifier(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )

    model.fit(
        X_train,
        y_train,
    )

    return model


# ============================================================
# EVALUATE CLASSIFICATION
# ============================================================

def evaluate_predictions(
    name: str,
    y_true: pd.Series,
    probabilities: np.ndarray,
) -> None:

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(
        f"Trades: {len(y_true)}"
    )

    print(
        f"Accuracy: "
        f"{accuracy_score(y_true, predictions):.4f}"
    )

    # ROC-AUC requires both classes
    if len(np.unique(y_true)) == 2:

        auc = roc_auc_score(
            y_true,
            probabilities,
        )

        print(
            f"ROC-AUC: {auc:.4f}"
        )

    print()

    print(
        "Confusion matrix:"
    )

    print(
        confusion_matrix(
            y_true,
            predictions,
        )
    )

    print()

    print(
        classification_report(
            y_true,
            predictions,
            zero_division=0,
        )
    )


# ============================================================
# TRADE FILTER ANALYSIS
# ============================================================

def analyze_filter(
    df: pd.DataFrame,
    probabilities: np.ndarray,
    name: str,
) -> None:

    result = df.copy()

    result["probability"] = probabilities

    # --------------------------------------------------------
    # ML decision
    # --------------------------------------------------------

    result["take_trade"] = (
        result["probability"]
        >= THRESHOLD
    )

    all_returns = (
        result["trade_return"]
    )

    filtered = result[
        result["take_trade"]
    ]

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------

    baseline_compound = (
        (1 + all_returns).prod()
        - 1
    )

    # --------------------------------------------------------
    # ML filtered
    # --------------------------------------------------------

    if len(filtered) > 0:

        filtered_returns = (
            filtered["trade_return"]
        )

        filtered_compound = (
            (1 + filtered_returns).prod()
            - 1
        )

        filtered_win_rate = (
            filtered["good_trade"].mean()
        )

        filtered_avg_return = (
            filtered_returns.mean()
        )

    else:

        filtered_compound = np.nan
        filtered_win_rate = np.nan
        filtered_avg_return = np.nan

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        f"{name} — TRADE FILTER"
    )
    print("=" * 70)

    print(
        f"All strategy trades: "
        f"{len(result)}"
    )

    print(
        f"ML accepted trades: "
        f"{len(filtered)}"
    )

    print(
        f"ML rejection rate: "
        f"{(1 - len(filtered) / len(result)) * 100:.2f}%"
    )

    print()

    print(
        f"Baseline win rate: "
        f"{result['good_trade'].mean() * 100:.2f}%"
    )

    print(
        f"Filtered win rate: "
        f"{filtered_win_rate * 100:.2f}%"
        if len(filtered) > 0
        else "Filtered win rate: N/A"
    )

    print()

    print(
        f"Baseline average return: "
        f"{all_returns.mean() * 100:.4f}%"
    )

    print(
        f"Filtered average return: "
        f"{filtered_avg_return * 100:.4f}%"
        if len(filtered) > 0
        else "Filtered average return: N/A"
    )

    print()

    print(
        f"Baseline compounded return: "
        f"{baseline_compound * 100:.2f}%"
    )

    print(
        f"Filtered compounded return: "
        f"{filtered_compound * 100:.2f}%"
        if len(filtered) > 0
        else "Filtered compounded return: N/A"
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def print_feature_importance(
    model: XGBClassifier,
) -> None:

    importance = pd.Series(
        model.feature_importances_,
        index=FEATURES,
    ).sort_values(
        ascending=False
    )

    print()
    print("=" * 70)
    print("FEATURE IMPORTANCE")
    print("=" * 70)

    print(
        importance.to_string()
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "QUANTFORGE — TRADE LEVEL ML EXPERIMENT"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_dataset()

    print()
    print(
        f"Total trades: {len(df)}"
    )

    print(
        f"Period: "
        f"{df['entry_date'].min().date()} -> "
        f"{df['exit_date'].max().date()}"
    )

    # --------------------------------------------------------
    # Chronological split
    # --------------------------------------------------------

    train = df[
        df["entry_date"].dt.year <= 2022
    ].copy()

    validation = df[
        df["entry_date"].dt.year == 2023
    ].copy()

    test = df[
        df["entry_date"].dt.year == 2024
    ].copy()

    print()
    print("=" * 70)
    print("CHRONOLOGICAL SPLIT")
    print("=" * 70)

    print(
        f"Train 2020-2022: "
        f"{len(train)} trades"
    )

    print(
        f"Validation 2023: "
        f"{len(validation)} trades"
    )

    print(
        f"Test 2024: "
        f"{len(test)} trades"
    )

    # --------------------------------------------------------
    # Class distributions
    # --------------------------------------------------------

    print()
    print("Training class distribution:")

    print(
        train["good_trade"]
        .value_counts()
        .sort_index()
    )

    print()
    print("Validation class distribution:")

    print(
        validation["good_trade"]
        .value_counts()
        .sort_index()
    )

    print()
    print("Test class distribution:")

    print(
        test["good_trade"]
        .value_counts()
        .sort_index()
    )

    # --------------------------------------------------------
    # Prepare X/y
    # --------------------------------------------------------

    X_train = train[
        FEATURES
    ]

    y_train = train[
        "good_trade"
    ]

    X_validation = validation[
        FEATURES
    ]

    y_validation = validation[
        "good_trade"
    ]

    X_test = test[
        FEATURES
    ]

    y_test = test[
        "good_trade"
    ]

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("TRAINING XGBOOST")
    print("=" * 70)

    model = train_model(
        X_train,
        y_train,
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    validation_probability = (
        model.predict_proba(
            X_validation
        )[:, 1]
    )

    evaluate_predictions(
        "2023 VALIDATION",
        y_validation,
        validation_probability,
    )

    analyze_filter(
        validation,
        validation_probability,
        "2023 VALIDATION",
    )

    # --------------------------------------------------------
    # Final test
    # --------------------------------------------------------

    test_probability = (
        model.predict_proba(
            X_test
        )[:, 1]
    )

    evaluate_predictions(
        "2024 FINAL TEST",
        y_test,
        test_probability,
    )

    analyze_filter(
        test,
        test_probability,
        "2024 FINAL TEST",
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    print_feature_importance(
        model
    )

    # --------------------------------------------------------
    # Show individual test predictions
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("2024 TEST TRADE PREDICTIONS")
    print("=" * 70)

    test_output = test[
        [
            "entry_date",
            "exit_date",
            "position",
            "z_score",
            "trade_return",
            "good_trade",
        ]
    ].copy()

    test_output[
        "probability"
    ] = test_probability

    test_output[
        "ML_decision"
    ] = np.where(
        test_probability >= THRESHOLD,
        "TAKE",
        "SKIP",
    )

    print(
        test_output.to_string(
            index=False
        )
    )

    print()
    print("=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()