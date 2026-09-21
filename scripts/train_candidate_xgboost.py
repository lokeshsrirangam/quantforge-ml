import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DATA_PATH = "data/features/ml_candidates.csv"

TRAIN_END = "2022-12-31"

VALIDATION_START = "2023-01-01"
VALIDATION_END = "2023-12-31"

TEST_START = "2024-01-01"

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
    "candidate_position",
]

TARGET = "good_trade"


def calculate_filter_performance(
    data: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:

    selected = (
        probabilities >= threshold
    )

    trades = data.loc[selected].copy()

    if len(trades) == 0:
        return {
            "threshold": threshold,
            "trades": 0,
            "win_rate": 0.0,
            "avg_return": 0.0,
            "compound_return": 0.0,
            "profit_factor": 0.0,
        }

    returns = trades[
        "future_net_return"
    ]

    wins = (
        returns > 0
    ).sum()

    win_rate = (
        wins / len(returns)
    )

    compound_return = (
        (1 + returns).prod() - 1
    )

    gross_profit = (
        returns[returns > 0].sum()
    )

    gross_loss = abs(
        returns[returns < 0].sum()
    )

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else 0.0
    )

    return {
        "threshold": threshold,
        "trades": len(trades),
        "win_rate": win_rate,
        "avg_return": returns.mean(),
        "compound_return": compound_return,
        "profit_factor": profit_factor,
    }


def evaluate_model(
    name: str,
    model,
    X: pd.DataFrame,
    y: pd.Series,
):
    probabilities = (
        model.predict_proba(X)[:, 1]
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y,
        predictions,
    )

    precision = precision_score(
        y,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y,
        predictions,
        zero_division=0,
    )

    auc = roc_auc_score(
        y,
        probabilities,
    )

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(
        f"Observations: {len(y)}"
    )

    print(
        f"Positive rate: "
        f"{y.mean() * 100:.2f}%"
    )

    print(
        f"Accuracy:  {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall:    {recall:.4f}"
    )

    print(
        f"ROC-AUC:   {auc:.4f}"
    )

    return probabilities


def main():

    data = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"],
    )

    data = (
        data
        .sort_values("date")
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # Chronological datasets
    # --------------------------------------------------

    train = data[
        data["date"] <= TRAIN_END
    ].copy()

    validation = data[
        (data["date"] >= VALIDATION_START)
        & (data["date"] <= VALIDATION_END)
    ].copy()

    test = data[
        data["date"] >= TEST_START
    ].copy()

    print()
    print("=" * 70)
    print("QUANTFORGE ML — FINAL OOS XGBOOST")
    print("=" * 70)

    print(
        f"Training:   {len(train)}"
    )

    print(
        f"Validation: {len(validation)}"
    )

    print(
        f"Test:       {len(test)}"
    )

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_validation = validation[FEATURES]
    y_validation = validation[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = XGBClassifier(
        n_estimators=150,
        max_depth=2,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
    )

    model.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    validation_probabilities = (
        evaluate_model(
            "2023 VALIDATION",
            model,
            X_validation,
            y_validation,
        )
    )

    # --------------------------------------------------
    # Choose threshold ONLY on validation data
    # --------------------------------------------------

    thresholds = [
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
    ]

    validation_results = []

    for threshold in thresholds:

        result = calculate_filter_performance(
            validation,
            validation_probabilities,
            threshold,
        )

        validation_results.append(
            result
        )

    validation_results = pd.DataFrame(
        validation_results
    )

    print()
    print("=" * 70)
    print("VALIDATION THRESHOLD ANALYSIS")
    print("=" * 70)

    print(
        validation_results.to_string(
            index=False,
            formatters={
                "win_rate": "{:.3f}".format,
                "avg_return": "{:.5f}".format,
                "compound_return": "{:.5f}".format,
                "profit_factor": "{:.3f}".format,
            },
        )
    )

    # --------------------------------------------------
    # Select threshold.
    #
    # Require at least 3 validation trades.
    # Primary objective = average return.
    # --------------------------------------------------

    eligible = validation_results[
        validation_results["trades"] >= 3
    ].copy()

    if eligible.empty:
        selected_threshold = 0.50
    else:
        selected_threshold = (
            eligible
            .sort_values(
                [
                    "avg_return",
                    "profit_factor",
                ],
                ascending=False,
            )
            .iloc[0]["threshold"]
        )

    print()
    print(
        f"Selected validation threshold: "
        f"{selected_threshold:.2f}"
    )

    # --------------------------------------------------
    # FINAL OOS TEST
    #
    # Threshold is now frozen.
    # --------------------------------------------------

    test_probabilities = (
        evaluate_model(
            "2024 FINAL OOS TEST",
            model,
            X_test,
            y_test,
        )
    )

    test_result = calculate_filter_performance(
        test,
        test_probabilities,
        selected_threshold,
    )

    print()
    print("=" * 70)
    print("2024 FINAL OOS FILTER PERFORMANCE")
    print("=" * 70)

    print(
        f"Threshold:       "
        f"{test_result['threshold']:.2f}"
    )

    print(
        f"Trades selected: "
        f"{test_result['trades']}"
    )

    print(
        f"Win rate:        "
        f"{test_result['win_rate'] * 100:.2f}%"
    )

    print(
        f"Average return:  "
        f"{test_result['avg_return'] * 100:.4f}%"
    )

    print(
        f"Compound return: "
        f"{test_result['compound_return'] * 100:.3f}%"
    )

    print(
        f"Profit factor:   "
        f"{test_result['profit_factor']:.3f}"
    )

    # --------------------------------------------------
    # Compare against taking every 2024 candidate
    # --------------------------------------------------

    baseline_returns = (
        test["future_net_return"]
    )

    baseline_compound = (
        (1 + baseline_returns).prod() - 1
    )

    baseline_win_rate = (
        (baseline_returns > 0).mean()
    )

    baseline_profit = (
        baseline_returns[
            baseline_returns > 0
        ].sum()
    )

    baseline_loss = abs(
        baseline_returns[
            baseline_returns < 0
        ].sum()
    )

    baseline_pf = (
        baseline_profit / baseline_loss
        if baseline_loss > 0
        else 0.0
    )

    print()
    print("=" * 70)
    print("2024 BASELINE VS ML FILTER")
    print("=" * 70)

    print(
        f"All candidates: "
        f"{len(test)} trades"
    )

    print(
        f"Baseline win rate: "
        f"{baseline_win_rate * 100:.2f}%"
    )

    print(
        f"Baseline compound: "
        f"{baseline_compound * 100:.3f}%"
    )

    print(
        f"Baseline PF: "
        f"{baseline_pf:.3f}"
    )

    print()

    print(
        f"ML filtered trades: "
        f"{test_result['trades']}"
    )

    print(
        f"ML win rate: "
        f"{test_result['win_rate'] * 100:.2f}%"
    )

    print(
        f"ML compound: "
        f"{test_result['compound_return'] * 100:.3f}%"
    )

    print(
        f"ML PF: "
        f"{test_result['profit_factor']:.3f}"
    )

    # --------------------------------------------------
    # Feature importance
    # --------------------------------------------------

    importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance": (
                model.feature_importances_
            ),
        }
    ).sort_values(
        "importance",
        ascending=False,
    )

    print()
    print("=" * 70)
    print("FEATURE IMPORTANCE")
    print("=" * 70)

    print(
        importance.to_string(
            index=False
        )
    )

    # --------------------------------------------------
    # OOS predictions
    # --------------------------------------------------

    output = test[
        [
            "date",
            "candidate_position",
            "entry_threshold",
            "future_net_return",
            "good_trade",
        ]
    ].copy()

    output["ml_probability"] = (
        test_probabilities
    )

    output["ml_trade"] = (
        output["ml_probability"]
        >= selected_threshold
    )

    print()
    print("=" * 70)
    print("2024 OOS PREDICTIONS")
    print("=" * 70)

    print(
        output.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()