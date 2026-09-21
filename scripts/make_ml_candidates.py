import numpy as np
import pandas as pd

from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)


DATA_PATH = "data/processed/ko_pep_daily.csv"
OUTPUT_PATH = "data/features/ml_candidates.csv"

# Multiple dislocation levels.
CANDIDATE_THRESHOLDS = [
    0.75,
    1.00,
    1.25,
    1.50,
    1.75,
]

HOLDING_PERIOD = 5
COOLDOWN_BARS = 5

ROUND_TRIP_COST = 0.0016


def build_features(signals: pd.DataFrame) -> pd.DataFrame:

    result = signals.copy()

    result["absolute_z_score"] = (
        result["z_score"].abs()
    )

    result["z_score_change_1d"] = (
        result["z_score"].diff()
    )

    result["spread_change_1d"] = (
        result["spread"].diff()
    )

    result["spread_volatility"] = (
        result["spread"]
        .diff()
        .rolling(20)
        .std()
    )

    result["asset_a_return_1d"] = (
        result["asset_a"].pct_change()
    )

    result["asset_b_return_1d"] = (
        result["asset_b"].pct_change()
    )

    result["asset_a_return_5d"] = (
        result["asset_a"].pct_change(5)
    )

    result["asset_b_return_5d"] = (
        result["asset_b"].pct_change(5)
    )

    result["pair_return_5d"] = (
        0.5
        * (
            result["asset_a_return_5d"]
            - result["asset_b_return_5d"]
        )
    )

    return result


def main():

    prices = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"],
    ).set_index("date")

    prices = prices.sort_index()

    config = PairsTradingConfig(
        lookback=20,
        entry_z=1.5,
        exit_z=0.5,
        hedge_ratio=1.0,
    )

    signals = create_pairs_signals(
        prices,
        config,
    )

    signals = build_features(
        signals
    )

    # Future returns are calculated once.
    # They are used ONLY for labels.
    future_a = (
        signals["asset_a"]
        .shift(-HOLDING_PERIOD)
        / signals["asset_a"]
        - 1
    )

    future_b = (
        signals["asset_b"]
        .shift(-HOLDING_PERIOD)
        / signals["asset_b"]
        - 1
    )

    all_candidates = []

    # --------------------------------------------------
    # Generate candidate events for each threshold
    # --------------------------------------------------

    for threshold in CANDIDATE_THRESHOLDS:

        candidate_position = np.where(
            signals["z_score"] <= -threshold,
            1.0,
            np.where(
                signals["z_score"] >= threshold,
                -1.0,
                0.0,
            ),
        )

        previous_position = (
            pd.Series(
                candidate_position,
                index=signals.index,
            )
            .shift(1)
            .fillna(0.0)
        )

        candidate_event = (
            (candidate_position != 0)
            & (
                candidate_position
                != previous_position
            )
        )

        candidate_indices = np.where(
            candidate_event
        )[0]

        selected_indices = []

        last_selected = (
            -COOLDOWN_BARS - 1
        )

        for i in candidate_indices:

            if (
                i - last_selected
                <= COOLDOWN_BARS
            ):
                continue

            selected_indices.append(i)
            last_selected = i

        if not selected_indices:
            continue

        candidates = signals.iloc[
            selected_indices
        ].copy()

        candidates["candidate_position"] = (
            candidate_position[
                selected_indices
            ]
        )

        candidates["entry_threshold"] = (
            threshold
        )

        # --------------------------------------------------
        # Future outcome
        # --------------------------------------------------

        candidates["future_pair_return"] = (
            candidates["candidate_position"]
            * 0.5
            * (
                future_a.loc[
                    candidates.index
                ]
                - future_b.loc[
                    candidates.index
                ]
            )
        )

        candidates["future_net_return"] = (
            candidates["future_pair_return"]
            - ROUND_TRIP_COST
        )

        candidates["good_trade"] = (
            candidates["future_net_return"] > 0
        ).astype(int)

        all_candidates.append(
            candidates
        )

    # --------------------------------------------------
    # Combine all threshold events
    # --------------------------------------------------

    if not all_candidates:
        raise RuntimeError(
            "No candidate events were generated."
        )

    candidates = pd.concat(
        all_candidates,
        axis=0,
    )

    # --------------------------------------------------
    # Remove duplicate events occurring on the same
    # date. Keep the strongest dislocation.
    # --------------------------------------------------

    candidates = (
        candidates
        .reset_index()
        .rename(columns={"index": "date"})
    )

    candidates["absolute_z_score"] = (
        candidates["z_score"].abs()
    )

    candidates = (
        candidates
        .sort_values(
            [
                "date",
                "absolute_z_score",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .drop_duplicates(
            subset=["date"],
            keep="first",
        )
    )

    feature_columns = [
        "date",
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
        "entry_threshold",
        "future_pair_return",
        "future_net_return",
        "good_trade",
    ]

    candidates = (
        candidates[
            feature_columns
        ]
        .dropna()
        .sort_values("date")
        .reset_index(drop=True)
    )

    candidates.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("QUANTFORGE ML CANDIDATE DATASET")
    print("=" * 70)

    print(
        f"Candidate events: "
        f"{len(candidates)}"
    )

    print(
        f"Good trades: "
        f"{candidates['good_trade'].sum()}"
    )

    print(
        f"Bad trades: "
        f"{(candidates['good_trade'] == 0).sum()}"
    )

    print(
        f"Positive rate: "
        f"{candidates['good_trade'].mean() * 100:.2f}%"
    )

    print(
        f"Long candidates: "
        f"{(candidates['candidate_position'] == 1).sum()}"
    )

    print(
        f"Short candidates: "
        f"{(candidates['candidate_position'] == -1).sum()}"
    )

    print(
        f"Average future net return: "
        f"{candidates['future_net_return'].mean() * 100:.4f}%"
    )

    print()
    print("Candidates by threshold:")

    threshold_counts = (
        candidates[
            "entry_threshold"
        ]
        .value_counts()
        .sort_index()
    )

    for threshold, count in (
        threshold_counts.items()
    ):
        print(
            f"  |Z| >= {threshold:.2f}: "
            f"{count}"
        )

    print()

    dates = pd.to_datetime(
        candidates["date"],
        utc=True,
    )

    print("Date range:")

    print(
        f"{dates.min().date()} "
        f"→ "
        f"{dates.max().date()}"
    )

    print()

    print(
        f"Saved to: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()