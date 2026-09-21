from run_demo import make_demo_prices

from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)


# ------------------------------------------------
# 1. Get our demo price data
# ------------------------------------------------

prices = make_demo_prices()


# ------------------------------------------------
# 2. Tell our strategy its rules
# ------------------------------------------------

config = PairsTradingConfig(
    lookback=20,
    entry_z=1.5,
    exit_z=0.5,
    hedge_ratio=1.0,
)


# ------------------------------------------------
# 3. Calculate the strategy
# ------------------------------------------------

signals = create_pairs_signals(
    prices,
    config,
)


# ------------------------------------------------
# 4. Show only days where the position changes
# ------------------------------------------------

changes = signals[
    signals["target_position"]
    != signals["target_position"].shift(1)
]


# ------------------------------------------------
# 5. Print the signals
# ------------------------------------------------

print()
print("=" * 60)
print("QUANTFORGE TRADING SIGNALS")
print("=" * 60)

for date, row in changes.iterrows():

    position = row["target_position"]

    if position == 1:
        decision = "BUY A / SELL B"

    elif position == -1:
        decision = "SELL A / BUY B"

    else:
        decision = "EXIT / WAIT"

    print(
        f"{date.date()} | "
        f"Z-score: {row['z_score']:.2f} | "
        f"{decision}"
    )