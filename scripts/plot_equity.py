import matplotlib.pyplot as plt

from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)
from run_demo import make_demo_prices


# 1. Create demo prices
prices = make_demo_prices()

# 2. Create our trading rules
config = PairsTradingConfig(
    lookback=20,
    entry_z=1.5,
    exit_z=0.5,
    hedge_ratio=1.0,
)

# 3. Create trading signals
signals = create_pairs_signals(prices, config)

# 4. Run the backtest
result = run_pairs_backtest(signals)

# 5. Get the equity curve
equity = result["equity"]
initial_money = 100000

account_value = equity * initial_money

# 6. Draw the equity curve
plt.figure(figsize=(10, 5))

plt.plot(equity)

plt.title("QuantForge Demo Equity Curve")
plt.xlabel("Time")
plt.ylabel("Account Value")

plt.grid(True)

# 7. Save the picture
plt.savefig("equity_curve.png")

# 8. Show the picture
plt.show()

print("Starting money: ₹", account_value.iloc[0])
print("Final money: ₹", account_value.iloc[-1])

print("Equity curve saved as equity_curve.png")