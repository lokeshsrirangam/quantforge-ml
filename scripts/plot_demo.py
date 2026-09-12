from pathlib import Path

import matplotlib.pyplot as plt
from run_demo import make_demo_prices

prices = make_demo_prices()

plt.figure(figsize=(12, 5))

plt.plot(prices.index, prices["asset_a"], label="Asset A")
plt.plot(prices.index, prices["asset_b"], label="Asset B")

plt.title("My First QuantForge Price Chart")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid()

output_file = Path("demo_prices.png")
plt.savefig(output_file, dpi=150, bbox_inches="tight")

print(f"Chart saved as: {output_file}")