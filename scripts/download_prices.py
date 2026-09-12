from pathlib import Path

import pandas as pd
import yfinance as yf

START_DATE = "2020-01-01"
END_DATE = "2025-01-01"

asset_a = yf.Ticker("KO")
asset_b = yf.Ticker("PEP")

ko_prices = asset_a.history(
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
)

pep_prices = asset_b.history(
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
)

prices = pd.DataFrame(
    {
        "asset_a": ko_prices["Close"],
        "asset_b": pep_prices["Close"],
    }
).dropna()

output_folder = Path("data/processed")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "ko_pep_daily.csv"
prices.to_csv(output_file, index_label="date")

print(f"Saved {len(prices)} days of real price data.")
print(f"File created: {output_file}")
print()
print(prices.head())