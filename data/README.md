# Local research data

This folder contains local historical inputs and derived experiment datasets. Keep data provenance, provider, timezone, adjustment policy, frequency, license, and download date with each dataset. Do not commit credentials or licensed data that cannot be redistributed.

The `data/processed/multi_pair` CSV files are daily price panels with `asset_a` and `asset_b` columns indexed by date. They are suitable only for daily-bar research, not HFT claims. `data/features` holds derived or experiment output; regenerate it from source data and versioned code when reproducibility matters.
