from pathlib import Path

import yfinance as yf
import pandas as pd


OUTPUT_DIR = Path("data/processed/multi_pair")

START = "2020-01-01"
END = "2025-01-01"


PAIRS = {
    "KO_PEP": ("KO", "PEP"),
    "XOM_CVX": ("XOM", "CVX"),
    "JPM_BAC": ("JPM", "BAC"),
    "V_MA": ("V", "MA"),
    "HD_LOW": ("HD", "LOW"),
    "WMT_COST": ("WMT", "COST"),
    "CAT_DE": ("CAT", "DE"),
    "UPS_FDX": ("UPS", "FDX"),
    "GM_F": ("GM", "F"),
    "TGT_WMT": ("TGT", "WMT"),
}


def download_ticker(ticker: str) -> pd.Series:

    data = yf.download(
        ticker,
        start=START,
        end=END,
        auto_adjust=True,
        progress=False,
    )

    if data.empty:
        raise RuntimeError(
            f"No data returned for {ticker}"
        )

    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"][ticker]
    else:
        close = data["Close"]

    close = close.rename(ticker)

    return close


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 80)
    print("QUANTFORGE MULTI-PAIR DATA DOWNLOAD")
    print("=" * 80)

    tickers = sorted(
        {
            ticker
            for pair in PAIRS.values()
            for ticker in pair
        }
    )

    print(
        f"\nDownloading {len(tickers)} unique stocks..."
    )

    prices = {}

    for ticker in tickers:

        print(
            f"Downloading {ticker}..."
        )

        try:
            prices[ticker] = download_ticker(
                ticker
            )

        except Exception as exc:

            print(
                f"FAILED {ticker}: {exc}"
            )

    prices = pd.DataFrame(
        prices
    ).sort_index()

    print()
    print(
        f"Downloaded columns: "
        f"{list(prices.columns)}"
    )

    print(
        f"Date range: "
        f"{prices.index.min()} -> "
        f"{prices.index.max()}"
    )

    print(
        f"Observations: "
        f"{len(prices)}"
    )

    print()

    successful = 0

    for pair_name, (
        asset_a,
        asset_b,
    ) in PAIRS.items():

        if (
            asset_a not in prices.columns
            or asset_b not in prices.columns
        ):

            print(
                f"SKIP {pair_name}: "
                f"missing data"
            )

            continue

        pair = prices[
            [
                asset_a,
                asset_b,
            ]
        ].dropna()

        pair = pair.rename(
            columns={
                asset_a: "asset_a",
                asset_b: "asset_b",
            }
        )

        if len(pair) < 500:

            print(
                f"SKIP {pair_name}: "
                f"only {len(pair)} observations"
            )

            continue

        output = (
            OUTPUT_DIR
            / f"{pair_name.lower()}.csv"
        )

        pair.to_csv(output)

        successful += 1

        print(
            f"OK   {pair_name}: "
            f"{len(pair)} observations"
        )

    print()
    print("=" * 80)
    print(
        f"SUCCESSFUL PAIRS: "
        f"{successful}/{len(PAIRS)}"
    )
    print("=" * 80)

    print(
        f"Saved to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()