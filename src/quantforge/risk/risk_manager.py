"""Risk-management utilities for QuantForge."""

import pandas as pd


def apply_max_holding_period(
    positions: pd.Series,
    max_holding_bars: int,
) -> pd.Series:
    """Exit positions after a maximum number of bars.

    Parameters
    ----------
    positions:
        Series containing target positions:
        1 = long A / short B
        -1 = short A / long B
        0 = flat

    max_holding_bars:
        Maximum number of bars a position may remain open.

    Returns
    -------
    pd.Series
        Risk-managed positions.
    """

    if max_holding_bars < 1:
        raise ValueError(
            "max_holding_bars must be at least 1"
        )

    result = positions.copy()

    current_position = 0.0
    holding_bars = 0

    for i in range(len(result)):

        signal = result.iloc[i]

        # -----------------------------------------------
        # New position
        # -----------------------------------------------
        if current_position == 0.0 and signal != 0.0:

            current_position = signal
            holding_bars = 1

        # -----------------------------------------------
        # Existing position
        # -----------------------------------------------
        elif current_position != 0.0:

            if signal == 0.0:

                # Normal strategy exit
                current_position = 0.0
                holding_bars = 0

            elif signal != current_position:

                # Reverse position
                current_position = signal
                holding_bars = 1

            else:

                holding_bars += 1

                # Maximum holding period reached
                if holding_bars >= max_holding_bars:

                    current_position = 0.0
                    holding_bars = 0

        result.iloc[i] = current_position

    return result