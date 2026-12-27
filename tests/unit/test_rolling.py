"""Unit tests for leakage-safe rolling features."""

import pandas as pd

from orderpulse.features.rolling import add_rolling_features


def test_rolling_features_exclude_current_and_future_orders() -> None:
    df = pd.DataFrame(
        {
            "order_id": ["O1", "O2", "O3"],
            "restaurant_id": ["R1", "R1", "R1"],
            "zone_id": ["Z1", "Z1", "Z1"],
            "customer_id": ["C1", "C2", "C3"],
            "order_placed_at": pd.to_datetime(
                ["2026-04-10 19:00:00", "2026-04-10 19:10:00", "2026-04-10 19:45:00"]
            ),
        }
    )
    out = add_rolling_features(df)
    assert out.loc[0, "kitchen_load_30m"] == 0.0
    assert out.loc[1, "kitchen_load_30m"] == 1.0
    assert out.loc[2, "kitchen_load_30m"] == 0.0
