"""Unit tests for chronological splitting and end-to-end feature pipeline."""

import pandas as pd

from orderpulse.features.pipeline import chronological_split


def test_chronological_split_has_no_date_overlap() -> None:
    df = pd.DataFrame(
        {
            "order_id": [f"O{i}" for i in range(20)],
            "order_placed_at": pd.date_range("2026-04-01", periods=20, freq="h"),
        }
    )
    train, val, test = chronological_split(df)
    assert len(train) == 14
    assert len(val) == 3
    assert len(test) == 3
    assert train["order_placed_at"].max() < val["order_placed_at"].min()
    assert val["order_placed_at"].max() < test["order_placed_at"].min()
