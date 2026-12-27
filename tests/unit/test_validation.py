"""Unit tests for coordinate repair and Pandera schema validation."""

import pandas as pd

from orderpulse.data.validation import repair_india_coordinates


def test_repair_india_coordinates() -> None:
    df = pd.DataFrame(
        {
            "restaurant_lat": [-12.97, 0.0],
            "restaurant_lon": [77.59, 0.0],
            "drop_lat": [12.99, 0.0],
            "drop_lon": [77.61, 0.0],
        }
    )
    repaired = repair_india_coordinates(df)
    assert len(repaired) == 1
    assert repaired.loc[0, "restaurant_lat"] == 12.97
