"""Unit tests for temporal and cyclical features."""

import numpy as np
import pandas as pd

from orderpulse.features.temporal import add_temporal_features


def test_temporal_features_and_ipl_window() -> None:
    df = pd.DataFrame(
        {
            "order_placed_at": [
                "2026-04-10 20:15:00",
                "2026-04-11 09:00:00",
            ]
        }
    )
    out = add_temporal_features(df)
    assert out.loc[0, "is_match_window"] == 1
    assert out.loc[1, "is_match_window"] == 0
    assert out.loc[1, "is_weekend"] == 1
    assert np.isclose(out.loc[0, "hour_sin"] ** 2 + out.loc[0, "hour_cos"] ** 2, 1.0, atol=1e-5)
