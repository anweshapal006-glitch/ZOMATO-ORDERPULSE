"""Temporal and cyclical feature engineering."""

import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame, ts_col: str = "order_placed_at") -> pd.DataFrame:
    """Add hour, day-of-week, meal slot, IPL match window, and cyclical sin/cos features.

    Args:
        df: Input DataFrame containing ``ts_col``.
        ts_col: Name of the timestamp column.

    Returns:
        DataFrame with added temporal columns.
    """
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])

    hour = ts.dt.hour.astype(np.int8)
    dow = ts.dt.dayofweek.astype(np.int8)

    out["hour_of_day"] = hour
    out["day_of_week"] = dow
    out["is_weekend"] = (dow >= 5).astype(np.int8)

    out["meal_slot"] = pd.cut(
        hour,
        bins=[-1, 6, 11, 15, 18, 23],
        labels=[0, 1, 2, 3, 4],
    ).astype(np.int8)

    minutes_of_day = hour.astype(np.int16) * 60 + ts.dt.minute.astype(np.int16)
    out["is_match_window"] = ((minutes_of_day >= 19 * 60 + 30) & (minutes_of_day <= 23 * 60 + 30)).astype(np.int8)

    angle = 2.0 * np.pi * hour.to_numpy(dtype=np.float32) / 24.0
    out["hour_sin"] = np.sin(angle).astype(np.float32)
    out["hour_cos"] = np.cos(angle).astype(np.float32)

    return out
