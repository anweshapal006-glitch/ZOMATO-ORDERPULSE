"""Schema validation and data quality checks using Pandera."""

import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

INDIA_LAT_MIN, INDIA_LAT_MAX = 6.0, 37.5
INDIA_LON_MIN, INDIA_LON_MAX = 68.0, 97.5


class OrdersSchema(pa.DataFrameModel):
    """Pandera schema for the cleaned orders table."""

    order_id: Series[str] = pa.Field(unique=True)
    customer_id: Series[str]
    restaurant_lat: Series[float] = pa.Field(ge=INDIA_LAT_MIN, le=INDIA_LAT_MAX)
    restaurant_lon: Series[float] = pa.Field(ge=INDIA_LON_MIN, le=INDIA_LON_MAX)
    drop_lat: Series[float] = pa.Field(ge=INDIA_LAT_MIN, le=INDIA_LAT_MAX)
    drop_lon: Series[float] = pa.Field(ge=INDIA_LON_MIN, le=INDIA_LON_MAX)
    order_value_inr: Series[float] = pa.Field(gt=0.0)
    promised_eta_min: Series[int] = pa.Field(ge=15, le=90)
    actual_delivery_min: Series[int] = pa.Field(ge=1, le=300)

    class Config:
        coerce = True
        strict = False


def validate_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the orders DataFrame against OrdersSchema.

    Args:
        df: Orders DataFrame.

    Returns:
        Validated DataFrame.
    """
    return OrdersSchema.validate(df)


def repair_india_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Repair negative coordinates if their absolute value falls in India, else drop.

    Args:
        df: DataFrame with ``restaurant_lat``, ``restaurant_lon``, ``drop_lat``, ``drop_lon``.

    Returns:
        DataFrame with valid India coordinates.
    """
    out = df.copy()
    coord_cols = ["restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon"]
    for col in coord_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").abs()

    valid_mask = (
        out["restaurant_lat"].between(INDIA_LAT_MIN, INDIA_LAT_MAX)
        & out["restaurant_lon"].between(INDIA_LON_MIN, INDIA_LON_MAX)
        & out["drop_lat"].between(INDIA_LAT_MIN, INDIA_LAT_MAX)
        & out["drop_lon"].between(INDIA_LON_MIN, INDIA_LON_MAX)
    )
    return out.loc[valid_mask].reset_index(drop=True)
