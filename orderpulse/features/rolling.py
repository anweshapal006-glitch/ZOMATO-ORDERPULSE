"""Leakage-safe rolling window features."""

import numpy as np
import pandas as pd


def add_rolling_features(
    orders: pd.DataFrame,
    tickets: pd.DataFrame | None = None,
    rider_pings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute trailing 30-min kitchen load, 60-min zone density, and 30d refund count.

    Uses ``closed='left'`` so the current order is never included in its own window,
    preventing future-data leakage.

    Args:
        orders: Orders DataFrame sorted or unsorted by ``order_placed_at``.
        tickets: Optional support tickets DataFrame for ``refund_count_30d``.

    Returns:
        Orders DataFrame with rolling features attached.
    """
    out = orders.sort_values("order_placed_at").reset_index(drop=True).copy()
    indexed = out.set_index("order_placed_at")

    kitchen_load = (
        indexed.groupby("restaurant_id")["order_id"]
        .rolling("30min", closed="left")
        .count()
        .reset_index(level=0, drop=True)
        .fillna(0.0)
        .astype(np.float32)
    )
    out["kitchen_load_30m"] = kitchen_load.to_numpy()

    zone_density = (
        indexed.groupby("zone_id")["order_id"]
        .rolling("60min", closed="left")
        .count()
        .reset_index(level=0, drop=True)
        .fillna(0.0)
        .astype(np.float32)
    )
    out["zone_density_60m"] = zone_density.to_numpy()

    if tickets is not None and not tickets.empty:
        t_sorted = tickets.sort_values("created_at").copy()
        t_sorted["refund_flag"] = (t_sorted["credit_inr"].fillna(0) > 0).astype(np.int32)
        t_idx = t_sorted.set_index("created_at")
        t_sorted["cum_refunds"] = (
            t_idx.groupby("customer_id")["refund_flag"]
            .rolling("30D", closed="left")
            .sum()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
            .to_numpy()
        )
        merged = pd.merge_asof(
            out[["order_id", "customer_id", "order_placed_at"]].sort_values("order_placed_at"),
            t_sorted[["customer_id", "created_at", "cum_refunds"]].sort_values("created_at"),
            left_on="order_placed_at",
            right_on="created_at",
            by="customer_id",
            direction="backward",
            allow_exact_matches=False,
        )
        refund_map = merged.set_index("order_id")["cum_refunds"].fillna(0.0)
        out["refund_count_30d"] = out["order_id"].map(refund_map).fillna(0.0).astype(np.float32)
    else:
        out["refund_count_30d"] = np.float32(0.0)

    if rider_pings is not None and not rider_pings.empty and "rider_id" in out.columns:
        pings_sorted = rider_pings[["rider_id", "ping_ts", "speed_kmph"]].sort_values("ping_ts").copy()
        pings_sorted["rider_id"] = pings_sorted["rider_id"].astype(str)
        out_riders = out[["order_id", "rider_id", "order_placed_at"]].sort_values("order_placed_at").copy()
        out_riders["rider_id"] = out_riders["rider_id"].astype(str)
        rider_merged = pd.merge_asof(
            out_riders,
            pings_sorted,
            left_on="order_placed_at",
            right_on="ping_ts",
            by="rider_id",
            direction="backward",
            allow_exact_matches=False,
        )
        speed_map = rider_merged.set_index("order_id")["speed_kmph"].fillna(22.0)
        out["rider_speed_kmph"] = out["order_id"].map(speed_map).fillna(22.0).astype(np.float32)
    else:
        out["rider_speed_kmph"] = np.float32(22.0)

    return out
