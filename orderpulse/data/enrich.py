"""Vectorized data enrichment and synthetic supporting table generation."""

import numpy as np
import pandas as pd

from orderpulse.features.geo import haversine_km

CUISINES = ("North Indian", "Biryani", "South Indian", "Chinese", "Pizza", "Desserts")
KITCHEN_NOTES_NORMAL = (
    "Order packing in progress",
    "Freshly prepared, waiting for rider",
    "Packing complete, handed to rider",
    "Normal kitchen load",
)
KITCHEN_NOTES_DELAY = (
    "gas khatam, 10 min extra",
    "bulk order ahead, 12 min delay",
    "Biryani batch delayed, 2 large party orders ahead",
    "tandoor full hai, thoda time lagega",
    "heavy rain, rider late arriving at restaurant",
    "packaging shortage, 8 min extra",
)
TICKET_TEMPLATES_DELAY = (
    "Order {delay} min late hai aur rider call nahi utha raha. Kya scene hai?",
    "My order is delayed by {delay} minutes. Please check.",
    "bhai {delay} min ho gaye, kab aayega?",
    "Still waiting for my food, {delay} mins past ETA.",
)
TICKET_TEMPLATES_COLD = (
    "Khana bilkul thanda aaya, {delay} min late tha.",
    "Food arrived cold and soggy. Want refund.",
    "Paneer tikka was completely cold and the gravy spilled in the bag.",
)


def fix_midnight_rollover(
    placed_at: pd.Series,
    picked_up_at: pd.Series,
) -> pd.Series:
    """Add one day to ``picked_up_at`` where it precedes ``placed_at``.

    Args:
        placed_at: Order placement timestamps.
        picked_up_at: Order pickup timestamps.

    Returns:
        Corrected pickup timestamps.
    """
    rollover_mask = picked_up_at < placed_at
    return picked_up_at.where(~rollover_mask, picked_up_at + pd.Timedelta(days=1))


def compute_promised_eta(
    distance_km: pd.Series,
    city_type: pd.Series,
) -> pd.Series:
    """Compute promised delivery ETA in minutes using the PRD formula.

    Formula: ``round(8 + 2.6 * distance_km + city_base)``, clipped to [20, 55].

    Args:
        distance_km: Haversine distance in km.
        city_type: City tier string (Metropolitan, Urban, Semi-Urban).

    Returns:
        Promised ETA in minutes (int16).
    """
    base_map = {
        "Metropolitan": 10.0,
        "Metropolitian": 10.0,
        "Urban": 12.0,
        "Semi-Urban": 16.0,
    }
    city_base = city_type.astype(str).map(base_map).fillna(12.0)
    eta = np.round(8.0 + 2.6 * distance_km.to_numpy(dtype=np.float64) + city_base.to_numpy())
    return pd.Series(np.clip(eta, 20, 55).astype(np.int16), index=distance_km.index)


def enrich_orders_table(
    raw_df: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Clean and enrich raw Kaggle orders into the canonical ``orders`` table.

    Args:
        raw_df: Raw DataFrame loaded from ``orders_base.csv``.
        seed: Random seed for reproducibility.

    Returns:
        Enriched ``orders`` DataFrame.
    """
    rng = np.random.default_rng(seed)
    df = raw_df.copy()

    col_map = {
        "ID": "raw_id",
        "Delivery_person_ID": "rider_id",
        "Restaurant_latitude": "restaurant_lat",
        "Restaurant_longitude": "restaurant_lon",
        "Delivery_location_latitude": "drop_lat",
        "Delivery_location_longitude": "drop_lon",
        "Order_Date": "order_date",
        "Time_Orderd": "time_ordered",
        "Time_Order_picked": "time_picked",
        "Weatherconditions": "weather",
        "Road_traffic_density": "traffic_density",
        "Type_of_vehicle": "vehicle_type",
        "multiple_deliveries": "multiple_deliveries",
        "Festival": "is_festival",
        "City": "city_type",
        "Time_taken(min)": "actual_delivery_min",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    if "weather" in df.columns:
        df["weather"] = df["weather"].astype(str).str.replace("conditions ", "", regex=False).str.strip()
    if "city_type" in df.columns:
        df["city_type"] = df["city_type"].astype(str).str.replace("Metropolitian", "Metropolitan", regex=False).str.strip()

    if "actual_delivery_min" in df.columns:
        df["actual_delivery_min"] = (
            df["actual_delivery_min"]
            .astype(str)
            .str.extract(r"(\d+)", expand=False)
            .astype(float)
            .fillna(25.0)
            .astype(np.int16)
        )

    if "order_placed_at" not in df.columns:
        date_str = df.get("order_date", pd.Series("2022-03-01", index=df.index)).astype(str)
        time_str = df.get("time_ordered", pd.Series("19:00:00", index=df.index)).astype(str)
        df["order_placed_at"] = pd.to_datetime(date_str + " " + time_str, errors="coerce")
        df["order_placed_at"] = df["order_placed_at"].fillna(pd.Timestamp("2022-03-01 19:00:00"))

    if "picked_up_at" not in df.columns:
        date_str = df.get("order_date", pd.Series("2022-03-01", index=df.index)).astype(str)
        pick_str = df.get("time_picked", pd.Series("19:15:00", index=df.index)).astype(str)
        df["picked_up_at"] = pd.to_datetime(date_str + " " + pick_str, errors="coerce")
        df["picked_up_at"] = df["picked_up_at"].fillna(df["order_placed_at"] + pd.Timedelta(minutes=12))

    df["picked_up_at"] = fix_midnight_rollover(df["order_placed_at"], df["picked_up_at"])

    if "city" not in df.columns:
        df["city"] = df["rider_id"].astype(str).str.extract(r"^([A-Z]+)", expand=False).fillna("BLR")

    n = len(df)
    date_part = df["order_placed_at"].dt.strftime("%Y%m%d")
    seq = pd.Series(np.arange(100000, 100000 + n), index=df.index).astype(str)
    df["order_id"] = "ZMT-" + df["city"].astype(str) + "-" + date_part + "-" + seq

    cust_ids = rng.integers(10_000_000, 10_009_000, size=n)
    df["customer_id"] = pd.Series(cust_ids, index=df.index).map(lambda x: f"CUS-{x}")

    rest_key = df["restaurant_lat"].round(3).astype(str) + "_" + df["restaurant_lon"].round(3).astype(str)
    rest_codes, _ = pd.factorize(rest_key)
    df["restaurant_id"] = pd.Series(rest_codes, index=df.index).map(lambda x: f"RST-{x:05d}")

    lat_bin = pd.cut(df["restaurant_lat"], bins=15, labels=False).fillna(0).astype(int)
    lon_bin = pd.cut(df["restaurant_lon"], bins=15, labels=False).fillna(0).astype(int)
    df["zone_id"] = df["city"].astype(str) + "-Z" + (lat_bin * 15 + lon_bin).astype(str).str.zfill(3)

    df["distance_km"] = haversine_km(
        df["restaurant_lat"],
        df["restaurant_lon"],
        df["drop_lat"],
        df["drop_lon"],
    )
    df["promised_eta_min"] = compute_promised_eta(
        df["distance_km"],
        df.get("city_type", pd.Series("Urban", index=df.index)),
    )

    raw_val = np.exp(rng.normal(loc=np.log(380.0), scale=0.55, size=n))
    df["order_value_inr"] = np.clip(raw_val, 80.0, 4500.0).astype(np.float32)

    df["delay_min"] = (df["actual_delivery_min"] - df["promised_eta_min"]).astype(np.int16)
    df["sla_breach"] = (df["delay_min"] > 10).astype(np.int8)

    if "is_festival" in df.columns:
        df["is_festival"] = df["is_festival"].astype(str).str.lower().isin(["yes", "true", "1"])
    else:
        df["is_festival"] = False

    if "multiple_deliveries" in df.columns:
        df["multiple_deliveries"] = pd.to_numeric(df["multiple_deliveries"], errors="coerce").fillna(0).astype(np.int8)
    else:
        df["multiple_deliveries"] = np.int8(0)

    return df


def build_restaurants_table(orders: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Generate the ``restaurants`` dimension table from unique restaurant IDs."""
    rng = np.random.default_rng(seed)
    unique_ids = orders["restaurant_id"].drop_duplicates().reset_index(drop=True)
    n = len(unique_ids)
    return pd.DataFrame(
        {
            "restaurant_id": unique_ids,
            "cuisine_primary": rng.choice(CUISINES, size=n),
            "avg_prep_time_min": rng.uniform(10.0, 28.0, size=n).astype(np.float32),
            "kitchen_capacity": rng.integers(3, 15, size=n, dtype=np.int16),
            "rating": np.clip(rng.normal(4.1, 0.4, size=n), 2.5, 5.0).astype(np.float32),
            "is_cloud_kitchen": rng.random(size=n) < 0.25,
        }
    )


def build_prep_logs_table(orders: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Generate the ``prep_logs`` table with Hinglish/English kitchen notes."""
    rng = np.random.default_rng(seed)
    n = len(orders)
    accepted_at = orders["order_placed_at"] + pd.to_timedelta(rng.uniform(0.5, 3.0, size=n), unit="m")
    food_ready_at = orders["picked_up_at"] - pd.to_timedelta(rng.uniform(1.0, 6.0, size=n), unit="m")

    missing_mask = rng.random(size=n) < 0.03
    food_ready_at = food_ready_at.mask(missing_mask)

    is_delayed = orders["delay_min"].to_numpy() > 10
    notes = np.where(
        is_delayed & (rng.random(size=n) < 0.7),
        rng.choice(KITCHEN_NOTES_DELAY, size=n),
        rng.choice(KITCHEN_NOTES_NORMAL, size=n),
    )

    return pd.DataFrame(
        {
            "order_id": orders["order_id"].values,
            "accepted_at": accepted_at.values,
            "food_ready_at": food_ready_at.values,
            "kitchen_note": notes,
        }
    )


def build_support_tickets_table(orders: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic ``support_tickets`` for delayed/stormy orders."""
    rng = np.random.default_rng(seed)
    delay = orders["delay_min"].to_numpy(dtype=np.float64)
    prob = 1.0 / (1.0 + np.exp(-(delay - 12.0) / 4.0))
    if "weather" in orders.columns:
        stormy = orders["weather"].astype(str).str.contains("Stormy", case=False, na=False).to_numpy()
        prob = np.where(stormy, np.minimum(prob * 1.6, 0.95), prob)

    ticket_mask = rng.random(size=len(orders)) < (prob * 0.35)
    sub = orders.loc[ticket_mask].copy()
    m = len(sub)
    if m == 0:
        return pd.DataFrame(
            columns=[
                "ticket_id", "order_id", "customer_id", "is_gold_member",
                "created_at", "message", "intent", "resolution", "credit_inr", "csat",
            ]
        )

    is_gold = rng.random(size=m) < 0.28
    intents = rng.choice(["late_delivery", "cold_food", "missing_item", "spillage"], size=m, p=[0.55, 0.25, 0.1, 0.1])
    messages = [
        rng.choice(TICKET_TEMPLATES_COLD if intent == "cold_food" else TICKET_TEMPLATES_DELAY).format(delay=max(5, int(d)))
        for intent, d in zip(intents, sub["delay_min"].to_numpy(), strict=False)
    ]
    credit = np.where(is_gold, rng.integers(50, 200, size=m), rng.integers(30, 120, size=m)).astype(np.float32)
    csat_raw = rng.integers(1, 6, size=m).astype(float)
    csat_raw[rng.random(size=m) < 0.4] = np.nan

    return pd.DataFrame(
        {
            "ticket_id": [f"TKT-{10000000 + i}" for i in range(m)],
            "order_id": sub["order_id"].values,
            "customer_id": sub["customer_id"].values,
            "is_gold_member": is_gold,
            "created_at": (sub["order_placed_at"] + pd.to_timedelta(sub["actual_delivery_min"] + 5, unit="m")).values,
            "message": messages,
            "intent": intents,
            "resolution": "credit",
            "credit_inr": credit,
            "csat": pd.array(csat_raw, dtype="Int8"),
        }
    )


def build_rider_pings_table(
    orders: pd.DataFrame,
    seed: int = 42,
    pings_per_order: int = 8,
) -> pd.DataFrame:
    """Generate vectorized ``rider_pings`` with GPS noise, gaps, and 1% jump outliers.

    Args:
        orders: Enriched orders DataFrame.
        seed: Random seed for reproducibility.
        pings_per_order: Number of base GPS pings per order before gap drops.

    Returns:
        DataFrame with ``order_id``, ``rider_id``, ``ping_ts``, ``lat``, ``lon``, ``speed_kmph``.
    """
    rng = np.random.default_rng(seed)
    n = len(orders)
    if n == 0:
        return pd.DataFrame(columns=["order_id", "rider_id", "ping_ts", "lat", "lon", "speed_kmph"])

    t_frac = np.linspace(0.0, 1.0, pings_per_order, dtype=np.float64)[None, :]  # (1, K)
    lat0 = orders["restaurant_lat"].to_numpy(dtype=np.float64)[:, None]
    lon0 = orders["restaurant_lon"].to_numpy(dtype=np.float64)[:, None]
    lat1 = orders["drop_lat"].to_numpy(dtype=np.float64)[:, None]
    lon1 = orders["drop_lon"].to_numpy(dtype=np.float64)[:, None]

    # Gaussian GPS noise (~15 m ≈ 0.000135 deg)
    lat = lat0 + (lat1 - lat0) * t_frac + rng.normal(0.0, 0.000135, size=(n, pings_per_order))
    lon = lon0 + (lon1 - lon0) * t_frac + rng.normal(0.0, 0.000135, size=(n, pings_per_order))

    # 1% jump outliers (>2 km ≈ 0.02 deg)
    outlier_mask = rng.random(size=(n, pings_per_order)) < 0.01
    lat = np.where(outlier_mask, lat + rng.choice([-0.025, 0.025], size=(n, pings_per_order)), lat)

    # Timestamps from picked_up_at to order_placed_at + actual_delivery_min
    start_ns = pd.to_datetime(orders["picked_up_at"]).astype("int64").to_numpy()[:, None]
    dur_ns = (orders["actual_delivery_min"].to_numpy(dtype=np.int64) * 60 * 1_000_000_000)[:, None]
    ping_ns = start_ns + (dur_ns * t_frac * 0.6).astype(np.int64)

    # Random drops (~10% of intermediate pings) to simulate 3-8 min low-network gaps
    keep_mask = rng.random(size=(n, pings_per_order)) >= 0.10
    keep_mask[:, 0] = True

    flat_keep = keep_mask.ravel()
    order_ids = np.repeat(orders["order_id"].to_numpy(), pings_per_order)[flat_keep]
    rider_ids = np.repeat(orders["rider_id"].to_numpy(), pings_per_order)[flat_keep]
    ping_ts = pd.to_datetime(ping_ns.ravel()[flat_keep])
    flat_lat = lat.ravel()[flat_keep].astype(np.float32)
    flat_lon = lon.ravel()[flat_keep].astype(np.float32)
    speed = np.clip(rng.normal(24.0, 7.0, size=len(order_ids)), 2.0, 80.0).astype(np.float32)

    return pd.DataFrame(
        {
            "order_id": order_ids,
            "rider_id": rider_ids,
            "ping_ts": ping_ts,
            "lat": flat_lat,
            "lon": flat_lon,
            "speed_kmph": speed,
        }
    )

