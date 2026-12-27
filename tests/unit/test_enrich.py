"""Unit tests for data enrichment and midnight rollover."""

import pandas as pd

from orderpulse.data.enrich import compute_promised_eta, enrich_orders_table, fix_midnight_rollover


def test_fix_midnight_rollover() -> None:
    placed = pd.Series(pd.to_datetime(["2026-04-10 23:52:00", "2026-04-10 12:00:00"]))
    picked = pd.Series(pd.to_datetime(["2026-04-10 00:05:00", "2026-04-10 12:15:00"]))
    fixed = fix_midnight_rollover(placed, picked)
    assert fixed.iloc[0] == pd.Timestamp("2026-04-11 00:05:00")
    assert fixed.iloc[1] == pd.Timestamp("2026-04-10 12:15:00")


def test_compute_promised_eta_clipped() -> None:
    eta = compute_promised_eta(pd.Series([1.0, 30.0]), pd.Series(["Metropolitan", "Semi-Urban"]))
    assert eta.iloc[0] == 21
    assert eta.iloc[1] == 55


def test_enrich_orders_table_synthetic() -> None:
    raw = pd.DataFrame(
        {
            "Delivery_person_ID": ["BLRRES01DEL01", "MUMRES02DEL02"],
            "Restaurant_latitude": [12.97, 19.07],
            "Restaurant_longitude": [77.59, 72.87],
            "Delivery_location_latitude": [12.99, 19.09],
            "Delivery_location_longitude": [77.61, 72.89],
            "Order_Date": ["2022-03-01", "2022-03-01"],
            "Time_Orderd": ["19:00:00", "20:00:00"],
            "Time_Order_picked": ["19:15:00", "20:10:00"],
            "Weatherconditions": ["conditions Sunny", "conditions Stormy"],
            "City": ["Metropolitian", "Urban"],
            "Time_taken(min)": ["(min) 25", "(min) 45"],
        }
    )
    enriched = enrich_orders_table(raw, seed=42)
    assert "order_id" in enriched.columns
    assert "delay_min" in enriched.columns
    assert "sla_breach" in enriched.columns
    assert enriched["city_type"].iloc[0] == "Metropolitan"
