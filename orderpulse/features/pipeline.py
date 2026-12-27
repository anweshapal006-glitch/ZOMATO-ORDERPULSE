"""End-to-end feature pipeline with chronological splitting and CLI entry point."""

import sys
from pathlib import Path

import pandas as pd

from orderpulse.config import settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.data.enrich import (
    build_prep_logs_table,
    build_restaurants_table,
    build_rider_pings_table,
    build_support_tickets_table,
    enrich_orders_table,
)
from orderpulse.data.loaders import RawDatasetNotFoundError, load_raw_orders, optimize_memory
from orderpulse.data.validation import repair_india_coordinates, validate_orders
from orderpulse.features.rolling import add_rolling_features
from orderpulse.features.temporal import add_temporal_features

logger = get_logger(__name__)


def chronological_split(
    df: pd.DataFrame,
    ts_col: str = "order_placed_at",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame chronologically into train (70%), val (15%), and test (15%).

    Args:
        df: Input DataFrame.
        ts_col: Timestamp column to sort by.
        train_frac: Fraction of rows for training.
        val_frac: Fraction of rows for validation.

    Returns:
        Tuple of ``(train_df, val_df, test_df)``.
    """
    sorted_df = df.sort_values(ts_col).reset_index(drop=True)
    n = len(sorted_df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return (
        sorted_df.iloc[:train_end].copy(),
        sorted_df.iloc[train_end:val_end].copy(),
        sorted_df.iloc[val_end:].copy(),
    )


def run_feature_pipeline(
    raw_path: Path | None = None,
    output_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, int]:
    """Run the full Phase 1 data engineering and feature pipeline.

    Args:
        raw_path: Path to ``orders_base.csv``. Defaults to ``settings.data_raw_path``.
        output_dir: Directory to write Parquet outputs. Defaults to ``settings.data_processed_dir``.
        seed: Random seed.

    Returns:
        Summary dictionary with row counts.
    """
    raw_path = raw_path or settings.data_raw_path
    output_dir = output_dir or settings.data_processed_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_orders(raw_path)
    orders = enrich_orders_table(raw_df, seed=seed)
    orders = repair_india_coordinates(orders)
    orders = validate_orders(orders)

    restaurants = build_restaurants_table(orders, seed=seed)
    prep_logs = build_prep_logs_table(orders, seed=seed)
    tickets = build_support_tickets_table(orders, seed=seed)
    rider_pings = build_rider_pings_table(orders, seed=seed)

    features = add_temporal_features(orders)
    features = add_rolling_features(features, tickets=tickets, rider_pings=rider_pings)
    features = features.merge(
        prep_logs[["order_id", "kitchen_note"]],
        on="order_id",
        how="left",
    )

    mem_before = features.memory_usage(deep=True).sum()
    features = optimize_memory(features)
    mem_after = features.memory_usage(deep=True).sum()
    logger.info(
        "memory_optimized",
        before_mb=round(mem_before / 1e6, 2),
        after_mb=round(mem_after / 1e6, 2),
    )

    train_df, val_df, test_df = chronological_split(features)

    features.to_parquet(output_dir / "features.parquet", index=False)
    train_df.to_parquet(output_dir / "train.parquet", index=False)
    val_df.to_parquet(output_dir / "val.parquet", index=False)
    test_df.to_parquet(output_dir / "test.parquet", index=False)
    restaurants.to_parquet(output_dir / "restaurants.parquet", index=False)
    prep_logs.to_parquet(output_dir / "prep_logs.parquet", index=False)
    tickets.to_parquet(output_dir / "tickets.parquet", index=False)
    rider_pings.to_parquet(output_dir / "rider_pings.parquet", index=False)

    return {
        "total_orders": len(features),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "restaurants": len(restaurants),
        "tickets": len(tickets),
    }


def main() -> None:
    """CLI entry point for ``make data``."""
    configure_logging()
    try:
        summary = run_feature_pipeline(seed=settings.random_seed)
        print("OrderPulse Phase 1 Data Pipeline Complete:")
        for k, v in summary.items():
            print(f"  {k}: {v}")
    except RawDatasetNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
