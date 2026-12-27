"""Unit tests for raw data loaders and memory optimization."""

from pathlib import Path

import pandas as pd
import pytest

from orderpulse.data.loaders import (
    RawDatasetNotFoundError,
    load_raw_orders,
    normalize_string_columns,
    optimize_memory,
)


def test_missing_raw_csv_raises_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(RawDatasetNotFoundError, match="kaggle.com"):
        load_raw_orders(tmp_path / "missing.csv")


def test_normalize_string_columns_and_memory() -> None:
    df = pd.DataFrame(
        {
            "city": [" Bengaluru ", "NaN ", "Mumbai"],
            "val": [1.0, 2.0, 3.0],
        }
    )
    cleaned = normalize_string_columns(df)
    assert pd.isna(cleaned.loc[1, "city"])
    assert cleaned.loc[0, "city"] == "Bengaluru"

    opt = optimize_memory(cleaned)
    assert str(opt["val"].dtype) == "float32"
