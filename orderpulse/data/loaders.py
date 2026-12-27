"""Typed raw data loaders and chunked generators."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from orderpulse.core.logging import get_logger

logger = get_logger(__name__)

NULL_LIKE_STRINGS: tuple[str, ...] = ("NaN", "NaN ", "nan", "NULL", "null", "None", "", " ")


class RawDatasetNotFoundError(FileNotFoundError):
    """Raised when the required raw Kaggle dataset CSV is missing."""


def normalize_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from string columns and replace null-like strings with pd.NA.

    Args:
        df: Input DataFrame.

    Returns:
        Cleaned DataFrame with normalized string columns.
    """
    out = df.copy()
    obj_cols = out.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        stripped = out[col].astype("string").str.strip()
        out[col] = stripped.replace(list(NULL_LIKE_STRINGS), pd.NA)
    return out


def optimize_memory(df: pd.DataFrame, categorical_threshold: int = 5000) -> pd.DataFrame:
    """Downcast numeric columns and convert low-cardinality strings to category.

    Args:
        df: Input DataFrame.
        categorical_threshold: Max unique values to convert string/object to category.

    Returns:
        Memory-optimized DataFrame.
    """
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], downcast="float").astype("float32")
        elif pd.api.types.is_integer_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], downcast="integer")
        elif pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            n_unique = out[col].nunique(dropna=True)
            if 0 < n_unique <= categorical_threshold:
                out[col] = out[col].astype("category")
    return out


def load_raw_orders(path: Path) -> pd.DataFrame:
    """Load the raw Kaggle food delivery dataset CSV.

    Args:
        path: Path to ``orders_base.csv``.

    Returns:
        Cleaned raw DataFrame.

    Raises:
        RawDatasetNotFoundError: If ``path`` does not exist.
    """
    if not path.exists():
        raise RawDatasetNotFoundError(
            f"Raw dataset not found at '{path}'.\n"
            "Download the Kaggle Food Delivery Dataset from:\n"
            "  https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset\n"
            f"and save it as '{path}'."
        )

    logger.info("loading_raw_orders", path=str(path))
    df = pd.read_csv(path, na_values=list(NULL_LIKE_STRINGS), keep_default_na=True)
    df.columns = [str(c).strip() for c in df.columns]
    df = normalize_string_columns(df)
    logger.info("raw_orders_loaded", rows=len(df), cols=len(df.columns))
    return df


def iter_ping_chunks(path: Path, chunksize: int = 50_000) -> Iterator[pd.DataFrame]:
    """Stream rider ping records in chunks from a Parquet or CSV file.

    Args:
        path: Path to rider pings file.
        chunksize: Number of rows per yielded chunk.

    Yields:
        DataFrame chunks of rider pings.
    """
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        for start in range(0, len(df), chunksize):
            yield df.iloc[start : start + chunksize]
    else:
        yield from pd.read_csv(path, chunksize=chunksize)
