"""Feature contract, preprocessing, PyTorch Dataset, and collate function."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

CATEGORICAL_COLS: tuple[str, ...] = (
    "restaurant_id",
    "zone_id",
    "rider_id",
    "city",
    "weather",
    "traffic_density",
    "vehicle_type",
)

DENSE_COLS: tuple[str, ...] = (
    "distance_km",
    "promised_eta_min",
    "order_value_inr",
    "multiple_deliveries",
    "is_festival",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "meal_slot",
    "is_match_window",
    "hour_sin",
    "hour_cos",
    "kitchen_load_30m",
    "zone_density_60m",
    "refund_count_30d",
    "rider_speed_kmph",
)


@dataclass(frozen=True)
class FeatureContract:
    """Authoritative feature and target contract between Phase 1 and Phase 2."""

    categorical_cols: tuple[str, ...] = CATEGORICAL_COLS
    dense_cols: tuple[str, ...] = DENSE_COLS
    text_col: str = "kitchen_note"
    text_emb_dim: int = 384
    reg_target: str = "delay_min"
    cls_target: str = "sla_breach"


@dataclass
class FeaturePreprocessor:
    """Training-only encoder and scaler with index 0 reserved for unknown categories."""

    contract: FeatureContract = field(default_factory=FeatureContract)
    vocab_maps: dict[str, dict[str, int]] = field(default_factory=dict)
    scaler: StandardScaler = field(default_factory=StandardScaler)
    dense_medians: dict[str, float] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "FeaturePreprocessor":
        """Fit categorical vocabularies and numerical scaler on training data only."""
        for col in self.contract.categorical_cols:
            if col in df.columns:
                uniques = sorted(df[col].dropna().astype(str).unique().tolist())
                self.vocab_maps[col] = {val: idx + 1 for idx, val in enumerate(uniques)}
            else:
                self.vocab_maps[col] = {}

        dense_df = self._extract_dense_df(df)
        for col in dense_df.columns:
            med = float(dense_df[col].median()) if not dense_df[col].dropna().empty else 0.0
            self.dense_medians[col] = med
            dense_df[col] = dense_df[col].fillna(med)
        self.scaler.fit(dense_df.to_numpy(dtype=np.float32))
        return self

    def transform(
        self,
        df: pd.DataFrame,
    ) -> tuple[dict[str, npt.NDArray[np.int64]], npt.NDArray[np.float32]]:
        """Transform DataFrame into encoded categoricals and standardized dense array."""
        cats: dict[str, npt.NDArray[np.int64]] = {}
        for col in self.contract.categorical_cols:
            mapping = self.vocab_maps.get(col, {})
            if col in df.columns:
                encoded = df[col].astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64)
            else:
                encoded = np.zeros(len(df), dtype=np.int64)
            cats[col] = encoded

        dense_df = self._extract_dense_df(df)
        for col in dense_df.columns:
            dense_df[col] = dense_df[col].fillna(self.dense_medians.get(col, 0.0))
        dense_arr = np.asarray(
            self.scaler.transform(dense_df.to_numpy(dtype=np.float32)),
            dtype=np.float32,
        )
        return cats, dense_arr

    def vocab_sizes(self) -> dict[str, int]:
        """Return vocabulary size (including index 0 for unknown) per categorical column."""
        return {col: len(mapping) + 1 for col, mapping in self.vocab_maps.items()}

    def _extract_dense_df(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in self.contract.dense_cols:
            if col in df.columns:
                out[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
            else:
                out[col] = np.float32(0.0)
        return out


class OrderDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset returning categorical, dense, text embedding, and target tensors."""

    def __init__(
        self,
        cats: dict[str, npt.NDArray[np.int64]],
        dense: npt.NDArray[np.float32],
        text_embs: npt.NDArray[np.float32],
        delay_min: npt.NDArray[np.float32] | None = None,
        sla_breach: npt.NDArray[np.float32] | None = None,
    ) -> None:
        self.cats = {k: torch.as_tensor(v, dtype=torch.long) for k, v in cats.items()}
        self.dense = torch.as_tensor(dense, dtype=torch.float32)
        self.text_embs = torch.as_tensor(text_embs, dtype=torch.float32)
        self.delay_min = (
            torch.as_tensor(delay_min, dtype=torch.float32) if delay_min is not None else None
        )
        self.sla_breach = (
            torch.as_tensor(sla_breach, dtype=torch.float32) if sla_breach is not None else None
        )
        self._len = len(dense)

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "cats": {k: v[idx] for k, v in self.cats.items()},
            "dense": self.dense[idx],
            "text_emb": self.text_embs[idx],
        }
        if self.delay_min is not None:
            item["delay_min"] = self.delay_min[idx]
        if self.sla_breach is not None:
            item["sla_breach"] = self.sla_breach[idx]
        return item


def collate_orders(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Custom collate function for OrderDataset batches."""
    cat_keys = batch[0]["cats"].keys()
    cats = {k: torch.stack([b["cats"][k] for b in batch]) for k in cat_keys}
    out: dict[str, Any] = {
        "cats": cats,
        "dense": torch.stack([b["dense"] for b in batch]),
        "text_emb": torch.stack([b["text_emb"] for b in batch]),
    }
    if "delay_min" in batch[0]:
        out["delay_min"] = torch.stack([b["delay_min"] for b in batch])
    if "sla_breach" in batch[0]:
        out["sla_breach"] = torch.stack([b["sla_breach"] for b in batch])
    return out
