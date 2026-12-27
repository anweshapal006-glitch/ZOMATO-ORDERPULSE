"""Unit tests for Phase 2: Dataset, OrderPulseNet, calibration, registry, and trainer."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from orderpulse.models.calibration import TemperatureScaler, compute_ece, optimize_cost_threshold
from orderpulse.models.dataset import FeaturePreprocessor, OrderDataset, collate_orders
from orderpulse.models.network import OrderPulseNet
from orderpulse.models.registry import ModelRegistry
from orderpulse.models.trainer import train_orderpulse_model


def _make_synthetic_df(n: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "restaurant_id": rng.choice(["R1", "R2", "R3"], size=n),
            "zone_id": rng.choice(["Z1", "Z2"], size=n),
            "rider_id": rng.choice(["RD1", "RD2", "RD3"], size=n),
            "city": rng.choice(["BLR", "MUM"], size=n),
            "weather": rng.choice(["Sunny", "Stormy"], size=n),
            "traffic_density": rng.choice(["Low", "Jam"], size=n),
            "vehicle_type": rng.choice(["motorcycle", "scooter"], size=n),
            "distance_km": rng.uniform(1.0, 10.0, size=n).astype(np.float32),
            "promised_eta_min": rng.integers(20, 45, size=n),
            "order_value_inr": rng.uniform(150.0, 900.0, size=n).astype(np.float32),
            "multiple_deliveries": rng.integers(0, 2, size=n),
            "is_festival": rng.integers(0, 2, size=n),
            "hour_of_day": rng.integers(0, 24, size=n),
            "day_of_week": rng.integers(0, 7, size=n),
            "is_weekend": rng.integers(0, 2, size=n),
            "meal_slot": rng.integers(0, 5, size=n),
            "is_match_window": rng.integers(0, 2, size=n),
            "hour_sin": rng.uniform(-1.0, 1.0, size=n).astype(np.float32),
            "hour_cos": rng.uniform(-1.0, 1.0, size=n).astype(np.float32),
            "kitchen_load_30m": rng.uniform(0.0, 5.0, size=n).astype(np.float32),
            "zone_density_60m": rng.uniform(0.0, 10.0, size=n).astype(np.float32),
            "refund_count_30d": rng.uniform(0.0, 2.0, size=n).astype(np.float32),
            "rider_speed_kmph": rng.uniform(10.0, 40.0, size=n).astype(np.float32),
            "delay_min": rng.normal(5.0, 8.0, size=n).astype(np.float32),
            "sla_breach": rng.integers(0, 2, size=n).astype(np.int64),
        }
    )


def test_unknown_categorical_ids_map_to_zero() -> None:
    train_df = _make_synthetic_df(20, seed=1)
    prep = FeaturePreprocessor().fit(train_df)
    unseen_df = train_df.iloc[:2].copy()
    unseen_df["restaurant_id"] = "R_UNKNOWN"
    cats, dense = prep.transform(unseen_df)
    assert np.all(cats["restaurant_id"] == 0)
    assert dense.shape == (2, len(prep.contract.dense_cols))


def test_dataset_and_network_forward_shapes() -> None:
    df = _make_synthetic_df(16, seed=2)
    prep = FeaturePreprocessor().fit(df)
    cats, dense = prep.transform(df)
    text_embs = np.zeros((16, 384), dtype=np.float32)
    ds = OrderDataset(cats, dense, text_embs, df["delay_min"].to_numpy(np.float32), df["sla_breach"].to_numpy(np.float32))
    batch = collate_orders([ds[i] for i in range(4)])

    net = OrderPulseNet(vocab_sizes=prep.vocab_sizes(), num_dense=dense.shape[1])
    delay_pred, breach_logit = net(batch["cats"], batch["dense"], batch["text_emb"])
    assert delay_pred.shape == (4,)
    assert breach_logit.shape == (4,)


def test_calibration_and_cost_threshold() -> None:
    rng = np.random.default_rng(42)
    logits = rng.normal(0.0, 2.0, size=100).astype(np.float32)
    labels = (logits > 0.0).astype(np.float32)
    scaler = TemperatureScaler()
    temp = scaler.fit(logits, labels)
    assert temp > 0.0
    probs = 1.0 / (1.0 + np.exp(-logits / temp))
    ece = compute_ece(probs.astype(np.float64), labels.astype(np.float64))
    assert 0.0 <= ece <= 1.0
    tau, cost = optimize_cost_threshold(probs.astype(np.float64), labels.astype(np.float64))
    assert 0.05 <= tau <= 0.95
    assert cost >= 0.0


def test_train_and_registry_reload_consistency(tmp_path: Path) -> None:
    train_df = _make_synthetic_df(40, seed=10)
    val_df = _make_synthetic_df(20, seed=11)
    test_df = _make_synthetic_df(20, seed=12)

    res = train_orderpulse_model(
        train_df,
        val_df,
        test_df,
        epochs=2,
        batch_size=16,
        registry_dir=tmp_path / "models",
        tensorboard_dir=tmp_path / "runs",
        version="v_test",
    )
    assert (tmp_path / "models" / "v_test" / "model.pt").exists()
    assert "orderpulse_net" in res["metrics"]

    registry = ModelRegistry(base_dir=tmp_path / "models")
    model, prep, _, _ = registry.load("v_test")
    cats, dense = prep.transform(test_df.iloc[:4])
    cats_t = {k: torch.as_tensor(v, dtype=torch.long) for k, v in cats.items()}
    with torch.no_grad():
        d1, c1 = model(cats_t, torch.as_tensor(dense), torch.zeros((4, 384)))
        d2, c2 = model(cats_t, torch.as_tensor(dense), torch.zeros((4, 384)))
    assert torch.allclose(d1, d2)
    assert torch.allclose(c1, c2)
