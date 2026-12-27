"""Reproducible training loop with early stopping, TensorBoard, calibration, and CLI."""

import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from orderpulse.config import settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.models.baselines import evaluate_predictions, train_and_evaluate_baselines
from orderpulse.models.calibration import (
    TemperatureScaler,
    compute_ece,
    optimize_cost_threshold,
)
from orderpulse.models.dataset import FeaturePreprocessor, OrderDataset, collate_orders
from orderpulse.models.network import OrderPulseNet
from orderpulse.models.registry import ModelRegistry

logger = get_logger(__name__)


def set_reproducible_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, val_loss: float) -> bool:
        """Return True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def train_orderpulse_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_text_embs: npt.NDArray[np.float32] | None = None,
    val_text_embs: npt.NDArray[np.float32] | None = None,
    test_text_embs: npt.NDArray[np.float32] | None = None,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    huber_delta: float = 5.0,
    lambda_reg: float = 1.0,
    lambda_cls: float = 5.0,
    patience: int = 5,
    seed: int = 42,
    version: str = "v1",
    registry_dir: Path | None = None,
    tensorboard_dir: Path | None = None,
) -> dict[str, Any]:
    """Train OrderPulseNet, calibrate on validation set, evaluate on test set, and save."""
    set_reproducible_seed(seed)
    device = torch.device("cpu")

    preprocessor = FeaturePreprocessor().fit(train_df)
    cats_tr, dense_tr = preprocessor.transform(train_df)
    cats_va, dense_va = preprocessor.transform(val_df)
    cats_te, dense_te = preprocessor.transform(test_df)

    def _zeros(n: int) -> npt.NDArray[np.float32]:
        return np.zeros((n, preprocessor.contract.text_emb_dim), dtype=np.float32)

    t_tr = train_text_embs if train_text_embs is not None else _zeros(len(train_df))
    t_va = val_text_embs if val_text_embs is not None else _zeros(len(val_df))
    t_te = test_text_embs if test_text_embs is not None else _zeros(len(test_df))

    y_reg_tr = train_df[preprocessor.contract.reg_target].to_numpy(dtype=np.float32)
    y_cls_tr = train_df[preprocessor.contract.cls_target].to_numpy(dtype=np.float32)
    y_reg_va = val_df[preprocessor.contract.reg_target].to_numpy(dtype=np.float32)
    y_cls_va = val_df[preprocessor.contract.cls_target].to_numpy(dtype=np.float32)
    y_reg_te = test_df[preprocessor.contract.reg_target].to_numpy(dtype=np.float32)
    y_cls_te = test_df[preprocessor.contract.cls_target].to_numpy(dtype=np.float32)

    ds_tr = OrderDataset(cats_tr, dense_tr, t_tr, y_reg_tr, y_cls_tr)
    ds_va = OrderDataset(cats_va, dense_va, t_va, y_reg_va, y_cls_va)
    ds_te = OrderDataset(cats_te, dense_te, t_te, y_reg_te, y_cls_te)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, collate_fn=collate_orders, drop_last=len(ds_tr) > batch_size)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, collate_fn=collate_orders)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, collate_fn=collate_orders)

    model_config: dict[str, Any] = {
        "vocab_sizes": preprocessor.vocab_sizes(),
        "num_dense": dense_tr.shape[1],
        "text_emb_dim": preprocessor.contract.text_emb_dim,
    }
    model = OrderPulseNet(**model_config).to(device)

    n_pos = max(1.0, float(np.sum(y_cls_tr == 1)))
    n_neg = max(1.0, float(np.sum(y_cls_tr == 0)))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    huber_fn = nn.HuberLoss(delta=huber_delta)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    early_stopper = EarlyStopping(patience=patience)

    writer = SummaryWriter(log_dir=str(tensorboard_dir or Path("runs") / version))
    best_state: dict[str, torch.Tensor] | None = None
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in dl_tr:
            optimizer.zero_grad()
            cats_b = {k: v.to(device) for k, v in batch["cats"].items()}
            dense_b = batch["dense"].to(device)
            text_b = batch["text_emb"].to(device)
            reg_pred, cls_logit = model(cats_b, dense_b, text_b)
            loss_reg = huber_fn(reg_pred, batch["delay_min"].to(device))
            loss_cls = bce_fn(cls_logit, batch["sla_breach"].to(device))
            loss = lambda_reg * loss_reg + lambda_cls * loss_cls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss += float(loss.item())

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for batch in dl_va:
                cats_b = {k: v.to(device) for k, v in batch["cats"].items()}
                reg_pred, cls_logit = model(cats_b, batch["dense"].to(device), batch["text_emb"].to(device))
                loss_reg = huber_fn(reg_pred, batch["delay_min"].to(device))
                loss_cls = bce_fn(cls_logit, batch["sla_breach"].to(device))
                va_loss += float((lambda_reg * loss_reg + lambda_cls * loss_cls).item())

        va_loss /= max(1, len(dl_va))
        scheduler.step(va_loss)
        writer.add_scalar("loss/train", tr_loss / max(1, len(dl_tr)), epoch)
        writer.add_scalar("loss/val", va_loss, epoch)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if early_stopper.step(va_loss):
            break

    writer.close()
    if best_state is not None:
        model.load_state_dict(best_state)

    # Validation calibration & threshold optimization
    val_logits = _collect_outputs(model, dl_va, device)[1]
    scaler_temp = TemperatureScaler()
    temp = scaler_temp.fit(val_logits, y_cls_va)
    val_probs = 1.0 / (1.0 + np.exp(-val_logits / temp))
    best_tau, min_cost = optimize_cost_threshold(val_probs.astype(np.float64), y_cls_va.astype(np.float64))

    # Test evaluation
    te_delay, te_logits = _collect_outputs(model, dl_te, device)
    te_probs = 1.0 / (1.0 + np.exp(-te_logits / temp))
    nn_metrics = evaluate_predictions(
        y_reg_te.astype(np.float64),
        te_delay.astype(np.float64),
        y_cls_te.astype(np.int64),
        te_probs.astype(np.float64),
        threshold=best_tau,
    )
    nn_metrics["ece"] = compute_ece(te_probs.astype(np.float64), y_cls_te.astype(np.float64))

    baselines = train_and_evaluate_baselines(
        dense_tr, y_reg_tr, y_cls_tr.astype(np.int64),
        dense_te, y_reg_te, y_cls_te.astype(np.int64),
        seed=seed,
    )

    calibration = {"temperature": temp, "threshold": best_tau, "val_cost_per_1000": min_cost}
    metrics = {"orderpulse_net": nn_metrics, "baselines": baselines}

    registry = ModelRegistry(base_dir=registry_dir or (settings.artifacts_dir / "models"))
    saved_path = registry.save(version, model, preprocessor, model_config, metrics, calibration)
    logger.info("model_trained_and_saved", version=version, path=str(saved_path), mae=round(nn_metrics["mae"], 3))
    return {"saved_path": str(saved_path), "metrics": metrics, "calibration": calibration}


def _collect_outputs(
    model: OrderPulseNet,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    model.eval()
    delays: list[npt.NDArray[np.float32]] = []
    logits: list[npt.NDArray[np.float32]] = []
    with torch.no_grad():
        for batch in loader:
            cats_b = {k: v.to(device) for k, v in batch["cats"].items()}
            d_pred, c_logit = model(cats_b, batch["dense"].to(device), batch["text_emb"].to(device))
            delays.append(d_pred.cpu().numpy())
            logits.append(c_logit.cpu().numpy())
    return np.concatenate(delays), np.concatenate(logits)


def main() -> None:
    """CLI entry point for ``make train``."""
    configure_logging()
    proc_dir = settings.data_processed_dir
    required = [proc_dir / "train.parquet", proc_dir / "val.parquet", proc_dir / "test.parquet"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print(
            f"ERROR: Missing processed datasets: {missing}.\nRun `python -m orderpulse.features.pipeline` first.",
            file=sys.stderr,
        )
        sys.exit(1)

    train_df = pd.read_parquet(proc_dir / "train.parquet")
    val_df = pd.read_parquet(proc_dir / "val.parquet")
    test_df = pd.read_parquet(proc_dir / "test.parquet")
    result = train_orderpulse_model(train_df, val_df, test_df, seed=settings.random_seed, version=settings.model_version)
    print("Training Complete:", result["metrics"]["orderpulse_net"])


if __name__ == "__main__":
    main()
