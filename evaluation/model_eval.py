"""Model evaluation script: MAE, RMSE, R2, Precision, Recall, F1, ROC-AUC, ECE."""

import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, roc_auc_score
from torch.utils.data import DataLoader

from orderpulse.config import settings
from orderpulse.models.baselines import evaluate_predictions
from orderpulse.models.calibration import compute_ece
from orderpulse.models.dataset import OrderDataset, collate_orders
from orderpulse.models.registry import ModelRegistry


def main() -> None:
    """Evaluate the registered OrderPulseNet model on ``data/processed/test.parquet``."""
    test_path = settings.data_processed_dir / "test.parquet"
    if not test_path.exists():
        print(f"ERROR: Missing '{test_path}'. Run `make data` and `make train` first.", file=sys.stderr)
        sys.exit(1)

    registry = ModelRegistry(base_dir=settings.artifacts_dir / "models")
    model, prep, _, cal = registry.load(settings.model_version, device="cpu")
    test_df = pd.read_parquet(test_path)

    cats, dense = prep.transform(test_df)
    text_embs = np.zeros((len(test_df), prep.contract.text_emb_dim), dtype=np.float32)
    y_reg = test_df[prep.contract.reg_target].to_numpy(dtype=np.float32)
    y_cls = test_df[prep.contract.cls_target].to_numpy(dtype=np.float32)

    ds = OrderDataset(cats, dense, text_embs, y_reg, y_cls)
    dl = DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate_orders)

    delays, logits = [], []
    with torch.no_grad():
        for b in dl:
            d, logit = model(b["cats"], b["dense"], b["text_emb"])
            delays.append(d.numpy())
            logits.append(logit.numpy())

    y_delay_pred = np.concatenate(delays).astype(np.float64)
    y_logit = np.concatenate(logits).astype(np.float64)
    temp = float(cal.get("temperature", 1.0))
    tau = float(cal.get("threshold", 0.5))
    probs = 1.0 / (1.0 + np.exp(-y_logit / max(temp, 1e-3)))

    metrics = evaluate_predictions(y_reg.astype(np.float64), y_delay_pred, y_cls.astype(np.int64), probs, threshold=tau)
    metrics["r2"] = float(r2_score(y_reg, y_delay_pred))
    metrics["roc_auc"] = float(roc_auc_score(y_cls, probs)) if len(np.unique(y_cls)) > 1 else 0.0
    metrics["ece"] = compute_ece(probs, y_cls.astype(np.float64))

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
