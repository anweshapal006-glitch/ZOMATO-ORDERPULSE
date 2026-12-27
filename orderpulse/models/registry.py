"""Versioned model registry for saving and loading OrderPulseNet artifacts."""

import json
import pickle
from pathlib import Path
from typing import Any

import torch

from orderpulse.models.dataset import FeaturePreprocessor
from orderpulse.models.network import OrderPulseNet


class ModelRegistry:
    """Save and load versioned model weights, preprocessors, metrics, and calibration."""

    def __init__(self, base_dir: Path = Path("artifacts/models")) -> None:
        self.base_dir = base_dir

    def save(
        self,
        version: str,
        model: OrderPulseNet,
        preprocessor: FeaturePreprocessor,
        model_config: dict[str, Any],
        metrics: dict[str, Any],
        calibration: dict[str, Any],
    ) -> Path:
        """Persist all artifacts for ``version`` under ``artifacts/models/{version}/``."""
        out_dir = self.base_dir / version
        out_dir.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), out_dir / "model.pt")
        with (out_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(model_config, f, indent=2)
        with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        with (out_dir / "calibration.json").open("w", encoding="utf-8") as f:
            json.dump(calibration, f, indent=2)
        with (out_dir / "encoders.pkl").open("wb") as f:
            pickle.dump(preprocessor, f)

        return out_dir

    def load(
        self,
        version: str,
        device: str = "cpu",
    ) -> tuple[OrderPulseNet, FeaturePreprocessor, dict[str, Any], dict[str, Any]]:
        """Load model, preprocessor, metrics, and calibration for ``version``."""
        in_dir = self.base_dir / version
        with (in_dir / "config.json").open("r", encoding="utf-8") as f:
            model_config = json.load(f)
        with (in_dir / "metrics.json").open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        with (in_dir / "calibration.json").open("r", encoding="utf-8") as f:
            calibration = json.load(f)
        with (in_dir / "encoders.pkl").open("rb") as f:
            preprocessor: FeaturePreprocessor = pickle.load(f)

        model = OrderPulseNet(**model_config)
        state = torch.load(in_dir / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        return model, preprocessor, metrics, calibration
