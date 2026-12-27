"""Temperature scaling, Expected Calibration Error, and cost-based threshold optimization."""

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling fitted on validation logits."""

    def __init__(self, initial_temp: float = 1.0) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * initial_temp)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by temperature T > 0."""
        return logits / self.temperature.clamp(min=1e-3)

    def fit(self, logits: npt.NDArray[np.float32], labels: npt.NDArray[np.float32]) -> float:
        """Fit temperature T on validation logits by minimizing NLL."""
        logits_t = torch.as_tensor(logits, dtype=torch.float32)
        labels_t = torch.as_tensor(labels, dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.05, max_iter=50)

        def closure() -> float:
            optimizer.zero_grad()
            loss: torch.Tensor = criterion(self.forward(logits_t), labels_t)
            loss.backward()  # type: ignore[no-untyped-call]
            return float(loss.item())

        optimizer.step(closure)  # type: ignore[no-untyped-call]
        return float(self.temperature.clamp(min=1e-3).item())


def compute_ece(
    probs: npt.NDArray[np.float64],
    labels: npt.NDArray[np.float64],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) using ``n_bins`` equal-width bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1] if i < n_bins - 1 else probs <= 1.0)
        if np.any(mask):
            acc = float(np.mean(labels[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def optimize_cost_threshold(
    probs: npt.NDArray[np.float64],
    labels: npt.NDArray[np.float64],
    c_reactive: float = 95.0,
    c_proactive: float = 35.0,
    c_false_alarm: float = 12.0,
) -> tuple[float, float]:
    """Find classification threshold minimizing business cost.

    Returns:
        Tuple of ``(best_threshold, min_cost_per_1000_orders)``.
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    best_tau = 0.5
    best_cost = float("inf")
    n = max(1, len(labels))

    for tau in thresholds:
        preds = (probs >= tau).astype(np.int64)
        tp = float(np.sum((preds == 1) & (labels == 1)))
        fp = float(np.sum((preds == 1) & (labels == 0)))
        fn = float(np.sum((preds == 0) & (labels == 1)))
        total_cost = (fn * c_reactive + fp * c_false_alarm + tp * c_proactive) * (1000.0 / n)
        if total_cost < best_cost:
            best_cost = total_cost
            best_tau = float(tau)

    return round(best_tau, 4), round(best_cost, 2)
