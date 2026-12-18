"""
VOLT — training loss

Paper: https://arxiv.org/abs/2612.10678

[UNSPECIFIED] The paper never states the pre-training or fine-tuning loss (§IV-A3 gives only the
optimizer, learning rate, epochs and batch size). It reports MAE, RMSE and R² (§IV-B1), all
point-forecast metrics, so VOLT is a deterministic point forecaster (§V lists probabilistic
forecasting as future work), which rules out quantile / likelihood losses.

Using: mean squared error between Ŷ (after inverse RevIN) and Y, on the dataset's
       max-normalised scale (§IV-A1 "normalized by their maximum values").
Alternatives:
  - MAE (L1): more robust to outliers; directly optimises the paper's MAE column.
  - Huber: a compromise between the two.
  - MSE in the RevIN-normalised space ((Y − μ)/σ vs the head output): weights every sample
    equally regardless of its scale; common in PatchTST-style code.
"""

import torch
import torch.nn.functional as F


def forecast_loss(y_hat: torch.Tensor, y: torch.Tensor, kind: str = "mse") -> torch.Tensor:
    """[UNSPECIFIED] point-forecast loss.

    EDUCATIONAL NOTE: MSE punishes a 0.2 error 4x more than a 0.1 error, so it chases peaks
    (e.g. midday PV, wind ramps); MAE punishes them equally and tends toward the median.

    Args:
        y_hat: forecast Ŷ (batch, H)
        y:     ground truth Y (batch, H)
        kind:  "mse" | "mae" | "huber"

    Returns:
        scalar loss (mean over batch and horizon)
    """
    if kind == "mse":
        return F.mse_loss(y_hat, y)  # mean over all batch·H elements
    if kind == "mae":
        return F.l1_loss(y_hat, y)
    if kind == "huber":
        return F.huber_loss(y_hat, y)  # [UNSPECIFIED] delta = 1.0 (PyTorch default)
    raise ValueError(f"unknown loss kind: {kind}")
