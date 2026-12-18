"""
VOLT — evaluation metrics (§IV-B1: "mean absolute error (MAE), root mean square error (RMSE),
and coefficient of determination (R²)").

Paper: https://arxiv.org/abs/2612.10678

These are metric functions only: no data or model loading.

[PARTIALLY_SPECIFIED] Scale: Tables III-VI report values like MAE = 0.0137, which only makes
sense on the max-normalised scale of §IV-A1 ("normalized by their maximum values"). Compute
metrics on series divided by their maximum.
[UNSPECIFIED] Aggregation: the paper does not say whether metrics are pooled over all forecast
points of all files of a data type, or averaged per file / per window. Using: pooled over every
forecast point passed in. R² in particular differs between the two.
[UNSPECIFIED] Evaluation windows: Fig. 3 uses "one-week rolling day-ahead forecasting"; the
stride of the windows behind Tables III-VI is not stated (day-ahead → stride H = 96 is a guess).
"""

import torch


def mae(y_hat: torch.Tensor, y: torch.Tensor) -> float:
    """MAE = mean |ŷ − y| over all elements."""
    return (y_hat - y).abs().mean().item()


def rmse(y_hat: torch.Tensor, y: torch.Tensor) -> float:
    """RMSE = sqrt(mean (ŷ − y)²) over all elements."""
    return (y_hat - y).pow(2).mean().sqrt().item()


def r2(y_hat: torch.Tensor, y: torch.Tensor) -> float:
    """R² = 1 − SS_res / SS_tot, pooled over all elements.

    EDUCATIONAL NOTE: R² = 1 is perfect; R² = 0 means "no better than predicting the mean of y";
    it can be negative. Moirai 1.0 gets 0.0428 on PV in Table III — barely better than the mean.
    """
    ss_res = (y - y_hat).pow(2).sum()
    ss_tot = (y - y.mean()).pow(2).sum()
    return (1.0 - ss_res / ss_tot).item()


def evaluate_forecasts(y_hat: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """All three metrics of Tables III-VI. y_hat, y: (n_windows, H) on the max-normalised scale."""
    return {"MAE": mae(y_hat, y), "RMSE": rmse(y_hat, y), "R2": r2(y_hat, y)}
