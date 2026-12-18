"""
VOLT — minimal training example

Paper: https://arxiv.org/abs/2612.10678

This is NOT a full pre-training pipeline. VOLT is an architecture paper (§III); this script only
shows the optimizer set-up of §IV-A3 and one forward/backward/update step on random data.

What the paper's actual pre-training needs (§IV-A):
  - the 432-file, 81.6M-step corpus of §IV-A1 (not released; see src/data.py)
  - T = 864, H = 96 at 15-min resolution; AdamW, lr 6e-5, 10 epochs, batch size 2048, one A100
  - an unstated loss (we use MSE, see src/loss.py)
Fine-tuning (§IV-C1): same procedure for 5 epochs on a downstream training set (lr not stated).

Run from the project root:  python -m src.train
"""

import torch
import yaml

from src.loss import forecast_loss
from src.model import VOLT, ModelConfig


def build_optimizer(model: torch.nn.Module, train_cfg: dict) -> torch.optim.Optimizer:
    """§IV-A3 — "The model is optimized using AdamW with an initial learning rate of 6×10^-5".

    [UNSPECIFIED] betas, eps and weight decay (PyTorch defaults in configs/base.yaml), and whether
    weight decay skips biases / LayerNorm (here: applied to all parameters).
    [UNSPECIFIED] LR schedule: "initial learning rate" suggests the rate changes, but no schedule
    is given. We keep it constant.
    """
    return torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        betas=tuple(train_cfg["betas"]),
        eps=train_cfg["eps"],
        weight_decay=train_cfg["weight_decay"],
    )


def train_step(
    model: VOLT, optimizer: torch.optim.Optimizer, batch: dict[str, torch.Tensor], loss_kind: str
) -> float:
    """One step: Ŷ = F_θ(X, Z) (Eq. 1) -> loss -> backward -> AdamW update."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    y_hat = model(batch["x"], batch["z"])  # (batch, H)
    loss = forecast_loss(y_hat, batch["y"], loss_kind)
    loss.backward()
    optimizer.step()
    return loss.item()


def main(config_path: str = "configs/base.yaml") -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(cfg["training"]["seed"])

    model = VOLT(ModelConfig(**cfg["model"]))
    optimizer = build_optimizer(model, cfg["training"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"VOLT parameters: {n_params / 1e6:.1f}M (paper, Table VII: 97M)")

    # Random stand-in batch. Real training: DataLoader(WindowDataset(...), batch_size=2048).
    batch_size, t_len, h_len, n_cov = 4, cfg["data"]["lookback"], cfg["data"]["horizon"], 5
    batch = {
        "x": torch.rand(batch_size, t_len),  # (batch, T)
        "z": torch.rand(batch_size, t_len + h_len, n_cov),  # (batch, T+H, C)
        "y": torch.rand(batch_size, h_len),  # (batch, H)
    }
    loss = train_step(model, optimizer, batch, cfg["training"]["loss"])
    print(f"one training step on random data: loss = {loss:.4f}")


if __name__ == "__main__":
    main()
