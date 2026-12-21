# VOLT: A Foundation Model for Universal Time-Series Forecasting of Power Systems

Implementation of [VOLT: A Foundation Model for Universal Time-Series Forecasting of Power Systems](https://arxiv.org/abs/2612.10678) (Yanshuo Ge, Yanzhen Zhou, Qinglai Guo, 2026). Generated in **educational** mode, with PyTorch.

## What this implements

VOLT forecasts load, PV generation and wind power zero-shot from a target's history plus meteorological covariates that also cover the forecast horizon (weather forecasts). It accepts any input/output length, number of covariates and temporal resolution. This repository implements the full architecture of §III / Fig. 2:

| Component | Paper | File / class |
|---|---|---|
| Reversible instance normalisation | §III-A, Eq. 2 | `RevIN` |
| Covariate mixer: time-weighted maximum correntropy, solved by IRLS | §III-B, Eq. 3–5 | `CovariateMixer` |
| Resampling-based patch tokenizer | §III-C | `ResamplingTokenizer` |
| Shared encoder with top-2-of-12 MoE FFN | §III-D, Eq. 6–10 | `Encoder`, `MoEFFN` |
| Covariate decoder (cross-attention along variables) | §III-E, Eq. 11–12 | `CovariateDecoder` |
| MoE-RNN connector | §III-F, Algorithm 1 | `RNNConnector`, `MoERNN` |
| Covariate-biased decoder | §III-G, Eq. 13–18 | `CovariateBiasedDecoder` |
| Linear head, inverse resampling, inverse RevIN | p.6 | `VOLT.forward` |

**Not included:** pretrained weights (none are published), the pre-training corpus (not released), baselines, ablation variants. No official code exists, so **31 implementation choices are ours**. They are listed in [REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md), and the most consequential are the missing positional encoding and the undefined "MoE-RNN".

## Quick start

```bash
pip install -r requirements.txt
```

```python
import torch
from src.model import VOLT, ModelConfig

model = VOLT(ModelConfig())          # Table II hyperparameters (67.2M params with our choices)

x = torch.rand(2, 864)               # X: 9 days of 15-min history         (batch, T)
z = torch.rand(2, 864 + 96, 5)       # Z: 5 covariates over history + 1 day (batch, T+H, C)
y_hat = model(x, z)                  # Ŷ: day-ahead forecast                (batch, H)
print(y_hat.shape)                   # torch.Size([2, 96])

# Hourly data, a different horizon, and 3 covariates: no retraining needed
y_hat = model(torch.rand(2, 168), torch.rand(2, 168 + 24, 3), resolution_min=60)   # -> (2, 24)
```

The weights are randomly initialised. To use the model for real you have to pre-train it on your own data, as in §IV-A.

```bash
python -m src.train                  # one AdamW step on random data (run from this folder)
jupyter notebook notebooks/walkthrough.ipynb
```

## Public data for experiments

`data/` holds processed hourly series for the same 15 regions as the paper's Table I: EIA-930 load and wind, OPSD PV, and ERA5 weather covariates from Open-Meteo. `notebooks/data_exploration.ipynb` explores them. See [data/README.md](data/README.md) for columns, known issues, how the files were made, and source attribution.

These 15 regions are the paper's **evaluation** set, so they must not be used for pre-training. [docs/pretrain_data_plan.md](docs/pretrain_data_plan.md) (Korean) plans a public substitute for the unreleased pre-training corpus: about 220 series from EIA-930 and OPSD that exclude the Table I regions, plus sources that need network access.

These come from the paper's *sources and regions*, not its exact data: the paper does not give file selection, periods or weather variables. Raw downloads are not committed. To rebuild after placing them in `data/raw/`:

```bash
python scripts/prepare_public_data.py data/raw data/series     # 15 hourly series
python scripts/fetch_weather.py data/series data/weather        # weather covariates
```

## File structure

```
volt/
├── README.md                 # This file
├── PAPER_GUIDE.md            # The paper explained section by section (educational mode)
├── REPRODUCTION_NOTES.md     # Ambiguity audit: what's specified vs. assumed
├── requirements.txt          # Dependencies
├── src/
│   ├── model.py              # Full VOLT architecture, one class per paper component
│   ├── utils.py              # Resampling, padding, sinusoidal positions (tokenizer + head)
│   ├── loss.py               # Forecast loss (unstated in the paper; MSE by default)
│   ├── data.py               # Sliding-window dataset skeleton + few-shot split (§IV-C)
│   ├── train.py              # AdamW set-up (§IV-A3) + one training step
│   └── evaluate.py           # MAE, RMSE, R² (§IV-B1)
├── configs/
│   └── base.yaml             # All hyperparameters, each cited or flagged
├── data/                     # Processed public data (see data/README.md)
│   ├── series/               # 15 hourly target series
│   └── weather/              # Weather covariates per series
├── scripts/
│   ├── prepare_public_data.py  # EIA/OPSD raw files -> 15 Table I series
│   └── fetch_weather.py        # ERA5 weather covariates (Open-Meteo)
└── notebooks/
    ├── walkthrough.ipynb       # Paper → code → assertions, with background and experiments
    └── data_exploration.ipynb  # Public-data exploration before training (Korean)
```

## Important: read REPRODUCTION_NOTES.md

This implementation flags every choice that the paper does not specify. Before using this code for research, read [REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md) to see which details come from the paper and which are our choices. In particular, the Table II configuration gives **67.2M** parameters here against the paper's **97M**, so some of the authors' architecture is not described in the paper.

## Citation

```bibtex
@article{ge2026volt,
  title   = {{VOLT}: A Foundation Model for Universal Time-Series Forecasting of Power Systems},
  author  = {Ge, Yanshuo and Zhou, Yanzhen and Guo, Qinglai},
  journal = {arXiv preprint arXiv:2612.10678},
  year    = {2026}
}
```

---

*Generated by [paper2code](https://github.com/PrathamLearnsToCode/paper2code) — citation-anchored paper implementation.*
