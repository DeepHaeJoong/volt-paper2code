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

## Public data for experiments (optional)

`notebooks/data_exploration.ipynb` explores public data from the same 15 regions as the paper's Table I (EIA-930 load and wind, OPSD PV, ERA5 weather from Open-Meteo). The data is not in the repository; rebuild it with:

```bash
mkdir -p data/raw/eia
# EIA-930 half-year files, e.g. 2020 Jan_Jun ... 2026 Jul_Dec
curl -L -o data/raw/eia/EIA930_BALANCE_2023_Jan_Jun.csv https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2023_Jan_Jun.csv
curl -L -o data/raw/opsd_60min.csv https://data.open-power-system-data.org/time_series/latest/time_series_60min_singleindex.csv
python scripts/prepare_public_data.py data/raw data/series     # 15 hourly series
python scripts/fetch_weather.py data/series data/weather        # weather covariates
```

These are the paper's *sources and regions*, not its exact data: file selection, periods and weather variables are not given in the paper. See the docstrings of both scripts for every choice made.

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
