"""
VOLT — dataset skeleton

Paper: https://arxiv.org/abs/2612.10678

§IV-A1 — "All time series are organized into a unified CSV format at a temporal resolution of
15 minutes and normalized by their maximum values. The resulting dataset for pre-training contains
432 time-series files, comprising 153 load series, 113 PV generation series, and 166 wind power
generation series, with a total of 81,597,024 time steps."

The pre-training corpus is NOT released. It is assembled from public sources [24]-[30]
(EIA Open Data, Open Power System Data, GEFCom2012, GEFCom2014, RTE, Elia, SMARD) plus Chinese
competition datasets [31], [32] and provincial/municipal data that are not public.
Nothing here downloads data: point `WindowDataset.from_csv` at files you prepared yourself.

The evaluation set (§IV-A2, Table I) is 15 files: EIA load (EPE, FLA, MISO, NYIS, TPWR), OPSD PV
(DK, GB, IT, PT, RO) and EIA wind (BPAT, ERCO, MISO, PACW, PJM).

[UNSPECIFIED] Which meteorological covariates, and from which NWP product. §II-A only says
"meteorological covariates ... typically available from numerical weather prediction (NWP)
products". §I mentions solar irradiance, zonal/meridional wind components and temperature as
examples; §IV-E uses C = 20 for the efficiency test.
[UNSPECIFIED] Whether covariates are also max-normalised. We apply the same max-normalisation
to every column. Alternative: standardise covariates (z-score) per file.
[UNSPECIFIED] Sliding-window stride when cutting training samples (config: data.stride).
"""

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    """Sliding windows over one series: (look-back target, covariates over T+H, future target).

    Each item:
        x: (T,)      historical target X           — §II-A "X ∈ R^T"
        z: (T+H, C)  covariates over both horizons — §II-A "Z ∈ R^{(T+H)×C}"
        y: (H,)      future target Y               — §II-A "Y ∈ R^H"
    """

    def __init__(self, target: np.ndarray, covariates: np.ndarray, lookback: int, horizon: int, stride: int):
        """
        Args:
            target:     (L,) already max-normalised target series
            covariates: (L, C) already normalised covariates, time-aligned with target
            lookback:   T — §IV-A3 "T = 864"
            horizon:    H — §IV-A3 "H = 96"
            stride:     [UNSPECIFIED] step between consecutive windows
        """
        assert target.shape[0] == covariates.shape[0], "target and covariates must be time-aligned"
        self.target = torch.as_tensor(target, dtype=torch.float32)  # (L,)
        self.covariates = torch.as_tensor(covariates, dtype=torch.float32)  # (L, C)
        self.lookback, self.horizon = lookback, horizon
        n_windows = (len(target) - lookback - horizon) // stride + 1
        self.starts = [i * stride for i in range(max(0, n_windows))]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.starts[idx]
        t, h = self.lookback, self.horizon
        return {
            "x": self.target[s : s + t],  # (T,)
            "z": self.covariates[s : s + t + h],  # (T+H, C)
            "y": self.target[s + t : s + t + h],  # (H,)
        }

    @classmethod
    def from_csv(
        cls,
        path: str,
        target_col: str,
        covariate_cols: Sequence[str],
        lookback: int,
        horizon: int,
        stride: int,
    ) -> "WindowDataset":
        """Load one CSV of the "unified CSV format" (§IV-A1) and max-normalise every column.

        TODO: the paper does not publish the column layout of its unified CSV format. Adjust
              `target_col` / `covariate_cols` to your files. Expected: one row per 15-min step,
              no gaps (fill or drop gaps before calling this; gap handling is not described).
        """
        import pandas as pd  # only needed for CSV loading

        df = pd.read_csv(path)
        cols = [target_col, *covariate_cols]
        values = df[cols].to_numpy(dtype=np.float64)  # (L, 1+C)
        # §IV-A1 — "normalized by their maximum values". [UNSPECIFIED] max of |value| vs max of value,
        # and whether covariates are normalised the same way. Using max |value| for every column.
        scale = np.abs(values).max(axis=0)  # (1+C,)
        scale[scale == 0] = 1.0
        values = values / scale  # (L, 1+C)
        return cls(values[:, 0], values[:, 1:], lookback, horizon, stride)


def few_shot_split(n_steps_per_day: int, series_len: int) -> tuple[slice, slice, slice]:
    """§IV-C — few-shot protocol: "the last 365 days of each series are selected and chronologically
    divided into training, validation, and test sets with a ratio of 219 : 73 : 73 (3 : 1 : 1)".

    Returns index slices (train, val, test) into a series of `series_len` steps.
    For the full-shot test (§IV-C) the test slice is the same; everything before it is split 3 : 1.
    """
    day = n_steps_per_day
    start = series_len - 365 * day
    assert start >= 0, "series shorter than 365 days"
    train = slice(start, start + 219 * day)
    val = slice(start + 219 * day, start + 292 * day)
    test = slice(start + 292 * day, series_len)
    return train, val, test
