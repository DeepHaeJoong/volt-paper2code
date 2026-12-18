"""
VOLT — shared helpers for the resampling-based tokenizer (§III-C) and the output head (§III, p.6).

Paper: https://arxiv.org/abs/2612.10678

The same resampling function is used twice:
  * forward direction, inside the tokenizer (§III-C): "resampled ... to a unified temporal
    resolution through linear interpolation or downsampling";
  * backward direction, after the output head (p.6): "the inverse operation of resampling
    and RevIN is then applied to obtain the final forecasted target series".

EDUCATIONAL NOTE — why resample at all?
  A foundation model is pre-trained at ONE resolution (15 min here). If you feed it hourly data,
  one patch of 32 steps would cover 32 h instead of 8 h, and every periodic pattern the model
  learned (e.g. the daily PV bell curve spanning 96 steps) would be squeezed 4x. Resampling to
  the pre-training grid keeps "one patch = 8 hours" for every input.
"""

import math

import torch
import torch.nn.functional as F


def resample_time(x: torch.Tensor, new_len: int) -> torch.Tensor:
    """§III-C — resample a series along its time axis (dim 1) to `new_len` steps.

    "the sequences are first resampled, if necessary, to a unified temporal resolution
     through linear interpolation or downsampling"

    [PARTIALLY_SPECIFIED] The paper names the two operations but not their exact form.
    Using: linear interpolation (align_corners=False) when making the series LONGER
           (coarse input -> 15-min grid), and window averaging (`mode="area"`) when making it
           SHORTER (fine input -> 15-min grid).
    Alternatives: align_corners=True; plain decimation (keep every k-th sample) for downsampling.

    Args:
        x: (batch, L) or (batch, L, C)
        new_len: target number of time steps

    Returns:
        (batch, new_len) or (batch, new_len, C)
    """
    length = x.shape[1]
    if new_len == length:
        return x
    squeeze = x.dim() == 2
    if squeeze:
        x = x.unsqueeze(-1)  # (batch, L) -> (batch, L, 1)
    x_t = x.transpose(1, 2)  # (batch, L, C) -> (batch, C, L) — F.interpolate works on the last dim
    if new_len > length:
        out = F.interpolate(x_t, size=new_len, mode="linear", align_corners=False)  # (batch, C, new_len)
    else:
        out = F.interpolate(x_t, size=new_len, mode="area")  # (batch, C, new_len) — average over windows
    out = out.transpose(1, 2)  # (batch, new_len, C)
    return out.squeeze(-1) if squeeze else out


def resampled_length(length: int, src_resolution_min: float, dst_resolution_min: float) -> int:
    """§III-C — number of steps a series of `length` steps has on the destination grid.

    Example: 216 hourly steps (9 days) -> 216 * 60 / 15 = 864 steps at 15 min.
    """
    return max(1, int(round(length * src_resolution_min / dst_resolution_min)))


def pad_history_and_future(
    hist: torch.Tensor, fut: torch.Tensor, patch_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """§III-C — make history and horizon lengths multiples of L_P before patching.

    "the sequences are divided into non-overlapping patches of length L_P"

    [UNSPECIFIED] The paper does not say what happens when T or H is not a multiple of L_P
    (with T = 864, H = 96 and L_P = 32 it never arises in pre-training: 864 = 27·32, 96 = 3·32).
    Using: zero-pad the history on the LEFT (oldest side) and the horizon on the RIGHT, so the
           boundary between history and future always falls on a patch boundary.
    Alternatives: replicate-pad; truncate the oldest history instead of padding.

    Args:
        hist: (batch, T', ...) history part
        fut:  (batch, H', ...) future part (may have H' = 0 for the target series)

    Returns:
        hist padded to (batch, P·L_P, ...), fut padded to (batch, Q·L_P, ...)
    """
    t_len, h_len = hist.shape[1], fut.shape[1]
    pad_t = (-t_len) % patch_len
    pad_h = (-h_len) % patch_len
    if pad_t:
        zeros = hist.new_zeros((hist.shape[0], pad_t) + tuple(hist.shape[2:]))
        hist = torch.cat([zeros, hist], dim=1)  # (batch, P·L_P, ...)
    if pad_h:
        zeros = fut.new_zeros((fut.shape[0], pad_h) + tuple(fut.shape[2:]))
        fut = torch.cat([fut, zeros], dim=1)  # (batch, Q·L_P, ...)
    return hist, fut


def sinusoidal_positional_encoding(n_positions: int, d_model: int, device: torch.device) -> torch.Tensor:
    """[UNSPECIFIED] Positional information for patch tokens.

    The paper never mentions positional encoding. Without one, the encoder's self-attention
    (Eq. 6) is permutation-equivariant: it could not tell the newest patch from the oldest.
    Using: fixed sinusoidal encoding (Vaswani et al., 2017), which extrapolates to any length —
           needed because VOLT accepts "variable input/output lengths" (§I).
    Alternatives: RoPE (also length-agnostic), learned embeddings (fixed maximum length), none.

    EDUCATIONAL NOTE: each position p gets a vector of sines and cosines at geometrically spaced
    frequencies; nearby positions get similar vectors, so attention can learn "how far apart"
    two patches are.

    Returns:
        (n_positions, d_model)
    """
    position = torch.arange(n_positions, device=device, dtype=torch.float32).unsqueeze(1)  # (n, 1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )  # (d_model/2,)
    pe = torch.zeros(n_positions, d_model, device=device)  # (n, d_model)
    pe[:, 0::2] = torch.sin(position * div_term)  # even dims
    pe[:, 1::2] = torch.cos(position * div_term)  # odd dims
    return pe
