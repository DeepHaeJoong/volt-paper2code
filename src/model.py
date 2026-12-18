"""
VOLT: A Foundation Model for Universal Time-Series Forecasting of Power Systems — Model Architecture

Paper: https://arxiv.org/abs/2612.10678
Authors: Yanshuo Ge, Yanzhen Zhou, Qinglai Guo (2026)

Implements: the full VOLT forward pass, Fig. 2 —
    RevIN -> covariate mixer -> resampling tokenizer -> shared MoE encoder
    -> covariate decoder -> MoE-RNN connector -> covariate-biased decoder
    -> linear head -> inverse resampling -> inverse RevIN.

Section references:
  §II-A, Eq. 1   — problem: Ŷ = F_θ(X, Z), X ∈ R^T, Z ∈ R^{(T+H)×C}, Ŷ ∈ R^H
  §III-A, Eq. 2  — RevIN on the historical target
  §III-B, Eq. 3-5 — covariate mixer (time-weighted maximum correntropy, solved by IRLS)
  §III-C         — resampling-based tokenizer (patches of L_P, shared linear projection)
  §III-D, Eq. 6-10 — encoder with MoE-FFN
  §III-E, Eq. 11-12 — covariate decoder (inter-variable cross-attention)
  §III-F, Alg. 1 — MoE-RNN connector
  §III-G, Eq. 13-18 — covariate-biased decoder
  p.6 (end of §III-G) — linear projection + inverse resampling + inverse RevIN
  Table II       — hyperparameters

No official code was found, so every choice marked [UNSPECIFIED] is ours, not the authors'.
See REPRODUCTION_NOTES.md for the full list.

Usage:
    from src.model import VOLT, ModelConfig
    model = VOLT(ModelConfig())
    y_hat = model(x, z)                 # x: (B, T), z: (B, T+H, C) -> y_hat: (B, H)
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import (
    pad_history_and_future,
    resample_time,
    resampled_length,
    sinusoidal_positional_encoding,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """All VOLT hyperparameters. Defaults: Table II, or flagged [UNSPECIFIED].

    Mirrors the `model:` section of configs/base.yaml.
    """
    # Table II
    patch_len: int = 32             # Table II — L_P = 32
    d_model: int = 256              # Table II — d_m = 256
    d_ff: int = 1024                # Table II — d_ff = 1024
    n_layers: int = 3               # Table II — N = 3
    n_experts: int = 12             # Table II — E = 12
    top_k: int = 2                  # Table II — |T_k| = 2
    # Not in the paper
    n_heads: int = 8                # [UNSPECIFIED] Alternatives: 4, 16
    dropout: float = 0.1            # [UNSPECIFIED] Alternatives: 0.0
    activation: str = "gelu"        # [UNSPECIFIED] φ in Eq. 9. Alternatives: relu, silu
    norm_eps: float = 1e-5          # [UNSPECIFIED] LayerNorm epsilon
    attn_bias: bool = True          # [UNSPECIFIED] bias in attention projections
    pos_encoding: str = "sinusoidal"  # [UNSPECIFIED] "sinusoidal" or "none"
    renormalize_topk: bool = False  # [PARTIALLY_SPECIFIED] Eq. 7-8 as written: no renormalisation
    rnn_cell: str = "gru"           # [UNSPECIFIED] "gru" | "lstm" | "rnn"
    rnn_layers: int = 1             # [UNSPECIFIED]
    bias_init: str = "zeros"        # [UNSPECIFIED] W^B init: "zeros" | "xavier"
    revin_eps: float = 1e-5         # [UNSPECIFIED]
    mcc_sigma: float = 1.0          # [UNSPECIFIED] kernel bandwidth σ (Eq. 4)
    irls_iters: int = 5             # [UNSPECIFIED]
    irls_ridge: float = 1e-4        # [UNSPECIFIED]
    base_resolution_min: float = 15.0  # §IV-A1 — pre-training data "at a temporal resolution of 15 minutes"


_ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}
_RNN_CELLS = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}


# ---------------------------------------------------------------------------
# §III-A — Reversible instance normalisation (RevIN)
# ---------------------------------------------------------------------------

class RevIN(nn.Module):
    """§III-A, Eq. 2 — X̄ = (X − μ(X)) / σ(X).

    "RevIN normalizes each input instance using its own statistics, thereby reducing
     distribution shifts across temporal samples."

    EDUCATIONAL NOTE: a 50 MW wind farm and a 5 GW load area look completely different in raw
    units. Dividing each *sample* by its own mean/std makes them comparable, so one network can
    serve both. The statistics are remembered and applied in reverse to the forecast ("reversible").

    [PARTIALLY_SPECIFIED] The original RevIN [23] also has learnable affine parameters (γ, β).
    Eq. 2 has none, so we implement Eq. 2 exactly — no learnable parameters.
    [UNSPECIFIED] population vs sample std, and an epsilon. Using: population std + revin_eps.
    """

    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps

    def normalize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (batch, T) -> (x̄ (batch, T), μ (batch, 1), σ (batch, 1))."""
        mu = x.mean(dim=1, keepdim=True)  # (batch, 1)
        sigma = x.std(dim=1, keepdim=True, unbiased=False) + self.eps  # (batch, 1)
        return (x - mu) / sigma, mu, sigma  # (batch, T)

    def denormalize(self, y: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """p.6 — "the inverse operation of ... RevIN": y (batch, H) -> y·σ + μ (batch, H)."""
        return y * sigma + mu


# ---------------------------------------------------------------------------
# §III-B — Covariate mixer (time-weighted MCC solved by IRLS)
# ---------------------------------------------------------------------------

class CovariateMixer(nn.Module):
    """§III-B, Eq. 3-5 — sample-adaptive linear combination of covariates.

    "The mixer estimates a sample-specific weight vector W ∈ R^C such that the mixed covariate
     Z_h W approximates X̄."

    Eq. 4: W* = argmax_W  Σ_t α_t · exp( −(x̄_t − z_tᵀW)² / (2σ²) ),   α_t = (t−1)/(T−1)
    Eq. 5: Z̃ = Z W*   (applied over BOTH look-back and forecast horizons)

    This module has NO learnable parameters: W is re-solved for every sample at inference time.

    EDUCATIONAL NOTE — why correntropy instead of least squares?
      Least squares (Eq. 3) squares every residual, so one corrupted measurement can drag W far
      away. The correntropy kernel exp(−e²/2σ²) saturates: a residual of 10σ contributes almost
      nothing, so outliers are effectively ignored. α_t additionally up-weights recent steps.

    EDUCATIONAL NOTE — why IRLS solves Eq. 4:
      Setting the gradient of Eq. 4 to zero gives Σ_t w_t (x̄_t − z_tᵀW) z_t = 0 with
      w_t = α_t·exp(−e_t²/2σ²). If the weights w_t were fixed, this is just a *weighted* least
      squares problem with closed-form solution W = (Zᵀ D Z)⁻¹ Zᵀ D x̄, D = diag(w).
      IRLS alternates: solve for W with fixed w, recompute w from the new residuals, repeat.
    """

    def __init__(self, sigma: float, n_iters: int, ridge: float):
        super().__init__()
        self.sigma = sigma        # [UNSPECIFIED] kernel bandwidth σ (Eq. 4)
        self.n_iters = n_iters    # [UNSPECIFIED] IRLS iteration count
        self.ridge = ridge        # [UNSPECIFIED] Tikhonov term — keeps Zᵀ D Z invertible (e.g. a
                                  # covariate that is constant in the window, or a padded one)

    @staticmethod
    def temporal_weights(t_len: int, device: torch.device) -> torch.Tensor:
        """§III-B — "a temporal weight α_t = (t−1)/(T−1) is assigned to each time step".

        t = 1 (oldest) gets weight 0, t = T (newest) gets weight 1. Returns (T,).
        """
        if t_len == 1:
            return torch.ones(1, device=device)
        return torch.arange(t_len, device=device, dtype=torch.float32) / (t_len - 1)  # (T,)

    def _weighted_least_squares(
        self, z_h: torch.Tensor, x_bar: torch.Tensor, w: torch.Tensor
    ) -> torch.Tensor:
        """Solve argmin_W Σ_t w_t (x̄_t − z_tᵀW)² + ridge·‖W‖² for every sample.

        z_h: (batch, T, C), x_bar: (batch, T), w: (batch, T) -> W: (batch, C)
        """
        n_cov = z_h.shape[-1]
        zw = z_h * w.unsqueeze(-1)  # (batch, T, C) — rows scaled by w_t (= D Z)
        gram = zw.transpose(1, 2) @ z_h  # (batch, C, T) @ (batch, T, C) -> (batch, C, C) = Zᵀ D Z
        gram = gram + self.ridge * torch.eye(n_cov, device=z_h.device)  # (batch, C, C)
        rhs = (zw.transpose(1, 2) @ x_bar.unsqueeze(-1))  # (batch, C, 1) = Zᵀ D x̄
        return torch.linalg.solve(gram, rhs).squeeze(-1)  # (batch, C)

    @torch.no_grad()  # no parameters; nothing to back-propagate into
    def forward(
        self, x_bar: torch.Tensor, z: torch.Tensor, cov_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_bar: RevIN-normalised history (batch, T)
            z: covariates over history + horizon (batch, T+H, C)
            cov_mask: (batch, C) bool, True = real covariate, False = padding (optional)

        Returns:
            z_tilde: mixed covariate Z̃ = Z W* (batch, T+H)       — Eq. 5
            w_star:  mixing weights W* (batch, C)
        """
        t_len = x_bar.shape[1]
        z = z.float()
        if cov_mask is not None:
            z = z * cov_mask.unsqueeze(1).float()  # (batch, T+H, C) — padded covariates set to 0 -> W_c = 0
        z_h = z[:, :t_len]  # (batch, T, C) — "Z_h ∈ R^{T×C} denote the historical covariates"

        alpha = self.temporal_weights(t_len, x_bar.device).expand_as(x_bar)  # (batch, T)

        # [UNSPECIFIED] IRLS initialisation. Using: the α-weighted least-squares solution
        # (= the correntropy kernel set to 1 for every step). Alternatives: plain LS, W = 0.
        w_star = self._weighted_least_squares(z_h, x_bar, alpha)  # (batch, C)
        two_sigma_sq = 2.0 * self.sigma ** 2
        for _ in range(self.n_iters):
            resid = x_bar - (z_h @ w_star.unsqueeze(-1)).squeeze(-1)  # (batch, T) — e_t = x̄_t − z_tᵀW
            weights = alpha * torch.exp(-resid.pow(2) / two_sigma_sq)  # (batch, T) — α_t·κ_σ(e_t)
            w_star = self._weighted_least_squares(z_h, x_bar, weights)  # (batch, C)

        z_tilde = (z @ w_star.unsqueeze(-1)).squeeze(-1)  # (batch, T+H, C) @ (batch, C, 1) -> (batch, T+H)
        return z_tilde, w_star


# ---------------------------------------------------------------------------
# §III-C — Resampling-based tokenizer
# ---------------------------------------------------------------------------

class ResamplingTokenizer(nn.Module):
    """§III-C — resample to the pre-training grid, cut into patches of L_P, project to d_m.

    "Each patch is then mapped to a d_m-dimensional token through a shared linear projection
     Linear(·): R^{L_P} → R^{d_m} ... the same projection layer is shared across them"

    Produces H_X ∈ R^{P×d_m}, H_Z ∈ R^{(P+Q)×C×d_m} and H̃_Z ∈ R^{(P+Q)×d_m}.
    (We store H_Z as (batch, C, P+Q, d_m) — variable axis first — which is the same tensor.)

    EDUCATIONAL NOTE — patching: a 864-step history becomes 27 tokens of 32 steps each. Attention
    cost drops from 864² to 27², and each token carries a local shape (a ramp, a peak) instead of a
    single number, which is far more informative for attention to compare.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.patch_len = cfg.patch_len
        self.d_model = cfg.d_model
        self.base_resolution = cfg.base_resolution_min
        self.pos_encoding = cfg.pos_encoding
        # §III-C — shared Linear(·): R^{L_P} → R^{d_m}. [UNSPECIFIED] bias: using bias=True
        self.proj = nn.Linear(cfg.patch_len, cfg.d_model)

    def _to_tokens(self, series: torch.Tensor) -> torch.Tensor:
        """(..., L) with L a multiple of L_P -> (..., L / L_P, d_m)."""
        patches = series.unflatten(-1, (-1, self.patch_len))  # (..., n_patches, L_P)
        return self.proj(patches)  # (..., n_patches, d_m)

    def forward(
        self,
        x_bar: torch.Tensor,
        z: torch.Tensor,
        z_tilde: torch.Tensor,
        resolution_min: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Args:
            x_bar:   (batch, T)       normalised target history
            z:       (batch, T+H, C)  covariates
            z_tilde: (batch, T+H)     mixed covariate
            resolution_min: sampling interval of the inputs, in minutes

        Returns:
            h_x  (batch, P, d_m), h_z (batch, C, P+Q, d_m), h_zt (batch, P+Q, d_m),
            h_res: forecast length H' on the 15-min grid (before padding), needed by the head
        """
        t_len, h_len = x_bar.shape[1], z.shape[1] - x_bar.shape[1]
        t_res = resampled_length(t_len, resolution_min, self.base_resolution)  # T'
        h_res = resampled_length(h_len, resolution_min, self.base_resolution)  # H'

        # Resample (no-op when resolution_min == 15)
        x_r = resample_time(x_bar, t_res)  # (batch, T')
        z_r = resample_time(z, t_res + h_res)  # (batch, T'+H', C)
        zt_r = resample_time(z_tilde, t_res + h_res)  # (batch, T'+H')

        # Pad history (left) and horizon (right) to multiples of L_P — [UNSPECIFIED], see utils
        x_r, _ = pad_history_and_future(x_r, x_r[:, :0], self.patch_len)  # (batch, P·L_P)
        z_h, z_f = pad_history_and_future(z_r[:, :t_res], z_r[:, t_res:], self.patch_len)
        z_r = torch.cat([z_h, z_f], dim=1)  # (batch, (P+Q)·L_P, C)
        zt_h, zt_f = pad_history_and_future(zt_r[:, :t_res], zt_r[:, t_res:], self.patch_len)
        zt_r = torch.cat([zt_h, zt_f], dim=1)  # (batch, (P+Q)·L_P)

        h_x = self._to_tokens(x_r)  # (batch, P, d_m)
        h_z = self._to_tokens(z_r.transpose(1, 2))  # (batch, C, (P+Q)·L_P) -> (batch, C, P+Q, d_m)
        h_zt = self._to_tokens(zt_r)  # (batch, P+Q, d_m)

        if self.pos_encoding == "sinusoidal":
            # [UNSPECIFIED] positions 0..P-1 = history patches, P..P+Q-1 = future patches, shared by
            # all three streams so that "patch p" means the same time span everywhere.
            n_pos = h_zt.shape[1]
            pe = sinusoidal_positional_encoding(n_pos, self.d_model, h_x.device)  # (P+Q, d_m)
            h_x = h_x + pe[: h_x.shape[1]]  # (batch, P, d_m)
            h_z = h_z + pe  # (batch, C, P+Q, d_m)
            h_zt = h_zt + pe  # (batch, P+Q, d_m)
        return h_x, h_z, h_zt, h_res


# ---------------------------------------------------------------------------
# Multi-head attention (used four ways: MSA, MCA_var, MSA_causal, MCA_bias)
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Multi-head (cross-)attention with an optional additive bias — Eq. 6, 11, 14, 16-17.

    Eq. 16: O_r = Softmax( Q_r K_rᵀ / √d_k + B ) V_r,   Eq. 17: Q_r = S W_r^Q, K_r = H W_r^K, V_r = H W_r^V

    Self-attention (Eq. 6, 14) is the special case query = key_value; Eq. 16 with B = 0 is the
    standard cross-attention used in Eq. 11.

    [PARTIALLY_SPECIFIED] Eq. 16 only gives the per-head outputs O_r. Combining them by
    concatenation + an output projection W^O (Vaswani et al., 2017) is our reading.
    [UNSPECIFIED] number of heads (n_heads), projection biases (attn_bias), attention dropout.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float, bias: bool):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # Eq. 16 — "d_k is the dimension of each key vector"
        self.w_q = nn.Linear(d_model, d_model, bias=bias)  # all heads' W_r^Q stacked
        self.w_k = nn.Linear(d_model, d_model, bias=bias)  # all heads' W_r^K stacked
        self.w_v = nn.Linear(d_model, d_model, bias=bias)  # all heads' W_r^V stacked
        self.w_o = nn.Linear(d_model, d_model, bias=bias)  # W^O
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        causal: bool = False,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            query:     (batch, L_q, d_m)
            key_value: (batch, L_k, d_m)
            attn_bias: (batch, L_q, L_k) additive bias B, shared by all heads (Eq. 16) — optional
            causal:    apply a causal mask (Eq. 14, MSA_causal); requires L_q == L_k
            key_padding_mask: (batch, L_k) bool, True = attend, False = ignore — optional

        Returns:
            (batch, L_q, d_m)
        """
        b, l_q, d = query.shape
        l_k = key_value.shape[1]
        q = self.w_q(query).view(b, l_q, self.n_heads, self.d_k).transpose(1, 2)  # (batch, h, L_q, d_k)
        k = self.w_k(key_value).view(b, l_k, self.n_heads, self.d_k).transpose(1, 2)  # (batch, h, L_k, d_k)
        v = self.w_v(key_value).view(b, l_k, self.n_heads, self.d_k).transpose(1, 2)  # (batch, h, L_k, d_k)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)  # (batch, h, L_q, L_k) — Q_r K_rᵀ / √d_k
        if attn_bias is not None:
            scores = scores + attn_bias.unsqueeze(1)  # (batch, 1, L_q, L_k) broadcast over heads — "+ B"
        if causal:
            future = torch.ones(l_q, l_k, dtype=torch.bool, device=query.device).triu(1)  # (L_q, L_k)
            scores = scores.masked_fill(future, float("-inf"))  # token q may not see tokens > q
        if key_padding_mask is not None:
            scores = scores.masked_fill(~key_padding_mask[:, None, None, :], float("-inf"))  # (batch, 1, 1, L_k)

        attn = self.attn_dropout(torch.softmax(scores, dim=-1))  # (batch, h, L_q, L_k)
        out = attn @ v  # (batch, h, L_q, d_k) — O_r for every head r
        out = out.transpose(1, 2).reshape(b, l_q, d)  # (batch, L_q, d_m) — concat heads
        return self.w_o(out)  # (batch, L_q, d_m)


# ---------------------------------------------------------------------------
# §III-D, Eq. 7-9 — Mixture-of-experts feed-forward network
# ---------------------------------------------------------------------------

class MoEFFN(nn.Module):
    """§III-D, Eq. 7-9 — top-k routed mixture of two-layer FFN experts.

    Eq. 7: MoE-FFN(S) = Σ_{e ∈ T_k(S)} g_e(S) f_e(S)
    Eq. 8: g(S) = Softmax(S W^G)
    Eq. 9: f_e(S) = φ(S W_{e,1} + b_{e,1}) W_{e,2} + b_{e,2}

    "To enhance its adaptability to heterogeneous power-system time series, the FFN is further
     equipped with an MoE structure."

    EDUCATIONAL NOTE: instead of one FFN, there are E = 12 FFNs ("experts"). A tiny linear router
    scores every token against every expert; only the k = 2 best experts run for that token.
    Capacity grows 12x while compute per token grows only 2x. §IV-B argues that VOLT, never told
    whether a series is load, PV or wind, routes them to different experts on its own.

    Routing is per token (Eq. 8 is applied to S^{(n)} row-wise).
    [PARTIALLY_SPECIFIED] Eq. 8 normalises over ALL E experts and Eq. 7 uses those g_e directly, so
    the two selected weights sum to less than 1. Many MoE implementations renormalise over the
    top-k; set renormalize_topk=True for that.
    [UNSPECIFIED] no load-balancing auxiliary loss is mentioned; none is implemented. See
    REPRODUCTION_NOTES.md (expert collapse risk).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.top_k = cfg.top_k
        self.renormalize = cfg.renormalize_topk
        # Eq. 8 — W^G, no bias term in the equation
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        # Eq. 9 — each expert: Linear(d_m, d_ff) -> φ -> Linear(d_ff, d_m), both with biases
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_ff),  # W_{e,1}, b_{e,1}
                _ACTIVATIONS[cfg.activation](),    # φ — [UNSPECIFIED]
                nn.Linear(cfg.d_ff, cfg.d_model),  # W_{e,2}, b_{e,2}
            )
            for _ in range(cfg.n_experts)
        )
        self.last_topk_indices: Optional[torch.Tensor] = None  # kept for inspection in the notebook

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """s: (..., d_m) -> (..., d_m)."""
        shape = s.shape
        flat = s.reshape(-1, shape[-1])  # (N, d_m) — N = all tokens
        gates = torch.softmax(self.router(flat), dim=-1)  # (N, E) — Eq. 8
        top_w, top_i = gates.topk(self.top_k, dim=-1)  # (N, k), (N, k) — T_k(S)
        if self.renormalize:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)  # (N, k)
        self.last_topk_indices = top_i.detach()

        out = torch.zeros_like(flat)  # (N, d_m)
        for e, expert in enumerate(self.experts):
            hit = top_i == e  # (N, k) — where expert e was selected
            rows = hit.any(dim=-1)  # (N,)
            if not rows.any():
                continue
            idx = rows.nonzero(as_tuple=True)[0]  # (n_e,) — tokens routed to expert e
            weight = (top_w * hit).sum(dim=-1)[idx]  # (n_e,) — g_e for those tokens
            out = out.index_add(0, idx, weight.unsqueeze(-1) * expert(flat[idx]))  # (N, d_m) — Eq. 7 summand
        return out.reshape(shape)


# ---------------------------------------------------------------------------
# §III-D — Encoder
# ---------------------------------------------------------------------------

class EncoderBlock(nn.Module):
    """§III-D, Eq. 6 + Eq. 10 — post-norm Transformer encoder block with MoE-FFN.

    Eq. 6:  S^(n) = LN( H^(n−1) + MSA(H^(n−1)) )
    Eq. 10: H^(n) = LN( S^(n) + MoE-FFN(S^(n)) )

    EDUCATIONAL NOTE: this is POST-norm (LayerNorm after the residual add), as in the original
    Transformer. Most modern LLMs use pre-norm (LN inside the residual branch) because it trains
    more stably when deep; with N = 3 layers post-norm is usually fine. The equations are explicit,
    so we follow them.

    [UNSPECIFIED] dropout placement: applied to each sublayer output before the residual add.
    [UNSPECIFIED] attention mask: none (bidirectional over patches) — "temporal self-attention".
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, cfg.attn_bias)
        self.norm1 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.moe = MoEFFN(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (batch, L, d_m) -> (batch, L, d_m)."""
        s = self.norm1(h + self.dropout(self.self_attn(h, h)))  # Eq. 6 — (batch, L, d_m)
        return self.norm2(s + self.dropout(self.moe(s)))  # Eq. 10 — (batch, L, d_m)


class Encoder(nn.Module):
    """§III-D — N stacked encoder blocks, SHARED by H_X, every covariate of H_Z, and H̃_Z.

    "the token representations H_X, H_Z, and H̃_Z are independently fed into the shared encoder"

    Each covariate is encoded as its own sequence (channel-independent), so the encoder never
    sees C — this is what lets the number of covariates vary.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.blocks = nn.ModuleList(EncoderBlock(cfg) for _ in range(cfg.n_layers))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (batch', L, d_m) -> (batch', L, d_m). After N blocks: H^(N)."""
        for block in self.blocks:
            h = block(h)
        return h


# ---------------------------------------------------------------------------
# §III-E — Covariate decoder
# ---------------------------------------------------------------------------

class CovariateDecoderBlock(nn.Module):
    """§III-E, Eq. 11-12 — inter-variable cross-attention + MoE-FFN, post-norm.

    Eq. 11: S̃^(n) = LN( H̃^(n−1) + MCA_var(H̃^(n−1), H_Z^enc, H_Z^enc) )
    Eq. 12: H̃^(n) = LN( S̃^(n) + MoE-FFN(S̃^(n)) )

    "the attention operation in the covariate decoder is performed along the variable dimension
     ... each patch only requires attention between one mixed-covariate token and C covariate
     tokens, the inter-variable cross-attention complexity is reduced to O(C)"

    EDUCATIONAL NOTE: for every patch p separately, the mixed-covariate token (1 query) looks at
    the C covariate tokens of the SAME patch (C keys). Time is folded into the batch axis. The
    mixer gave a *linear* summary of the covariates; this lets the network pull in *nonlinear*
    information (e.g. wind power ~ wind speed³) from whichever covariate is relevant right now.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, cfg.attn_bias)
        self.norm1 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.moe = MoEFFN(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self, h_tilde: torch.Tensor, h_z_enc: torch.Tensor, cov_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        Args:
            h_tilde: H̃^(n−1) (batch, P+Q, d_m)
            h_z_enc: H_Z^enc (batch, C, P+Q, d_m)
            cov_mask: (batch, C) bool or None
        Returns:
            H̃^(n) (batch, P+Q, d_m)
        """
        b, n_cov, n_tok, d = h_z_enc.shape
        q = h_tilde.reshape(b * n_tok, 1, d)  # (batch·(P+Q), 1, d_m) — one query per patch
        kv = h_z_enc.permute(0, 2, 1, 3).reshape(b * n_tok, n_cov, d)  # (batch·(P+Q), C, d_m)
        mask = None
        if cov_mask is not None:
            mask = cov_mask.unsqueeze(1).expand(b, n_tok, n_cov).reshape(b * n_tok, n_cov)  # (batch·(P+Q), C)
        attended = self.cross_attn(q, kv, key_padding_mask=mask)  # (batch·(P+Q), 1, d_m)
        s = self.norm1(q + self.dropout(attended)).reshape(b, n_tok, d)  # Eq. 11 — (batch, P+Q, d_m)
        return self.norm2(s + self.dropout(self.moe(s)))  # Eq. 12 — (batch, P+Q, d_m)


class CovariateDecoder(nn.Module):
    """§III-E — N covariate decoder blocks: H̃^(0) = H̃_Z^enc -> H̃_Z^dec = H̃^(N).

    Keys/values are H_Z^enc in every block (Eq. 11); only the query stream is updated.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.blocks = nn.ModuleList(CovariateDecoderBlock(cfg) for _ in range(cfg.n_layers))

    def forward(
        self, h_zt_enc: torch.Tensor, h_z_enc: torch.Tensor, cov_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """h_zt_enc (batch, P+Q, d_m), h_z_enc (batch, C, P+Q, d_m) -> (batch, P+Q, d_m)."""
        h = h_zt_enc
        for block in self.blocks:
            h = block(h, h_z_enc, cov_mask)
        return h


# ---------------------------------------------------------------------------
# §III-F, Algorithm 1 — MoE-RNN connector
# ---------------------------------------------------------------------------

class MoERNN(nn.Module):
    """§III-F — "MoE-RNN": the recurrent network inside the connector.

    [UNSPECIFIED] The paper only names it "MoE-RNN" (Algorithm 1, line 6; Fig. 2 shows
    "RNN Connector (MoE)" with RNN cells). Its internal structure is never described.
    Using: E RNN experts (GRU, hidden size d_m, 1 layer), each reading the whole window;
           a linear router on the window's mean input picks the top-k experts per sample with
           the same softmax gating as Eq. 7-8; output = Σ g_e · (last hidden state of expert e).
    Alternatives: one shared RNN followed by an MoE-FFN on its last state; MoE inside the RNN
           cell's gates; token-level routing per time step; LSTM or vanilla RNN experts.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d_in = 2 * cfg.d_model  # Alg. 1 line 2 — r_p = [h_p^X ; h̃_{p+1}^Z] ∈ R^{2 d_m}
        self.top_k = cfg.top_k
        self.renormalize = cfg.renormalize_topk
        self.router = nn.Linear(d_in, cfg.n_experts, bias=False)  # [UNSPECIFIED] routing input
        rnn_cls = _RNN_CELLS[cfg.rnn_cell]
        self.experts = nn.ModuleList(
            rnn_cls(d_in, cfg.d_model, num_layers=cfg.rnn_layers, batch_first=True)  # [UNSPECIFIED] hidden = d_m
            for _ in range(cfg.n_experts)
        )

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """r: window R (batch, W, 2·d_m) -> O = Last(MoE-RNN(R)) (batch, d_m)."""
        gates = torch.softmax(self.router(r.mean(dim=1)), dim=-1)  # (batch, E)
        top_w, top_i = gates.topk(self.top_k, dim=-1)  # (batch, k)
        if self.renormalize:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        out = r.new_zeros(r.shape[0], self.experts[0].hidden_size)  # (batch, d_m)
        for e, rnn in enumerate(self.experts):
            hit = top_i == e  # (batch, k)
            rows = hit.any(dim=-1)  # (batch,)
            if not rows.any():
                continue
            idx = rows.nonzero(as_tuple=True)[0]  # (n_e,) — samples routed to expert e
            weight = (top_w * hit).sum(dim=-1)[idx]  # (n_e,)
            seq_out, _ = rnn(r[idx])  # (n_e, W, d_m)
            out = out.index_add(0, idx, weight.unsqueeze(-1) * seq_out[:, -1])  # Last(·) — (batch, d_m)
        return out


class RNNConnector(nn.Module):
    """§III-F, Algorithm 1 — generate the initial future target tokens Ĥ_Y autoregressively.

    "Each input token concatenates a target token with the one-patch-ahead covariate token,
     thereby incorporating available future covariate information. At each step, the MoE-RNN
     processes the current window. Its last hidden state is projected to a future target token,
     which is concatenated with the next covariate token to update the window."

    EDUCATIONAL NOTE: the decoder in §III-G needs *some* starting guess for the Q future tokens.
    Ablation variant 3 simply repeats the last history token Q times (the Aurora strategy) and
    is worse (Table VI). Here an RNN rolls forward one patch at a time, each step seeing "what the
    target just did" together with "what the weather will do next".
    The window length stays P: the oldest entry is dropped when a new one is appended.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.moe_rnn = MoERNN(cfg)
        # Alg. 1 line 7 — "Projection(O)". [PARTIALLY_SPECIFIED] form not given; using Linear(d_m, d_m)
        self.projection = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, h_x_enc: torch.Tensor, h_zt_dec: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h_x_enc:  H_X^enc  = {h_1^X ... h_P^X}         (batch, P, d_m)
            h_zt_dec: H̃_Z^dec = {h̃_1^Z ... h̃_{P+Q}^Z}     (batch, P+Q, d_m)
        Returns:
            Ĥ_Y = {ĥ_{P+1}^Y ... ĥ_{P+Q}^Y}                 (batch, Q, d_m)
        """
        n_p = h_x_enc.shape[1]
        n_q = h_zt_dec.shape[1] - n_p
        # Alg. 1 lines 1-4 — r_p = [h_p^X ; h̃_{p+1}^Z]. 0-indexed: h_x[i] pairs with h_zt[i+1].
        window = torch.cat([h_x_enc, h_zt_dec[:, 1 : n_p + 1]], dim=-1)  # (batch, P, 2·d_m)

        future_tokens = []
        for q in range(1, n_q + 1):  # Alg. 1 line 5
            o = self.moe_rnn(window)  # line 6 — (batch, d_m)
            h_y = self.projection(o)  # line 7 — ĥ_{P+q}^Y (batch, d_m)
            future_tokens.append(h_y)
            if q < n_q:  # line 8
                # line 9 — r_{P+q} = [ĥ_{P+q}^Y ; h̃_{P+q+1}^Z]; 1-indexed P+q+1 is 0-indexed P+q
                r_new = torch.cat([h_y, h_zt_dec[:, n_p + q]], dim=-1)  # (batch, 2·d_m)
                # line 10 — R ← [r_{q+1} ... r_{P+q}]: drop oldest, append newest
                window = torch.cat([window[:, 1:], r_new.unsqueeze(1)], dim=1)  # (batch, P, 2·d_m)
        return torch.stack(future_tokens, dim=1)  # line 13 — (batch, Q, d_m)


# ---------------------------------------------------------------------------
# §III-G — Covariate-biased decoder
# ---------------------------------------------------------------------------

class CovariateBiasedDecoderBlock(nn.Module):
    """§III-G, Eq. 14-18 — causal self-attention, bias-guided cross-attention, MoE-FFN; post-norm.

    Eq. 14: Ŝ^(n) = LN( Ĥ^(n−1) + MSA_causal(Ĥ^(n−1)) )
    Eq. 15: C^(n) = LN( Ŝ^(n) + MCA_bias(Ŝ^(n), H_X^enc, H_X^enc; B) )
    Eq. 18: Ĥ^(n) = LN( C^(n) + MoE-FFN(C^(n)) )
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, cfg.attn_bias)
        self.norm1 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, cfg.attn_bias)
        self.norm2 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.moe = MoEFFN(cfg)
        self.norm3 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, h: torch.Tensor, h_x_enc: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """h (batch, Q, d_m), h_x_enc (batch, P, d_m), bias B (batch, Q, P) -> (batch, Q, d_m)."""
        s = self.norm1(h + self.dropout(self.self_attn(h, h, causal=True)))  # Eq. 14 — (batch, Q, d_m)
        c = self.norm2(s + self.dropout(self.cross_attn(s, h_x_enc, attn_bias=bias)))  # Eq. 15-17
        return self.norm3(c + self.dropout(self.moe(c)))  # Eq. 18 — (batch, Q, d_m)


class CovariateBiasedDecoder(nn.Module):
    """§III-G — refine Ĥ_Y with attention biased toward history patches with similar covariates.

    Eq. 13: B = H̃_{Z,f}^dec W^B (H̃_{Z,h}^dec)ᵀ ∈ R^{Q×P}
    "the covariate-derived bias guides each decoder token to focus more on historical target
     tokens associated with similar covariate conditions"

    EDUCATIONAL NOTE: B[q, p] is large when future patch q and historical patch p have similar
    (decoded) weather. Adding B to the attention logits (Eq. 16) makes future token q copy more
    from the target's behaviour in patch p — "it was this sunny last Tuesday; do what happened then".

    B is computed ONCE (Eq. 13 sits outside the per-block equations) and the same B is added for
    every head r (Eq. 16) and every block n.
    [UNSPECIFIED] W^B initialisation. Using zeros, so B = 0 at initialisation and the decoder starts
    as plain cross-attention; W^B still receives gradients and learns. Without scaling, a random
    W^B gives B entries of order √d_m that would dominate the attention logits at the start.
    Alternatives: Xavier init; dividing B by √d_m.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_b = nn.Parameter(torch.empty(cfg.d_model, cfg.d_model))  # W^B ∈ R^{d_m×d_m}
        if cfg.bias_init == "zeros":
            nn.init.zeros_(self.w_b)
        else:
            nn.init.xavier_uniform_(self.w_b)
        self.blocks = nn.ModuleList(CovariateBiasedDecoderBlock(cfg) for _ in range(cfg.n_layers))

    def covariate_bias(self, h_zt_dec: torch.Tensor, n_hist: int) -> torch.Tensor:
        """Eq. 13 — h_zt_dec (batch, P+Q, d_m) -> B (batch, Q, P)."""
        h_hist = h_zt_dec[:, :n_hist]  # H̃_{Z,h}^dec (batch, P, d_m)
        h_fut = h_zt_dec[:, n_hist:]  # H̃_{Z,f}^dec (batch, Q, d_m)
        return (h_fut @ self.w_b) @ h_hist.transpose(1, 2)  # (batch, Q, d_m) @ (batch, d_m, P) -> (batch, Q, P)

    def forward(self, h_y: torch.Tensor, h_x_enc: torch.Tensor, h_zt_dec: torch.Tensor) -> torch.Tensor:
        """h_y (batch, Q, d_m), h_x_enc (batch, P, d_m), h_zt_dec (batch, P+Q, d_m) -> Ĥ_Y^dec (batch, Q, d_m)."""
        bias = self.covariate_bias(h_zt_dec, h_x_enc.shape[1])  # (batch, Q, P)
        h = h_y  # Ĥ^(0) = Ĥ_Y
        for block in self.blocks:
            h = block(h, h_x_enc, bias)
        return h  # Ĥ_Y^dec = Ĥ^(N)


# ---------------------------------------------------------------------------
# §III — VOLT
# ---------------------------------------------------------------------------

class VOLT(nn.Module):
    """§III, Fig. 2 — VOLT: covariate-informed foundation model for power-system forecasting.

    "After normalizing the historical target series, a covariate mixer derives a target-relevant
     mixed covariate sequence. The target series, individual covariates, and mixed sequence are
     tokenized and encoded by a shared MoE encoder. A covariate decoder captures nonlinear
     covariate–target dependencies, after which an RNN connector generates initial future target
     representations that are refined by a covariate-biased decoder. A linear projection and
     inverse normalization then yield the forecast."  (§III, first paragraph)

    Composed of:
      RevIN (§III-A) · CovariateMixer (§III-B) · ResamplingTokenizer (§III-C) · Encoder (§III-D)
      CovariateDecoder (§III-E) · RNNConnector (§III-F) · CovariateBiasedDecoder (§III-G) · head (p.6)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.revin = RevIN(cfg.revin_eps)
        self.mixer = CovariateMixer(cfg.mcc_sigma, cfg.irls_iters, cfg.irls_ridge)
        self.tokenizer = ResamplingTokenizer(cfg)
        self.encoder = Encoder(cfg)
        self.covariate_decoder = CovariateDecoder(cfg)
        self.connector = RNNConnector(cfg)
        self.biased_decoder = CovariateBiasedDecoder(cfg)
        # p.6 — "a linear projection maps Ĥ_Y^dec to the prediction in the normalized space".
        # [PARTIALLY_SPECIFIED] Using: one shared Linear(d_m, L_P) per future token (each token = one patch).
        self.head = nn.Linear(cfg.d_model, cfg.patch_len)

    def forward(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        resolution_min: Optional[float] = None,
        cov_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Eq. 1 — Ŷ = F_θ(X, Z).

        Args:
            x: historical target X (batch, T)
            z: meteorological covariates Z over history + horizon (batch, T+H, C)
            resolution_min: sampling interval of x and z in minutes (default: 15, the pre-training grid)
            cov_mask: (batch, C) bool, True = real covariate (for batches with different C) — optional

        Returns:
            Ŷ (batch, H)
        """
        if resolution_min is None:
            resolution_min = self.cfg.base_resolution_min
        b, t_len = x.shape
        h_len = z.shape[1] - t_len
        assert h_len > 0, "z must cover the look-back window AND the forecast horizon (T+H steps)"

        # §III-A — RevIN on the target history
        x_bar, mu, sigma = self.revin.normalize(x)  # (batch, T), (batch, 1), (batch, 1)

        # §III-B — covariate mixer
        z_tilde, _ = self.mixer(x_bar, z, cov_mask)  # (batch, T+H)

        # §III-C — resampling + patching + shared projection
        h_x, h_z, h_zt, h_res = self.tokenizer(x_bar, z, z_tilde, resolution_min)
        # h_x (batch, P, d_m), h_z (batch, C, P+Q, d_m), h_zt (batch, P+Q, d_m)
        n_cov, n_tok, d = h_z.shape[1], h_z.shape[2], h_z.shape[3]

        # §III-D — one shared encoder, applied independently to each stream
        h_x_enc = self.encoder(h_x)  # H_X^enc (batch, P, d_m)
        h_z_enc = self.encoder(h_z.reshape(b * n_cov, n_tok, d)).reshape(b, n_cov, n_tok, d)  # H_Z^enc (batch, C, P+Q, d_m)
        h_zt_enc = self.encoder(h_zt)  # H̃_Z^enc (batch, P+Q, d_m)

        # §III-E — covariate decoder
        h_zt_dec = self.covariate_decoder(h_zt_enc, h_z_enc, cov_mask)  # H̃_Z^dec (batch, P+Q, d_m)

        # §III-F — RNN connector (Algorithm 1)
        h_y = self.connector(h_x_enc, h_zt_dec)  # Ĥ_Y (batch, Q, d_m)

        # §III-G — covariate-biased decoder
        h_y_dec = self.biased_decoder(h_y, h_x_enc, h_zt_dec)  # Ĥ_Y^dec (batch, Q, d_m)

        # p.6 — linear projection, then inverse resampling and inverse RevIN
        y_norm = self.head(h_y_dec).reshape(b, -1)  # (batch, Q, L_P) -> (batch, Q·L_P)
        y_norm = y_norm[:, :h_res]  # (batch, H') — drop right padding
        y_norm = resample_time(y_norm, h_len)  # (batch, H) — back to the input resolution
        return self.revin.denormalize(y_norm, mu, sigma)  # (batch, H)
