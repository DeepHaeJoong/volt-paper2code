# Reproduction Notes: VOLT — A Foundation Model for Universal Time-Series Forecasting of Power Systems

> This document records every implementation choice, whether the paper specified it,
> and what alternatives exist. If you're reproducing this paper, **read this first.**

---

## Paper

- **Title:** VOLT: A Foundation Model for Universal Time-Series Forecasting of Power Systems
- **Authors:** Yanshuo Ge, Yanzhen Zhou, Qinglai Guo (State Key Laboratory of Power Systems, Tsinghua University)
- **Year:** 2026
- **ArXiv:** https://arxiv.org/abs/2612.10678
- **Official code:** None found. The paper text and arXiv page link no repository, and no pretrained checkpoint is referenced.

---

## What this implements

The complete VOLT forward pass of §III / Fig. 2 in PyTorch:
- RevIN (Eq. 2)
- a covariate mixer that solves a time-weighted maximum-correntropy regression by IRLS (Eq. 3–5)
- a resampling-based patch tokenizer (§III-C)
- a shared post-norm Transformer encoder with top-2-of-12 MoE feed-forward layers (Eq. 6–10)
- a covariate decoder with inter-variable cross-attention (Eq. 11–12)
- the autoregressive MoE-RNN connector (Algorithm 1)
- a covariate-biased decoder whose cross-attention logits get a bilinear covariate bias B (Eq. 13–18)
- a linear head followed by inverse resampling and inverse RevIN

Also included: the AdamW set-up of §IV-A3, the MAE/RMSE/R² metrics of §IV-B1, and a sliding-window dataset skeleton. Pre-training itself (on a 432-file corpus that is not released) is not reproduced.

---

## Verified against

- [x] Paper equations: Eq. 2–18 were checked against the rendered PDF pages, because the text extraction garbled several equations.
- [x] Paper Algorithm box: Algorithm 1. The notebook asserts the one-patch-ahead indexing.
- [ ] Official code: none available.
- [ ] Well-known reimplementation: none known.
- [x] Shapes and behaviour: the walkthrough notebook asserts shapes, RevIN reversibility, MCC robustness to outliers, masking of padded covariates, Algorithm 1 indexing, decoder causality, and gradient flow. All checks pass on CPU.
- [ ] Numbers in Tables III–VII: **not verified**. They need the unreleased pre-training corpus.

---

## Unspecified choices

Every implementation choice the paper does not state explicitly. 31 items.

| # | Component | Our choice | Alternatives | Paper quote (if partial) | Section |
|---|-----------|-----------|--------------|--------------------------|---------|
| 1 | Positional encoding | Sinusoidal, added to all three token streams; positions 0..P+Q−1 shared | RoPE, learned, none | — (never mentioned) | §III-C/D |
| 2 | Attention heads | 8 (d_k = 32) | 4, 16 | "multi-head self-attention" | Eq. 6 |
| 3 | Activation φ in experts | GELU | ReLU, SiLU | "φ(·) denotes the activation function" | Eq. 9 |
| 4 | Dropout | 0.1 on attention weights and on sublayer outputs before each residual add | 0.0 | — | — |
| 5 | LayerNorm ε | 1e-5 | 1e-6 | — | — |
| 6 | Bias in Q/K/V/O projections | yes | no | — | Eq. 17 |
| 7 | Combining heads | concat + output projection W^O | — | Eq. 16 gives per-head O_r only | Eq. 16 |
| 8 | Encoder attention mask | none (bidirectional over patches, including future covariate patches) | causal | "temporal self-attention" | §III-D |
| 9 | Top-k weight renormalisation | not renormalised (Eq. 7–8 as written) | renormalise over the k selected | Eq. 7–8 | §III-D |
| 10 | MoE load-balancing / auxiliary loss | none | Switch-style balance loss, router z-loss | — | — |
| 11 | MoE-RNN internals | 12 GRU experts; a router on the window's mean input picks the top-2 per sample; output = Σ g_e · last state of expert e | single RNN + MoE-FFN; MoE inside RNN gates; per-step routing | "MoE-RNN", Fig. 2 "RNN Connector (MoE)" | §III-F, Alg. 1 |
| 12 | RNN cell, depth, hidden size | GRU, 1 layer, hidden = d_m | LSTM, vanilla RNN; more layers | — | Alg. 1 |
| 13 | Connector "Projection" | Linear(d_m, d_m) | MLP | "Projection(O)" | Alg. 1 line 7 |
| 14 | W^B initialisation | zeros (so B = 0 at start) | Xavier; scale B by 1/√d_m | — | Eq. 13 |
| 15 | Output head | one shared Linear(d_m, L_P) applied to every future token | Linear(Q·d_m, H) flatten head | "a linear projection maps Ĥ_Y^dec to the prediction" | p.6 |
| 16 | Tokenizer projection bias | yes | no | "Linear(·): R^{L_P} → R^{d_m}" | §III-C |
| 17 | Weight initialisation (all else) | PyTorch defaults | Xavier, N(0, 0.02) | — | — |
| 18 | RevIN affine parameters | none (Eq. 2 exactly) | learnable γ, β as in RevIN [23] | Eq. 2 | §III-A |
| 19 | RevIN std and ε | population std + 1e-5 | sample std | — | §III-A |
| 20 | Mixer kernel bandwidth σ | 1.0 (target is unit-variance after RevIN) | Silverman's rule on residuals; adaptive per iteration | "σ is the kernel bandwidth" | Eq. 4 |
| 21 | IRLS iterations / initialisation | 5 iterations, starting from the α-weighted least-squares solution | more iterations or a convergence tolerance; plain LS init | "efficiently solved by IRLS" | §III-B |
| 22 | Ridge term in IRLS | 1e-4 | 0 | — | Eq. 3–4 |
| 23 | Covariate scaling at model input | none (rely on dataset-level max-normalisation) | per-instance z-score of each covariate | only X is RevIN-normalised | §III-A, §IV-A1 |
| 24 | Resampling operators | upsampling: linear interpolation (align_corners=False); downsampling: window average (`area`) | align_corners=True; decimation | "linear interpolation or downsampling" | §III-C |
| 25 | Padding when T or H is not a multiple of L_P | zero-pad history on the left, horizon on the right | replicate-pad; truncate oldest history | — | §III-C |
| 26 | Training loss | MSE on the denormalised forecast | MAE, Huber; MSE in RevIN space | — | §IV-A3 |
| 27 | AdamW betas / ε / weight decay | (0.9, 0.999) / 1e-8 / 0.01, decay applied to all parameters | (0.9, 0.95); no decay on norms and biases | "AdamW" | §IV-A3 |
| 28 | LR schedule | constant 6e-5 | cosine or linear decay, warmup | "initial learning rate of 6×10⁻⁵" | §IV-A3 |
| 29 | Gradient clipping, precision, seed | none / fp32 / 0 | clip 1.0; bf16 (bf16 is used for the efficiency test, §IV-E) | — | — |
| 30 | Training-window stride | 96 steps | 1, 32 | — | §IV-A1 |
| 31 | Covariate variables and NWP source | user-supplied columns | solar irradiance, u/v wind, temperature (examples in §I) | "meteorological covariates" | §II-A |

Evaluation-only ambiguities, which affect how numbers are computed rather than the model:

| Item | Our choice | Note |
|------|-----------|------|
| Metric aggregation | pooled over all forecast points | Per-file averaging gives different R² |
| Evaluation window stride | 96 (day-ahead rolling, as in Fig. 3) | Not stated for Tables III–VI |
| Fine-tuning learning rate | not set | §IV-C1 gives only "5 epochs" |
| Max-normalisation of covariates | max \|value\| per column | §IV-A1 only says "time series ... normalized by their maximum values" |

---

## Known deviations

| Deviation | Paper says | We do | Reason |
|-----------|-----------|-------|--------|
| Parameter count | 97M (Table VII) | 67.2M with Table II values and our choices | Missing architectural details (likely the MoE-RNN, per-stream modules, or the head). We cannot close the gap without guessing. See the breakdown below. |
| Positional encoding added | not mentioned | sinusoidal | Without it the encoder ignores patch order, which is demonstrated in the notebook. |
| Ridge term added to IRLS | Eq. 3/4 have none | λ = 1e-4 | Keeps the C×C system solvable for constant or padded covariates. Its effect on well-conditioned problems is negligible. |

Parameter breakdown at the Table II configuration: encoder 19.7M, covariate decoder 19.7M, RNN connector 7.2M, biased decoder 20.6M, tokenizer and head < 0.1M. The 12 experts of 0.53M each in every MoE layer dominate: 9 MoE layers × 6.3M ≈ 57M.

---

## Expected results

From the paper. These are **not** reproduced here, because they need the unreleased corpus.

| Metric | Paper's number | Data | Conditions |
|--------|---------------|------|------------|
| RMSE | 0.0207 / 0.0567 / 0.0884 | load / PV / wind | zero-shot, Table III |
| MAE | 0.0137 / 0.0276 / 0.0609 | load / PV / wind | zero-shot, Table III |
| R² | 0.9782 / 0.9534 / 0.8727 | load / PV / wind | zero-shot, Table III |
| RMSE | 0.0198 / 0.0836 / 0.0867 | load / PV / wind | fine-tuned, full-shot, Table IV (different test window from Table III) |
| Params / memory / FLOPs | 97M / 409 MB / 6.0×10⁹ | — | T = 864, H = 96, C = 20, batch 1, bf16, Table VII |

All errors are on the max-normalised scale. Tables III and IV report different zero-shot numbers for VOLT, for example PV RMSE 0.0567 vs 0.0846. Table IV tests only on the last 73 days of each series (§IV-C), so its zero-shot column is not comparable with Table III.

**Note:** Exact reproduction of these numbers requires matching all unspecified choices above, the exact pre-training corpus, and the paper's random seeds.

---

## Debugging tips

1. **Router collapse.** With no load-balancing loss (item 10), one or two experts can take all tokens. Check the histogram of `MoEFFN.last_topk_indices`. If it collapses, add a balance loss and record it as a deviation.
2. **Attention dominated by B.** If you change `bias_init` to Xavier, B entries are of order √d_m ≈ 16 at initialisation and the biased cross-attention becomes nearly one-hot. Training may stall. Keep zeros, or scale B.
3. **Mixer instability.** `torch.linalg.solve` fails or returns huge W when covariates are constant, duplicated, or all-zero in the history. Keep the ridge term. Check that padded covariates are masked.
4. **Data leakage in the mixer.** W* must be fitted on history only (`z[:, :T]`). If you see suspiciously good validation scores, check this first.
5. **Off-by-one in Algorithm 1.** If future covariates seem to have no effect, check that `r_p` pairs target patch p with covariate patch p+1. The notebook has an assertion for this.
6. **Post-norm instability.** The equations specify post-norm. If deeper variants diverge, use warmup or pre-norm, and record the change as a deviation.
7. **Resolution mismatch.** Pass `resolution_min` for non-15-minute data. Otherwise a patch spans a different wall-clock time than in pre-training.

---

## Scope decisions

### Implemented
- Every component of §III (core contribution)
- Optimizer set-up and one training step (§IV-A3); type (a) paper, so this is a minimal example only
- MAE / RMSE / R² (§IV-B1)
- Windowed dataset skeleton and the few-shot split of §IV-C

### Intentionally excluded
- Baselines: TimesFM-2.5, Moirai 1.0/2.0, Chronos-1/2, Toto-2.0, Aurora; Informer, DLinear, PatchTST, iTransformer, UniMATS, PowerMamba
- Ablation variants 1–4 (Table VI)
- Efficiency benchmarking (Table VII)
- Full pre-training loop, checkpointing, distributed training

### Needed for full reproduction (not included)
- **Pre-training corpus** (§IV-A1): 432 series assembled from EIA [24], OPSD [25], GEFCom2012/2014 [26, 27], RTE [28], Elia [29], SMARD [30], two Chinese competition datasets [31, 32], and non-public provincial and municipal data, plus matching NWP covariates. Not released.
- **Evaluation set** (Table I): 15 EIA/OPSD files. They are public, but the exact files, date ranges and covariates are not specified.
- **The authors' architecture details** behind the 30M parameter gap.

---

## References

- [23] Kim et al., *Reversible instance normalization for accurate time-series forecasting against distribution shift*, ICLR 2022. The paper cites it for RevIN; we use only the Eq. 2 form, without the affine parameters.
- [19] Wu et al., *Aurora*, ICLR 2026. Source of the "repeat last token Q times" strategy used by ablation variant 3; not implemented.
- Vaswani et al., *Attention Is All You Need*, 2017. Source of the multi-head concatenation and sinusoidal encoding conventions used for the unspecified items 1 and 7.
