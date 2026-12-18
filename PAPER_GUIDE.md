# Paper guide: VOLT, section by section

*VOLT: A Foundation Model for Universal Time-Series Forecasting of Power Systems*, Ge, Zhou, Guo (2026), [arXiv:2612.10678](https://arxiv.org/abs/2612.10678)

This guide reads the paper in order. For each section it says what the section claims, the background you need, and where it lives in the code. Quotes are from the paper. Anything marked **(our choice)** is not in the paper.

---

## The paper in one paragraph

Power-system operators must forecast load, solar (PV) and wind output, often for **new** plants or areas with little history. Classic models are trained per dataset and need lots of history. General-purpose time-series foundation models (Chronos, TimesFM, Moirai, …) work zero-shot but use weather forecasts poorly, and weather is what drives PV and wind. VOLT is a foundation model built for this domain. It is pre-trained on 432 load, PV and wind series, and it is designed around **future meteorological covariates**. A per-sample robust regression finds the weather combination that best explains the target. Attention modules then use that combination to roll the forecast forward and to look up historical periods with similar weather. VOLT beats every foundation model it is compared with zero-shot, and beats supervised models even without fine-tuning, while being the smallest covariate-aware model compared (Table VII).

---

## Abstract and §I — Introduction

**Claims.** Three challenges (§I, mirrored in Fig. 1):
1. **Heterogeneous tasks.** Load, PV and wind behave differently. *Answer:* mixture-of-experts layers.
2. **Variable configurations.** Inputs differ in length, resolution and number of covariates. *Answer:* attention over patches, an RNN rollout, a resampling tokenizer, and attention across variables.
3. **Diverse, time-varying covariate–target relations.** Load rises with temperature in summer and falls with it in winter; wind power depends on the wind direction relative to the turbine yaw. *Answer:* the covariate mixer, covariate decoder, RNN connector and biased decoder.

**Background: foundation model.** A model pre-trained once on a broad corpus and then used on new tasks either *zero-shot* (no further training) or after light *fine-tuning*. For forecasting this means a new wind farm can get forecasts on day one.

**Background: zero-shot / few-shot / full-shot.**
- Zero-shot: no training data from the target series.
- Few-shot: a little, here 219 days (§IV-C).
- Full-shot: all available history, here about 5–6 years.

---

## §II-A — Problem formulation (Eq. 1)

$X \in \mathbb{R}^T$ is the target history, $Z \in \mathbb{R}^{(T+H)\times C}$ the covariates over history **and** horizon, $\widehat Y = F_\theta(X, Z) \in \mathbb{R}^H$ the forecast.

**Background.** The key fact is that $Z$ is $H$ steps longer than $X$. Numerical weather prediction (NWP) gives tomorrow's irradiance and wind today. Models that use only past covariates ("historical covariates", §I) waste this information.

**Code:** `VOLT.forward(x, z)` with `x: (B, T)` and `z: (B, T+H, C)`.

## §II-B — Solution framework (Fig. 1)

A map from each challenge to the components that address it. Read it after §III, when the component names mean something.

---

## §III — Method (Fig. 2)

The data flow, top to bottom of Fig. 2:

```
X ──RevIN──► X̄ ──┐
                  ├─► covariate mixer ─► Z̃ (mixed covariate, T+H steps)
Z ────────────────┘
X̄, Z, Z̃ ──resample + patch + shared Linear──► H_X (P tokens), H_Z (C×(P+Q) tokens), H̃_Z (P+Q tokens)
each stream ──shared MoE encoder──► H_X^enc, H_Z^enc, H̃_Z^enc
H̃_Z^enc attends over the C covariates of each patch ──covariate decoder──► H̃_Z^dec
H_X^enc + H̃_Z^dec ──RNN connector (Alg. 1)──► Ĥ_Y (Q initial future tokens)
Ĥ_Y ──covariate-biased decoder (attends to H_X^enc, bias from H̃_Z^dec)──► Ĥ_Y^dec
Ĥ_Y^dec ──Linear──► patches ──inverse resample, inverse RevIN──► Ŷ
```

With the paper's settings, T = 864 and L_P = 32 give P = 27 history patches; H = 96 gives Q = 3 future patches.

### §III-A — Normalization (Eq. 2)

$\bar X = (X - \mu(X)) / \sigma(X)$ per sample, undone at the end.

**Background: RevIN.** Each window is standardised with its own mean and std, so a 5 GW load area and a 50 MW wind farm look alike to the network. The model predicts *shape*; the scale is restored afterwards. Only the **target** is normalised this way. The paper says nothing about per-sample covariate normalisation. **(our choice: none)**

**Code:** `RevIN`. Eq. 2 has no learnable affine parameters, unlike the original RevIN paper.

### §III-B — Covariate mixer (Eq. 3–5)

Find $W \in \mathbb{R}^C$ so that $Z_h W \approx \bar X$ on the history, then apply it to the whole $Z$: $\widetilde Z = Z W^*$, a single "best weather proxy" series covering the horizon.

Two refinements of plain least squares (Eq. 3):
- **Maximum correntropy (MCC).** Maximise $\sum \exp(-e_t^2 / 2\sigma^2)$ instead of minimising $\sum e_t^2$. A bad measurement contributes at most 1, so it cannot drag the fit.
- **Temporal weights** $\alpha_t = (t-1)/(T-1)$. These run linearly from 0 for the oldest step to 1 for the newest, because the relation drifts (summer vs winter).

**Background: IRLS.** Iteratively reweighted least squares. Freeze per-step weights $w_t = \alpha_t \exp(-e_t^2/2\sigma^2)$, solve the weighted least-squares problem in closed form, recompute residuals and weights, and repeat.

**Why it matters.** The ablation that replaces the mixer with a plain average of covariates (variant 1) loses accuracy on every metric except wind R² (Table VI).

**Code:** `CovariateMixer`. It has no learnable parameters: W is solved fresh for each sample. σ, the iteration count and the ridge term are **(our choice)**.

### §III-C — Resampling-based tokenizer

Resample everything to the 15-min pre-training grid, cut into non-overlapping patches of $L_P = 32$, and map each patch to $d_m = 256$ with **one shared** linear layer.

**Background: patching** (PatchTST). Tokens are chunks of 32 steps rather than single steps. Sequences are 32× shorter, and each token carries local shape.

**Background: why resample.** The model learned that 96 steps make a day. Hourly input is interpolated to 15 minutes so that this still holds.

**Gap in the paper:** no positional encoding is mentioned anywhere. Self-attention without one cannot tell patch order (demonstrated in the notebook). **(our choice: sinusoidal)**

**Code:** `ResamplingTokenizer`, plus `src/utils.py`.

### §III-D — Encoder (Eq. 6–10)

A standard **post-norm** Transformer encoder, $\mathrm{LN}(x + \mathrm{sublayer}(x))$, in which every FFN is a mixture of experts: 12 experts, the top 2 per token, softmax router (Eq. 7–9). One encoder is **shared** by the target, each covariate separately, and the mixed covariate.

**Background: mixture of experts.** A router sends each token to 2 of 12 FFNs. The model has 12× the FFN parameters for 2× the compute. The paper's argument (§IV-B) is that load, PV and wind tokens end up with different experts, so one model can serve all three tasks **without being told which task it is**.

**Background: channel independence.** Each covariate is encoded as its own sequence, so the encoder does not depend on C.

**Code:** `EncoderBlock`, `Encoder`, `MoEFFN`. Number of heads, dropout and activation are **(our choice)**.

### §III-E — Covariate decoder (Eq. 11–12)

For **each patch separately**, the mixed-covariate token is a query over the $C$ individual covariate tokens of that patch: cross-attention along the variable axis, then MoE-FFN, N = 3 blocks. Cost is $O(C)$ per patch instead of the $O(C^2)$ of full inter-variable self-attention.

**Purpose.** The mixer is linear; wind power ∝ wind speed³ is not. This lets the model pull nonlinear information from whichever covariate matters. Removing it (variant 2) is the **worst** ablation in Table VI, which makes this the most important covariate component.

**Code:** `CovariateDecoderBlock`, `CovariateDecoder`. The notebook shows that masked padding covariates are ignored, so a batch can mix different C.

### §III-F — RNN connector (Algorithm 1)

Produces the $Q$ initial future target tokens **autoregressively**:
- the window starts as $[h^X_p ; \tilde h^Z_{p+1}]$, each history token paired with the *next* patch's covariate token;
- an RNN reads the window, and its last state is projected to a predicted future token;
- that token, paired with the next covariate token, is appended and the oldest entry dropped;
- this repeats Q times.

**Background: why not just repeat the last token?** That is Aurora's strategy (ablation variant 3), and it is worse. The rollout lets each future step react to the weather forecast for that step.

**Gap in the paper:** "MoE-RNN" is never defined. **(our choice: 12 GRU experts, window-level top-2 router)** This is the least certain part of the implementation and a plausible source of the parameter gap (67.2M here vs 97M reported).

**Code:** `MoERNN`, `RNNConnector`.

### §III-G — Covariate-biased decoder (Eq. 13–18)

A post-norm Transformer decoder over the $Q$ future tokens:
- causal self-attention (Eq. 14);
- cross-attention to the encoded target history $H_X^{enc}$, with an **additive bias** $B$ on the attention logits (Eq. 15–17);
- MoE-FFN (Eq. 18).

$B = \widetilde H^{dec}_{Z,f} W^B (\widetilde H^{dec}_{Z,h})^\top \in \mathbb{R}^{Q\times P}$ scores how similar the decoded weather of future patch $q$ is to that of history patch $p$. The same $B$ is used by every head and every block.

**Background: attention bias.** Adding a matrix to the logits before the softmax tilts attention toward chosen keys, as in ALiBi or T5. Here the effect is: "tomorrow afternoon looks like last Tuesday afternoon, so copy what the target did then." Removing $B$ (variant 4) hurts all metrics except wind R².

**Final step (p.6).** A linear layer maps each refined token to its 32 values, then resampling and RevIN are inverted.

**Code:** `CovariateBiasedDecoderBlock`, `CovariateBiasedDecoder`, end of `VOLT.forward`. W^B initialisation is **(our choice: zeros)**.

---

## §IV — Case study

### §IV-A — Data and training

- **Pre-training corpus:** 432 series (153 load, 113 PV, 166 wind), 81.6M steps, 15-min resolution, max-normalised. Sources are EIA, OPSD, GEFCom2012/2014, RTE, Elia, SMARD, Chinese competitions, and provincial data. Not released.
- **Evaluation set:** 15 files (Table I): 5 load, 5 PV and 5 wind regions in the US and Europe. Same and overlapping regions are excluded from pre-training to prevent leakage.
- **Training:** T = 864 (9 days), H = 96 (1 day), AdamW at lr 6×10⁻⁵, 10 epochs, batch 2048, one A100. Hyperparameters in Table II. The **loss is not stated**. **(our choice: MSE)**

**Code:** `configs/base.yaml`, `src/data.py`, `src/train.py`.

### §IV-B — Zero-shot vs foundation models (Table III, Fig. 3)

VOLT beats TimesFM-2.5, Moirai 1.0/2.0, Chronos-1/2, Toto-2.0 and Aurora on every metric. Its RMSE is 32.6% / 13.4% / 7.53% lower than Chronos-2, the runner-up, for load / PV / wind.

Two observations:
- Covariate-aware models generally beat univariate ones, which confirms that weather forecasts matter.
- VOLT is never told the task type, yet its forecasts show task-appropriate behaviour: PV is zero at night, load is periodic, wind is irregular. The paper credits the MoE routing.

**Code:** `src/evaluate.py` (MAE, RMSE, R² on the max-normalised scale).

### §IV-C — vs supervised models (Tables IV–V)

Compared with Informer, DLinear, PatchTST, iTransformer, UniMATS and PowerMamba, each trained per dataset:
- **Full-shot:** fine-tuned VOLT (5 epochs) is best, and zero-shot VOLT already beats all supervised models.
- **Few-shot** (219 training days): supervised models degrade sharply, e.g. Informer's load RMSE +93%, while VOLT barely changes.

Practical message: use VOLT zero-shot when history is scarce, and fine-tune when it is plentiful.

**Code:** `few_shot_split` in `src/data.py`.

### §IV-D — Ablation (Table VI)

| Variant | What is removed | Effect |
|---|---|---|
| 1 | MCC mixer → plain average of covariates | worse except wind R² |
| 2 | covariate decoder | **worst overall** |
| 3 | RNN connector → repeat last token (Aurora-style) | worse except wind R² |
| 4 | bias B | worse except wind R² |

Original VOLT is best on every metric except wind R². There, variants 1, 3 and 4 all score slightly higher (0.8881 / 0.8872 / 0.8846 vs 0.8727), while wind MAE and RMSE still favour the original.

### §IV-E — Efficiency (Table VII)

With T = 864, H = 96, C = 20, batch 1 and bf16, VOLT has 97M parameters, uses 409 MB of GPU memory and 6.0×10⁹ FLOPs. That is the fewest parameters, least memory and fewest FLOPs among the covariate-aware models compared. It has the second-fastest inference time, after Chronos-2. The paper attributes this mainly to the O(C) covariate attention.

---

## §V — Conclusion and future work

The authors list three directions:
- longer horizons, such as week-ahead;
- **probabilistic** forecasting, since VOLT is a point forecaster today;
- more data types, such as electricity prices.

---

## Reading checklist: what to look for if you reimplement it

- [ ] Where do positions come from? Not stated (§III-C/D).
- [ ] What exactly is "MoE-RNN"? Not stated (§III-F).
- [ ] What is the training loss? Not stated (§IV-A3).
- [ ] Is there a load-balancing loss for the MoE layers? Not stated.
- [ ] Why 97M parameters? Table II plus standard choices gives fewer.
- [ ] Which covariates, and from which NWP product? Not stated.

All of these are tracked in [REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md).
