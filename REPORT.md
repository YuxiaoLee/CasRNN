# Cascaded forecasting of electromagnetic time-domain responses: status report

*Status as of 2026-12-07. Each number gives its source: a log file in this repo, or
"re-run", meaning it was recomputed for this report with a script in this repo.*

## 1. Summary

**Task.** A structure is excited by a fixed input pulse. The task is to predict the late part
of its time-domain response from the early part, so the full-wave simulation can be
stopped early. The prediction is made in stages (a *cascade*): each stage forecasts the
next segment from the previous one.

**Main findings.**

1. **Cascades work on the dielectric and graphene datasets.** The best model on each
   reaches an MSE of 0.001–0.03 (§5).
2. **On freeform, every trained network loses to a closed-form linear predictor.** A
   per-channel ridge map from the 400-sample prefix to the 800-sample target scores
   **0.035** test MSE (re-run). The best end-to-end network, the PatchTST cascade, scores
   0.077. The BA / dual-branch model shown in the slides scores 0.089 (§6.2).
3. **"L1 is bad, L3/L4 are good" comes from the energy distribution, not from model
   quality.** Block 1 holds **88%** of the target energy. On blocks 2–4, every network's
   error is 82–100% of the error of predicting zero (§6.3). L3/L4 look small only because
   there is almost no signal left there.
4. **The context window ends 23 samples before the pulse peak.** In the input-length sweep
   from the slides (Fig. 1, re-run), the best linear predictor of a fixed target goes from
   R² = 0.22 at prefix 400 to **0.87** at prefix 600. The curve turns sharply at the
   peak (sample 423). Making the old L1 segment part of the input, as the slides propose,
   is the single largest available gain.
5. **The `BA_*` models do not do batch attention.** Their `InterBatchAttention` attends over
   time inside each sample (§7, `utils/check_batch_attention.py`). Every BA vs non-BA
   comparison so far therefore measures an extra temporal-attention block. Only the 2024
   `model/ba_at.py` attends across samples.

**Recommended next steps** are in §9. In short: report a linear baseline and per-block
relative error with every result, move the context past the peak, and fix or rename BA.

---

## 2. Problem setup

A structure is driven by a fixed pulse x(t). Its response y(t) is sampled at a fixed step.
The model sees the prefix y[0:p] and predicts y[p:p+H]. H is several times p, so the
forecast runs past the pulse and into the ring-down.

**Cascade.** The horizon is cut into K segments. Stage 1 maps the prefix to segment 1.
Stage k maps the output of stage k−1, or a concatenation of earlier outputs, to segment k.
The losses are:

* **L_k**: MSE on segment k.
* **concat**: MSE on the whole concatenated forecast, i.e. the length-weighted mean of the
  L_k.

There are two training modes:

* **joint**: end-to-end through the whole cascade on the concat loss (or on a weighted
  sum of the L_k).
* **detach**: stage by stage. Stage k is trained with stages 1…k−1 frozen.

The scheme follows cascaded-GRU forecasting. A reference implementation and its
pretrained GRU models are in `meta_train/fully_trained_model/`.

## 3. Datasets

| Dataset | Train / test | Channels × length | Scale in loader | Prefix → target, cascade windows (input→output) |
|---|---|---|---|---|
| Dielectric (`Ex_data_average_final_set.mat`) | 4000 / 1000 | 1 × 2500 | ×1000 | [100:300] → [300:1700]; 200→200, 400→400, 800→800 |
| New_Dielectric (`dataset.mat`) | 12000 / 2999 | 1 × 2500 | ×1000 | [100:500] → [500:2500]; 400→400, 400→400, 400→400, 800→800 |
| Graphene (`dataset_app3_new_5_diff.mat`) | 800 / 200 | 1 × 600 | — | [0:150] → [150:600]; 150→150, 300→300 |
| **Freeform, old version** (in the slides) | 50000 / 10000 | 3 × 2500 | — | [0:500] → [500:2500]; 500→250, 250→250, 500→500, 500→1000 |
| **Freeform, current** (`freeform_data.mat`) | 50000 / 10000 | 3 × 2000 (xx, xy, yy), dt = 0.1 fs, + 64×64 geometry image | ×10 | [0:400] → [400:1200]; 400→200, then 200→200 three times |
| OptoLLM 1M (side study, §8.1) | 900000 / 50001 / 49999 | 3 × 2000, generated on the fly | ×20 | same as current freeform |

The **freeform** traces are synthesised, not simulated in time. Each one is
`Re IFFT[S(f)·X(f)]`, where S(f) is the 61-point 600–1200 nm spectrum and X(f) is the CST
pulse (`dataset/input_fs.txt`). §6.5 explains why this matters.

The old 2500-sample freeform version and its logs are no longer on disk. The slide numbers
in §6.1 are quoted from the slides, and they cannot be compared directly with the current
version.

## 4. Models

| Name | File | Description |
|---|---|---|
| RNN | `model/RNN.py` | GRU encoder–decoder (seq2seq) per stage |
| SegRNN | `model/SegRNN.py` | RevIN + patch embedding → GRU encoder/decoder over patches |
| PatchTST | `model/PatchTST.py` | RevIN, overlapping patches (stride = patch/2), learnable positions, Transformer encoder, flatten head; one encoder per channel |
| PatchTST_CA | `model/PatchTST_CA.py` | PatchTST with alternating time and channel attention |
| BA_* | `model/BA_RNN.py`, `BA_SegRNN.py`, `BA_PatchTST.py`, `BA_PatchTST_CA.py` | The base model plus an `InterBatchAttention` block per layer. Intended to "calculate the attention score of data in the batch" (slides); see §7 for what it really does |
| BA_Patch_dual | `model/BA_Patch_dual.py` | Two branches: time patches and FFT-magnitude patches, fused by cross-attention. Inter-batch attention is optional and **off by default** |
| Stru+time | `model/Dual_patchtst.py` | Stage-wise PatchTST whose time tokens are modulated (multi-head FiLM) by a CNN embedding of the 64×64 geometry image |
| GRU (freeform) | `freeform_train/GRU/train.py` | Plain GRU cascade with teacher forcing option |
| PINN | `model/PINN_damped_osc.py` | Geometry image (optionally with the prefix) → parameters of 16 damped oscillators → signal |
| Foundation models | `freeform_train/Timer/` | LoRA / head fine-tuning of Sundial-128M, Timer-84M, TimesFM-2.0-500M, MOMENT-1-large and TimeMoE-200M on channel 0 |

## 5. Dielectric and graphene results

Each model was trained once with seed 42 for 50 epochs. The numbers are the last line of
each `logs/loss_log.txt`. The dataset is the one selected by the flag currently set at the
top of each script.

| Dataset | RNN | BA_RNN | SegRNN | BA_SegRNN | PatchTST | BA_PatchTST |
|---|---|---|---|---|---|---|
| New_Dielectric (test) | 0.0204 | 0.0218 | — | — | 0.0250 | **0.0170** |
| Dielectric (test) | — | — | 0.0023 | **0.0013** | — | — |
| Graphene | 0.276 (test) | 0.138 (test) | **0.0166** (val) | 0.0228 (val) | 0.0279 (val) | 0.0214 (val) |

The 2024 attention experiments in `meta_train/BA_at` reached 0.0155 test on Dielectric.
That run does use real batch attention (§7). `meta_train/self_at` diverged at epoch 9–10:
its loss jumped from 0.16 to about 0.9 and never recovered.

How to read this table:

* **BA is not consistently better.** It helps in 4 of 6 pairs and hurts in 2, from a single
  seed each. After §7, these differences measure an extra temporal-attention block, not
  batch attention.
* The graphene runs log validation loss only for the SegRNN and PatchTST families, so the
  graphene row mixes val and test numbers.

## 6. Freeform

### 6.1 What the slides reported (old 2500-sample version)

The setup was [0:500] → [500:2500], with stages 500→250, 250→250, 500→500 and 500→1000.
The model was BA_PatchTST trained jointly.

| Concat | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| 0.0043 | 0.0263 | 0.0043 | 0.0006 | 0.0006 |

The slides concluded that L3 and L4 are good, L2 is OK and L1 is bad. They proposed two
fixes: feed L1 in as input instead of predicting it, and sweep the input length. §6.3
argues that the first conclusion comes from how the signal energy is distributed. §6.4
carries out the sweep.

### 6.2 Current benchmark (T = 2000, [0:400] → [400:1200])

All rows use the same 10 000-sample test split and MSE in ×10 units over 3 channels × 800
samples. R² = 1 − MSE / 0.3389, where 0.3389 is the MSE of predicting zero.

| Model | Test MSE | R² | Source |
|---|---|---|---|
| Predict zero | 0.3389 | 0 | re-run |
| **Ridge (OLS), per channel, λ tuned on val** | **0.0350** | **0.897** | re-run, `utils/prefix_sweep_ols.py --prefixes 400 --tg_start 400` |
| Ridge, λ = 1e-8 (coarser grid) | 0.0384 | 0.887 | `freeform_train/PatchTST/logs/residual_ridge.txt` |
| Ridge (λ = 1e-8) + PatchTST trained on the residual | 0.0373 | 0.890 | same file |
| … + geometry image | 0.0369 | 0.891 | `.../residual_geom.txt` |
| PatchTST cascade (4 × 200) | 0.0772 | 0.772 | `freeform_train/PatchTST/logs/loss_log.txt` |
| Stru+time (PatchTST + geometry image, 300 epochs) | 0.0800 | 0.764 | `freeform_train/Stru+time/logs/loss_log.txt` |
| BA_Patch_dual, joint, concat loss | 0.0886 | 0.739 | `freeform_train/BA_PatchTST/logs/loss_log.txt` |
| GRU cascade | 0.097 (val, no test logged) | — | `freeform_train/GRU/logs_gru/loss_log.txt` |
| Sundial-128M, direct 800-step head, channel 0 only | 0.102 (val) | — | `freeform_train/Timer/models_timer_direct/loss_log.txt` |
| Timer-84M, stage-wise, channel 0 only | 0.139 (val) | — | `freeform_train/Timer/models_timer/loss_log.txt` |
| PINN, 16 damped oscillators | did not converge: val reconstruction MSE stayed at ≈1.1 for 80 epochs | — | `freeform_train/PINN/logs/loss_log.txt` |

**The linear map wins by a factor of two over every network trained end to end.** The
residual runs show that a network can still add something on top of a linear prior, but
only about 4% (0.0384 → 0.0369). That gain was measured against the weaker λ = 1e-8 prior.
Retuning λ alone (0.0350) beats both residual runs.

![BA_Patch_dual prediction, test sample 1000](freeform_train/BA_PatchTST/figs/sample_pred.png)

*BA_Patch_dual on test sample 1000: target (blue) and prediction (orange) over
[400:1200]. The first ~150 samples are tracked. After that the prediction falls toward zero
while the target keeps ringing.*

### 6.3 Why L1 looks bad and L3/L4 look good: energy per block

Re-run on the test split. "Relative error" is L_k divided by the predict-zero MSE of the
same block. A value of 1.0 means the model is no better than predicting zero. The ridge
column uses the logged λ = 1e-8 fit from `residual_ridge.txt`.

| Block | Samples | Predict-zero MSE | Share of target energy | BA_Patch_dual rel. err | Stru+time rel. err | Ridge rel. err |
|---|---|---|---|---|---|---|
| L1 | 400–600 | 1.199 | **88.4%** | 0.186 | 0.153 | **0.021** |
| L2 | 600–800 | 0.133 | 9.8% | 0.82 | 0.85 | 0.80 |
| L3 | 800–1000 | 0.0195 | 1.4% | 0.96 | 0.99 | 0.96 |
| L4 | 1000–1200 | 0.0037 | 0.3% | 0.98 | 1.00 | 0.90 |

* **Absolute L_k falls by about 60× from L1 to L4 only because the signal decays.** On
  blocks 3 and 4 every model, linear or not, is close to predicting zero. Block 4 is only
  about 3× above the numerical floor of the traces: mean power beyond sample 1250 is
  1.1e-3 (re-run).
* **Almost all of the concat loss comes from block 1.** There the linear map has 7–9×
  lower relative error than the networks.
* The slide numbers in §6.1 decay in the same way from L1 to L4. The old data are no
  longer available, so the same breakdown could not be computed for them.

**Recommendation.** Report the per-block relative error (NMSE) next to the absolute L_k.
Absolute per-block MSE rewards blocks that contain nothing.

### 6.4 Input-length sweep (the open item from the slides)

`utils/prefix_sweep_ols.py`, re-run. The target is fixed at y[600:1200], so every point
predicts the same quantity. The model is the best linear predictor, a per-channel ridge
with λ picked on a 10% validation split.

![Prefix sweep](docs/figs/prefix_sweep_ols.png)

*Fig. 1. Top: mean trace power on the test split (log scale). The pulse peak is at sample
423 and the shaded band is the fixed target. Bottom: test R² against prefix length.*

| Prefix p | 100 | 200 | 300 | 350 | **400** | 423 (peak) | 450 | 500 | 550 | **600** |
|---|---|---|---|---|---|---|---|---|---|---|
| Energy of [0:1200] inside the prefix | 0.04% | 0.13% | 5.5% | 18% | 39% | 51% | 64% | 81% | 89% | 93% |
| Test R² on y[600:1200] | 0.04 | 0.07 | 0.09 | 0.11 | **0.22** | 0.31 | 0.44 | 0.65 | 0.78 | **0.87** |

* **The curve is flat before the peak and steep after it.** The first half of the current
  prefix holds 0.13% of the energy. The current context of 400 stops just before the
  steep part.
* **"Use L1 as input" means p = 600.** It lifts even a linear model from R² 0.22 to 0.87 on
  the same target. This is the largest single improvement available, and it costs only
  200 more simulated samples (20 fs).
* Plotting the trained cascades on the same axes is the natural follow-up: retrain at
  p ∈ {400, 450, 500, 600}. A network is worth keeping only where it beats this curve.

### 6.5 Why a linear map is so hard to beat on this dataset

These facts come from an earlier analysis (September–October 2026) of the IFFT generator
script, which is outside this repo. They were not re-run for this report.

* **The traces are linear in a low-dimensional basis.** Each trace is Re IFFT[S·X], and
  only about 50 FFT bins fall inside the 600–1200 nm band. Each channel therefore lies in
  a ~100-dimensional subspace: σ₁₀₀/σ₁ ≈ 4e-9, which is the float32 floor. The map from
  prefix to suffix is linear in principle, only ill-conditioned. More data cannot change
  this.
* **The spectra include a fixed ~27 fs delay** (5th percentile of group delay; the median is
  32 fs). This is consistent with a reference plane about 4 µm above the surface that was
  never de-embedded. Much of the 40 fs prefix is therefore propagation dead time, not
  structure response. De-embedding it would move the informative part of the trace into
  the prefix.
* **The modes are broad and overlap.** The median Q is about 21 (f₀ ≈ 343 THz, linewidth
  ≈ 17 THz inside a 250 THz band). Prony / LPSVD pole extrapolation from the post-peak
  signal did worse than predicting zero in every fit window tried. A pole-based physics
  prior is not an easy alternative on this data.

### 6.6 A modelling detail worth an ablation

Every PatchTST variant (`PatchTST`, `PatchTST_CA`, `BA_PatchTST`, `BA_PatchTST_CA`,
`BA_Patch_dual`, `Dual_patchtst`) normalises each input window per sample with RevIN.
None of them restores the scale on the output: the de-normalisation line is commented
out or replaced by `y_pred = y_pred`. The network sees only the *shape* of the prefix, never its amplitude,
and has to infer the output amplitude from shape alone.

For a linear response the output scales with the input. Removing the input scale turns an
exactly linear problem into a non-linear one. This is a plausible contributor to the gap
to OLS. It has not been tested. Two cheap ablations:

* (a) restore the scale on the output (the standard RevIN de-normalisation);
* (b) keep the normalisation but feed log σ and μ to the head as an extra token.

## 7. Batch attention check

The slides describe BA as "calculate the attention score of data in the batch". Every
`InterBatchAttention` module (in `BA_RNN`, `BA_SegRNN`, `BA_PatchTST`, `BA_PatchTST_CA`
and `BA_Patch_dual`) is implemented as follows:

```python
self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout)   # batch_first=False
def forward(self, x):            # x: [B, T, D]
    x = x.transpose(0, 1)        # [T, B, D]
    attn_out, _ = self.attn(x, x, x)
```

With `batch_first=False`, `nn.MultiheadAttention` reads its input as
[sequence, batch, embed]. After the transpose the sequence axis is **T**, so the attention
runs over time patches inside each sample. The samples never interact.

`utils/check_batch_attention.py` checks this directly. It replaces samples 1…B−1 of a
batch with new data and measures the change in sample 0's output:

| Module | max \|Δ output of sample 0\| | Mixes samples? |
|---|---|---|
| BA_PatchTST, BA_PatchTST_CA, BA_Patch_dual (inter-batch on), BA_SegRNN, BA_RNN | **0** (exactly) | no |
| `ba_at.SelfAttention` (2024, `meta_train/BA_at`) | 4.9 | yes |
| Control: the same `nn.MultiheadAttention` on [B, T, D] without the transpose | 2.7 | yes |

**What this means for the results.**

* Every BA vs non-BA comparison in §5 and §6 measures extra temporal self-attention + FFN
  blocks: one per layer in the PatchTST variants, one in total in BA_RNN and BA_SegRNN.
  None of them measures batch attention.
* The freeform BA_Patch_dual run also used the default `use_inter_batch_attn=False`. It is a
  dual-branch (time + spectrum) PatchTST.
* The 2024 `ba_at.py` model, which does attend across samples, is the only real BA result
  (0.0155 on dielectric).

**If batch attention is wanted**, dropping the `transpose` in `InterBatchAttention` makes it
attend across samples at each token position (the control row above). Real batch attention
makes a sample's prediction depend on which other samples share its batch, so test results
then depend on batch size and order. A cleaner version is to attend to a fixed memory of
training samples (retrieval-style). That works at batch size 1 and makes the comparison
reproducible.

## 8. Side studies

### 8.1 OptoLLM 1M freeform set

`dataset_process/optollm_freeform.py` generates traces on the fly from a separate
1M-sample freeform spectral set. That set is an Au/SiO₂/Au MIM simulated in Lumerical and
de-embedded to the pattern top. It is **not** a superset of the 60k set: none of the 60k
geometries appear in it.

The generator uses a Gaussian pulse (f₀ = 302.3 THz, σ_f = 34 THz, t₀ = 20 fs) and the
same [0:400] → [400:1200] window. Baselines on the full test split
(`utils/results/optollm_baselines.json`):

| | NMSE | Blocks L1 / L2 / L3 / L4 |
|---|---|---|
| OLS (λ = 1e-13) | 0.085 | 0.027 / 0.91 / 0.91 / 0.70 |
| Geometry only (OptoLLM spectral model → same transform) | 0.131 | 0.114 / 0.34 / 0.60 / 0.80 |

The prefix wins block 1 and the geometry wins blocks 2–3. A model that combines the
prefix with geometry has a real target on this data, which the 60k set does not offer.

### 8.2 Time-varying photonics screen (`tv_fdtd/`)

This study asked whether there is a learning problem in dynamically modulated resonators:
store light, shift its frequency by ramping free carriers, then release it.

**Setup.** A 1D DBR cavity with an Si defect, Q = 85, 320 and 1172. The full-wave
reference is Lumerical with a custom C++ time-varying Drude material plugin
(`tv_fdtd/lumerical_plugin/`). The plugin was validated against TMM on a static slab, with
a T error of 4e-5.

**Grid.** 5 index changes (Δn up to −0.3) × 10 rise times × 3 cavities (150 points in
`runs/screen/results_table.csv`), plus calibration and resolution-check runs.

**Result.** Quasi-static coupled-mode theory (TCMT) whose adiabatic invariant is the
carrier-weighted energy U·ω matches the full-wave result closely:

* energy error ≤ 0.15% and spectral error ≤ 1.5% for rise times ≥ 5 optical cycles;
* up to ~4% for rise times ≤ 2 cycles.

The textbook photon-number TCMT carries an energy error of up to 8% that does not go away
for slow ramps (6% for rises ≥ 5 cycles, still 5% at ≥ 50 cycles).

**Verdict.** For the 1D single-mode case a cheap physical model is enough, so there is no
learning niche. The open cases are multimode, spatially non-uniform pumping and 2D/3D
metasurfaces. Figures: `tv_fdtd/figs/check1_conversion.png`,
`tv_fdtd/figs/check2_tcmt_error.png`.

### 8.3 CST automation (`CST/`)

These scripts drive CST Studio from Python. They set geometry parameters, run the
solver, and export port time signals (`.a`/`.b`/`.c` files). They are Windows-only, and the
paths in `user_setting.py` are hard-coded.

## 9. Recommended next steps

In rough order of value per effort:

1. **Always report a linear baseline and per-block relative error.** Report the ridge
   map's MSE next to every freeform number, along with the L1–L4 NMSE (§6.3). These cost
   seconds to compute and settle whether a network is adding anything.
2. **Move the context past the peak.** Do the slide's "use L1 as input" (p = 600), or at
   least p ≥ 450. Then retrain the cascade at p ∈ {400, 450, 500, 600} and plot it against
   Fig. 1.
3. **Decide what BA should be.** Either fix the transpose and evaluate with a fixed memory
   bank (§7), or rename the current blocks as extra temporal attention. Either way, re-read
   the BA rows in §5 with this in mind.
4. **Run the RevIN de-normalisation ablation (§6.6).** It is a one-line change in the model
   files.
5. **For the freeform data itself:** de-embed the ~27 fs reference delay before
   synthesising traces. Consider whether a dataset whose traces are linear by construction
   can show a learning advantage at all. The OptoLLM set (§8.1), where geometry carries
   information that the prefix lacks, is the more promising testbed for a
   prefix + geometry model.

## Appendix: reproducing the numbers in this report

| Number | Command (repo root, `taskset -c 0-7,12-31` on the lab box) |
|---|---|
| Fig. 1, §6.4 table | `python utils/prefix_sweep_ols.py` → `utils/results/freeform/prefix_sweep_ols.json` |
| Ridge 0.0350 (§6.2) | `python utils/prefix_sweep_ols.py --prefixes 400 --tg_start 400 --tg_end 1200 --out_json /tmp/ols.json --out_png /tmp/ols.png` |
| §7 table | `CUDA_VISIBLE_DEVICES="" python utils/check_batch_attention.py` |
| §6.3 block energies | the predict-zero MSE of each 200-sample block of `test[:, :, 400:1200] * 10` |
| Everything else | the `loss_log.txt` / `residual_*.txt` files named in each table |
