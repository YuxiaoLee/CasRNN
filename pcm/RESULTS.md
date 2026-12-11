# PCM switching: dataset v1, learning curve, model comparison

Results as of 2026-12-10. The simulator is validated in `VALIDATION.md`. Everything below can be regenerated with the commands in `README.md`. Final runs are in `results/runs.jsonl`: tags `lc2`, `cmp2`, `lc2_16k36`, `lc2_40k`, `pst1` (PatchTST and fp32 controls), `scale1` (Transformer data scaling) and `ood1` (out-of-distribution splits).

## 1. Dataset v1 (`gen_dataset.py`)

- **Device.** A GSST pixel on a doped-Si heater: the validated stack with a 3 µm BOX and measured GSST thermal conductivity.
  - Heater width W is log-uniform in 3–30 µm, with the PCM at 0.7 W.
  - The drive is a constant voltage. The heater TCR is 1e-3 /K, so dissipated power sags as the heater heats.
- **Event.**
  - One to three trapezoidal pulses, with probabilities 50 / 35 / 15 %.
  - Pulse width is log-uniform in 0.3–10 µs. Rise is 10–300 ns and fall is 10 ns–5 µs.
  - Amplitude is 0.7–1.8× the melting onset for that heater width and pulse width (`data/v1/threshold_table.json`).
  - The window is 0–50 µs on a 0.1 µs grid, and the device is then simulated until it is below 500 K.
- **History.** Each chain is four events on one device. Every event starts from the previous settled phase map, except with probability 0.4, when it starts fully crystalline.
- **Size.** 20,000 events in 5,000 chains, split by chain into 16k / 2k / 2k for train / val / test.
  - A further 20,000 events (chains 5000–9999, `data/v1b/`) are used only for the 32k-event point of the learning curve.
  - Generation takes about 6 s of CPU per event, which is about 70 min per 20k events on 26 cores.
- **Contents.**
  - 8 channels: P_nom, P_diss, T_heater, T_pcm_mean, T_pcm_max, X_mean, liq_frac and R at 1550 nm.
  - Initial and final crystalline maps on a normalized 32×16 grid, plus scalars.
- **Statistics.**
  - 68 % of events change the phase state: 60 % amorphize and 8 % recrystallize.
  - Final crystalline fractions cover 0–1.
  - The median peak GSST temperature is 1134 K; 2.8 % of events exceed 1600 K.
  - Reflectance is not monotonic in the crystalline fraction, because of thin-film interference. R alone does not determine the state.

## 2. Tasks and models (`train_pcm.py`)

- **emu (emulator).** Inputs are the heater width, the initial phase map and the full drive. The model predicts all traces and the final map.
- **fc (forecast under partial observation).** The phase map is hidden. Inputs are the heater width, the measured R0, the full drive, and the observable channels (P_diss, T_heater, R) up to 10 µs. Scoring starts after 10 µs.
- **Baselines.**
  - Persistence.
  - Ridge, an LTI Green's-function fit: 100 drive lags plus 8 long bins, multiplied by [1, z, z²] where z is the normalized log W.
- **Networks.** GRU, TCN and Transformer have 1.5–2.1 M parameters; the PatchTSTs have 4.7–5.8 M, most of it in the flatten head. All are trained for 24k steps at batch 64 with AdamW and a one-cycle schedule, and the checkpoint with the best validation loss is kept.
  - GRU (2×192, causal).
  - Causal TCN (dilated convolutions with FiLM conditioning).
  - Patch Transformer (non-causal, patch 1 µs). All channels and the drive share one token.
  - PatchTST, channel-independent, built as `../model/PatchTST.py`: per-channel RevIN, overlapping patches, and a per-channel Transformer and flatten head. The RevIN de-normalization, which the repo version skips, is applied. Forecast task only: each observed channel sees only its own first 10 µs, as in Cas_RNN.
  - PatchTST + drive. Still channel-independent (one shared Transformer, one token sequence per output channel), but every token also carries the drive on its patch.
  - PatchTST + drive with channel attention (5.8 M parameters, Section 3 only). Each layer first attends across the channels within a patch, then along time within each channel.
  - GRU, TCN and Transformer can optionally learn only the residual on top of the ridge prediction (`--residual`).
- **Precision.** TCN and Transformer were trained under bf16 autocast, the GRU in fp32. Retraining the Transformer in fp32 changes its errors by at most 11 % (heater T 3.40 → 3.36 K emulator, 3.80 → 3.60 K forecast; forecast R 0.0085 → 0.0076). It stays about 2× behind the GRU on R, so precision does not explain the ranking.

## 3. Learning curve: how much data

The model is a GRU on the emulator task, scored on the fixed test set of 2,000 events. Each metric is the mean absolute error over the test events. Sizes of 2k events and below are the mean of two seeds.

| training events | 500 | 1k | 2k | 4k | 8k | 16k | 16k* | 32k* |
|---|---|---|---|---|---|---|---|---|
| heater T (K) | 4.41 | 3.29 | 2.36 | 2.17 | 1.84 | 1.86 | 1.69 | 1.60 |
| X(t) | 0.0209 | 0.0141 | 0.0088 | 0.0072 | 0.0056 | 0.0050 | 0.0052 | 0.0044 |
| R(t) | 0.0175 | 0.0123 | 0.0072 | 0.0060 | 0.0044 | 0.0040 | 0.0041 | 0.0036 |
| final X, switched events | 0.0361 | 0.0228 | 0.0128 | 0.0087 | 0.0063 | 0.0046 | 0.0049 | 0.0044 |
| final R, switched events | 0.0285 | 0.0198 | 0.0112 | 0.0081 | 0.0059 | 0.0046 | 0.0047 | 0.0043 |

\* These two columns use 36k training steps, so that 16k and 32k events are compared at the same training budget.

![learning curve](figures/learning_curve_emu.png)

- **1k–8k events.** Each doubling cuts the final-state errors by 27–44 % (local exponents −0.46 to −0.83) and the trace errors by 8–41 %.
- **8k → 16k events, at 24k steps.** The final-state errors still fall 22–27 % and X(t) and R(t) about 10 %, but heater T does not move (1.84 → 1.86 K). It improves only with more steps (1.69 K at 36k), so for heater T the limit is the training budget, not the data.
- **16k → 32k events, at the same budget.** Doubling gives only 5–15 %: exponents of −0.08 to −0.24. The knee is at **about 16–32k events**.
- **Recommendation.**
  - 20k events (v1) is enough for this event family and model size.
  - Use the 40k set when the last ~10 % matters.
  - Past that, gains should come from the model, not more data. The remaining final-state error, about 0.4 % in crystalline fraction, is consistent with propagated temperature error: about 1.7 K against the ~100 K vertical gradient across the GSST shifts the melt depth by a few nm.
- **The ridge-residual hybrid** helps only at 1k events and below (final X 0.018 vs 0.023 at 1k). From 2k events the plain GRU learns the thermal response itself and is better.

**Does more data help the Transformer family?** Same setup as the starred columns: 16k vs 32k events, 36k steps, v1 test set (`run_lc.sh scale`, `plot_results.py scale_table`).

| model | heater T (K) | X(t) | R(t) | final X, switched |
|---|---|---|---|---|
| GRU | 1.69 → 1.60 (−5 %) | 0.0052 → 0.0044 (−15 %) | 0.0041 → 0.0036 (−12 %) | 0.0049 → 0.0044 (−11 %) |
| Transformer | 2.99 → 2.94 (−2 %) | 0.0088 → 0.0082 (−8 %) | 0.0073 → 0.0067 (−8 %) | 0.0092 → 0.0068 (−27 %) |
| PatchTST + drive | 2.24 → 2.18 (−3 %) | 0.0117 → 0.0108 (−8 %) | 0.0093 → 0.0084 (−10 %) | 0.0096 → 0.0069 (−28 %) |
| PatchTST + drive, channel attention | 2.43 → 2.37 (−3 %) | 0.0111 → 0.0099 (−11 %) | 0.0091 → 0.0080 (−13 %) | 0.0099 → 0.0071 (−28 %) |

- **Trajectories.** Doubling the data helps the Transformer family no more than the GRU: 2–3 % on heater T and 8–13 % on X(t) and R(t). At 32k events all three are still behind the GRU trained on 16k: 1.3–1.7× on heater T, 1.6–2.1× on X(t), 1.6–2.0× on R(t). Since the GRU improves too, the gap does not close.
- **Final state.** Here the Transformer family gains more (27–28 % against the GRU's 11 %). Against the GRU at the same size, the gap narrows from 1.9–2.0× to 1.5–1.6×.
- **Channel attention** changes the channel-independent PatchTST + drive by at most 10 %: better on X and R, worse on heater T and the final state. Mixing channels alone does not close the gap.
- **Conclusion.** Lack of data is not why the Transformers trail on trajectories. The causal recurrent state, which carries the hidden phase and the thermal history from step to step, is the likelier reason. It is also what lets the GRU carry over to more pulses than it was trained on (Section 6).

## 4. Model comparison (16k training events)

Emulator (initial phase map known):

| model | heater T (K) | GSST max T (K) | X(t) | R(t) | final X | final R | final map |
|---|---|---|---|---|---|---|---|
| persistence | 217 | 250 | 0.301 | 0.202 | 0.343 | 0.223 | 0.346 |
| ridge (LTI) | 17.0 | 20.3 | 0.178 | 0.144 | 0.343 | 0.223 | 0.346 |
| TCN | 3.73 | 4.32 | 0.0120 | 0.0094 | 0.0096 | 0.0082 | 0.0134 |
| Transformer | 3.40 | 3.92 | 0.0098 | 0.0079 | 0.0068 | 0.0059 | 0.0111 |
| PatchTST + drive | 2.70 | 3.45 | 0.0133 | 0.0110 | 0.0072 | 0.0065 | 0.0112 |
| **GRU** | **1.86** | **2.16** | **0.0050** | **0.0040** | **0.0037** | **0.0037** | **0.0080** |

Forecast (phase map hidden, observations to 10 µs, scored after 10 µs):

| model | heater T (K) | GSST max T (K) | X(t) | R(t) | final X | final R | final map |
|---|---|---|---|---|---|---|---|
| persistence / train mean | 246 | 164 | 0.358 | 0.052 | 0.349 | 0.199 | 0.399 |
| ridge (LTI) | 13.9 | 17.3 | 0.201 | 0.144 | 0.349 | 0.199 | 0.399 |
| PatchTST (repo design: own past only) | 48.8 | – | – | 0.0508 | – | – | – |
| TCN | 3.64 | 4.47 | 0.0137 | 0.0080 | 0.0095 | 0.0055 | 0.0139 |
| Transformer | 3.80 | 4.73 | 0.0147 | 0.0085 | 0.0103 | 0.0065 | 0.0149 |
| GRU + ridge residual | 3.41 | 4.32 | 0.0120 | 0.0063 | 0.0086 | 0.0053 | 0.0130 |
| PatchTST + drive | 3.28 | 3.19 | 0.0238 | 0.0114 | 0.0093 | 0.0054 | 0.0137 |
| **GRU** | **2.57** | **3.04** | **0.0075** | **0.0039** | **0.0067** | **0.0038** | **0.0111** |

A dash means the model cannot predict that quantity: the repo-design PatchTST only extends the channels it observes.

Forecast errors after 10 µs, split by whether the drive continues past 10 µs (`plot_results.py fc_split`). Each cell is heater T (K) / R.

| model | all (2000) | drive after 10 µs (691) | cooling only (1309) |
|---|---|---|---|
| hold the value at 10 µs | 246 / 0.052 | 366 / 0.137 | 182 / 0.0071 |
| PatchTST (repo design) | 48.8 / 0.0508 | 107 / 0.108 | 18.2 / 0.0204 |
| the same, trained and tested on cooling-only events | – | – | 3.54 / 0.0039 |
| TCN | 3.64 / 0.0080 | 5.28 / 0.0119 | 2.78 / 0.0059 |
| Transformer (fp32) | 3.60 / 0.0076 | 6.41 / 0.0146 | 2.11 / 0.0040 |
| PatchTST + drive | 3.28 / 0.0114 | 5.83 / 0.0231 | 1.94 / 0.0052 |
| **GRU** | **2.57 / 0.0039** | **4.06 / 0.0066** | **1.78 / 0.0024** |

Final-state error distribution for the GRU:

| task | median | p90 | p99 | test events within 0.01 |
|---|---|---|---|---|
| emulator | 0.0012 | 0.008 | 0.039 | 93 % |
| forecast | 0.0018 | 0.014 | 0.082 | 86 % |

- **Thermal part.** It is close to LTI, but ridge still misses by 14–17 K. The misses come from TCR droop, latent heat and phase-dependent properties.
- **Phase-dependent quantities.** Crystalline fraction, reflectance and final state are threshold-like and history-dependent. Ridge is no better than persistence there, and the networks are 20–50× better.
- **Hidden state.** The forecaster recovers it from R0 and 10 µs of electrical and optical signals. Its final-state error is 1.8× the emulator's, which has X0 given.
- **Ranking.** The GRU beats the TCN and the Transformer by about 2× at equal parameters and steps. The Transformer trains about 8× faster.
- **Channel-wise PatchTST (repo design).** It is 19× worse than the GRU on heater T (48.8 vs 2.57 K) and 13× worse on R.
  - It sees no drive, so it cannot know about drive after 10 µs (35 % of test events). It also hedges between "another pulse" and "none" on events that only cool, where its R error (0.0204) is worse than holding the 10 µs value (0.0071).
  - Trained and tested only on cooling-only events, which is the Cas_RNN setting of free evolution, it reaches 3.5 K and R 0.0039. That is still 2.0× and 1.6× the GRU's errors on the same events.
  - It cannot predict the hidden channels or the final state at all.
- **PatchTST + drive.** It has the second-best heater T in both tasks (2.70 K emulator, 3.28 K forecast), but it is the worst network on crystalline fraction (X(t) 0.0133 vs the GRU's 0.0050 in the emulator, 0.0238 vs 0.0075 in the forecast) and on R. Channel independence costs exactly the coupled quantities: in the forecast task the hidden X channel cannot look at the observed T and R.

![forecast examples](figures/pred_gru_fc_n16000_s0.png)

The prediction figures show one random test event per outcome class, plus the model's worst final-X error.

**Failure modes.**

- **Partial amorphization followed by regrowth during cooling** (for example test event 1756). The GRU misjudges how much regrows. In the forecast task its crystalline fraction can drift upward after 30 µs, when the device is too cold for any kinetics. Reflectance errors in these events are larger than the X errors, because R depends on *where* the regrown material is.
- **Emulator worst case** (event 7917, X 0.17 → 0.03). It starts mostly amorphous. The GRU underestimates the melt and predicts 0.14.
- **Forecast worst case** (event 8758, X 0.17 → 0.17). Nothing switches, and the model must infer X from R0 = 0.175. Among the 84 events with R0 in 0.170–0.180, X0 runs from 0.1 to 0.6 with a median of 0.47, because R is not monotonic in X. The GRU predicts 0.41, close to that median. With no switching, the signals carry nothing that tells the cases apart: this is a limit of observability, not of the model.

## 5. How alike are the test events?

The test events can look alike, and for the phase channels they largely are (`plot_results.py nn_check`).

- **Outcome classes.**
  - 33.6 % of test events do not change, 21.7 % go from fully crystalline to amorphous, 38.3 % amorphize partially, and 6.5 % recrystallize.
  - 61 % start fully crystalline, 22 % fully amorphous and 17 % in between.
  - Among switched events, 40 % go from fully crystalline to amorphous. A random pick of switched events is therefore dominated by one shape; the first version of the prediction figures showed three such events out of four.
- **Lookup check.** For each test event, take the training event whose true trace is closest, chosen separately per channel using the test truth. This is an optimistic lookup, since it peeks at the answer.

| channel | closest training trace | GRU emulator |
|---|---|---|
| heater T (K) | 18.0 | 1.86 |
| X(t) | 0.0072 | 0.0050 |
| R(t) | 0.0053 | 0.0040 |

- **Heater T.** Traces differ a lot between events (timing, amplitude, number of pulses, heater width), and the GRU is 10× better than any lookup.
- **Crystalline fraction and R.** Traces are step-like with a few levels, and much more alike. A lookup that peeks at the answer is only 1.3–1.4× worse than the GRU. The phase part of this test set is close to the training distribution, so the X and R accuracy should not be read as generalization to new kinds of trajectories.

## 6. Out-of-distribution tests

Each split trains the GRU and the Transformer (24k steps) only on the in-distribution part of the 40k-event set. They are scored on the in-distribution (ID) and out-of-distribution (OOD) parts of its 4,000 test events (`run_lc.sh ood`, `plot_results.py ood_table`).

- **Width.** Train on W ≤ 15 µm (22,412 events), test OOD on W ≥ 20 µm (776). Widths of 15–20 µm are left out.
- **Pulse count.** Train on one or two pulses (27,334), test OOD on three (586).
- **Initial state.** Train on pure starts, X0 < 0.1 or > 0.95 (25,757), test OOD on the mixed starts in between (717).

Each cell is ID / OOD. The lookup is the closest ID training trace, chosen with the test truth as in Section 5.

| split | model | heater T (K) | X(t) | R(t) | final X |
|---|---|---|---|---|---|
| width | GRU | 1.67 / 20.4 | 0.0048 / 0.0375 | 0.0041 / 0.0300 | 0.0036 / 0.0298 |
| width | Transformer | 3.28 / 15.4 | 0.0092 / 0.0613 | 0.0077 / 0.0320 | 0.0062 / 0.0947 |
| width | lookup | 17.1 / 23.6 | 0.0066 / 0.0082 | 0.0049 / 0.0059 | – |
| pulse count | GRU | 1.63 / 3.89 | 0.0049 / 0.0054 | 0.0041 / 0.0041 | 0.0036 / 0.0039 |
| pulse count | Transformer | 2.82 / 12.7 | 0.0090 / 0.0207 | 0.0073 / 0.0154 | 0.0061 / 0.0110 |
| pulse count | lookup | 12.8 / 44.6 | 0.0055 / 0.0147 | 0.0041 / 0.0103 | – |
| initial state | GRU | 1.74 / 17.6 | 0.0037 / 0.190 | 0.0029 / 0.142 | 0.0029 / 0.0807 |
| initial state | Transformer | 3.17 / 7.59 | 0.0083 / 0.133 | 0.0068 / 0.155 | 0.0052 / 0.145 |
| initial state | lookup | 17.2 / 17.4 | 0.0058 / 0.0263 | 0.0042 / 0.0276 | – |

- **Pulse count: the GRU generalizes.** Trained on one or two pulses, it predicts three-pulse events almost as well as ID events: X(t) 0.0054 vs 0.0049, R unchanged, final X 0.0039 vs 0.0036. Only heater T doubles, to 3.9 K.
  - It beats the lookup that peeks at the answer by 2.5–2.7× on X and R. On this axis it has learned dynamics, not a table of trajectories.
  - The Transformer degrades 1.8–4.5×.
- **Width: neither network extrapolates.** The GRU's heater-T error grows with the distance from the training range: 1.5–1.8 K inside it, 16 K at 20–24 µm and 24 K at 24–30 µm.
  - It underestimates how hot wide heaters get: the mean bias is −9 and −13 K, the peak bias −14 and −17 K.
  - The phase errors follow. X(t) and R(t) are about 5× the lookup's.
- **Mixed initial states: both networks fail at the input.** Trained on pure starts only, they treat X0 as binary.
  - At 0.1 µs the GRU predicts X = −0.15 for starts with X0 in 0.3–0.6 (true mean 0.46), and 0.99 for X0 in 0.6–0.95 (true 0.77).
  - Even the 202 OOD events in which nothing switches have X errors of 0.25–0.28.
  - The wrong state also spoils the thermal prediction: heater T is off by 30 K for X0 in 0.3–0.6.
- **Implications.**
  - A surrogate must be trained across the full range of device parameters and initial states it will serve. Extrapolation along them should be tested, but not expected. v2 therefore needs heater widths randomized over the target range, and partial and patterned initial maps.
  - The time axis composes: a causal recurrent model carries over to pulse sequences longer than any it was trained on. Multi-pulse programming (incremental pulses, program-and-verify) needs exactly that.
  - Anchoring X to the given initial state (X = X0 plus temperature-gated increments, Section 7) would reproduce X0 by construction and keep X in [0, 1]. Here the GRU's X even goes below 0.

## 7. Caveats and next steps

Dataset v2 (`gen_dataset_v2.py`, `CALIBRATION.md`) addresses the first two points below; its results are in `RESULTS_v2.md`.

- **Dataset diversity.** The drive family is RESET-like: amplitudes are 0.7–1.8× the melting onset. Events are therefore dominated by amorphization from a crystalline start, and the phase trajectories repeat (Section 5).
  - A v2 dataset needs more varied initial states (partial and patterned phase maps) and crystallization (SET) pulses. Section 6 shows that without them the networks do not generalize to new initial states.
  - Keep the held-out splits of Section 6 (width, pulse count, initial state) as standard tests.
- **Kinetics and optics are assumed, not validated** (`VALIDATION.md`), and a literature check (`MATERIALS.md`) finds three v1 GSST inputs off. The networks learn the simulator, so v1 says nothing about real devices until these are fixed.
  - **Crystalline loss at 1550 nm.** v1 uses n_c = 5.10 + 0.002i; Zhang 2019's table gives 5.08 + 0.35i. With it the 1550 nm contrast between fully crystalline and fully amorphous drops from 0.485 to 0.14 (uniform films, room temperature), and R(X) becomes U-shaped with its minimum near X = 0.4 and R(0) ≈ R(0.7). Single-wavelength R is then an even weaker state readout than in Section 4. (An earlier secondary-source value, 5.0 + 0.42i, gave 0.060.)
  - **Kinetics.** The measured GSST TTT nose is near 820 K (v1: 740 K). No device SET in the literature is shorter than about 11 ms, while v1 crystallizes in ~60 µs near the nose. The v1 growth speed (2 cm/s) has no source. Regrowth during cooling, the GRU's hardest class (Section 4), rests on that number.
  - **Melting and interfaces.** GSST re-amorphizes above ~890–900 K (v1: Tm = 873 K). The one measured GSST/Al2O3 boundary conductance is 20 MW/m²K (v1: 100). The crystalline ρc_p is ~20 % higher than in v1.
  - **BOX and cap.** Platforms differ: the Lincoln Laboratory test platform uses a 3 µm BOX, Garud/Popescu 2024 ~1 µm, AIM 2 µm. Popescu's voltages favour a TCR near 1e-3, which puts the validation device on 2–3 µm, consistent with v1's 3 µm. The 875 nm SiNx cap slows cooling up to 4× (`CALIBRATION.md`).
- **Physics constraint.** Make X evolve only through increments gated by temperature, so it cannot change below about 550 K. That would remove the cold-tail drift and should help the regrowth events.
- **Segment-wise RNN** (as in the repo's SegRNN). Running the GRU over 0.5–1 µs segments would make training about 5–10× faster than step-by-step.
- **Next event families.** Crystallization (ms, SET) events and multi-event history inputs, for closed-loop programming as in Garud et al. 2024. Longer horizons and model-predictive pulse design on top of the forecaster.
