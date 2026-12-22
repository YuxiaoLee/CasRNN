# PCM switching: dataset v2 and three tasks

Results as of 2026-12-10; Sections 14–17 were added on 2026-12-15, Sections 18–19 on 2026-12-16 and Section 20 on 2026-12-17. Runs are in `results/runs_v2.jsonl` (tag `v2a`) and `results/runs_chain.jsonl` (tag `c1`), one log per run in `results/logs_v2/` and `results/logs_chain/`; `python v2_table.py` prints the tables of Sections 3–7. The closed-loop study is in `results/closed_loop.json` and `results/closed_loop.log`. Sections 14–19 write `results/readout_*.json`, `results/optical_program_*.json` (files ending in `_val` are on validation devices), `results/partial_shape_*.json`, `results/knob_tolerance.json` and `results/trace_program.json`. Section 20 (arrays) writes `results/pcm_array_*.json`, `results/runs_array.jsonl` and `results/array_program_test_100*.json` / `.log`. Calibration of the simulator inputs is in `CALIBRATION.md`; the v1 study is in `RESULTS.md`. A literature check of Sections 14–17 is in `research_notes/novelty_partial_state_shape.md`.

The survey in `reports/` found that predicting v1's fixed-device traces was not what experiments need. Hu's group and others measure one event at a time, know the device geometry but not its exact material state, and read the device out electrically and with a camera. v2 is built around three questions that follow from that:

- **Design.** With every device and material parameter known, how well does a learned surrogate predict a switching event, compared with the linear thermal model that pulse designers use?
- **Early decision.** With the geometry and the starting phase map known but the material parameters hidden, what does watching the heater current or the 1550 nm reflectance during the pulse add, and how early?
- **Observability.** With the starting state also hidden, what can the sensors recover: the initial and final phase maps, and which device parameters?

## 1. Dataset v2 (`gen_dataset_v2.py`)

- **Material.** Literature GSST (`materials.py`, `MATERIALS.md`): melting near 893 K, a TTT nose at 820 K / 10 ms, a 20 MW/m²K PCM boundary conductance, and tabulated optical dispersion (Zhang 2019). Nineteen material and device parameters are sampled per device and are *hidden* from the early and observability tasks:
  - thermal: GSST conductivities (amorphous, crystalline cold and hot, liquid), ρc_p scale, liquid c_p, latent heat, PCM boundary conductance, SiN cap c_p;
  - melting and kinetics: Tm 880–905 K, TTT nose 790–850 K and 3–30 ms, low-temperature crystallization time 0.5–100 s, rim growth speed 10⁻⁴–0.1 m/s, nucleation spread;
  - electrical: heater TCR 0.5–1.5×10⁻³ /K, series resistance 0–30 %;
  - optical: crystalline k at 1550 nm 0.15–0.48 (`nk_mix`), amorphous n shift −0.1 to +0.3.
- **Device.** The ten *known* parameters: heater width W 3–200 µm (log), heater length, BOX 1–3 µm, Si, oxide, GSST (50–400 nm), Al2O3 and SiN cap thicknesses (20 nm or 200–900 nm), PCM fraction and sheet resistance.
- **Drive.** Amplitudes are relative to a per-device melting-onset estimate.

  | family | share | pulses |
  |---|---|---|
  | single | 31 % | one pulse, 0.3–20 µs, 0.6–2.2× onset |
  | incremental chain | 31 % | the same pulse each event, amplitude stepped up 2–8 % |
  | multi | 14 % | 2–3 pulses, 0.3–8 µs each |
  | burst | 10 % | 3–6 pulses of 0.2–1.5 µs |
  | long | 7 % | one 15–30 µs pulse, 0.9–1.5× onset |
  | anneal | 7 % | one 5–30 µs pulse below the onset |

- **Initial states.** Crystalline, amorphous, uniform partial, a melt-shaped amorphous dome or a smooth random field; within a chain, the previous event's settled map. Between events a quasi-static SET (probability 0.5, 650–850 K for 1 ms–1 s with the device's own kinetics) recrystallizes part of the film, so chains cycle between RESET and SET.
- **Signals.** 0–50 µs on a 0.1 µs grid: drive voltage and nominal power, current, heater resistance and temperature, GSST mean and peak temperature, crystalline and liquid fractions, reflectance at 1550 nm and averaged over 0.6–1.7 µm. Initial and final phase maps, peak-temperature and time-above-Tm maps (32×16), and the device's linear step response for the baseline.
- **Size and split.** 21,000 events in 3,500 chains of six, split by chain 80 / 10 / 10 into 16,800 / 2,100 / 2,100. Generation took 76 min on 26 cores.
- **Statistics** (`CALIBRATION.md` §5).
  - Within the event: 58 % of events leave the state unchanged, 41 % amorphize and 1 % crystallize; recrystallization happens between events.
  - 59 % start from a pure state.
  - 11 % regrow from the melt rim, and 7–10 % overdrive above 1300 K.
- **What the optics can tell you.** On switched events the 1550 nm reflectance changes by a median of 0.08, and its sign matches the sign of the phase change in only 56 % of events: R(X) is U-shaped and varies between devices. The camera-band change is a median of 0.02.

## 2. Model and baselines (`train_v2.py`)

- **Network.**
  - A 2-layer GRU (192 units) reads the drive (V and P normalized per event) and, where used, the observed sensor traces with a mask.
  - A static encoder reads the device parameters (all 29 for design, the ten known ones otherwise), the drive amplitude (log V_max, log P_max) and the pre-pulse reflectances R0 at 1550 nm and in the camera band. Design and early also get an 8×4 summary of the initial map.
  - The drive amplitude and the geometry together fix the series resistance s: V_max² / (P_max·L·R_0) = (1 + s)². A real experiment gets s the same way, from the measured heater resistance against the nominal sheet resistance.
  - Outputs:
    - all traces at every step;
    - the final, peak-temperature and time-above-Tm maps;
    - five final scalars with Gaussian uncertainty: final X, melted and amorphized fraction, GSST and heater peak temperature;
    - an overdrive-risk logit (above 1300 K).
- **Anchored map head** (design and early): final map = (1 − m)·(X0 + (1 − X0)·c) + m·r, where m is the melted fraction, c crystallization and r regrowth. "Nothing happens" is the default.
- **Training.** 20,000 steps, batch 64, AdamW with one-cycle learning rate 10⁻³. The checkpoint with the lowest validation loss is kept; the final-scalar term in that loss is the MAE of the predicted mean, not the NLL. About 24 min per run with four on one 24 GB GPU; 2.9–3.7 M parameters. One seed per configuration.
- **Linear Green's-function baseline.** The device's own step response (from the simulator, so it knows every thermal parameter), convolved with the drive, with the TCR and series-resistance power droop iterated explicitly. No latent heat and no phase-dependent properties. It predicts the peak temperatures and, by thresholding at Tm, whether the film melts.

## 3. Design surrogate

Test chains (2,100 events, devices not seen in training). MAE unless stated.

| metric | GRU, anchored head | GRU, free head | linear Green's function |
|---|---|---|---|
| heater T trace (K) | 5.1 | 5.3 | – |
| GSST peak T trace (K) | 6.4 | 6.4 | – |
| X(t) trace | 0.020 | 0.020 | – |
| R1550(t) trace | 0.054 | 0.053 | – |
| Rband(t) trace | 0.012 | 0.012 | – |
| GSST peak T (K) | **8.3** | 8.6 | 34.3 |
| heater peak T (K) | **8.5** | 8.6 | 22.1 |
| melt AUROC | 0.995 | 0.995 | 0.993 |
| melt accuracy | **0.971** | 0.971 | 0.944 |
| overdrive-risk AUROC | 0.998 | 0.998 | 0.995 |
| final X mean | 0.012 | 0.012 | – |
| final X mean, switched events | 0.025 | 0.025 | – |
| final X map | **0.013** | 0.019 | – |
| final X map, unchanged events | **0.0014** | 0.0085 | – |
| peak-T map (K) | 11.8 | 12.0 | – |
| final X, 90 % interval coverage | 0.89 | 0.89 | – |

- The surrogate predicts peak temperatures 4× (GSST) and 2.6× (heater) more accurately than the linear model, which misses the latent heat and the phase-dependent conductivity. Its melt decisions are wrong for 2.9 % of events, against 5.6 % for the linear model.
- The anchored head leaves unchanged events 6× closer to their initial map; on everything else the two heads tie. Use the anchored head.
- The 90 % intervals are calibrated for the phase fractions (0.89–0.91) but too narrow for the peak temperatures (0.66–0.69).
- The 1550 nm reflectance is the least accurate trace (0.054): it inherits the non-monotonic R(X).
- Validation loss was still falling at 20,000 steps.

## 4. Held-out regions

Anchored head. ID is the in-range part of the test chains. OOD events never enter training or early stopping: for the device-level splits (width, kinetics, BOX) whole chains are held out and every OOD event is tested; for the event-level splits (family, initial state) the OOD events of the validation and test chains are tested.

| split | ID / OOD region | n test | heater T trace (K) | GSST peak T (K) | linear: peak T (K) | melt AUROC | linear: melt AUROC | final X | final X, switched |
|---|---|---|---|---|---|---|---|---|---|
| width | W < 60 / ≥ 100 µm | 1566 / 3546 | 5.1 / 10.2 | 8.9 / 13.9 | 32.4 / 33.4 | 0.995 / 0.994 | 0.994 / 0.993 | 0.014 / 0.021 | 0.029 / 0.040 |
| kinetics | u_max < 0.01 / ≥ 0.03 m/s | 1452 / 3492 | 5.6 / 6.0 | 9.8 / 10.8 | 34.0 / 32.7 | 0.995 / 0.993 | 0.995 / 0.991 | 0.012 / 0.025 | 0.024 / 0.052 |
| BOX | < 2.2 / ≥ 2.6 µm | 1218 / 4104 | 5.1 / 10.1 | 10.5 / 19.9 | 33.4 / 34.2 | 0.994 / 0.975 | 0.992 / 0.994 | 0.013 / 0.024 | 0.026 / 0.049 |
| family | all but bursts / bursts | 1891 / 406 | 5.1 / 12.7 | 8.1 / 50.0 | 31.4 / 56.7 | 0.995 / 0.992 | 0.992 / 0.996 | 0.012 / 0.034 | 0.027 / 0.049 |
| initial state | all but random fields / fields | 2023 / 147 | 5.1 / 7.3 | 8.3 / 15.7 | 34.2 / 35.6 | 0.996 / 0.987 | 0.993 / 0.997 | 0.012 / 0.027 | 0.025 / 0.034 |

- Errors roughly double outside the training region. In v1, held-out widths raised the heater error 12×. v2's wider training ranges make extrapolation much gentler, though the splits differ and are not directly comparable.
- Bursts of short pulses are the hard case: the GSST peak-T error rises 6× to 50 K. The linear model degrades too (31 → 57 K), because heat accumulates over the burst and the latent heat is released and absorbed repeatedly. Bursts belong in training.
- Faster regrowth than seen in training doubles the error on switched events (0.024 → 0.052) but leaves the temperatures intact. The kinetics only act on the phase, as expected.
- On thick BOX and on random-field initial states the network's melt AUROC falls below the linear model's (0.975 vs 0.994, 0.987 vs 0.997). The linear model gets the device's true step response for free, so it does not need to extrapolate the thermal physics.
- Even out of distribution, the network's peak-temperature error stays below the linear model's in every split.

## 5. Early decision

The geometry, the drive plan and the initial map are known; the 19 material parameters are hidden. The network sees the sensor traces up to the observation point t_s + f·(t_e − t_s), where t_s and t_e are the start and end of the drive, and predicts the outcome and the rest of the traces. f = 0 means nothing beyond the pre-pulse value. Test chains, 2,100 events.

| observed | f = 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| **GSST peak T, MAE (K)** | | | | | |
| plan only | 45.0 | 45.0 | 45.0 | 45.0 | 45.0 |
| current | 42.2 | 32.3 | 31.1 | 30.7 | 30.6 |
| 1550 nm reflectance | 43.5 | 43.4 | 43.3 | 43.3 | 43.2 |
| current + 1550 nm | 42.2 | 30.8 | 29.9 | 29.8 | 29.8 |
| **final X mean, MAE** | | | | | |
| plan only | 0.050 | 0.050 | 0.050 | 0.050 | 0.050 |
| current | 0.046 | 0.038 | 0.036 | 0.036 | 0.036 |
| 1550 nm reflectance | 0.051 | 0.051 | 0.051 | 0.051 | 0.051 |
| current + 1550 nm | 0.045 | 0.037 | 0.036 | 0.035 | 0.035 |
| **final X mean on switched events, MAE** | | | | | |
| plan only | 0.081 | 0.081 | 0.081 | 0.081 | 0.081 |
| current | 0.082 | 0.067 | 0.063 | 0.062 | 0.063 |
| current + 1550 nm | 0.081 | 0.065 | 0.063 | 0.062 | 0.063 |
| **melted fraction, MAE** | | | | | |
| plan only | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 |
| current | 0.081 | 0.063 | 0.060 | 0.059 | 0.059 |
| current + 1550 nm | 0.078 | 0.061 | 0.059 | 0.058 | 0.058 |
| **overdrive-risk AUROC** | | | | | |
| plan only | 0.972 | 0.972 | 0.972 | 0.972 | 0.972 |
| current | 0.969 | 0.982 | 0.983 | 0.984 | 0.984 |
| current + 1550 nm | 0.974 | 0.985 | 0.986 | 0.986 | 0.986 |
| **heater T after the observation point, MAE (K)** | | | | | |
| plan only | 13.1 | 12.7 | 12.0 | 10.9 | 9.6 |
| current | 12.8 | 9.2 | 8.6 | 8.1 | 7.3 |
| current + 1550 nm | 12.9 | 9.2 | 8.6 | 8.0 | 7.3 |
| **X(t) after the observation point, MAE** | | | | | |
| plan only | 0.051 | 0.052 | 0.053 | 0.053 | 0.053 |
| current | 0.045 | 0.040 | 0.039 | 0.039 | 0.039 |
| current + 1550 nm | 0.046 | 0.040 | 0.039 | 0.039 | 0.039 |

- **Not knowing the material costs 4–5×.** From the plan alone, the GSST peak-T error is 45 K and the final-X error 0.050, against 8.3 K and 0.012 when every parameter is known (Section 3).
- **The heater current recovers about 40 % of that, and it does so early.**
  - By a quarter of the drive span, current brings the peak-T error from 45 to 32 K. The final-X error falls by 25 % and the melted-fraction error by 28 %.
  - Little changes after f = 0.5. The current measures the heater's resistance as it heats, so it reveals the TCR (Section 6) and hence the actual dissipated power in the first microseconds.
- **The 1550 nm reflectance adds nothing on its own** and little next to the current (30.6 → 29.8 K). During the pulse it mixes the phase change with the U-shaped R(X).
- **What the current cannot fix.** The remaining gap (30 vs 8 K) comes from the GSST and cap thermal properties, which barely touch the heater current. Section 6 confirms none of them can be recovered from it.
- **Uncertainty is usable.** The 90 % intervals for final X cover 0.89–0.93 at every f.
- With current observed, the network's peak-T error (30 K) is lower than that of the linear model (34 K), which is given the true step response.

## 6. Observability

Only the geometry, the drive and the pre-pulse reflectances (1550 nm and camera band) are known. The network sees the full sensor traces and infers the initial and final maps and the 19 hidden parameters. Test chains, 2,100 events.

| MAE | constant | geometry + pre-pulse R (boosted trees) | current | 1550 nm | current + 1550 nm | current + band | current + 1550 nm + band |
|---|---|---|---|---|---|---|---|
| initial X mean | 0.360 | 0.263 | 0.260 | 0.183 | 0.181 | 0.197 | **0.174** |
| initial X map | 0.378 | – | 0.271 | 0.197 | 0.192 | 0.209 | 0.187 |
| final X mean | 0.406 | – | 0.177 | 0.172 | 0.162 | 0.171 | **0.154** |
| final X map | – | – | 0.169 | 0.163 | 0.154 | 0.168 | **0.151** |
| GSST peak T (K) | – | – | 32.0 | 42.9 | 31.6 | 29.9 | 31.0 |

R² of the hidden parameters (0 = no better than the mean):

| parameter | current | 1550 nm | current + 1550 nm | current + band | current + 1550 nm + band |
|---|---|---|---|---|---|
| series resistance | 0.91 | 0.90 | 0.87 | 0.92 | 0.91 |
| heater TCR | 0.83 | 0.11 | 0.78 | 0.83 | 0.82 |
| the other 17 (thermal, melting, kinetics, optical) | −0.07 to −0.02 | −0.08 to −0.01 | −0.07 to −0.03 | −0.08 to −0.04 | −0.11 to −0.03 |

- **Only the TCR is recovered from the sensors.**
  - It needs the current: R² 0.8 with it, 0.11 from the reflectance alone.
  - The series resistance (R² ≈ 0.9 everywhere) comes from the static inputs (Section 2), not from the sensors.
  - None of the GSST thermal, melting, kinetic or optical parameters can be recovered from a single event with any sensor set.
- **The initial state is hard to recover.** Current adds nothing to what the pre-pulse reflectance already gives: 0.260 vs 0.263 for boosted trees on the static inputs alone. The 1550 nm trace lowers the error to 0.18, still half of a constant guess.
  - The camera band is worse than 1550 nm (0.197), because its contrast is 4× smaller. All three sensors together give the best result (0.174), only 4 % better than current + 1550 nm.
  - Two scalar reflectances cannot pin down a 32×16 map.
- **Without the initial map, the final state is uncertain too** (0.15–0.18, against 0.035 in the early task where X0 is known). The device's history, or a camera image before the pulse, is worth more than any in-pulse sensor studied here.

## 7. Multi-event inference (`train_chain.py`)

One event cannot identify the material, so the network now also sees the k most recent *earlier* events on the same device (one chain of dataset v2). Each context event gives:
- its drive and its current, 1550 nm and camera-band traces;
- its pre-pulse reflectances;
- 8×4 summaries of its initial and final maps (a readout after every pulse).

Later events are excluded: they start from a copy of the target's final state.

A set encoder (a GRU per event with mean and max pooling over time, then a masked mean over events) gives a device embedding. The embedding predicts the 19 hidden parameters and conditions the early-decision model for the target event (initial map and geometry known, current observed up to f). Training samples k uniformly up to the number of earlier events. Results are in `results/runs_chain.jsonl` (tag `c1`; two seeds with final maps, one without).

Test targets with at least three earlier events (1,050 events), MAE:

| context | GSST peak T (K), plan only | with current to f = 0.5 | final X, plan only | with current to f = 0.5 |
|---|---|---|---|---|
| no history (k = 0) | 42.5 | 38.4 | 0.047 | 0.044 |
| k = 1 | 31.7 | 29.5 | 0.036 | 0.035 |
| k = 2 | 30.6 | 28.4 | 0.034 | 0.034 |
| k = 3 | 30.3 | **28.0** | 0.034 | **0.033** |
| k = 3, without the earlier final maps | 31.2 | 26.9 | 0.034 | 0.033 |
| early model (Section 5), no history | 41.8 | 31.1 | 0.047 | 0.037 |
| design model, every parameter known | 8.1 | | 0.011 | |

R² of the hidden parameters against k (one target per test device, 350 devices):

| parameter | k = 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| series resistance | 0.00 | 0.87 | 0.91 | 0.93 | 0.94 | 0.95 |
| heater TCR | 0.00 | 0.76 | 0.84 | 0.87 | 0.89 | 0.90 |
| the other 17 | | | | | | −0.03 to 0.01 |

- **One earlier pulse is worth as much as watching the current.** It cuts the plan-only peak-T error from 42.5 to 31.7 K, about what the current gave the early model (31.1 K). History and current together reach 28 K. Returns diminish after the first one or two events.
- **The earlier final maps are not needed** (31.2 vs 30.3 K without them, within seed noise). The electrical traces of earlier pulses carry the information.
- **The material still cannot be identified.** Even with five earlier events and their outcomes, every GSST thermal, melting, kinetic and optical parameter stays at R² ≈ 0. The TCR improves from 0.76 to 0.90 as events accumulate, and the series resistance again comes from the drive amplitudes. History supplies an effective "how this device heats" that the network uses without resolving the parameters, and the remaining gap to the design model (28 vs 8 K) is that unresolved material.

## 8. Closed-loop programming (`closed_loop.py`)

- **The task: multilevel RESET with one pulse.** On a fully crystalline pixel, reach a target crystalline fraction X* = 0.25, 0.5 or 0.75 with one pulse of fixed amplitude, by choosing when to end it.
  - Also full RESET (X ≤ 0.05) with the shortest pulse, which limits peak temperature and energy.
  - Devices: the first 120 test chains (never seen in training).
  - Amplitude: 1.15× the 5 µs melting onset computed with *nominal* material values but the true geometry and heater electrics (TCR, series resistance). The true onset differs from the nominal by 4.6 % (sd; −12 % to +12 %).
  - Correction (Section 11): the amplitude therefore compensates each heater's TCR, which is hidden from the early models. A model that does not know the TCR reads the compensation as a stronger or weaker drive, and this is the main error of the plan-only controller.
- **The physics makes this hard.** With the oracle's end times, X falls from 0.75 to 0.25 within a median 0.6 µs (10 % of devices: 0.2 µs), around a median switching time of 5.1 µs. A ±0.1 window in X therefore needs the end time to about ±0.1 µs, or 2 % of the switching time.
- **Strategies.** Each picks an end time on a 0.1 µs grid, and the chosen pulse is then simulated:
  - *open*: the plan-only early model, open loop.
  - *closed*: the early model watching the current; at each 0.1 µs step it compares ending now with ending one step later. *Closed, I + R1550* also watches the 1550 nm reflectance.
  - *with history*: the multi-event model (Section 7), given the device's last three events in dataset v2.
  - *perfectly calibrated*: the design surrogate given the device's true parameters, open loop.
  - *oracle*: bisection on the simulator.
  - For full RESET, the end time is the first one predicted below X = 0.03. *Open + 20 %* adds the usual safety margin.

| strategy | within ±0.1 of X* (0.25 / 0.5 / 0.75) | MAE (0.25 / 0.5 / 0.75) | end-time error vs oracle, median abs (µs) | mean bias (µs) |
|---|---|---|---|---|
| open, plan only | 5 / 6 / 12 % | 0.32 / 0.39 / 0.38 | 0.7–0.9 | +0.3 to +0.7 |
| closed, current | 11 / 18 / 21 % | 0.26 / 0.34 / 0.31 | 0.4–0.6 | +0.1 to +0.4 |
| closed, current + 1550 nm | 13 / 16 / 20 % | 0.26 / 0.33 / 0.32 | 0.4–0.55 | +0.1 to +0.3 |
| open, with history | 14 / 17 / 24 % | 0.25 / 0.32 / 0.31 | 0.4–0.5 | +0.2 to +0.4 |
| closed, with history | 17 / 18 / 30 % | 0.25 / 0.33 / 0.27 | 0.4–0.5 | +0.1 to +0.35 |
| perfectly calibrated (true parameters) | 42 / 43 / 62 % | 0.14 / 0.14 / 0.10 | 0.1 | 0.0 |
| oracle | 98 / 94 / 96 % | 0.03 / 0.04 / 0.03 | – | – |

| full RESET | success (X ≤ 0.05) | pulse length (µs) | peak T (K) |
|---|---|---|---|
| open, plan only | 75 % | 7.1 | 1005 |
| open + 20 % margin | 93 % | 8.5 | 1045 |
| closed, current | 83 % | 6.7 | 1000 |
| closed, current + 1550 nm | 72 % | 6.4 | 990 |
| open, with history | 92.5 % | 7.0 | 1003 |
| closed, with history | 92.5 % | 6.9 | 1001 |
| perfectly calibrated | 77.5 % | 6.1 | 970 |
| oracle | 100 % | 5.9 | 965 |

No strategy overdrove a device (> 1300 K) at this amplitude.

- **Multilevel by pulse length is physically possible but not reachable with these sensors.** The oracle lands within ±0.1 in 94–98 % of cases.
  - The surrogate is not the limit. Given the true parameters, it picks the right end time to within one 0.1 µs step (median); its misses come from the steepest devices, where one step is 0.25 in X.
  - Without the parameters, every strategy is off by 0.4–0.9 µs and is systematically late: it predicts the mean over the unknown material, which smears the threshold. Current, reflectance and history each remove about a third to a half of that error, and stop there. Section 11 shows that the plan-only model's error follows mainly the heater TCR, which the current reveals (Section 6; not checked here for the closed-loop model). The material parameters that set the rest of the melting time are invisible to these sensors.
- **Full RESET is where prediction pays.** History matches the safety margin's success (92.5 vs 93 %) with a 19 % shorter pulse and 44 K lower peak temperature. The current alone reaches 83 % with a 6.7 µs pulse. The calibrated surrogate's 77.5 % shows that its stop threshold of X = 0.03 is too eager; the threshold should be tuned for the success rate.
- **What would make multilevel work.** Either a sensor that sees the GSST melt itself (the reflectance here does not localize it; a probe with larger liquid contrast or a transient-thermoreflectance signal might), or a calibration step that measures this device's switching threshold directly (a short threshold sweep, as Aryana did). The alternative is program-and-verify over several pulses, the field's current practice; a learned model would set the first pulse and the increments.

## 9. Trial-and-verify programming (`program_verify.py`)

- **The task.** When one pulse cannot hit a level, the field's practice is to pulse, read and retry.
  - Each trial here restores the crystalline state (a SET), applies one pulse at the Section 8 amplitude with a chosen end time, and reads the final X.
  - The loop stops at |X − X*| ≤ 0.1, after 8 trials, or when no grid point is left between a pulse that fell short and one that overshot. That last case is called *stuck*: the transition is steeper than the 0.1 µs grid.
  - Devices and levels are those of Section 8.
  - Every strategy starts from the same first pulse (the plan-only model's choice) and keeps to the bracket set by earlier trials.
- **Strategies.**
  - *bisect*, model-free: step out by 0.5 µs, doubling each time, until the target is bracketed, then bisect.
  - *shift*: take the plan-only model's curve X(end time) for this device and shift it in time to fit the readouts so far. The next pulse goes where the shifted curve crosses X*.
  - *history*: the multi-event model (Section 7), given this device's trials so far as its history, predicts a new curve.

| strategy | hit within 1 trial (0.25 / 0.5 / 0.75) | within 2 | within 4 | within 8 | stuck | trials, median (mean) |
|---|---|---|---|---|---|---|
| bisect | 5 / 6 / 12 % | 23 / 16 / 34 % | 51 / 53 / 67 % | 96 / 91 / 95 % | 3–5 % | 4 (4.2) |
| shift | 5 / 6 / 12 % | 23 / 34 / 33 % | 66 / 68 / 72 % | 94 / 92 / 93 % | 3–6 % | 3 (3.9) |
| history | 5 / 6 / 12 % | 13 / 23 / 32 % | 42 / 49 / 57 % | 69 / 74 / 78 % | 2–4 % | 5 (5.2) |

The trial columns are over all 360 (device, level) targets; misses count as 9 trials in the median and mean.

- **The learned curve saves about one trial when it is used as a shape with one fitted offset.**
  - Shift needs a median of 3 trials against 4 for bisection, and puts 66–72 % of targets within 4 trials against 51–67 %.
  - Within 8 trials both reach 91–96 %.
  - The remaining misses are devices whose transition is steeper than the grid.
- **The multi-event model is worse than bisection** (69–78 % within 8 trials).
  - With its own trials as history, it still predicts the threshold right next to the last pulse that fell short or overshot. 69 % of its steps are one grid point (0.1 µs), against 8 % for bisection, so it searches linearly.
  - A pulse that already fully amorphized the film barely moves its predicted threshold.
  - This is Section 7 again: the history encoder learned to read the TCR and the series resistance, not the switching time. In dataset v2 the histories are random pulses on random states, which rarely pin the threshold. Training on trial sequences (same pulse shape, readouts that bracket the threshold) is the obvious fix. The one-parameter shift needs no training.
- **What the model is worth here.** In this loop the learned surrogate saves about one pulse in four per level. The saving comes from the shape of X(end time), not its position, which the readouts supply.

## 10. Which pulse knob to program with (`pulse_knobs.py`)

- **The question.** Sections 8–9 set the level with the pulse end time at a fixed amplitude. Literature multilevel schemes more often vary the amplitude. This compares five knobs on the same 120 devices, with the simulator only:
  - *width*: end time on the 0.1 µs grid at 1.15× the nominal 5 µs onset (Sections 8–9).
  - *amplitude at a fixed width* of 20 µs (quasi-steady), 5, 2 or 0.5 µs, in units of that width's nominal onset, on a 0.25 % grid up to 1.6×.
  - For each device and knob, bisection finds where X_final crosses 0.85, 0.75, …, 0.05. No device's curve is non-monotone by more than 0.05, except 3–4 of the 120 for the 20 µs and 5 µs amplitudes.
- **Two numbers decide multilevel programming.**
  - *Window*: the span of the knob that lands within ±0.1 of X*, relative to the knob value.
  - *Spread*: how far the hidden parameters move that value from device to device (sd of its logarithm).
  - Open loop can only work when the window is wider than the spread.

| knob | window, median (X* 0.25 / 0.5 / 0.75) | spread, sd of ln | window / spread | best single setting, hit (cross-validated) | devices that reach X*−0.1 within 1.6× | peak T at full RESET, median |
|---|---|---|---|---|---|---|
| width at 1.15× | 4.0 / 4.1 / 6.2 % | 0.17 / 0.14 / 0.12 | 0.24 / 0.29 / 0.52 | 8 / 13 / 26 % | all | 961 K |
| amplitude, 20 µs | 1.6 / 1.1 / 0.7 % | 0.041 / 0.037 / 0.035 | 0.39 / 0.29 / 0.20 | 17 / 13 / 7 % | all | 929 K |
| amplitude, 5 µs | 2.2 / 2.2 / 2.9 % | 0.083 / 0.074 / 0.063 | 0.26 / 0.30 / 0.46 | 14 / 12 / 24 % | 98–100 % | 963 K |
| amplitude, 2 µs | 3.2 / 4.6 / 5.3 % | 0.098 / 0.090 / 0.082 | 0.33 / 0.51 / 0.65 | 10 / 20 / 29 % | 87 / 93 / 98 % | 1013 K |
| amplitude, 0.5 µs | 5.9 / 7.8 / 10.5 % | 0.099 / 0.091 / 0.091 | 0.60 / 0.85 / 1.15 | 10 / 19 / 32 % | 38 / 54 / 83 % | 1096 K |

The best single setting is chosen on half of the devices and scored on the other half (20 random splits). The window is 0 % (one grid step jumps over the ±0.1 band) for at most 6 % of devices with any knob.

- **No knob makes one-pulse multilevel programming reliable.** The window is narrower than the device-to-device spread everywhere except the 0.5 µs pulse at X* = 0.75. The best fixed setting hits at most a third of devices.
- **Long pulses: smallest spread, but nearly binary.**
  - A 20 µs pulse reaches a quasi-steady temperature, which depends on thermal resistances but not on heat capacities or kinetics timing. Its switching amplitude varies by only 3.5–4 % between devices, close to the 4.6 % spread of the melting onset itself.
  - But the melted region is a *lateral stripe*, fully melted through the film at the heater centre and crystalline at the edges. The temperature profile across the heater is flat, so the stripe grows from nothing to the full width within 1–2 % of amplitude.
- **Short pulses: a wider window, at a price.**
  - A 2 µs pulse leaves a vertical gradient: the film melts from the heater side up, leaving a *buried amorphous layer* under a crystalline top. The melt depth grows gradually with amplitude, and the window relative to the spread doubles (0.33–0.65, 0.6–1.15 at 0.5 µs).
  - The cost is amplitude and heat. At 2 µs the best settings are 1.13–1.41× the onset, full RESET takes a median 1.30×, and 15 % of devices cannot be fully reset within 1.6×. At 0.5 µs two thirds cannot, and the median peak temperature at RESET is 1096 K.
  - Bisection's estimated trial count (log2 of the population range over the window, plus one) falls from 4.2–5.6 with the width knob to 4.0–4.9 at 2 µs and 2.8–3.5 at 0.5 µs.
- **The width knob sits in between.** On wide heaters its partial states are vertical, on narrow ones partly lateral (checked on three devices). Its spread is the largest (12–17 %) because the switching time integrates every thermal parameter.
- **Implication to check optically.** The same mean X can be a lateral stripe or a buried layer, depending on the pulse. A thin-film stack reflects the two differently, so an optical level is not a function of the mean crystalline fraction alone. The 56 % sign agreement between ΔR1550 and ΔX in dataset v2 (Section 1) may partly come from this.

## 11. From a predicted curve to a pulse (`decision_rules.py`, `bayes_program.py`)

- **Decision rules on the plan-only model do not beat a constant.** The windows of Section 10 (width knob, same drive as Section 8) score any choice of end time without new simulations. The scoring reproduces Section 8's open loop exactly (5 / 6 / 12 %).

| rule on the plan-only early model's curve | hit within ±0.1 (0.25 / 0.5 / 0.75) |
|---|---|
| end where the predicted mean crosses X* (Section 8) | 5 / 6 / 12 % |
| highest Gaussian probability of a hit | 7 / 7 / 15 % |
| crossing of a recalibrated level (cross-validated) | 7 / 10 / 12 % |
| predicted 50 % crossing plus a fitted offset (cross-validated) | 7 / 8 / 10 % |
| one end time for every device, no model (cross-validated) | 8 / 12 / 26 % |

- **The cause is the heater TCR, not the decision rule.**
  - The plan-only model's predicted switching time (X = 0.5) does not correlate with the true one: r = −0.02, error 1.08 µs, against 0.58 µs for a constant.
  - Its error follows the heater TCR (r = −0.72). Section 8 sets the amplitude from the onset computed with each heater's true TCR, which sets the power droop as the heater heats. A model that does not know the TCR reads that compensation as a stronger or weaker drive.
  - It is not a learned shortcut on the amplitude: 10 % more power moves the model's switching time by −0.90 µs, against −0.80 µs for the design surrogate.
  - The design surrogate with the true geometry and TCR and *nominal* material values tracks the true switching time (r = 0.73, error 0.40 µs). With a nominal TCR as well, it fails like the early model (r = 0.00, error 0.91 µs).
  - A heater TCR is a routine calibration (resistance against stage temperature), and the current reveals it (Section 6). So the fair controller knows it.
- **The design surrogate as a forward model.** It gets the known parameters, the measured TCR and the observed drive. The series resistance follows from V_max, P_max and R0. The 17 material parameters come from a prior: 96 draws of training devices.
  - *Plug-in*: material at nominal values.
  - *Marginal*: the chance of a hit at an end time is the share of draws that land within ±0.1, allowing for the surrogate's own 0.03 error.
  - *Bayes* (trial and verify): after each readout the draws are reweighted by the likelihood of the readout (σ = 0.05). The next pulse goes where the posterior chance of a hit is highest, inside the bracket.
  - All trial strategies here start from the marginal model's first pulse. Bisect and shift (now on the plug-in curve) are rerun from it.

| first pulse, hit within ±0.1 (0.25 / 0.5 / 0.75) | TCR measured | TCR unknown (drawn from the prior) |
|---|---|---|
| plan-only early model | 5 / 6 / 12 % | 5 / 6 / 12 % |
| one end time for every device (cross-validated) | 8 / 12 / 26 % | 8 / 12 / 26 % |
| plug-in surrogate | 22 / 22 / 38 % | 7 / 5 / 14 % |
| marginal, mean | 23 / 24 / 29 % | 7 / 6 / 13 % |
| marginal, highest chance of a hit | 20 / 23 / 27 % (it predicts 22 / 24 / 30 %) | 8 / 8 / 12 % |
| perfectly calibrated (true parameters) | 42 / 43 / 62 % | 42 / 43 / 62 % |

| trial and verify | TCR measured: within 2 / 3 / 4 trials | median (mean) trials | TCR unknown: within 2 / 3 / 4 trials | median (mean) trials |
|---|---|---|---|---|
| bisect | 41–45 / 62–72 / 78–85 % | 3 (3.0–3.2) | 18–23 / 37–48 / 55–65 % | 4 (4.0–4.3) |
| shift, plug-in curve | 57–69 / 79–86 / 91–92 % | 2 (2.5–2.6) | 31–49 / 57–66 / 75–81 % | 3 (3.3–3.7) |
| bayes | 57–72 / 81–93 / 93–94 % | 2 (2.3–2.6) | 40–50 / 68–80 / 81–90 % | 3, 2 at X* = 0.75 (2.9–3.2) |

Ranges are over the three levels; misses count as 9 trials. With a measured TCR, at most 3–6 % of targets per level are missed, all *stuck*: the ±0.1 band falls between two adjacent 0.1 µs grid points.

- **What this says about how to use a learned model.**
  - A model trained to map the known inputs straight to the outcome (the early task) averages over everything it was not told, including quantities an experimenter measures anyway. It breaks when the drive rule depends on one of them. A physics-structured surrogate with explicit unknowns can be given the measurement and marginalized over the rest.
  - Measuring the TCR is worth more than any sensor or history in Sections 8–9. The first pulse hits 3–4× more often than the plan-only model's, and a level takes a median of 2 pulses instead of 3–4.
  - When a parameter stays unknown, the Bayesian update recovers most of the loss (81–90 % within 4 trials, against 55–65 % for bisection); the one-parameter shift falls behind.
  - The marginal model's hit chances are calibrated (predicted 22 / 24 / 30 %, actual 20 / 23 / 27 %), so it also says when one pulse is not enough.

## 12. Retraining with the heater electrics known (`--known_elec`)

- **The change.** The heater TCR and the series resistance move from the hidden to the known inputs of the early-decision and multi-event models (`train_v2.py --known_elec`, `train_chain.py --known_elec`). The design task already had them. The other 17 parameters (GSST thermal, melting, kinetic and optical, plus the SiN heat capacity) stay hidden.
- **Runs.** Seed 0, 20,000 steps, the same settings as Sections 5 and 7: checkpoints `*_elec_s0.pt`. Programming reruns: `decision_rules.py --elec`, `program_verify.py --elec`.

Early models on the full test set, MAE of the GSST peak temperature (K) and final X (observing up to f of the pulse):

| model | peak T, f = 0 | f = 0.25 | f = 0.5 | final X, f = 0 | f = 0.5 | final X, switched events |
|---|---|---|---|---|---|---|
| plan only, TCR hidden | 45.0 | | | 0.050 | | 0.081 |
| plan only, **TCR known** | **22.5** | | | **0.028** | | **0.054** |
| current, TCR hidden | 42.2 | 32.3 | 31.1 | 0.046 | 0.036 | 0.063 (f = 0.5) |
| current, TCR known | 22.4 | 22.4 | 22.4 | 0.029 | 0.029 | 0.055 |
| current + 1550 nm, TCR hidden | 42.2 | 30.8 | 29.9 | 0.045 | 0.036 | 0.062 (f = 0.5) |
| current + 1550 nm, TCR known | 22.7 | 22.7 | 22.6 | 0.030 | 0.029 | 0.055 |
| design, every parameter known | 8.1 | | | 0.011 | | |

- **Knowing the TCR halves the plan-only error** (45 → 22.5 K, 0.050 → 0.028). The 90 % intervals of final X still cover 90–91 %. The AUROC for flagging an overheating risk rises from 0.972 to 0.993.
- **Once the TCR is known, the sensors add nothing.** Watching the current or the 1550 nm reflectance changes the error by less than 0.3 K at every f. The current's whole contribution in Sections 5–6 was the heater's TCR.

Multi-event model, test targets with at least three earlier events (seed 0; Section 7's subset):

| context | peak T (K), TCR hidden | TCR known | final X, TCR hidden | TCR known |
|---|---|---|---|---|
| no history (k = 0) | 43.5 | 23.1 | 0.048 | 0.030 |
| k = 1 | 31.9 | 22.8 | 0.037 | 0.030 |
| k = 3 | 30.9 | 22.4 | 0.035 | 0.029 |

- **History adds almost nothing once the TCR is known** (23.1 → 22.4 K with three events). Its value in Section 7 was likewise the TCR and the series resistance.
- **The material is still unidentified.** At k = 5, no hidden parameter reaches R² 0.2. The 22 K left against the design model's 8 K is the 17 material parameters. Neither one event's traces nor its history reveal them.

**Programming with the retrained plan-only model** (same 120 devices and drive as Sections 8–11):

| first pulse, hit within ±0.1 (0.25 / 0.5 / 0.75) | TCR hidden | TCR known |
|---|---|---|
| end where the predicted mean crosses X* | 5 / 6 / 12 % | 18 / 21 / 23 % |
| highest Gaussian probability of a hit | 7 / 7 / 15 % | 12 / 15 / 30 % |
| crossing of a recalibrated level (cross-validated) | 7 / 10 / 12 % | 14 / 17 / 23 % |
| predicted 50 % crossing plus a fitted offset (cross-validated) | 7 / 8 / 10 % | 12 / 16 / 20 % |
| one end time for every device (cross-validated) | 8 / 12 / 26 % | 8 / 12 / 26 % |
| design surrogate, marginal mean (Section 11) | 7 / 6 / 13 % | 23 / 24 / 29 % |

| trial and verify (misses count as 9) | within 1 / 2 / 3 / 4 / 8 trials, all levels | median (mean) trials |
|---|---|---|
| bisect, early model TCR hidden (Section 9) | 7 / 24 / 44 / 57 / 94 % | 4 (4.2) |
| shift, early model TCR hidden (Section 9) | 7 / 30 / 51 / 69 / 93 % | 3 (3.9) |
| bisect, early model TCR known | 21 / 45 / 61 / 78 / 96 % | 3 (3.2) |
| shift, early model TCR known | 21 / 50 / 70 / 85 / 96 % | 3 (3.0) |
| history, multi-event model TCR known | 21 / 41 / 53 / 64 / 86 % | 3 (4.0) |
| bayes, design surrogate, TCR from the prior (Section 11) | 9 / 44 / 74 / 86 / 96 % | 3 (3.1) |
| shift, design plug-in curve, TCR known (Section 11) | 23 / 64 / 84 / 91 / 96 % | 2 (2.6) |
| bayes, design surrogate, TCR known (Section 11) | 23 / 66 / 87 / 94 / 96 % | 2 (2.5) |

- **The amortized model's first pulse now matches the Bayesian marginal** (18–23 % vs 23–29 %), and its switching time tracks the truth (X = 0.5 crossing: r = 0.68, error 0.48 µs; plug-in surrogate r = 0.73, 0.40 µs; previously r = −0.02, 1.08 µs).
- **In the loop it still trails the physics surrogate by about half a pulse.** Shift on its curve needs a mean 3.0 trials against 2.6 on the plug-in curve. It uses fewer pulses than the plug-in on 22 % of targets and more on 45 % (paired, same devices). It does about as well as the Bayesian controller that does *not* know the TCR.
- **The cause is the curve's slope, not its position.** Against the simulated crossings (`pulse_knobs.py`), the true X(end time) falls from 0.85 to 0.15 within a median 0.85 µs:

| curve | X = 0.5 crossing, r / MAE (µs) | 0.85→0.15 span, predicted / true (median, IQR) | error left after the best constant shift (µs) |
|---|---|---|---|
| early model, TCR hidden | −0.02 / 1.08 | 1.83 (1.24–2.72) | 0.25 |
| early model, TCR known | 0.68 / 0.48 | 1.56 (1.14–2.04) | 0.14 |
| design plug-in, TCR known | 0.73 / 0.40 | 1.00 (0.88–1.33) | 0.08 |
| design, true parameters | 0.97 / 0.15 | 1.00 (0.94–1.29) | 0.07 |

  - The early model predicts the *mean* X over the material it cannot see. Averaging steps with different offsets gives a ramp 1.5–1.8× too shallow. Shift fixes the offset from the readouts but keeps the shallow ramp, so its next pulse lands short of a steep device's threshold.
  - The design surrogate at one material point gives a curve one real device could have, with the right steepness. The readouts then only need to move it.
- **The history model still searches linearly.** 84 % of its steps are one grid point (69 % before), against 14 % for bisection. It was trained on random pulse histories, not on trials that bracket a threshold.
- **Conclusions.**
  - Measure the TCR. It is worth more than every sensor and history tested, for the amortized model as for the physics surrogate.
  - With the TCR known, what is left is the GSST material. No electrical or 1550 nm signal in this device reveals it, so a model can only average over it (amortized) or carry it as an explicit unknown that readouts update (Bayes).
  - For control, a learned model should output curves one device could have: samples, or a curve with a separate offset and steepness, rather than a mean. That is the change that would let an amortized model match the Bayesian loop. Section 13 makes it.

## 13. Curves one device could have: a latent material code (`train_latent.py`)

- **The idea.** Section 12 traced the amortized model's extra half pulse to its curve: the mean over the material it cannot see, which is 1.5–1.8× too shallow.
  - The plan-only early model (TCR known) gets a latent code z as an extra static input.
  - In training, z comes from an encoder of the device's 17 hidden parameters: a conditional VAE with a KL penalty of weight β to N(0, I).
  - At test time the parameters are not used. Each z gives the curve of one possible device, and readouts reweight draws of z exactly as Section 11 reweights the design surrogate's parameter draws.
- **Runs.** One seed, 20,000 steps, β = 10⁻³; dz = 4 for programming, dz = 2 and 1 as an ablation (`checkpoints/latent_dz*_b0.001_s0.pt`, `results/runs_latent.jsonl`).
- **Programming.** `bayes_program.py --latent latent_dz4_b0.001_s0`. The draws are either the codes of the same 96 training devices as Section 11's prior (`--latent_draws train`) or z ~ N(0, I) (`prior`). Plug-in is z = 0.

Test set, plan only, TCR known, MAE:

| model | peak T (K) | final X | final X, switched events |
|---|---|---|---|
| early model (Section 12) | 22.5 | 0.028 | 0.054 |
| latent dz = 4, z = 0 | 20.7 | 0.027 | 0.053 |
| latent dz = 1, z = code of the true material | 17.0 | 0.018 | 0.036 |
| latent dz = 2, z = code of the true material | 10.6 | 0.015 | 0.030 |
| latent dz = 4, z = code of the true material | 9.9 | 0.013 | 0.026 |
| design, every parameter known | 8.1 | 0.011 | |

- **Two numbers carry almost everything the material does to an event.** With the true material's code, two dimensions bring the error to 10.6 K, against 8.1 K with all 29 parameters known; one dimension leaves 17 K.
  - The two dimensions are linear in the parameters (R² 0.95–0.98). They mix mainly the SiN heat capacity and the liquid GSST conductivity.
  - In the dz = 4 model, one code follows the SiN heat capacity (r = −0.91) and one the liquid conductivity (r = 0.95). The third carries almost nothing (KL 0.5 nats against 2.4–3.4).
  - These two set how fast the stack heats and how the melt spreads. Neither is visible to the sensors (Section 6), which is why one event cannot identify them.

X(end time) curves against the simulated crossings (as in Section 12):

| curve | X = 0.5 crossing, r / MAE (µs) | 0.85→0.15 span, predicted / true (median, IQR) | error left after the best constant shift (µs) |
|---|---|---|---|
| early model (Section 12) | 0.68 / 0.48 | 1.56 (1.14–2.04) | 0.14 |
| latent, z = 0 | 0.74 / 0.39 | 1.00 (0.89–1.33) | 0.08 |
| latent, code of the true material | 0.96 / 0.18 | 1.11 (0.96–1.33) | 0.08 |
| design plug-in (Section 12) | 0.73 / 0.40 | 1.00 (0.88–1.33) | 0.08 |

| first pulse, hit within ±0.1 (0.25 / 0.5 / 0.75) | latent model | design surrogate (Section 11) |
|---|---|---|
| early model, mean (Section 12) | 18 / 21 / 23 % | |
| plug-in | 23 / 28 / 31 % | 22 / 22 / 38 % |
| marginal, highest chance of a hit, training-device draws | 21 / 18 / 33 % (it predicts 22 / 23 / 34 %) | 20 / 23 / 27 % (it predicts 22 / 24 / 30 %) |
| marginal, highest chance of a hit, z ~ N(0, I) | 12 / 14 / 23 % (it predicts 19 / 21 / 29 %) | |
| true material | 33 / 32 / 55 % | 42 / 43 / 62 % |

| trial and verify (misses count as 9) | within 1 / 2 / 3 / 4 / 8 trials, all levels | median (mean) trials |
|---|---|---|
| shift, early model (Section 12) | 21 / 50 / 70 / 85 / 96 % | 3 (3.0) |
| shift, latent z = 0 | 24 / 61 / 84 / 92 / 96 % | 2 (2.6) |
| bayes, latent, training-device draws | 24 / 63 / 87 / 94 / 96 % | 2 (2.5) |
| bayes, latent, z ~ N(0, I) | 17 / 59 / 84 / 93 / 96 % | 2 (2.7) |
| shift, design plug-in (Section 11) | 23 / 64 / 84 / 91 / 96 % | 2 (2.6) |
| bayes, design surrogate (Section 11) | 23 / 66 / 87 / 94 / 96 % | 2 (2.5) |

Differences in mean trials, paired over the 120 devices × 3 levels (95 % bootstrap interval over devices):
- latent shift − early-model shift: −0.42 (−0.60 to −0.24); fewer pulses on 46 % of targets, more on 20 %.
- latent bayes − design bayes: +0.01 (−0.07 to +0.10).
- latent bayes with N(0, I) draws − with training-device draws: +0.16 (+0.03 to +0.29).

- **The half pulse is recovered.** With single-device curves, the learned model needs the same number of pulses as the physics surrogate with Bayesian updating (mean 2.5, median 2). It does not need the material parameterized, only a 2–4 number code learned in simulation.
- **The prior over codes matters for the first pulse.** With β = 10⁻³ the codes of real devices do not fill N(0, I) (sd 0.8 in the main dimensions, 0.24 in the weak one). Draws from N(0, I) include devices the data never held, which worsens the first pulse (12–23 % against 18–33 %) and costs 0.16 pulses. The codes of training devices are the natural prior; a larger β or a learned prior would be needed to draw from N(0, I).
- **Where this leaves the learned model.** In this loop, the learned model is worth what the physics surrogate is, once it outputs curves one device could have and the TCR is measured. What remains is set by the first pulse (about 20–30 % per level, against 33–62 % with the material known) and by the steepest devices (3–6 % of targets stuck between two 0.1 µs grid points).

## 14. Reading the state: reflectance instead of X (`readout.py`)

Sections 9–13 verify each trial with the exact simulated mean X. A bench reads light. `readout.py spectra` re-runs the width runs of Section 10 on the 120 test devices (2474 single pulses from the crystalline film; 6 min at 24 workers). For each run it keeps the final X field and the room-temperature reflectance spectrum, 600–1700 nm in 10 nm steps, of three films: the final one, the crystalline start and a fully amorphous one. `readout.py analyze` reads them (`results/readout_analysis.json`). The readout noise is 0.005 absolute reflectance.

**One wavelength does not determine X.**
- At 1550 nm, R is not monotone in X on 70 % of devices: it rises and then falls, or the reverse. A median 38 % of R's travel along a device's trajectory runs backwards.
- How far R departs from monotone follows the GSST thickness (rank correlation +0.63); no other known or hidden parameter exceeds 0.17. This fits Section 10's buried amorphous layer: a partly amorphized film is a bilayer, and its reflectance is set by interference rather than by mean X.
- Converting R linearly between the crystalline and amorphous readings misses X by more than 0.1:

| GSST thickness | devices | two-point X error, median | error > 0.1 |
|---|---|---|---|
| 50–100 nm | 36 | 0.010 | 25 % |
| 100–200 nm | 40 | 0.054 | 45 % |
| 200–400 nm | 44 | 0.171 | 60 % |

The devices this simulator was checked against are thick: Aryana's GSST is 210 nm and Popescu's 370 nm. The camera-band mean (Hu's SWIR images) is worse: a median 67 % of its travel runs backwards, and its crystalline-to-amorphous contrast has a median of 12 % of the crystalline reading.

**A few wavelengths carry the information.** Along each device's own trajectory, these are pairs of states whose X differ by more than 0.2 but whose readouts all agree within 0.01:

| readout | such pairs | devices with any |
|---|---|---|
| 1550 nm | 3.6 % | 67 % |
| camera band (mean) | 16 % | 91 % |
| 1310 + 1550 nm | 0.1 % | 7 % |
| 4 lasers, 1310/1450/1550/1620 nm | 0 | 0 |
| spectrometer, 1260–1680 nm | 0 | 0 |

**On an unseen device, the readout does not translate into X.** Gradient boosting maps the readout, the crystalline reference (and optionally an amorphous reference measured once with a long pulse) and the 10 known geometry parameters to X. Training is grouped 5-fold CV by device, so each fold trains on 96 devices. X error is reported over all states and over 0.15 < X < 0.85, where the targets lie:

| readout | references | error, median | > 0.1 | > 0.1 at 0.15 < X < 0.85 |
|---|---|---|---|---|
| 1550 nm | crystalline | 0.204 | 71 % | 74 % |
| 4 lasers | crystalline | 0.117 | 55 % | 63 % |
| spectrometer 1260–1680 | crystalline | 0.101 | 51 % | 53 % |
| 600–1700 nm | crystalline | 0.040 | 22 % | 36 % |
| 1550 nm | + amorphous | 0.108 | 53 % | 68 % |
| 4 lasers | + amorphous | 0.044 | 32 % | 53 % |
| spectrometer 1260–1680 | + amorphous | 0.035 | 26 % | 45 % |

- **The trial loops of Sections 9–13 assume a readout a bench does not have.** Their tolerance is ±0.1 in X. No readout here, generic or calibrated, places X within it reliably on a thick film.
- **The obstacle is the map, not the information.** With 2–4 wavelengths, states on one device never collide. But the map from spectrum to X depends on the hidden optical constants (`nk_mix`, `n_am_shift`) and on how the amorphous region is shaped, so it does not carry from device to device. Ninety-six training devices per fold is small, and a larger set may close some of the gap.
- **Two ways forward.**
  - Define the levels optically: the target is R* at the working wavelength, which is what an application needs, and the readout is then the target itself. The loop must handle R(w) that is not monotone.
  - Or make the model predict the readout as well as X, and infer the device's state from readouts (Section 13's code, fitted to spectra rather than to X).

## 15. Programming to a reflectance target (`optical_program.py`)

Section 14 left two options; this section takes the first. A level is now a reflectance at 1550 nm, which is what an application needs:

- R\*_q = R_c + q (R_e − R_c) for q = 0.25, 0.5, 0.75, where R_c is the crystalline reading and R_e the reading after the longest pulse on the grid. Both are read with noise.
- A trial hits when |R − R\*| ≤ 0.1 |R_e − R_c|.
- Every reading carries noise of 0.005 absolute reflectance.
- Devices with |R_e − R_c| < 0.05 are left out (112 of 120 kept).
- As in Sections 9–13, each trial starts from the crystalline film, with at most 8 trials and a miss scored as 9.

The truth is `readout.py curves`: all 120 test devices × 131 end times (0.5–13.5 µs), 15,720 simulations.

**Model: predicted X map + exact optics.**
- A learned reflectance head (`train_latent.py --rhead`) did not work. On the final 1550 nm reflectance it reached MAE 0.047 with the true code, and the code did not help (0.048 with z = 0).
- The hybrid instead takes Section 13's predicted 32 × 16 X map and computes R with a batched transfer matrix (`Optics`, the simulator's stack and Lorentz–Lorenz mixing; it matches `pcm_sim` to 7e-16).
- Passing the true map through the 32 × 16 grid costs a median 0.003 in R on partial states (p90 0.010).
- Over the whole grid, the hybrid's R error is 0.007 with the true code and 0.013 with z = 0. On partial states (0.1 < X < 0.9) it is 0.051 (median 0.028): the map error matters most where the film is a bilayer.
- With the nominal optical constants in place of the true ones, the error grows to 0.040 (true code) and 0.044 (z = 0).

**Strategies.**
- bisect, shift and bayes are those of Sections 9–11. Their first pulse is the model's most likely hit.
- bisect0 and step0 use no model. Their first pulse comes from a lookup table: per level, the median grid index where the other devices reach it.
  - bisect0 then bisects.
  - step0 is the heuristic of NEO-PGA (Chen et al., Sci. Adv.): step 8 grid points toward the target and halve the step whenever the direction reverses.

**Exact X readout, for reference** (Sections 9–13's setting, now with the model-free baselines):

| strategy | ≤ 1 | ≤ 3 | ≤ 8 | mean trials |
|---|---|---|---|---|
| bayes (latent code) | 0.24 | **0.87** | 0.96 | **2.51** |
| shift | 0.24 | 0.72 | 0.96 | 2.86 |
| bisect (model's first pulse) | 0.24 | 0.59 | 0.96 | 3.27 |
| bisect0 (no model) | 0.18 | 0.57 | 0.96 | 3.49 |
| step0 (NEO-PGA-style, no model) | 0.18 | 0.55 | 0.96 | 3.66 |

The model saves 1.15 trials per level against the incremental heuristic, and 0.98 against model-free bisection.

**Reflectance targets, width knob** (5 noise seeds):

| strategy | ≤ 1 | ≤ 3 | ≤ 8 | mean trials | wrong stops |
|---|---|---|---|---|---|
| bayes | 0.10 | 0.36 | 0.53 | 5.80 | 8.5 % |
| shift | 0.10 | 0.35 | 0.57 | 5.79 | 7.3 % |
| bisect | 0.10 | 0.24 | 0.59 | 5.95 | 8.3 % |
| bisect0 | 0.05 | 0.27 | 0.63 | 5.75 | 8.0 % |
| step0 | 0.05 | 0.21 | 0.63 | 6.25 | 7.4 % |
| *perfect model (truth as the model)* | 0.68 | 0.69 | 0.69 | 3.52 | 5.4 % |

A wrong stop is a reading inside the tolerance whose noiseless value is outside it.

**Why it fails: resolution, not the model.**
- **Reachability.** Only 73 % of the targets are reachable at any end time on the 0.1 µs grid. Even the perfect model hits only 0.69.
- **Window size.** The windows that exist are a median of one grid point wide. Hitting the unreachable targets would need a median step of 51 ns (p10 25 ns, p90 79 ns).
- **Jump size.** One 0.1 µs step moves R by up to 0.36 of the contrast, against 0.15 for X. The bilayer's interference makes R jump where X moves smoothly.
- **The model adds little here.** With the true material, shift reaches 0.61, and the model-based strategies are no better than bisect0. With the nominal optical constants, bayes falls to 0.46.
- **What this says.** Programming the width knob to a reflectance level is limited by the readout physics and the grid. A better model cannot fix it, but a knob that makes R smooth and monotone could. Sections 16–17 look for one.

## 16. What sets the shape of a partial state (`partial_shape.py`)

Section 10 found two shapes of partial state: a buried amorphous layer under a crystalline top, or a lateral stripe. Section 14 tied the buried layer to a reflectance that is not monotone in X. This section asks which knob gives which shape, and why.

**The knob decides the shape** (`readout.py knob` re-runs the pulse-knob states of Section 10 with spectra, `readout.py compare`).
- Layered share: the share of switched columns that keep crystal above amorphous.
- Readout error: the two-point X error at 1550 nm on partial states (0.1 < X < 0.9).

| knob | states (partial) | layered share, median | readout error > 0.1, by thickness 50–100 / 100–200 / 200–400 nm |
|---|---|---|---|
| width (end time at 1.15 × onset) | 2474 (1289) | 1.00 | 66 % / 83 % / 93 % |
| amplitude, 2 µs pulse | 5108 (4096) | 1.00 | 88 % / 92 % / 92 % |
| amplitude, 20 µs pulse | 3547 (2249) | 0.33 | **11 %** / 46 % / 81 % |

- Only a long pulse whose amplitude sets the level gives stripes, and only in thin films. There, the readout error falls to 11 %.
- Under the 20 µs amplitude knob, the median device's layered share is 0.09 at 50–100 nm, 0.26 at 100–200 nm and 0.54 at 200–400 nm.

**No single material constant causes the layering.**
- *Across devices.* Among films ≥ 150 nm under the 20 µs knob (n = 55), the layered share rises with the SiN cap thickness (rank correlation +0.35) and the BOX thickness (+0.31), and falls with the share of the heater the PCM covers (−0.37).
  - It does not follow the liquid conductivity (−0.11), the enthalpy of fusion (+0.22) or the PCM interface conductance (−0.23); none of these is significant.
  - A 20 nm cap lowers the median from 0.58 to 0.39.
- *Interventions* (`partial_shape.py cause`). Six thick films (223–388 nm, caps 20–869 nm), each layered at baseline, are changed one parameter at a time. The 20 µs amplitude is searched for mean X ≈ 0.5 (|X − 0.5| < 0.08). Medians over the six:

| change | layered share | bottom-to-top peak ΔT at the centre |
|---|---|---|
| none | 0.98 | 14 K |
| liquid conductivity 2 W/m/K (top of the sampled range) | 0.96 | 9 K |
| SiN cap 20 nm | 0.96 | 8 K |
| PCM interface conductance 1 GW/m²/K | 0.98 | 14 K |
| BOX 1 µm | 0.98 | 12 K |
| growth speed / 100 | 1.00 | 14 K |
| enthalpy of fusion / 4 | 0.85 | 10 K |
| liquid conductivity 10 W/m/K (outside the range) | 0.69 | 5 K |
| all solid conductivities × 3 | 0.63 | 9 K |
| cap 20 nm + liquid 2 W/m/K + interface 1 GW/m²/K | 0.61 | 4 K |
| 40 µs pulse | 0.67 | 7.5 K |
| 2 µs pulse | 1.00 | 169 K |

- **The crystal on top never melted.** In the baseline layered columns, 69–100 % of the remaining crystal never exceeded the melting window. The layer is not regrowth on cooling, and slowing growth 100-fold changes nothing.
- **Within the sampled ranges, no constant removes the layering.** One device stays fully layered under every change. Only changes outside the plausible ranges, or a 40 µs pulse, bring the median down to 0.6–0.7.
- **The temperature drops are small.** The bottom-to-top drop at the centre is 11–44 K at baseline (median 14 K), and the interventions bring it down to 1.5–8 K. Hu-group finite-element models report 1–4 K (Zhang 2021; Popescu 2025). A film is still layered with a drop of 3 K (device 1019, liquid conductivity 10 W/m/K: 68 % of columns layered).

**What decides it: the orientation of the melting isotherm.**
- A partial state forms where the melting isotherm cuts the film. The shape depends on how the two temperature drops across the switched part of the film compare:
  - the lateral drop, from the centre of the switched region to its edge;
  - the vertical drop, from the bottom of the film to its top.
- With Λ = lateral drop / vertical drop:
  - Λ ≪ 1: the isotherm is flat and the state is a buried layer;
  - Λ ≫ 1: the isotherm is steep and the state is a stripe.
- `partial_shape.py cause --iso` adds 40 devices (every third test device) at 20 µs and at 2 µs to the interventions: 430 partial states.

| Λ (from the run itself) | states | layered share, mean |
|---|---|---|
| < 0.5 | 126 | 0.96 |
| 0.5–1 | 110 | 0.97 |
| 1–2 | 63 | 0.59 |
| 2–5 | 32 | 0.40 |
| 5–20 | 30 | 0.23 |
| > 20 | 22 | 0.14 |

- **Λ predicts the shape.** Rank correlation with the layered share: −0.85 for the 20 µs states (n = 130), −0.75 for the interventions (n = 171).
- **The vertical drop is what changes.** The lateral drop over the switched region is 5–8 K at 20 µs whatever the thickness, while the vertical drop changes with thickness and pulse length:

| pulse | thickness | vertical drop | lateral drop | Λ | layered share |
|---|---|---|---|---|---|
| 20 µs | 50–100 nm | 0.6 K | 7.5 K | 9.4 | 0.11 |
| 20 µs | 100–200 nm | 2.5 K | 5.1 K | 1.6 | 0.40 |
| 20 µs | 200–400 nm | 9.5 K | 8.2 K | 0.8 | 1.00 |
| 2 µs | 50–100 nm | 18 K | 8.0 K | 0.35 | 1.00 |
| 2 µs | 200–400 nm | 147 K | 32 K | 0.22 | 1.00 |

**A design check without phase-change physics** (`partial_shape.py linear`).
- The Λ above uses the melted region of the run itself. Λ_lin needs only heat conduction: one sub-melt pulse of the same width at 0.9 × onset, with no state change. It is the lateral drop of the bottom temperature from the centre to half the PCM half-width, divided by the vertical drop at the centre.
- Λ_lin predicts the device's median layered share with rank correlation −0.69 at 20 µs (46 devices) and −0.61 over all 152 runs.
- It is weaker on the interventions (−0.35), because the enthalpy of fusion and the liquid conductivity do not enter a sub-melt simulation.
- When Λ_lin < 0.5, the mean layered share is 0.93.

**Relation to the literature.**
- Hu-group finite-element models give small through-thickness gradients: about 4 K across 250 nm of GSST at 5 µs for partial crystallization (Zhang 2021), and about 1 K across 180 nm at 15 µs (Popescu 2025). Aryana 2023, with the enthalpy of fusion and the heat-capacity step, gives about 104 K.
- The analysis here says a small gradient does not rule out layering. On a 200 µm-wide heater, the lateral profile is flat over most of the film, so even a 1–4 K vertical drop exceeds the lateral one.
- This is consistent with Popescu's cross-sectional STEM: crystals remain at the top of 180 nm GSST after a 15 µs amorphizing pulse, and a 30 µs pulse amorphizes almost all of it. Popescu attributes the residual crystals to incongruent melting. Here a congruently melting film forms the same geometry.
- The simulator has no composition and no incongruent melting, so it cannot say which explanation holds on real devices.

## 17. The 20 µs amplitude knob: readout gain, not a programming gain (`knob_tolerance.py`)

Section 16 says thin films under a long pulse switch as lateral stripes, and their reflectance is then nearly monotone. This section asks whether that makes reflectance levels easier to program.

**Truth.**
- `readout.py knob --knob grid_amp_20us` simulates every amplitude of the 20 µs knob on the 120 test devices: 151 points, 1.00–1.38 × the nominal 20 µs onset in 0.25 % steps, 18,120 simulations in 65 min at 24 workers.
- The same 112 devices pass the contrast cut on both knobs.

**On their grids, the amplitude knob looks much easier:**

| | width knob (0.1 µs grid) | amplitude knob (0.25 % grid) |
|---|---|---|
| reflectance targets reachable on the grid | 73 % | 96 % |
| hit window, median, in grid points | 1 | 4 |
| largest one-step change in R / contrast, median (50–100 / 100–200 / 200–400 nm) | 0.35 / 0.29 / 0.39 | 0.15 / 0.19 / 0.22 |
| share of R's travel that runs backwards, median (same bins) | 0.02 / 0.19 / 0.31 | 0.01 / 0.09 / 0.27 |
| perfect model: ≤ 8 trials / mean trials | 0.68 / 3.5 | 0.94 / 1.5 |
| bisect0 (no model): ≤ 8 / mean | 0.64 / 5.7 | 0.84 / 4.9 |
| step0 (NEO-PGA-style): ≤ 8 / mean | 0.63 / 6.2 | 0.83 / 4.7 |

**Most of that comes from the grid, not the knob.**
- The width grid's step is 2.0 % of the end time at the targets; the amplitude grid's is 0.22 %, nine times finer.
- Measured as a fraction of the knob value, the amplitude knob's windows are narrower:

| hit window / knob value, median | width knob | amplitude knob |
|---|---|---|
| reflectance target (±10 % of contrast) | 1.9 % | 0.78 % |
| X target (±0.1) | 4.6 % | 1.05 % |

- Neither grid is a hardware limit: generators set width to nanoseconds and amplitude to millivolts.
- What limits a real loop is drift in the delivered power (contact and heater resistance, supply). So the fair comparison is the relative power error each knob tolerates:
  - **Width knob:** each device is re-simulated at the grid end time nearest each target, with power × (1 ± 1 %); 1100 simulations.
  - **Amplitude knob:** the knob is the power.

| tolerated power error (full window), median [p25] | width knob | amplitude knob | ratio |
|---|---|---|---|
| reflectance targets, 50–100 nm | 1.02 % [0.67] | 0.84 % [0.59] | 0.88 |
| reflectance targets, 200–400 nm | 0.98 % [0.66] | 0.75 % [0.46] | 0.69 |
| reflectance targets, all | 0.99 % [0.67] | 0.78 % [0.51] | 0.79 |
| X targets, all | 2.2 % [1.38] | 1.0 % [0.71] | 0.46 |

- **The amplitude knob is the more sensitive one.** On the width knob, a 1 % power error moves a reflectance level by about the width of its window; on the amplitude knob, by more than its window. The gap is largest in thick films and for X targets.
- **Either knob needs the delivered power to stay within about 1 %** for a reflectance level at ±10 % of the contrast. Heater resistance drifts with cycling, so verifying after each write is unavoidable on either knob.

**Programming with the model on the amplitude grid.** The 0.25 % grid resolves the windows (0.78 % median), so this is a fair test of model-based programming against a reflectance readout.

- **Model error.** On the amplitude grid, the hybrid model's error (whole grid) is 0.020 in R with the true code and 0.022 with z = 0, against 0.007 and 0.013 on the width grid. In X it is 0.055 and 0.062, against 0.016 and 0.031.
- 20 µs lies at the edge of the training pulses (single pulses of 0.3–20 µs).

| strategy (amplitude knob) | R target: ≤ 3 | R target: ≤ 8 | R target: mean | X target: ≤ 3 | X target: mean |
|---|---|---|---|---|---|
| bayes | 0.47 | 0.72 | 4.77 | **0.73** | **2.91** |
| shift | 0.49 | 0.77 | 4.55 | 0.66 | 3.34 |
| bisect (model's first pulse) | 0.42 | 0.84 | 4.57 | 0.61 | 3.15 |
| bisect0 (no model) | 0.38 | 0.85 | 4.85 | 0.49 | 3.79 |
| step0 (NEO-PGA-style) | 0.39 | 0.83 | 4.76 | 0.56 | 3.50 |
| *true material: bisect / shift* | 0.51 / 0.53 | 0.86 / 0.78 | 4.08 / 4.41 | | |
| *perfect model: bayes* | 0.94 | 0.94 | 1.52 | 0.98 | 1.16 |

- **X readout: the model still helps.** Bayes needs 2.91 trials against 3.50 for the NEO-PGA-style heuristic: 0.6 fewer here, 1.15 fewer on the width knob.
- **Reflectance readout: the model does not help.** All strategies need 4.6–4.9 trials, and Bayes stops wrongly on 10 % of targets. A perfect model would need 1.5.
- **The gap is model accuracy.** The model's R error (0.02) is the size of the tolerance (0.1 × contrast, a median of about 0.02). With the true material code, bisect improves only to 4.08: the predicted map is the problem, more than the inferred code.
- Bayes with the true code alone (one curve, nothing to reweight) fails, so that row is left out.

**How accurate must the model be?**
- `optical_program.py --alpha_scan` shrinks the model's error toward the truth: every curve becomes truth + α (model − truth).
- The model's uncertainty widths shrink with it (σ_m = max(0.005, α · 0.02), σ_lik = max(0.01, α · 0.03)).
- Mean trials to a reflectance level (5 seeds):

| α | R error, amplitude grid | bayes, amplitude knob | R error, width grid | bayes, width knob |
|---|---|---|---|---|
| 1 (this model) | 0.023 | 4.77 | 0.013 | 5.80 |
| 0.75 | 0.017 | 3.90 | 0.010 | 5.11 |
| 0.5 | 0.011 | 3.11 | 0.006 | 4.48 |
| 0.25 | 0.006 | 2.20 | 0.003 | 3.96 |
| 0.1 | 0.002 | 1.56 | 0.001 | 3.63 |
| 0 (truth) | 0 | 1.52 | 0 | 3.52 |
| no model (bisect0 / step0) | | 4.85 / 4.76 | | 5.75 / 6.25 |

- **The requirement.** On the amplitude knob, halving the model's reflectance error (to about 0.01) saves 1.7 trials per level against model-free search (35 %); quartering it saves 2.6 (55 %). For every α < 1, Bayes is the best strategy.
- **On the width knob, the grid caps the gain.** Even the truth needs 3.5 trials there, because 27 % of targets fall between grid points.

**What holds and what does not.**
- *Holds:* in thin films, the long-pulse amplitude knob gives stripe states with a nearly monotone reflectance, and a two-point reading estimates X (error > 0.1 on 11 % of partial states, against 66 % for the width knob; Section 16). This does not depend on the grid.
- *Does not hold:* "the amplitude knob makes reflectance levels easier to program". The width knob on a grid as fine as its windows (about 0.5 % steps, 25 ns at 5 µs) should reach as many targets and tolerates more power drift. That is not yet simulated: a width truth grid at 25 ns steps means about 65,000 simulations, or about 16,000 restricted to each device's transition.

## 18. A stronger model for reflectance levels (`gen_long.py`, `train_latent.py`, `optical_program.py --levels`)

Section 17 ended with the model's reflectance error (0.02 on the amplitude grid) as large as the target tolerance, and 20 µs at the edge of the training pulses. This section adds long-pulse training data and retrains. It also changes the programming protocol and adds two baselines: a library of measured curves, and a network without a time axis.

**Long-pulse data (`gen_long.py`).**
- Only training and validation chains (chain % 10 ≤ 8). No test device is simulated.
- Each chain gets 8 single pulses, each from the crystalline film:
  - width 10–34 µs, in 0.1 µs steps;
  - amplitude 1.00–1.35 × the onset of the *nominal* material at that width.
- Because the amplitude is set from the nominal onset, the drive carries no information about the device's hidden parameters. Sampling near each device's own transition would have been more efficient, but it would leak the material through the drive (Section 22).
- 25,200 events on 3,150 chains, 66 min at 24 workers:
  - 30 % leave the film unchanged;
  - 18 % end partial (0.1 < X_f < 0.9);
  - 47 % fully amorphize.
- Merged with dataset v2, that makes 46,200 events (`data/v2_long/pcm_switch_v2long.npz`).
- The inputs are still z-scored on v2's training split (`V2Data.finalize(ref=)`), so the checkpoints read the same inputs the programming code builds.

**Retraining.**
- The latent model of Section 13 (dz 4, β 10⁻³), trained for 40,000 steps on the merged data.
- A control trains for 40,000 steps on v2 alone, to separate the effect of the data from that of training time.
- Test events of dataset v2 (3 seeds where given, mean ± s.d.):

| model | X map, code known | X map, z = 0 | mean X of switched events, code known | GSST peak T (K) | heater peak T (K) | melt fraction |
|---|---|---|---|---|---|---|
| Section 13 (v2, 20k steps) | 0.0134 | 0.0269 | 0.026 | 9.9 | 9.8 | 0.020 |
| v2, 40k steps (control) | 0.0135 | 0.0272 | 0.027 | 10.2 | 10.1 | 0.022 |
| v2 + long, 40k steps | 0.0122 ± 0.0002 | 0.0270 ± 0.0002 | 0.025 | 11.0 ± 0.1 | 10.6 ± 0.2 | 0.018 |
| v2 + long, static network (below) | 0.0205 ± 0.0008 | 0.0323 ± 0.0007 | 0.044 | 20.4 ± 0.2 | 20.7 ± 0.3 | 0.043 |

On v2's own events, the long pulses change little. On the knobs they were meant for, they change a lot:

| hybrid model error over the grid, code known / z = 0 | Section 13 | control | v2 + long (3 seeds) |
|---|---|---|---|
| R, amplitude grid | 0.020 / 0.022 | 0.020 / 0.022 | **0.0046** / 0.0164 |
| X, amplitude grid | 0.055 / 0.062 | – | **0.011** / 0.051 |
| R, width grid | 0.0073 / 0.0128 | – | 0.0046 / 0.0121 |
| X, width grid | 0.016 / 0.031 | – | 0.009 / 0.031 |

- With the material known, the reflectance error on the amplitude grid falls 4×. It is now below the 0.01 that Section 17's α scan asked for.
- The control does not move: the gain comes from the data, not from training longer.
- On the width grid, the error also falls by 37 % (R) and 42 % (X), although most width-knob pulses (0.5–13.5 µs) are shorter than any of the new ones. So the new data is not only memorized for the evaluation knob.

**Protocol: the levels of a device share their readings (`--levels shared`, now the default).**
- Sections 9–17 programmed each level from scratch.
- Every trial starts from the crystalline film, so a reading taken for one level is a reading of the same curve the next level needs. Under `shared`, every strategy keeps the device's readings:
  - a level starts on a past amplitude whose reading already hit the new target, if there is one;
  - bisect and bisect0 start inside the bracket that all readings give;
  - shift fits its shift to all readings;
  - bayes keeps its weights;
  - step0 starts where it stopped.
- With `--levels independent`, `optical_program.py` reproduces the earlier result files exactly.

**Programming to a reflectance level, 20 µs amplitude knob** (112 devices × 3 levels × 5 noise seeds; mean trials, a miss scored as 9):

| model | independent levels | shared levels | shared: level 1 / 2 / 3 |
|---|---|---|---|
| Section 13: shift / bayes | 4.55 / 4.77 | 3.83 / 4.00 | |
| control (v2, 40k): shift / bayes | 4.52 / 4.65 | 3.82 / 4.04 | |
| **v2 + long: shift / bayes** (seed 0) | 3.86 / 4.10 | **2.84** / 3.17 | 4.74 / 1.96 / 1.81 |
| v2 + long, material known: shift | 2.51 | 2.21 | 3.00 / 1.86 / 1.77 |
| bisect0 / step0 (no model) | 4.88 / 4.78 | 3.52 / 3.68 | 5.41 / 2.63 / 2.53 (bisect0) |
| perfect model: bayes | 1.52 | 1.52 | 1.63 / 1.48 / 1.46 |

- **Shared readings save about one trial for every strategy**, model-free ones included, so the comparison stays fair.
- **Under shared readings, only the strengthened model beats model-free search**: 2.84 against 3.52 (−19 %). The Section 13 model and the control trail it (3.83, 3.82).
- **Level 1 is where the trials go.** On a fresh device the model needs 4.74 trials, against 3.00 with the material known. Once level 1 is done, levels 2–3 are close to the material-known case.
- **The uncertainty widths were set for the old model.** With σ_m 0.01 and σ_lik 0.015, bayes needs 2.65 (shared) instead of 3.17. These widths were chosen on the test devices, so they are a sensitivity check, not a result. They should be set on validation devices.
- Wrong stops (6–10 %) occur at the same rate for every strategy, the model-free ones included. They come from read noise at the tolerance edge, not from the model.

**Where the remaining error sits** (amplitude knob, R targets; one grid point = 0.25 % of the nominal onset):
- **The hit window is narrow:** a median of 4 grid points, or 1 % of the drive amplitude.
- **With the material known, the model is now close to good enough.** Its first pulse lands in the window for 60 % of targets (Section 13 model: 15 %), and the median miss is 1.5 points.
- **With the material unknown, the first pulse lands in the window for 17 % of targets**, and the median miss is 6.5 points.
- **That error is almost a pure shift of the transition along the amplitude axis.** After each device's own mean offset is removed, the residual is 0.5 points, with the code known or not.
- **The training devices' codes spread their predicted transitions over 24 points** (p10–p90), about 6 % of the amplitude.
- So the model knows the shape of the curve but not where the device's transition sits. That is a single number per device, and nothing short of a trial pulse reveals it.

**Baseline 1: a library of measured curves instead of a network.**
- The other 111 test devices' true curves on this same knob serve as the model. Each is written in normalized progress and mapped onto the device's own R_c and R_e.
- That is generous to the model-free side: 111 calibration devices measured on exactly this knob.

| shared levels, amplitude knob, R targets | mean trials |
|---|---|
| network (v2 + long) | **2.84** |
| library + bisection | 3.43–3.62 |
| library + Bayes over the 111 curves | 3.89–4.11 |
| library + shift of the median shape | 4.30–4.40 |
| lookup table + bisection (bisect0) | 3.52 |

- The ranges span σ_m 0.01–0.02.
- **The library does no better than the lookup table.** Devices differ in where their transition sits, and the library cannot tell which curve belongs to the device.
- **What the network adds is the device's own prediction**, from its known geometry and heater electrics, not a generic curve shape.

**Baseline 2: a network without a time axis (`train_latent.py --static`).**
- `StaticNet` keeps GRUNet's static encoder and output head (same maps, scalars and risk) but drops the GRU and all traces.
- The drive enters as one vector, the mean and the maximum of V and P in 100 bins of 0.5 µs. A 20 µs rectangular pulse loses nothing in that form, and the amplitude is in the static input as before.
- It has 3.76 M parameters (GRU: 3.73 M). It is trained identically on the same data and evaluated with the same hybrid optics.
- On v2's test events (table above), its errors are 1.7× the GRU's on the final map with the code known, about 2× on the peak temperatures and 2.4× on the melt fraction.

| amplitude knob, shared levels, mean trials (3 training seeds, mean ± s.d.) | GRU | static | bisect0 / step0 | perfect |
|---|---|---|---|---|
| R target, material unknown (shift) | **2.87 ± 0.04** | 3.03 ± 0.11 | 3.52 / 3.68 | 1.57 |
| R target, material unknown (bayes) | **3.16 ± 0.01** | 3.29 ± 0.05 | | |
| R target, material known (shift) | **2.22 ± 0.02** | 2.64 ± 0.04 | | |
| X target, material unknown (bayes) | **1.56 ± 0.03** | 1.86 ± 0.03 | 2.64 / 2.91 | 1.16 |
| X target, material known (shift) | **1.32 ± 0.04** | 1.79 ± 0.07 | | |
| curve error, code known: R / X | 0.0046 / 0.011 | 0.0078 / 0.023 | | |

- **The time-domain model is the more accurate one**, by far more than the seed-to-seed spread, wherever model error matters: material known, or X targets.
- **With the material unknown and an R readout, the gap is 0.16 trials** (about 1.5 s.d. of the static seeds), because there the bottleneck is the unknown shift, not the model.
- Both networks beat model-free search.

**Width knob** (shared levels, mean trials):

| | v2 + long | Section 13 | static | bisect0 / step0 | perfect |
|---|---|---|---|---|---|
| R target (shift) | 4.73 | 4.87 | 4.91 | 4.84 / 5.29 | 3.55 |
| X target (bayes) | **1.84** | 1.93 | 2.32 | 2.60 / 3.24 | 1.33 |

As in Section 15, the width grid caps reflectance programming: even the perfect model needs 3.55 trials. The model still helps for X targets.

**What this says.**
- With long-pulse data, the model is accurate enough for reflectance levels once the material is known.
- The open problem is the first level on a fresh device: finding where its transition sits.
- A static network cannot use what happens during a trial; the time-domain model predicts the heater temperature, liquid fraction and reflectance traces of each trial. Section 19 tests whether those traces find the transition sooner. They do not; a protocol chosen on validation devices does help.

## 19. Material from the in-trial traces, and a protocol set on validation devices (`trial_traces.py`, `trace_program.py`, `optical_program.py --order --shift_start --split`)

Section 18 left one open problem: on a fresh device, the model knows the shape of the response curve but not where the device's transition sits. A time-domain model also predicts what happens *during* each trial: the heater temperature (readable from the heater resistance with the known TCR) and the moment the film starts to melt. This section asks whether those traces locate the transition sooner. They do not. A better protocol, chosen on validation devices, does help.

**Setup.**
- `trial_traces.py` re-simulates the 120 test devices × 151 amplitudes of the 20 µs knob, each from the crystalline film, and keeps all 13 channels as the truth (46 min at 24 workers).
- `trace_program.py curves` stores the model's heater-temperature rise and melt step (the first 0.1 µs step with liquid fraction > 1 %). The temperature is sampled every 0.5 µs over 1–26 µs. It covers the true code, z = 0 and the 96 training codes of the hybrid curves (19 min on the GPU).
- `trace_program.py analyze` runs the shared-level loops of Section 18 on R targets, levels in the order 0.25 → 0.5 → 0.75. Results are in `results/trace_program.json` and `.log`.
  - The measured heater temperature is the truth plus 2 K noise per sample.
  - The measured melt step is the truth plus 0.3 µs noise. That is an oracle: in the simulator the 1550 nm reflectance shows the melt late, and at the first pulse not on every device.

**Each device's offset.**
- The offset s_R is the shift of the z = 0 curve along the amplitude grid that best fits the device's true curve.
- Its median size is 7.0 grid points (1.75 % of the amplitude); its s.d. is 9.8.
- The melt step at a single amplitude gives nearly the same shift:

| amplitude index | devices that melt | r with s_R | median disagreement |
|---|---|---|---|
| 40 | 64 / 112 | 0.90 | 2 points |
| 60 | 105 / 112 | 0.90 | 3 points |
| 80 | 112 / 112 | 0.87 | 4 points |

- The model's heater temperature with the true code is off by 2.6 K (median). The training codes spread it by 6.9 K.

**Programming with the traces** (test devices, model seed 0, 5 noise seeds; mean trials, a miss scored as 9; the last column is the effective number of codes left after level 1):

| strategy | mean | level 0.25 / 0.5 / 0.75 | codes left |
|---|---|---|---|
| bayes, final readings only | 3.15 | 5.04 / 2.41 / 2.02 | 15.1 |
| + heater temperature (α 0.3) | 3.03 | 4.76 / 2.44 / 1.89 | 7.3 |
| + melt step, oracle (α 1) | 3.05 | 4.48 / 2.37 / 2.29 | 4.1 |
| + melt step, oracle (α 0.1) | 2.88 | 4.54 / 2.21 / 1.89 | 10.7 |
| + both (α 0.3) | 2.95 | 4.31 / 2.39 / 2.16 | 4.3 |
| shift (from its own curve) | 2.62 | 4.09 / 1.93 / 1.84 | |
| shift + melt step, oracle (λ 0.3 / 1 / 3) | 2.61 / 2.81 / 3.11 | 4.02 / 1.96 / 1.85 (λ 0.3) | |
| shift started from the true offset | 2.04 | 2.50 / 1.82 / 1.79 | |

α scales each trace term in the code log-weights. The heater term is also divided by 20, because its 50 samples are strongly correlated. λ weights the melt misfit in the shift fit.

**Why the traces do not help.**
- **They arrive with the reading.** The melt step does carry the offset. But it comes from the same trial as that trial's final reflectance, and with shared levels the first reading already pins the one-number offset almost as well. Before the first trial there is neither.
- **Strong trace terms collapse the posterior.** With the melt term at full weight, the effective number of codes after level 1 falls from 15 to 4. The few surviving codes fit the melt time but not the curve near the later targets, so levels 0.5 and 0.75 get worse.
- **The heater sees the thermal stack, not the offset.** Its 6.9 K code spread comes from parameters that do not set where the film switches.

**Nothing measured before the first trial gives the offset** (leave-one-out ridge to s_R, median |error| in grid points):

| measurement | error |
|---|---|
| nothing: the mean offset of the other devices | 6.6 |
| heater temperature of one pulse, raw or minus the z = 0 prediction (3 amplitudes) | 6.2–6.6 |
| crystalline spectrum, amorphous spectrum, or both (600–1700 nm) | 6.3–6.4 |

**The film's melting point sets the offset.**
- Its correlations with s_R: T_m +0.63, SiN heat capacity +0.37, latent heat +0.22, heater–GSST thermal boundary conductance −0.21.
- The 17 hidden material parameters explain 70 % of its variance linearly.
- To amorphize, the film must melt, and nothing a device shows below its melting point reveals that point.
- If the offset were known before the first trial, shift would need 2.04 trials (level 0.25: 2.50 instead of 4.09). That is the ceiling for any pre-trial measurement.

**A protocol chosen on validation devices.**
- `--split val` takes the first 120 validation chains (chain % 10 = 8). Training uses them only to pick checkpoints.
- Their true curves come from `readout.py knob --split val` (44 min at 24 workers). Their model curves come from `optical_program.hybrid_curves`, which now computes the optics in a process pool (`workers`), with output identical to before.
- 105 of the 120 devices pass the contrast cut.
- Three choices were scanned:
  - the order of the shared levels;
  - shift's first pulse: the shared first pulse (the code-averaged chance of a hit), or where its own z = 0 curve is closest to the target (`--shift_start plug`);
  - the bayes uncertainty widths.

| level order (validation, seed 0) | shift, shared start | shift, own curve | bayes | bisect0 | step0 |
|---|---|---|---|---|---|
| 0.25 → 0.5 → 0.75 (Section 18) | 2.70 | 2.60 | 2.95 | 3.58 | **3.50** |
| 0.25 → 0.75 → 0.5 | 2.71 | 2.56 | 3.11 | 3.48 | 3.54 |
| 0.5 → 0.25 → 0.75 | 2.57 | 2.52 | **2.72** | 3.65 | 3.88 |
| 0.5 → 0.75 → 0.25 | 2.59 | **2.50** | 2.78 | 3.62 | 3.83 |
| 0.75 → 0.25 → 0.5 | 2.61 | 2.61 | 3.07 | **3.45** | 3.80 |
| 0.75 → 0.5 → 0.25 | 2.64 | 2.63 | 2.90 | 3.47 | 3.77 |

- **Starting in the middle helps the model.** A first trial aimed at the 0.5 level lands on the steep part of the curve, so its reading pins the offset. A first trial aimed at 0.25 often reads "unchanged".
- **Model-free search does not gain from the order.** Each model-free strategy keeps its own best order.
- **Shift gains from starting on its own curve.** The code-averaged chance of a hit is flatter than any one device's curve.
- **Uncertainty widths** (validation, order 0.5 → 0.25 → 0.75):
  - bayes needs 2.72 trials at Section 18's σ_m 0.02 and σ_lik 0.03;
  - it needs 2.44–2.51 anywhere in σ_m 0.0025–0.01 and σ_lik 0.0075–0.015;
  - the best value is at σ_m 0.005, σ_lik 0.01.
- **Chosen:**
  - for the model strategies, order 0.5 → 0.25 → 0.75, shift from its own curve, σ_m 0.005 and σ_lik 0.01;
  - bisect0: 0.75 → 0.25 → 0.5;
  - step0: unchanged.

**On the test devices** (3 model seeds, mean ± s.d.; 112 devices × 3 levels × 5 noise seeds):

| strategy | Section 18 protocol | chosen on validation | levels 0.25 / 0.5 / 0.75 (chosen) |
|---|---|---|---|
| GRU, bayes | 3.16 ± 0.01 | **2.51 ± 0.05** | 2.47 / 3.22 / 1.85 |
| GRU, shift | 2.87 ± 0.03 | 2.57 ± 0.08 | 2.51 / 3.26 / 1.93 |
| static network, bayes | 3.29 ± 0.05 | 2.80 ± 0.08 | 2.80 / 3.42 / 2.19 |
| static network, shift | 3.03 ± 0.11 | 2.88 ± 0.07 | |
| bisect0 (no model) | 3.55 ± 0.02 | 3.52 ± 0.06 | 3.96 / 2.19 / 4.40 |
| step0 (no model) | 3.70 ± 0.01 | 3.70 ± 0.01 | |
| GRU, material known (shift) | 2.22 ± 0.02 | 2.22 ± 0.01 | 2.54 / 2.34 / 1.78 |
| perfect model (bayes) | 1.52 | 1.52 | 1.68 / 1.47 / 1.42 |

- **Model-based programming falls from 2.87 to 2.51 trials.** The margin over model-free search grows from 19 % to 29 %, and the gap to the material-known case shrinks from 0.65 to 0.29 trials.
- **The blind level now costs 3.2 trials instead of 4.7–5.2.** It is now the 0.5 level. The other two are as fast as with the material known (2.47 against 2.54, and 1.85 against 1.78).
- **The time-domain model's lead over the static network grows to 0.29 trials (bayes).** The protocol was chosen for the GRU. With σ and order picked on the test devices, which flatters it, the static network still needs 2.70–2.78.
- **The Section 13 model does not catch up under the chosen protocol.** It needs bayes 3.65 and shift 3.81, no better than model-free search; its first-pulse bisection gets 3.36.
- On the validation devices themselves (seed 0), the chosen protocol gives bayes 2.45 and shift 2.51 (before: 2.95 and 2.70). Model-free: bisect0 3.45 at its own order, step0 3.50.
- **The validation choices repeat for model seeds 1 and 2.**
  - For bayes, the orders that start at 0.5 are best: 2.74–2.82, against 3.01 for Section 18's order.
  - Shift gains 0.04–0.18 trials from starting on its own curve.
  - The best widths are σ_m 0.005–0.01 with σ_lik 0.01.
  - Model-free search gains from no order except bisect0's 0.75 → 0.25 → 0.5.
  - Under the chosen protocol, the three seeds give bayes 2.45 / 2.52 / 2.53 on the validation devices (before: 2.95 / 3.01 / 3.01). Scans: `results/optical_program_*_val.json` and logs `results/optical_program_hybrid_amp_R_long_s*_val.log`.

**Other targets and the width knob.** The same validation scans, run for X targets on both knobs and for R targets on the width knob:
- **X targets, amplitude knob** (exact readout, 3 seeds on validation). Section 18's protocol is kept; on the test devices bayes needs 1.56 ± 0.03, as before.
  - The level order changes bayes by at most 0.09 trials. Section 18's order is the best (1.64); starting at the near-onset level X* = 0.75 is the worst (1.73).
  - The widths change it by at most 0.07 (1.62–1.69).
  - Shift's first pulse changes it by 0.02.
- **X targets, width knob** (seed 0). Section 18's order is again best on validation (bayes 2.16; others 2.17–2.27), and the widths are flat (2.16–2.25). Section 18's protocol is kept (test: bayes 1.84).
- **R targets, width knob** (seed 0). The amplitude-knob choices carry over.
  - On validation, starting at 0.5 brings bayes from 4.60 to 4.36, and the chosen widths bring it to 4.22 (the best, σ_lik 0.015, gives 4.10).
  - Model-free search stays at 4.63–4.76 in every order.
  - The validation devices' true curves on this grid come from `readout.py curves --split val` (52 min at 24 workers).

| width knob, R targets (test, seed 0; best of shift and bayes) | Section 18 protocol | chosen on validation |
|---|---|---|
| GRU | 4.73 | **4.29** |
| static network | 4.91 | 4.62 |
| Section 13 model | 4.87 | 4.42 |
| bisect0 / step0 (no model; own best validation order) | 4.84 / 5.29 | 4.85 / 5.31 |
| GRU, material known (shift) | 4.32 | 4.10 |
| perfect model (bayes) | 3.55 | 3.52 |

- **On the width knob, model-based programming now beats model-free search by 11 %** (4.29 against 4.82), where Section 18 found 2 %.
- The grid still caps it: even the perfect model needs 3.52 trials.

**What this says.**
- In this simulator, on this knob, **the in-trial traces do not shorten programming.** What matters is where a device's transition sits, mostly set by its melting point. A first trial's final reading reveals that about as well as its melt time, and nothing measured before a trial reveals it.
- So a fresh device needs one informative trial, and the protocol should make it count: aim the first trial at the middle level and plan from the device's own predicted curve.
- The time-domain model earns its place by accuracy (Section 18), not by reading traces. That conclusion assumes the simulator's in-pulse signals. GSST dn/dT is not modelled; it would put the film temperature into the in-pulse reflectance and could show the melt more directly (Section 22).

## 20. Arrays: thermal crosstalk and programming a row (`pcm_array.py`, `gen_array.py`, `array_model.py`, `array_program.py`, `array_plan.py`)

A display or SLM writes many pixels; Hu's group and others write them one at a time. This section asks what writing several at once costs and whether a model can get it back.

**Simulator.** `pcm_array.py` extends the 2D model to a row of N strip pixels on one substrate. Each pixel has its own doped-Si heater, GSST film and cap; BOX and Si are shared; pitch is W + gap, with far field on each side. One pixel in the array code reproduces `pcm_sim.Device` to 1e-9 K and 1e-14 in reflectance (`results/pcm_array_check.json`). It is still a cross-section: the strips are infinitely long.

**Physics** (`results/pcm_array_check.json`, `pcm_array_reach.json`, `pcm_array_kappa.json`).
- **Stored states are not disturbed.** At a 0.5 µm gap, a neighbour's RESET heats an idle pixel to at most ~580 K for a few µs, and a ms SET keeps it below 500 K. At 500 K for 10 ms, the worst of 120 test devices nucleates 1.5 × 10⁻³ of its film. Only SET pulses near 1 s would matter. In GSST, crosstalk is about writing pixels at the same time.
- **Concurrent writes move the threshold.** With both neighbours firing, the 50 % amplitude A*(0.5) falls by 17–27 % at a 1 µm gap, 11–18 % at 2 µm, 8–11 % at 3 µm, 4–6 % at 5 µm and 1–3 % at 10 µm. The ±0.1 window in X is 0.5–1 % of the amplitude. An idle neighbour's heater sinks heat and raises the threshold by 4–8 % at 1 µm and 1–2 % at 2 µm.
- **Residual heat lasts ~200 µs and reaches 30–40 µm.** A neighbour fired 0–20 µs before the target leaves it fully amorphous (X = 0 instead of 0.48); 100 µs before, X is 0.44–0.46; after 200 µs there is no effect. In a 7-pixel row (6.8 µm pixels, 2 µm gaps), a pixel two positions away firing alone moves the target from 0.48 to 0.30.
- **The coupling is close to linear.** A coupling matrix from superposed mean PCM temperatures predicts the measured threshold shift to within 0.006 (4 devices × 4 gaps); superposed peak temperatures overstate it by up to 2×. Computed with the nominal material, the normalized matrix K = S / diag(S) differs from the true one by at most 0.016 (mean off-diagonal 0.0006, training devices).

**Dataset** (`gen_array.py`, `data/array_v1/`). Dataset v2 devices, with W 5–25 µm and gap 1.5–10 µm (both log), in rows of N = 8. Splits follow v2's chains: 1,200 training and 100 validation devices; the programming test uses the test chains. Each device runs 12 events from a random state.
- 74 % of events are targeted: amplitudes solve the linear coupling for random per-pixel drives near the device's own isolated transition. The rest are independent draws.
- 55 % of pixels fire per event, and 40 % of fired pixels end mid-transition (0.05 < X < 0.95).
- The training split took 13.2 h on 24 workers.

**Models** (`array_model.py`; validation devices, fired pixels; mean |ΔX| of the final mean X and the share within 0.1).

| predictor | material input | \|ΔX\| | within 0.1 |
|---|---|---|---|
| linear coupling + isolated curve (no learning) | true isolated curve | 0.035 | 90.0 % |
| network (token per pixel, transformer over the row) | true material code | 0.033 | 89.6 % |
| network without the linear drive u | true material code | 0.035 | 89.2 % |
| network | z = 0 (typical device) | 0.092 | 72.8 % |
| hybrid: network + the physics prediction as input (2 seeds) | true isolated curve | **0.016** | **96.9 %** |

- The physics predictor and the network fail in different places. Physics is best at wide gaps and few pixels firing (96 % within 0.1 at 6–10 µm, 98 % with 1–2 fired) and falls to 83 % at 1.5–2.5 µm. The network is flat at 88–93 % and wins at gaps below 4 µm. The hybrid takes the better of the two everywhere.
- The linear drive u adds little to the plain network (0.033 against 0.035): it learns the coupling from the geometry.
- The plain network overfits after ~8,000 steps; checkpoints are selected on validation devices.

**Programming a row** (`array_program.py`, `array_plan.py`; 100 test rows × 8 pixels; targets 0.25, 0.5 or 0.75 at random; read noise 0.005; tolerance 0.1; budget 8 rounds). A round fires every pixel not yet within tolerance once; events are ≥ 0.5 ms apart, so each starts cold. A pixel within tolerance is never fired again.
- `seq`: one pixel per event. `group3`: pixels i mod 3 together. `all`: every pixel left at once, coupling ignored.
- `linear`: every pixel at once, bisection on the linear effective drive (nominal coupling). `linear_known`: the same, starting from the true isolated thresholds.
- `linear_pool`: `linear` plus material inference pooled over the row: a posterior over the isolated curves of the 1,200 training devices, reweighted by the readings of all fired pixels, with each pixel kept inside its own bisection bracket.
- `model_s0`, `model_phys`: the same posterior, planner and brackets, with the plain or the hybrid network as the predictor (coordinate ascent on the expected number of pixels within tolerance).
- `linear_pool` and the model planners share the candidates, the likelihood width (0.05) and the tolerance smoothing (0.02), set before the test runs.

| strategy | rounds | rows done in 8 | pixels done | events per row | rounds at gap 1.5–2.5 / 2.5–4 / 4–6 / 6–10 µm |
|---|---|---|---|---|---|
| seq | 4.19 | 99 % | 99.9 % | 24.9 | 4.04 / 4.40 / 4.06 / 4.21 |
| group3 | 5.03 | 86 % | 97.2 % | 12.5 | 5.12 / 5.64 / 4.47 / 4.79 |
| all | 8.16 | 24 % | 63.8 % | 7.4 | 9.00 / 8.80 / 8.12 / 7.06 |
| linear | 5.19 | 85 % | 97.5 % | 5.0 | 5.76 / 5.60 / 4.71 / 4.70 |
| linear_known | 4.79 | 76 % | 95.6 % | 4.6 | 7.16 / 5.40 / 3.53 / 3.18 |
| linear_pool | 3.83 | 92 % | 98.5 % | 3.8 | 4.60 / 4.64 / 3.24 / 2.94 |
| model_s0 | 3.83 | 90 % | 98.5 % | 3.7 | 4.12 / 3.76 / 3.71 / 3.73 |
| **model_phys**, 2 seeds | **3.26** (3.11, 3.41) | **95 %** | **99.2 %** | **3.3** | 3.58 / 3.42 / 3.21 / 2.92 |

Rows by gap: 25 / 25 / 17 / 33. A row not finished in 8 rounds counts 9. `model_phys` is the mean of two model seeds; every other model row is seed 0.

- **Firing everything without compensation fails**: 64 % of pixels, 24 % of rows.
- **One pixel at a time works but is slow in time**: 25 events per row, against 3–5 for the concurrent strategies.
- **Material inference pooled over the row is worth 1.4 rounds** over linear compensation alone (`linear_pool` against `linear`). Every pixel's reading informs the one material the row shares.
- **Knowing the material does not rescue linear compensation at tight gaps** (`linear_known`: 7.16 rounds and 52 % of rows at 1.5–2.5 µm). Once finished pixels go idle, the firing pattern changes; the linear prediction is off for the new pattern, and the bisection brackets get contradicting readings.
- **The plain network ties `linear_pool`** (paired difference 0.00 ± 0.23 rounds): better below 4 µm, worse above, as its prediction errors suggest.
- **The hybrid planner is the best strategy**: 3.26 rounds over two seeds, 0.57 ± 0.16 fewer than `linear_pool` (paired over rows; better on 48 rows, worse on 28) and 0.93 ± 0.15 fewer than `seq`, with an eighth of its events. The gain is at tight gaps (3.58 / 3.42 against 4.60 / 4.64 rounds below 4 µm); above 4 µm it ties `linear_pool`. The two seeds differ by 0.30 ± 0.19 rounds (3.11 and 3.41), although their validation errors agree (0.0161 and 0.0160).

## 21. Problems found while running, and their fixes

- **Drive amplitude missing in the design task.** The drive is normalized per event, and the first design runs did not get log V_max and log P_max. They predicted the pulse shape without its height and lost to the linear model (128 K peak-T error). The amplitude is now part of the static input for every task.
- **Checkpoint selection on the NLL.** Validation NLL exploded as the network grew overconfident on unseen devices, so the selected checkpoint came from step ~4000. Selection now uses the MAE of the predicted mean.
- **Early task without a dense loss and without X0.** The first early runs trained only the end-of-sequence heads. The gradient had to cross hundreds of zero-input steps, and the network ignored the observations: identical results at every f. These runs also hid the initial map, which for the 58 % unchanged events is the answer. The early task now gets the initial map and the full trace loss, and reports the forecast error after the observation point.

## 22. Caveats and next steps

- **One seed, and training not converged** (Sections 3–17). Validation loss still falls at 20,000 steps; differences below ~10 % between configurations are not resolved. Section 18's long-data models have 3 seeds; their seed-to-seed spread is 0.01–0.11 trials.
- **Evaluation noise.** Within one noise seed, the strategies draw their readout noise from one shared stream, so a strategy's draws depend on how many trials the strategies before it used. Model-free results move by up to 0.1 trial between runs that differ only in another strategy's settings, so differences below about 0.1 trial are not resolved.
- **The simulator is only partly calibrated** (`CALIBRATION.md`).
  - The camera-band reflectance change is 3–11 % against Aryana's ~23 %.
  - Rim growth of GSST has no data and is sampled over three decades.
  - The Nobile thermal transients are 1.4× slow.
  - GSST dn/dT is not modelled; it would add a thermal signal to the in-pulse reflectance and could change Sections 5–6 and the trace result of Section 19.
- **Drive amplitudes in dataset v2 are set relative to each device's true melting onset.** The amplitude therefore carries some information about the hidden parameters (the factor is random over 0.6–2.2, so not much). The closed-loop study (Section 8) uses a nominal onset instead.
- **Calibration pulses.** The history in Section 7 is whatever the chain happened to contain. Designing a few pulses to measure the switching threshold, and testing how much they shorten the closed-loop timing error, is the next experiment.
- **Sections 5–9 treat the heater TCR as hidden.** Section 12 retrains the early and multi-event models with it known, and Section 13 gives the amortized model single-device curves. Sections 8–9's closed-loop numbers are the TCR-hidden case. Still to do: train the history model on trial sequences (Section 9).
- **The latent code is learned with the simulator's material parameters** (Section 13). Deployment needs none of them, but the decoder carries the simulator's physics: on real devices, any gap between simulator and device must be absorbed by the code fitted from readouts.
- **Drift is not modelled.** Sections 9–13 read exact X. Sections 15 and 17 read reflectance with 0.005 noise. No loop changes the device between trials, but each SET–RESET cycle may. Section 17 finds that a reflectance level tolerates only about 1 % drift in the delivered power on either knob.
- **Model accuracy for reflectance levels** (Sections 15, 17–19). With the long-pulse data, the model's reflectance error on the amplitude grid is 0.0046 with the material known (0.020 before). What remains is the unknown material, mostly the melting point. The in-trial traces do not reveal it sooner (Section 19). With the protocol chosen on validation devices, programming takes 2.51 trials, against 2.22 with the material known.
- **Protocol choices** (level order, shift's first pulse, σ_m and σ_lik) were made on validation devices (Section 19). R targets use one protocol on both knobs. X targets keep Section 18's, which the scan found as good as any. The width-knob results are from one model seed.
- **The width knob has not been tested on a grid that resolves its windows** (about 25 ns steps; Section 17).
- **Partial-state shape** (Section 16):
  - The interventions cover six thick devices.
  - Λ uses the peak-temperature map of the run itself. Λ_lin, which needs no phase change, is a weaker predictor (rank correlation −0.69, against −0.85).
  - The simulator has no composition, segregation or incongruent melting. It cannot tell whether real residual top crystals come from the isotherm geometry here or from Popescu's incongruent melting.
- **Windows assume X falls monotonically with the knob** (true for all but 3–4 devices per amplitude knob) and are resolved only to the 0.1 µs or 0.25 % grid.
- **Temperature intervals** need recalibration (66–69 % coverage at the 90 % level).
- **Arrays** (Section 20):
  - Strips in one row of 8, in cross-section: no coupling along the strip and no second array dimension.
  - Two model seeds for the hybrid, one for the plain network. The hybrid seeds differ by 0.30 rounds in programming with the same validation error, so the planner is sensitive to details the validation error does not show.
  - Training amplitudes are centred on each device's true isolated transition, so the amplitude carries some information about the material. That can flatter the z = 0 prediction numbers, not the programming test, where the planner chooses the amplitudes.
  - What fails under a changing firing pattern is the bracket handling (reopen ±0.03 around the last drive). A better fallback could help every bracketed strategy.
  - The planner settings (likelihood width, smoothing, brackets) were fixed before the test runs but not chosen on validation rows.
