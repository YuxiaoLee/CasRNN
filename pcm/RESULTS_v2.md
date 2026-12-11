# PCM switching: dataset v2 and three tasks

Results as of 2026-12-10. Runs are in `results/runs_v2.jsonl` (tag `v2a`), one log per run in `results/logs_v2/`; `python v2_table.py` prints every table below. Calibration of the simulator inputs is in `CALIBRATION.md`; the v1 study is in `RESULTS.md`.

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

## 7. Problems found while running, and their fixes

- **Drive amplitude missing in the design task.** The drive is normalized per event, and the first design runs did not get log V_max and log P_max. They predicted the pulse shape without its height and lost to the linear model (128 K peak-T error). The amplitude is now part of the static input for every task.
- **Checkpoint selection on the NLL.** Validation NLL exploded as the network grew overconfident on unseen devices, so the selected checkpoint came from step ~4000. Selection now uses the MAE of the predicted mean.
- **Early task without a dense loss and without X0.** The first early runs trained only the end-of-sequence heads. The gradient had to cross hundreds of zero-input steps, and the network ignored the observations: identical results at every f. These runs also hid the initial map, which for the 58 % unchanged events is the answer. The early task now gets the initial map and the full trace loss, and reports the forecast error after the observation point.

## 8. Caveats and next steps

- **One seed, and training not converged.** Validation loss still falls at 20,000 steps; differences below ~10 % between configurations are not resolved.
- **The simulator is only partly calibrated** (`CALIBRATION.md`).
  - The camera-band reflectance change is 3–11 % against Aryana's ~23 %.
  - Rim growth of GSST has no data and is sampled over three decades.
  - The Nobile thermal transients are 1.4× slow.
  - GSST dn/dT is not modelled; it would add a thermal signal to the in-pulse reflectance and could change Sections 5–6.
- **Multi-event inference is the obvious next step.** One event cannot identify the thermal and kinetic parameters, but a chain of events on the same device might. That is how devices are characterized in practice (Garud 2024: per-cycle readout). The data already come in chains of six.
- **Closed-loop programming.** The early-decision model is the piece a controller needs: stop or extend a pulse once the predicted final state is reached. The next experiment is to simulate that loop and compare the programming error with open-loop incremental chains.
- **Temperature intervals** need recalibration (66–69 % coverage at the 90 % level).
