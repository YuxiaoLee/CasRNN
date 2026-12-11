# Stage-0 calibration of pcm_sim (2026-12-10)

`VALIDATION.md` matched pcm_sim to the COMSOL model of Aryana et al. (Small 2023), using that paper's inputs. This stage checks the simulator against measurements and other models of the same platform, and replaces the GSST inputs that `MATERIALS.md` found off. Reproduce with `taskset -c 0-7,12-31 python -u calibrate.py all`; results go to `validation/calibration_results.json`.

## Code changes

All new options default to the v1 behaviour. With default parameters the new simulator reproduces v1 traces to rounding (max |ΔR| 1e-15 on two test events).

| option (`pcm_sim.Params`) | purpose |
|---|---|
| `G_tbc_pcm` | boundary conductance at the PCM's own interfaces |
| `cp_cr` | crystal heat capacity separate from the glass |
| `kin_nose` | nucleation calibrated by its maximum (TTT nose temperature and time) plus one low-temperature point |
| `passive` | override k, ρ, c_p of passive layers (e.g. the SiNx cap) |
| `r_series`, `heater_R0`, `heater_L` | series resistance; outputs V(t), I(t), heater resistance |
| `nk_pcm_am`, `nk_pcm_cr`, `nk_passive`, `probes` | tabulated dispersion; extra reflectance channels (e.g. a camera band) |
| outputs | also `T_heater_max` trace, `t_above_Tm` map (time each PCM cell spends above Tm) |

`materials.gsst_lit()` is the literature GSST set: Tm 893 K, measured ρc_p by phase, PCM boundary conductance 20 MW/m²K, nose 820 K / 10 ms through 60 s at 595 K, and n_c = 5.0 + 0.42i at 1550 nm. It loads dispersion tables from `optics/` when they exist.

## 1. Crystallization kinetics

Nucleation time 1/k(T) (s):

| T (K) | 550 | 595 | 650 | 700 | 740 | 760 | 800 | 820 | 850 |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 2.3 | 0.053 | 0.0014 | 1.3e-4 | **6.1e-5** | 8.4e-5 | 0.010 | 100 | 4e40 |
| literature set | 1100 | 60 | 3.0 | 0.31 | 0.067 | 0.034 | 0.012 | **0.010** | 0.034 |

- v1 has its nose at 740 K with 61 µs, and its low Tm (873 K) kills nucleation above ~810 K. The literature set has its nose at 820 K with 10 ms (activation energy solved: 1.83 eV).
- With the literature set, nucleation cannot recrystallize anything during a µs quench. Regrowth on cooling then comes only from crystalline rims, at a speed `u_max` for which no GSST measurement exists. **v1's hardest event class, regrowth during cooling, came largely from the v1 nose.**
- The low-temperature side is contested by ~100×: 500 ms SETs at a simulated 550–630 K (Zhang 2021) against ~60 s at 595 K (Vitale 2022). v2 samples τ(595 K) over 0.5–100 s, the nose over 790–850 K and 3–30 ms, and `u_max` over 10⁻⁴–0.1 m/s.

## 2. Thermal transients

**Platform model (arXiv:2307.06216).** 100 µm heater, 220 nm SOI, 12 µs pulse; time for the centre temperature rise to fall to 1/e after the pulse (exponential fit to 10 % in brackets):

| cap | BOX 1 µm | BOX 3 µm |
|---|---|---|
| 875 nm SiNx, c_p 1631 J/kg/K (Aryana Table 1) | 7.8 µs (11.6) | 20.2 µs (24.2) |
| 875 nm SiNx, c_p 700 | 4.6 µs (7.1) | 14.0 µs (16.6) |
| 300 nm SiNx, c_p 700 | 2.9 µs (5.2) | 10.3 µs (12.7) |
| ~no cap (20 nm) | **2.0 µs** (4.6) | **8.4 µs** (11.1) |
| target: the paper's COMSOL fit | 1.9 µs | 7.2 µs |

- With the stack the platform model most likely used (no thick cap), pcm_sim agrees within 5–17 %. The heat-transport physics is consistent.
- **The cap controls the quench.** An 875 nm cap slows cooling up to 4×. Half of that comes from Aryana Table 1's SiNx c_p of 1631 J/kg/K, about twice the usual Si3N4 value (~700). The cap differs between platforms (Popescu 2024: 310 nm), so v2 samples its thickness (20–900 nm) and c_p (700–1631).

**Measurement (Nobile et al. 2023).** 19×40 µm² heater, 140 nm Si, 1 µm BOX, 31/17/10 nm SiO2/GST/SiO2, 4.8 µs at 265 mW:

| | rise (63 %) | fall |
|---|---|---|
| pcm_sim (2D) | 1.11 µs | 1.19 µs (1/e); 1.43 µs (fit) |
| measured, thermoreflectance | 0.82 ± 0.14 µs | 0.84 ± 0.16 µs |

pcm_sim is ~1.4× slower. Candidates: the 2D cross-section ignores spreading along the 40 µm length; the paper's fitting convention; the thin-film BOX conductivity. Not resolved.

## 3. RESET voltages: BOX, TCR and cap are degenerate

10 µs pulses, literature GSST, 200 µm heater. Melting onset (5 % of the GSST above Tm) and full melting (99 %):

| case | BOX | TCR (1/K) | onset (V) | full (V) |
|---|---|---|---|---|
| Aryana 2023 stack (R0 40 / 45 / 50 Ω) | 1 µm | 0 | 36.8 / 39.0 / 41.1 | 40.1 / 42.5 / 44.8 |
| | 1 µm | 1e-3 | 45.2 / 47.9 / 50.5 | 49.9 / 52.9 / 55.8 |
| | 2 µm | 0 | 32.1 / 34.1 / 35.9 | 35.5 / 37.7 / 39.7 |
| | 2 µm | 1e-3 | 38.8 / 41.2 / 43.4 | 43.6 / 46.2 / 48.7 |
| | 3 µm | 0 | 31.0 / 32.8 / 34.6 | 34.5 / 36.6 / 38.5 |
| | 3 µm | 1e-3 | 37.1 / 39.4 / 41.5 | 42.1 / 44.6 / 47.0 |
| same, SiNx c_p 700 | 3 µm | 1e-3 | 32.9 / 34.9 / 36.8 | 35.3 / 37.5 / 39.5 |
| Popescu 2024 stack, 370 nm GSST (42 Ω) | 1.01 µm | 0 | 34.6 | 37.7 |
| | 1.01 µm | 1e-3 | **42.6** | **46.9** |

Targets: Aryana 2023 shows no change up to 42 V and saturates at 45.5 V. Popescu 2024 RESETs at 45 V.

- Aryana's voltages alone fit several combinations: BOX 2–3 µm with TCR 1e-3, or BOX 1 µm with TCR 0. The cap's heat capacity shifts the answer by another 5–8 V.
- Popescu's BOX is known (1.01 µm). There, TCR 0 would put 45 V far above full melting, while TCR 1e-3 brackets 45 V between onset and full. If both platforms' doped-Si heaters share a TCR near 1e-3, Aryana's device sat on a 2–3 µm BOX. That is consistent with the 3 µm Lincoln Laboratory wafers of the platform paper. Caveats: 45 V is Popescu's operating point, not a threshold, and contact resistance is unknown.
- Threshold voltages cannot separate BOX, TCR, series resistance and cap. The cooling time constant (BOX and cap only) and the in-pulse current droop (TCR versus series resistance) can. This is a concrete case for the electrical-inference task.

## 4. Optics

`optics/` now holds n, k tables (0.5–3 µm, 5 nm grid) for amorphous and crystalline GSST (Zhang 2019 Fig. 5, digitized; 1550 nm values from its SI table), the 250 °C and 350 °C anneals of US 10,634,938, Sb2Se3, Si, SiO2, Al2O3 and SiNx; sources and digitization errors are in `optics/SOURCES.md`. `materials.gsst_lit()` loads them; `nk_mix` ∈ [−1, 1] moves the crystal toward either anneal and `n_am_shift` shifts the amorphous n.

**1550 nm.** With the Zhang table the contrast R(1) − R(0) is +0.14 (v1: +0.49; the secondary-source k = 0.42 gave +0.06), and R(X) is U-shaped with its minimum near X = 0.4 (table in `MATERIALS.md` §1).

**Camera band (Aryana 2023: reflectance falls ~23 % on full amorphization, FLIR A6262, 0.6–1.7 µm).** Relative change crystalline → amorphous on the Aryana stack:

| optics | flat 0.6–1.7 µm | flat 0.9–1.7 µm | InGaAs QE × 3000 K lamp |
|---|---|---|---|
| v1 (no dispersion) | −23 % | | |
| Zhang 2019 | −3 % | +7 % | −3 % |
| 250 °C anneal | −5 % | +3 % | −9 % |
| 350 °C anneal | −11 % | −3 % | −8 % |
| either anneal, amorphous n + 0.3 (patent sample) | −2 to −9 % | | −4 % |

| thickness change (Zhang optics, QE-weighted) | change |
|---|---|
| SiN cap 0.9× / 0.95× / 1.05× / 1.1× | −7 / −8 / +4 / +9 % |
| GSST 190 / 230 nm | +9 / −3 % |
| Si heater 160 / 200 nm | +11 / −10 % |

The 875 nm cap puts dense fringes across the band (R from 0.08 to 0.55 at fixed X), so the band average depends on where they fall: ±10 % in one thickness flips its sign. No plausible combination reaches −23 %, and v1 matched it by accident. The camera-band number is therefore not a usable constraint on n, k. The difference may come from the real illumination and objective (NA averaging, source spectrum), a different film batch, or the camera's dark offset; none of these can be checked without the raw images. The v2 dataset keeps the Zhang tables, samples `nk_mix` and `n_am_shift` and all thicknesses, and reports `R_band` as a flat 12-point mean over 0.6–1.7 µm.

## 5. Dataset v2 pilot (`gen_dataset_v2.py`)

100 chains × 6 events, literature GSST with sampled device and material parameters, constant optics (dispersion tables pending):

| | |
|---|---|
| CPU per event | 3.2 s (p90 6.9 s); 20k events ≈ 40 min on 26 cores |
| outcome | 57 % no change, 42 % amorphize, 1 % crystallize within the event |
| final X deciles | 0.00 0.00 0.00 0.00 0.25 0.56 0.86 1.00 1.00 |
| initial state pure (X0 < 0.05 or > 0.95) | 55 % (v1: 83 %) |
| regrowth after melting | 12 % of events |
| overdrive (GSST > 1300 K / heater > 1300 K) | 9 % / 11 % |

**Full dataset** (`data/v2/pcm_switch_v2.npz`, 76 min on 26 cores): 3500 chains × 6 events = 21 000 events, dispersive optics with sampled `nk_mix` and `n_am_shift` (29 device parameters, 10 of them known geometry).

| | |
|---|---|
| CPU per event | 4.6 s (p90 10.0 s); W 3–10 / 10–50 / 50–200 µm: 3.3 / 3.5 / 6.9 s |
| outcome | 58 % no change, 41 % amorphize, 1 % crystallize within the event |
| final X deciles | 0.00 0.00 0.00 0.00 0.24 0.62 0.86 1.00 1.00 |
| initial state pure | 59 % |
| regrowth after melting | 11 % |
| overdrive (GSST > 1300 K / heater > 1300 K) | 7 % / 10 % |
| families (switch rate) | single 31 % (44 %), incremental 31 % (28 %), multi 14 % (69 %), burst 10 % (64 %), long 7 % (54 %), anneal 7 % (1 %) |
| optical readout on switched events | median abs(ΔR1550) 0.084, abs(ΔRband) 0.021; sign of ΔR1550 matches sign of ΔX in only 56 % |

Two design choices came out of the pilots:
- **Quasi-static SET between events.** Literature GSST does not recrystallize on µs scales, so chains got stuck amorphous (75 % of events unchanged). A SET between events (probability 0.5, isothermal nucleation at 650–850 K for 1 ms–1 s with the device's own kinetics) restores RESET/SET cycling without simulating milliseconds.
- **Incremental chains** start crystalline (or mostly so) and step the amplitude by 2–8 % per event.

## Open

- Camera band: the model gives a 3–11 % drop, Aryana measured ~23 % (§4). GSST dn/dT (3.2×10⁻⁴ /K in an unverified CLEO 2025 abstract) is not modelled; the Sb2Se3 tables of Teo 2022 (figshare) need a manual download.
- Nobile 1.4× rise and fall times.
- Rim-growth speed of GSST: no data. It is the main unknown for regrowth and stays a sampled parameter.
