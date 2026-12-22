# Forecasting time-varying metasurfaces (tvds)

## Task
Full-wave runs of a time-modulated metasurface are long because the resonances ring for
picoseconds. The forecaster reads the first part of a run and returns the rest. Its inputs are:
- the complex field envelopes at the transmission point ('out', 1.5 µm above the structure) and the
  reflection point ('down', 1.0 µm below) up to a cut time t_c;
- the carrier schedule dn(t) for the whole run, which the designer sets and therefore knows;
- optionally, the five geometry parameters.

It predicts both envelopes from t_c to 8 ps. Test structures are geometries never seen in
training. The cut is 0.5, 1, 2 or 3 ps, which saves 94–63 % of the simulated time.

## Data (`tvds.py`, `tvds_prep.py`, `tvds_mpm.py`)
- 240 bilayer Si strip gratings (geometry family and physics of §5–6 in `VALIDATION.md`): lower
  strip 380–420 nm, upper strip −15…+25 nm relative to it, gap 500–1000 nm, corner notch
  20–40 × 60–140 nm, period 1 µm, width 500 nm.
- 4 schedules per geometry. Carriers are injected only in the upper strip, in one or two rising
  raised-cosine steps: total dn −0.005…−0.08 at 1540 nm, first step at 0.2–3 ps, rise 2–400
  optical cycles, second step 0–2.5 ps after the first. Drude collision rate 1e13 s⁻¹.
- A fixed 20 fs probe at 1540 nm loads every mode in 1.42–1.66 µm. Lumerical runs in 2D with a
  5 nm mesh for 8 ps.
- Split by geometry index mod 10: 8 → val, 9 → test, the rest → train (192 / 24 / 24
  geometries, 768 / 96 / 96 runs).
- Envelopes are taken on a 10 fs grid (800 steps), band ±40 THz around 194.62 THz; reconstructing
  the real field gives NMSE 1e-4.
- The free ring-down continuation of every run is precomputed for cuts every 0.1 ps: matrix
  pencil with poles shared by both monitors, fitted only on the prefix before the first carrier
  step.

## What the prefix already gives
Before the first carrier step, matrix pencil on the prefix extrapolates the field essentially
exactly (NMSE < 1e-4 from a 1 or 2 ps prefix). After the step the free ring-down is worse than
predicting zero (NMSE 1–2, the phase drifts). So the forecasting problem is entirely the response
to carrier injection: mode shifts, Drude loss, the change in radiation to each port, and
Landau–Zener mixing where an upper-strip mode sweeps through a lower-strip mode.

## Models (`tvml.py`)
| name | what it is |
|---|---|
| `zero`, `mpm_all`, `mpm_pre` | baselines: zero; free ring-down fitted on the whole prefix / on the unmodulated prefix |
| `gru`, `tcn`, `tf` | black-box nets over [prefix envelope, mask, dn(t), geometry]: causal GRU, 1D U-Net, Transformer on 100 fs patches; per-sample prefix scaling, output × fixed 1/ps decay |
| `--resid` | the same nets, also given the free ring-down continuation; they predict only the change from it |
| `modal2` | prefix modes from matrix pencil; a Transformer over the mode tokens (plus geometry) predicts M(u) = diag(s) + Σ_j u^j (diag shifts + complex symmetric couplings) and the port changes C(u); the modes are integrated under the schedule (matrix exponential per 10 fs step, born-at-rest term −½ ω̇/ω), amplitudes refitted on the whole prefix |
| `modal` | older version that learns the static modes from geometry; it does not train (frequencies cannot be found by gradient descent over a 7 ps horizon) |

Loss: per-sample NMSE over the forecast window, plus 0.5 × the NMSE from 2 ps after the cut onward.
Reported metrics:
- median NMSE;
- 'late' NMSE (from 2 ps after the cut);
- power-spectrum L1 error;
- energy error;
- NMSE split by whether the first carrier step comes before or after the cut.

## Physics baseline: calibrated multi-mode TCMT (`tvds_cal.py`, `tvds_tcmt.py`)
For each test geometry:
- 7 static runs with carriers held fixed (dn 0, −0.01, −0.02, −0.03, −0.04, −0.06, −0.08), 3 ps
  each, i.e. 21 ps of extra simulation per structure.
- Matrix pencil gives every mode's complex rate and its amplitudes at both monitors. Modes are
  tracked from level to level (adiabatic eigen-branches).
- Ports from reciprocity: the probe enters through the 'down' port, so the amplitude at monitor ch
  is d_ch · d_down · P(s), with P the Laplace transform of the known probe envelope.
- Dynamic run: s_k and d_k interpolated along the schedule, born-at-rest term, no coupling between
  modes, mode amplitudes fitted to the prefix (same integrator as `modal2`).
- Variants: `tcmt_poles` (ports fixed at dn = 0) and `tcmt_ports` (ports follow the carrier level).

The calibration modes at dn = 0 match the modes in the dynamic runs' unmodulated prefixes to all
printed digits (g9: 1525.89 nm Q 244, 1534.85 nm Q 403, 1561.29 nm Q 3027, 1652.7 nm Q 17).

First geometry (g9, upper strip 15 nm shorter than the lower, so its mode never sweeps through the
lower strip's mode), 4 runs, median NMSE at cuts 0.5 / 1 / 2 / 3 ps:

| | 0.5 ps | 1 ps | 2 ps | 3 ps |
|---|---|---|---|---|
| tcmt_ports | 0.004 | 0.022 | 0.027 | 0.005 |
| tcmt_poles | 0.005 | 0.028 | 0.059 | 0.036 |
| mpm_pre | 0.044 | 0.24 | 0.54 | 0.41 |

So without a mode crossing, the calibrated TCMT is the bar a learned model has to reach without
the 21 ps of calibration. `tvds_compare.sh` repeats this on every calibrated test geometry after
each training stage and evaluates the trained models on the same runs
(`runs/tvds/ml/table_sub_A.md`, `_B.md`).

## Results on the full dataset (stage B, 2026-12-20)
Models were trained on 768 runs (192 geometries). The test set has 96 runs on 24 geometries, and
all of them are calibrated. Median NMSE at cuts 0.5 / 1 / 2 / 3 ps:

| | 0.5 ps | 1 ps | 2 ps | 3 ps |
|---|---|---|---|---|
| tcmt_ports | 0.0007 | 0.0015 | 0.0052 | 0.0045 |
| tcmt_poles | 0.0050 | 0.011 | 0.028 | 0.039 |
| modal2 | 0.010 | 0.022 | 0.074 | 0.145 |
| modal2 --no-geo | 0.007 | 0.019 | 0.059 | 0.145 |
| best black-box (`--resid`) | 0.043 | 0.109 | 0.305 | 0.600 |
| black-box without `--resid` | 0.66–1.0 | 0.61–1.0 | 0.56–1.0 | 0.52–1.0 |
| mpm_pre | 0.076 | 0.217 | 0.643 | 1.482 |

- **Geometry input does not help.** `modal2` without the geometry input does as well as with it,
  so the learned model works from the prefix modes alone.
- **More training data helps little.** Going from 388 to 768 training runs changes the medians by
  at most a factor of about 1.7.
- **The TCMT means are dominated by a few geometries.** Its mean NMSE is 0.03–0.28 against a
  median of 0.001–0.005.

The TCMT errors split by geometry. Per-run errors are in the session scratchpad
(`tcmt_perrun.py`, `model_perrun.py`); medians, with means in brackets:

| at the 1 ps cut | TCMT | modal2 |
|---|---|---|
| 19 geometries, 76 runs | 0.0009 (0.015) | 0.017 (0.120) |
| 5 crossing geometries, 20 runs | 0.21 (0.40) | 0.13 (0.34) |

The 5 failing geometries are g59, g129, g139, g219 and g239. In all of them the upper strip is
5–10 nm taller than the lower one. Their calibration tables show an avoided crossing between the
two strip modes:

- **g239:** the 1575 nm branch moves to 1557 nm and the 1559 nm branch moves to 1544 nm. The
  smallest gap is about 2.5 nm, at dn ≈ −0.04, where one branch reaches Q ≈ 4000. This is a
  Friedrich–Wintgen-type interference through the shared radiation channel.
- **Tracking:** the TCMT follows the adiabatic eigen-branches with no coupling. A carrier step of
  tens to hundreds of femtoseconds crosses the gap faster than the coupling time, so the energy
  partly stays on the diabatic mode (non-Hermitian Landau–Zener), which the TCMT does not
  represent.
- **Calibration grid:** the 7-level grid puts only 2–3 points across the crossing.
- **modal2:** it fails there too, even though it has learned pair couplings.

On the other 19 geometries the uncoupled TCMT is 10–60× more accurate than every learned model.

## Running
```bash
python tvds.py status
bash tvds_pipeline.sh          # waits for 480 runs (suffix _A) and 960 runs (_B), trains all models
python tvml_table.py --filter _A
python tvds_cal.py status           # static calibration runs (1 worker, ~90-150 s each)
bash tvds_compare.sh                # TCMT + trained models on the calibrated test runs
python tvml_table.py --sub --filter _A
```
Generation: 5 workers × 4 threads, about 290 s per run, which is about 56 runs/h under the
current machine load.
