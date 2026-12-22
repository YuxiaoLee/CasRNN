# Time-varying metasurface screen: where does cheap coupled-mode physics fail? (2026-12-19)

Question for the CasRNN direction: is there a regime of a pumped 2D metasurface where a
calibrated temporal coupled-mode model (TCMT) cannot reproduce full-wave FDTD, so that a learned
forecaster has a niche? All structures below are validated in `VALIDATION.md` (§2–§5).

## 1. Single notched strip, one quasi-BIC (`screen2d.py`, Q ≈ 172 at 1528.8 nm)
Pump in the whole strip, its left half, or its top 100 nm; dn = −0.01 … −0.3; raised-cosine
rises of 0.5–50 optical cycles; 141 full-wave runs.

- Single-mode TCMT with the output scaled by the total radiative rate failed for the left pump
  (spectral error up to 1.34, energy up to +3.85). The cause was static: the asymmetric pump
  turns the radiation from 51 % up to 90 % down, and the monitor reads only the up port.
- With the up port's share η_up (second monitor) the errors drop to ≤ 0.16 / 0.05; with the up
  port's phase as well (−0.55 rad at dn = −0.3, left pump) to ≤ 0.08 spectral.
- The remaining error grows with rise speed (genuinely non-adiabatic): ≤ 2 % for |dn| ≤ 0.1,
  4–8 % at dn = −0.3 for sub-cycle rises. Uniform and top pumps: ≤ 4 % throughout.

## 2. Two modes swept through an anticrossing (Landau–Zener)
Single strips cannot do this with a strongly coupled pair: whatever the pump layer (top 100 or
200 nm, mid-height 200 nm), both x-odd modes move by similar amounts, and the differential shift
stays ≤ 3 nm per Δn = −0.1 (`cross_scan.py`). A weakly coupled pair (κ ≲ 0.1 nm, H = 590 nm)
does cross, but the passage is diabatic for any rise we can simulate, so a single-mode model
that follows the diabatic branch suffices.

Bilayer grating (`bilayer.py`): two 400 nm notched strips (upper 405 nm), 700 nm air gap, only the
upper strip pumped (a surface-absorbed pump does this naturally). The upper mode sweeps ~25 nm
through the lower one between dn = 0 and −0.06 (about 3e19 cm⁻³ in Si). Two-level fit of 11 static
levels: κ = 3.17 nm, radiative coupling 0.39 nm, crossing at dn ≈ −0.024; the dark branch passes a
Friedrich–Wintgen maximum (Q ≈ 3.4 × 10⁴).

Dynamic runs (`bilayer_dyn.py`): a 0.5 ps probe loads the upper-strip branch (1546.32 nm,
Q 1176), then the carriers ramp to dn = −0.06 over τ. Models (`bilayer_tcmt.py`,
`runs/bilayer_dyn/analysis.txt`):

| τ (cycles) | spectral / energy error, single-mode adiabatic TCMT | two-mode, level-dependent ports | two-mode, fixed ports |
|---|---|---|---|
| 3 | 0.982 / −0.113 | 0.074 / +0.021 | 0.199 / +0.417 |
| 10 | 0.969 / −0.112 | 0.069 / +0.022 | 0.194 / +0.406 |
| 30 | 0.919 / −0.108 | 0.051 / +0.021 | 0.178 / +0.375 |
| 100 | 0.719 / −0.084 | 0.046 / +0.013 | 0.135 / +0.259 |
| 200 | 0.449 / −0.037 | 0.046 / +0.005 | 0.083 / +0.147 |
| 400 | 0.170 / −0.004 | 0.032 / +0.004 | 0.049 / +0.078 |

After the ramp the energy left in the upper-strip-like branch goes 0.76 → 0.24 as τ goes 3 → 400
cycles (full wave); the two-mode model gives the same trend (0.76 → 0.18). The integrator
reproduces exp(−2πκ²/α) to 1e-3 on a synthetic lossless pair.

Two-mode model: eigenvalues interpolated from the measured static poles, complex mixing angle
from the two-level fit, and up/down port vectors per level from the static amplitudes at the two
monitors with reciprocity (d_in = d_down). The ports agree with the model's radiative matrix to
1.6–8.6 % per level. Calibration: 6 mode-map runs + 11 static runs (≈ 1 h of 2D compute),
against ≈ 6–9 min per dynamic run.

## What this means for CasRNN
In every regime tried, a coupled-mode model with the right number of modes and correctly
calibrated output ports reproduces the full-wave output to 1–7 %. What failed each time was a
modelling choice, not the physics: a one-port output (5× error), fixed ports across pump levels
(40 % energy error), and one mode at an anticrossing (order-one error). Each needed a diagnosis
and extra static runs to find. A learned forecaster therefore has no regime where physics is
unavailable; its possible case is cost and automation: no per-structure modal model, port
calibration or ~17 static runs, when many structures or schedules are explored.
