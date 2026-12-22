# Validation of the time-varying FDTD setup against published results

## 1. Plugin against closed forms (2026-09-22/23, `../lum_validate.py`, `../lumerical_plugin/test_plugin.py`)
- Static Drude slab, plugin vs transfer matrix: max |T − T_tmm| = 4e-5.
- Flash ionisation of vacuum (Jiang 1975, IEEE TAP; Kalluri, *Electromagnetics of Time Varying
  Complex Media*): frequency W = sqrt(w0² + wp²), forward/backward amplitudes (1 ± w0/W)/2 and the
  static wiggler field, inside the real engine.
- Temporal boundary eps 1 → 4 (Morgenthaler 1958): forward/backward amplitudes 3/8, −1/8 at w0/2.
- 1D cavity: with carriers born at rest the adiabatic invariant is U·ω, not the photon number
  (Qu et al., PRE 98, 023202 (2018); Dodin & Fisch, Phys. Plasmas 17, 112113 (2010)).

## 2. Structure-level: Rawat, Mukherjee & Shvets, arXiv:2601.11003v2 (2026, preprint, COMSOL)
Ge metasurface with an optically injected, localized carrier hot spot; the same Drude model with
carriers born at rest as our plugin. `bench_rawat.py`, Lumerical 3D FDTD, plugin with carriers on
from t = 0, 20 nm mesh over the block, `runs/bench_rawat/summary_n3.980_dx20.json`.

| N_e (cm⁻³) | paper λ (µm) | ours λ (µm) | Δλ | paper Q | ours Q | ΔQ |
|---|---|---|---|---|---|---|
| 0 | 4.34 | 4.334 | −0.14 % | 287 | 278 | −3 % |
| 1.6e19 (perturbative, eps_hs ≈ 10) | 4.19 | 4.184 | −0.14 % | 318 | 295 | −7 % |
| 3.2e20 (metal-like, eps_hs ≈ −165) | 5.09 | 5.129 | +0.8 % | 53 | 47 | −11 % |

Shifts from N_e = 0: blue −0.150 µm (paper −0.15), red +0.795 µm (paper +0.75).

Our λ and Q are from a matrix-pencil fit to the ring-down above the metasurface (single dominant
pole, the same at a point inside the block). Settings the paper does not give and we had to choose:
hot-spot cylinder along z over the full 0.6 µm block height, plane wave from the air side,
semi-infinite CaF2 (n = 1.4), n_Ge = 3.98 (the paper also quotes eps_inf ≈ 16, i.e. n = 4.0), and
the paper's Q extraction method. The hot-spot height and the staircased 210 nm circle on a 20 nm
mesh mostly affect the two carrier cases; the N_e = 0 case depends only on the stated geometry.
Not yet checked: mesh convergence (15 nm) and n_Ge = 4.0.

### 2b. The paper's time interface (Sec. 4.1), `bench_rawat_ti.py`, 2026-12-19
Same unit cell, Bloch x boundary at k_x = 0.92 π/p_x (periodic y, PML z), z and x dipoles in
the block (70 THz, 60 fs), no plane wave. `ti`: the hot spot ramps N_e 0 → 3.2e20 cm⁻³ over
16 fs (raised cosine) at t = 3000 fs, 4.2 ps total. `static`: carriers on from t = 0, 2.5 ps.
Matrix pencil on each field component, windows before and after the interface
(`runs/bench_rawat_ti/summary.json`, `ti.npz`, `static.npz`).

| | paper | ours |
|---|---|---|
| guided wave before the interface (Ey at the probe point, lossless) | 70.1 THz | 70.148 THz (+0.07 %) |
| after the interface | ~59.4 THz | 58.994 THz, Q 366 (−0.7 %) |
| eigenmode of the static N_e = 3.2e20 structure at the same k_x | 59.4 THz ("exactly") | 58.994 THz, Q 370 |

The paper's claim that the post-interface frequency is the eigenfrequency of the new structure
holds in our run to < 0.01 % in frequency and 1 % in Q. The −0.7 % offset from the paper matches
the +0.8 % wavelength offset of the static N_e = 3.2e20 resonance above. The dipoles also excite a
second guided band at 65.797 THz (Ex/Ez); it goes to 64.36 THz, again the static eigenmode
(64.358 THz, Q 279).

## 3. The 2D screen structure (`screen2d.py`, `mesh_check.py`, `rcwa_notch.py`)
Quasi-BIC of the notched Si strip grating (no carriers), Lumerical ring-down vs RCWA (grcwa,
Fano fit with a linear background over ±10 nm):

| notch | Lumerical 5 nm | Lumerical 2.5 nm | RCWA |
|---|---|---|---|
| 30 × 200 nm (Q210) | 1528.80 nm, Q 172.2 | 1528.59 nm, Q 172.3 | 1528.48 nm, Q 177.4 |
| 30 × 100 nm (Q740) | 1535.14 nm, Q 631.6 | 1534.93 nm, Q 632.0 | 1534.86 nm, Q 653.6 |

The earlier RCWA Q ~212 was a fitting artefact: a Fano line without a background slope over
±20 nm. With the slope, RCWA is converged in harmonics (nG 61 → 201) and grid (Nx 500 → 2000).
Lumerical's Q is 3 % below RCWA for both notches and does not move at 2.5 nm. The Q ratio of the two
notches is 3.67 (Lumerical) and 3.68 (RCWA); halving the notch area would give 4 if
Q ∝ α⁻² held at first order.

## 4. Monitor port in the 2D screen's TCMT (2026-12-19)
The screen reads the transmitted field at one point above the grating. Single-mode TCMT
first scaled that output by Γ_rad(level)/Γ_rad(0) (`carrier` rows in `runs/Q210/analyse_two_port.txt`).
For the left-half pump this was wrong by up to 5×: after the ramp, the full-wave/TCMT
energy ratio was 0.963, 0.889, 0.642, 0.186 for dn = −0.01, −0.03, −0.1, −0.3, independent of
the rise time (0.5–50 cycles), so the error was static, not a failure of adiabatic following.
A second point monitor below the grating (`screen2d.py split`, lossless static runs) measured the
upward share of the radiation, η_up. For the left pump it falls from 0.514 to 0.100 at the top level;
the predicted ratios η_up(dn)/η_up(0) = 0.965, 0.894, 0.655, 0.194 match the post-ramp ratios
above. For the uniform and top pumps η_up stays within 0.50–0.52. The two-port TCMT (up port
rate Γ_rad · η_up, `two_port` rows) brings the left-pump errors from 1.34 (spectral) / 3.85
(energy) to 0.16 / 0.05 at dn = −0.3 and to ≤ 0.036 / 0.021 at |dn| ≤ 0.1; uniform ≤ 0.042 /
0.017, top ≤ 0.068 / 0.004.

## 5. Mode-crossing structures (2026-12-19, `cross_scan.py`, `bilayer.py`, `rcwa_cross.py`)
New geometries in the same family, checked against RCWA (grcwa, nG 61, Nx 1000, Drude ε per
wavelength for the pumped region, poles from an AAA rational fit of T(ω)). AAA on the Q210 cavity
gives 1528.46 nm, Q 177 (Fano fit 1528.48 nm, Q 177.4).

Single strip H = 600 nm, corner notch 30 × 100 nm, top 200 nm pumped (lossless Drude, dn at 1100 nm):

| dn | FDTD (mode map) | RCWA |
|---|---|---|
| 0 | 1101.12 nm Q 308; 1116.64 nm Q 451 | 1100.71 nm Q 309; 1116.31 nm Q 450 |
| −0.12 | 1093.59 nm Q 388; 1106.49 nm Q 666 | 1093.19 nm Q 391; 1106.17 nm Q 662 |
| −0.25 | 1086.45 nm Q 436; 1097.61 nm Q 1306 | 1086.08 nm Q 439; 1097.28 nm Q 1289 |

Bilayer (two 400 nm strips, upper 405 nm, gap 700 nm, notch 30 × 100 nm each, upper strip pumped,
dn at 1530 nm):

| dn | FDTD (mode map) | RCWA |
|---|---|---|
| 0 | 1535.25 nm Q 4286; 1546.32 nm Q 1176 | 1534.97 nm Q 4295; 1546.04 nm Q 1177 |
| −0.02 | 1533.76 nm Q 20996; 1539.56 nm Q 987 | 1533.48 nm Q 21064; 1539.28 nm Q 988 |
| −0.04 | 1528.39 nm Q 6871; 1536.87 nm Q 1115 | 1528.12 nm Q 6903; 1536.59 nm Q 1116 |

FDTD sits 0.3–0.4 nm (0.02–0.03 %) red of RCWA at every level and Q agrees within ~1 %, including
the dark branch near its Friedrich–Wintgen maximum (Q ~ 2 × 10⁴).

## 6. Forecasting dataset (2026-12-19, `tvds.py`, `rcwa_cross.py`)
Same physics and code path as §5, now with randomized geometries (H 380–420 nm, upper strip
H−15…H+25 nm, gap 500–1000 nm, notch 20–40 × 60–140 nm, all on the 5 nm grid), Drude collision
rate 1e13 s⁻¹, and one or two rising carrier steps in the upper strip (dn_tot −0.005…−0.08 at
1540 nm). The carrier density only increases, so every run stays within the born-at-rest model
that the Rawat time interface (§2b) validated. Spot check of the pre-modulation modes (matrix pencil on
the 'out' trace before the first carrier step) against RCWA at dn = 0:

| geometry (H/Hu/gap/notch, nm) | FDTD | RCWA |
|---|---|---|
| 385/390/930/35×130 (run 1) | 1494.57 Q 417; 1506.27 Q 484; 1553.70 Q 66 | 1494.28 Q 418; 1505.98 Q 484; 1553.46 Q 66 |
| 420/430/910/20×100 (run 4) | 1579.28 Q 84; 1580.98 Q 221; 1599.96 Q 882 | 1579.08 Q 84; 1580.67 Q 220; 1599.69 Q 879 |

Offsets of 0.2–0.3 nm, Q within 0.4 %, as in §5.

Engine note: OpenMPI's default binding pinned every `mpiexec -n 1` engine to cores 0–1, so all
earlier runs were effectively single-core whatever `-t` said (and parallel runs shared those two
cores). `run_engine` now passes `--bind-to none`; a 1 ps bilayer run takes 43 s at 1 thread,
19 s at 4, 17 s at 8; five 4-thread runs in parallel give ~6 s per simulated ps overall. Each CPU run
holds one `lum_fdtd_solve` seat (the GPU engine takes 8).
