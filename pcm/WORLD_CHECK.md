# Does a PCM strip-pixel row need a learned world model? (`world_check.py`, 2026-12-20)

## Question
A learned world model predicts the next state from the current state and the next action:
s_{t+1} = f(s_t, a_t), as in LEIA (arXiv 2605.28368). It is worth building only if all five of these
hold:
1. there is a hidden internal state with memory;
2. the transition is nonlinear;
3. each step is expensive to simulate;
4. actions are chosen step by step;
5. no compact physics model reproduces the transition.

Linear time-varying metasurfaces fail test 5, because calibrated TCMT is exact there
(`tv_fdtd/meta/TVDS.md`). This check asks the same question for a row of GSST strip pixels on
microheaters.

## Setup
- **Devices:** 24 test devices of dataset v2. Each is a row of 8 pixels. Heater width W (5–25 µm)
  and gap (1.5–10 µm) are sampled as in `gen_array.py`.
- **Sequences:** 8 events per row. No erase: unlike `gen_array.py`, every pulse lands on the partial
  state that the earlier pulses left.
- **Each event:** a random subset of pixels fires together with one pulse type, either 20 µs
  ("L") or 2 µs ("S"). Drives are aimed across the isolated pixel's transition through the row's
  linear thermal coupling.
- **Size:** 772 fired pixel-steps. 513 of them hit a pixel that was already partial (mean X < 0.95).
- **Ground truth:** the full row simulation, `pcm_array.run_event`.

## Compact physics models
Every model is given the device's true material and true coupling matrix. The effective drive
r_eff = (S P)_i / (S_iso · onset) comes from the linear coupling.

| model | state it carries | transition |
|---|---|---|
| persist | — | nothing changes |
| scalar | mean X per pixel | X_new = min(X_old, X_iso(r_eff)); R_iso when X changes, else R_old |
| union | crystalline map | X_new = min(X_old_map, X_iso_map(r_eff)), so amorphous regions add up; R from TMM |
| overwrite | crystalline map | isolated pixel's final map inside its melt pool, old map outside |
| state | crystalline map | full single-pixel simulation started from the TRUE previous map at r_eff |

"tf" means one step ahead from the true state. "ro" means rolled out over all 8 steps on the model's
own state.

## Results
Cells give the fraction of pixel-steps within |dX| ≤ 0.1 / within |dR| ≤ 0.01 (R at 1550 nm).

| group | n | persist | scalar tf | scalar ro | union tf | union ro | overwrite tf | state tf |
|---|---|---|---|---|---|---|---|---|
| fired, fresh pixel | 259 | 0.32 / 0.25 | 0.97 / 0.85 | 0.97 / 0.85 | 0.97 / 0.85 | 0.97 / 0.86 | 0.97 / 0.85 | 0.97 / 0.86 |
| fired, partial pixel | 513 | 0.71 / 0.58 | 0.87 / 0.72 | 0.80 / 0.56 | 0.90 / 0.76 | 0.85 / 0.60 | 0.77 / 0.40 | **0.99 / 0.93** |
| partial, 20 µs pulse | 257 | 0.63 / 0.44 | 0.82 / 0.64 | 0.77 / 0.54 | 0.86 / 0.67 | 0.81 / 0.57 | 0.69 / 0.41 | 0.98 / 0.88 |
| partial, X went up | 71 | 0.58 / 0.24 | 0.55 / 0.24 | 0.44 / 0.23 | 0.55 / 0.23 | 0.42 / 0.18 | 0.63 / 0.14 | 0.99 / 0.83 |
| not fired | 764 | 1 / 1 | 1 / 1 | 0.89 / 0.75 | 1 / 1 | 0.92 / 0.77 | 1 / 1 | 1 / 1 |

On partial pixels the median |dX| is 2e-4 for `state` and 0.004 for `union`; the 90th percentiles
are 0.011 and 0.092. On fresh pixels every model misses R on about 15% of steps. That is the floor
set by treating the neighbours through a linear effective drive.

## Why the map rules fail
The analysis uses the native-grid maps saved in `results/world_check/dev_*.npz`.
- **The previous state changes the melt pool.** Compared with the isolated pixel from the
  crystalline state, the true pool is larger by 6% (median) and by 71% at the 90th percentile.
  Their IoU is 0.87 (median) and 0.43 at the 10th percentile.
- **Remelted old amorphous cells almost never recrystallize.** Only 2% of them end crystalline,
  while the isolated pixel's map would put 28% there. About 97% of such a pool was already amorphous,
  so it has no crystalline rim to regrow from. This is why `overwrite` is worse than `union`.
- **When X goes up, the gain is mostly outside the melt pool.** On 14% of partial steps X rises,
  and a median 94% of that gain lies in cells that never melted. Crystal grows from the existing
  interfaces into old amorphous material heated into the crystallization window. How much it grows
  depends on where those interfaces are, that is, on the shape of the map.

So the next state depends on the whole hidden map, through both heat transport and kinetics, and
no geometric rule reproduces it. The neighbours' asymmetric heating does not matter at this level:
a linear effective drive is enough once the single pixel is simulated exactly from its true map.

## Cost
- **Full row:** one event takes a median 47 s on 1 core. That is a 2D cross-section; square pixels
  or larger arrays would cost much more.
- **Cheapest accurate physics (`state`):** one single-pixel simulation of about 5 s per fired pixel,
  that is, about 20 s for the 4 pixels fired per event. The result depends on the current map, so it
  cannot be tabulated in advance.
- **Compact rules:** microseconds, but they miss 10–23% of partial steps in X and 24–60% in R.

## Verdict against the five tests
| test | result |
|---|---|
| hidden state with memory | yes: the crystalline map; a scalar X misses 13% (X) and 28% (R) of partial steps one step ahead |
| nonlinear transition | yes: melt threshold, growth window |
| expensive step | yes: 47 s per event for the row, about 5 s per pixel for the cheapest accurate model |
| actions step by step | yes |
| no compact physics model | yes for rules on scalars or maps; the accurate model is itself a full single-pixel simulation |

The check also tells us how to structure the world model. The row transition factorizes into:
- linear thermal coupling between pixels, which is known;
- a single-pixel operator (map, effective drive, pulse type) → map, which is nonlinear, depends on
  the state, and is expensive.

A learned version of that single-pixel operator, composed with the coupling matrix, can be trained
on cheap single-pixel simulations and would roll out rows of any length in milliseconds per step.

## Caveats
- **Kinetics.** The X-up events come from rim growth. Its speed is measured for Sb2Se3 and Sb2S3
  but not for GSST; see the growth-kinetics check below.
- **Partial SET** (ms) is not included.
- **Material known.** Every compact model was given the true material. On a real device the
  material is hidden (17 parameters, R² ≈ 0 from sensors), and the map is hidden too.
- **2D cross-section**, which is exact for strip pixels.

## Growth-kinetics check (2026-12-20)
Question: do the X-up events rest on real physics? They need crystal to grow from an existing
crystalline boundary during µs sub-melt heating. The simulator samples the peak rim-growth speed
u_max over 10⁻⁴–0.1 m/s, with E = 2.2 eV in u(T) = u0·exp(−E/kT)·(1 − exp(−ΔH(Tm−T)/(Tm·kT))).

### Literature
Full text was read for every row except the reference row. Short keys are listed in MATERIALS.md Section 6.

| material | what is measured | rim-growth speed it implies |
|---|---|---|
| Sb2Se3 | **Lawson24** (OME 14, 22; arXiv:2310.10252), Sec. 4.2. Amorphous marks in a crystalline background fully re-crystallize with laser pulses "as short as 10 µs at a power of 12 mW". Pulses under 1 µs give "a partial crystalline state". This is "two orders of magnitude" faster than starting from pristine amorphous film, which takes ms. Lawson22 gives the marks as "several hundreds of nanometers in diameter". | Mean ≈ 0.02–0.4 m/s during the pulse, so u_max ≥ ~0.02 m/s. |
| Sb2Se3 | **Ríos22** (PhotoniX 3, 26): 30 nm film on a doped-Si heater. "We observed crystallization with 5 µs pulses." Beyond ~1 µs, "crystallization cannot be completely suppressed during cooling". | Regrowth on µs time scales near Tm. Qualitative only. |
| Sb2S3 | **Hoff25**: 1 → 3 nm/s at 493 → 508 K in a 30 nm capped film. Kissinger 2.72 eV at slow heating, 1.32 eV at 10³–7.5×10³ K/s. **Wu25** (in-situ STEM): 40–100 nm/s at 523 K. **Bentata25**: 275 nm/s at 523 K. **ChenR23**, Supp. S12: the first SET fails at 500 µs and needs 200 ms; afterwards there is "partial crystallization using much shorter 100-µs pulses". | Extrapolated with the simulator's u(T): u_max 0.02–0.4 m/s at 2.2 eV, ≥1 m/s at 2.7 eV. |
| GSST | **No growth velocity anywhere.** Only overall transformation is measured: ≥10 ms at the ~820 K nose, ~60 s at 595 K, apparent 3.2 eV (Vitale22 §2.3). GSST is called nucleation-dominated (Zhang19, ZhangY21). **Popescu25** (arXiv:2409.12313, SI Fig. 15) sees a crystalline front move in from the cold edge over 50–100 cycles, mixed with phase segregation; it gives no speed. | Unconstrained. |
| GST, AIST (reference) | Doped GST peaks at ~0.5 m/s (Sebastian14). For GST, ~2.5 m/s near 600 K is quoted from Orava12 (secondary source). AIST: >3 m/s at 553 K, 2.7 eV (Salinga 2013; read through a fetch tool). | ≥0.5 m/s |

- **"Nucleation-dominated" does not mean slow rim growth.** Thin Sb2S3 is nucleation-dominated (Hoff25: Avrami n ≈ 10). Even so, once crystal is present, partial SETs work at 100 µs (ChenR23).
- **Activation energy.** Measured low-temperature values are 2.6–3.0 eV (Sb2S3, AIST, doped GST); fast-heating Kissinger gives 1.3 eV (Sb2S3). The simulator's 2.2 eV lies between them and is kept.
- **Where the sampled range stands.** Every material with data sits at or above the top of the sampled range. The lowest decade (10⁻⁴–10⁻³ m/s) has no support from any material, but it is not ruled out for GSST.

### Numerical check
The check uses isothermal fronts on the PCM grid (cells 36–122 nm wide, 4.7 nm thick); script
`check_front_speed.py`.
- **Mean speed is right.** The amorphous amount halves at 0.50–0.52 of the ideal closing time, so the front moves at u(T).
- **The scheme smears the front.** It is upwind, so the last 10 % closes at 1.0–1.2× the ideal time and the last 1 % at 1.5–2×.
- **Effect on regrowth.** Complete regrowth is therefore slower than the physics. That errs on the conservative side for the X-up events.

### Rerun with the growth speed pinned
Same 24 devices and event generator; u_max is redrawn per device (`--umax`). Results are for
partial pixels, one step from the true state (tf) and after an 8-step rollout (ro):

| u_max (m/s) | n | X-up share | persist | scalar tf / ro | union tf / ro | overwrite tf | state replay tf |
|---|---|---|---|---|---|---|---|
| 0.02–0.3 (Sb2X3 range) | 491 | 33 % | 0.60 / 0.43 | 0.79 / 0.58 · 0.72 / 0.51 | 0.79 / 0.60 · 0.71 / 0.50 | 0.64 / 0.36 | **0.98 / 0.90** |
| 10⁻⁴–0.1 (original) | 513 | 14 % | 0.71 / 0.58 | 0.87 / 0.72 · 0.80 / 0.56 | 0.90 / 0.76 · 0.85 / 0.60 | 0.77 / 0.40 | **0.99 / 0.93** |
| 10⁻⁴–10⁻³ (slow) | 520 | 2 % | 0.77 / 0.69 | 0.92 / 0.79 · 0.87 / 0.57 | 0.97 / 0.85 · 0.93 / 0.66 | 0.77 / 0.43 | **0.99 / 0.95** |

- **Fast growth (measured Sb2Se3/Sb2S3 speeds).**
  - The best compact rule misses X on 21 % and R on 40 % of partial steps; after 8 steps it misses R on 50 %.
  - A third of partial steps gain crystal.
  - State replay misses 2 % (X) and 10 % (R).
- **Slow growth.**
  - Regrowth vanishes, and the union rule gets X right (0.97).
  - Reflectance still misses on 15 % of partial steps, against 5 % for state replay, and on 34 % after 8 steps.
  - The remaining error is the melt pool enlarged by the prior amorphous map. It needs no growth: amorphous cells have no latent heat to absorb and conduct heat worse.
- **The world-model case holds in both regimes.** With fast growth it rests on X and R; with slow growth, on reflectance alone.

**Verdict.** The regrowth mechanism behind the X-up events is backed by measurements in Sb2Se3
(and Sb2S3), not in GSST.
- **Material for a world-model study.** Sb2Se3 is the defensible choice. Its µs rim regrowth is measured, and it is already used for partial states (Lawson24 proposes it as a speed-up mechanism; Ríos22 uses partial re-crystallization levels).
- **If the study stays on GSST.** Its fast-growth results must be stated as conditional on an unmeasured speed.
- **Limit of the fast rerun.** It changed only the kinetics; the thermal and optical constants are still GSST's. Before quoting Sb2Se3 numbers, the simulator needs a full Sb2Se3 set and a new R tolerance for its smaller, lossless contrast:
  - k 0.22 (a), 0.36–0.72 (c);
  - Tm ≈ 885 K;
  - Δn ≈ 0.77 at 1550 nm (`optics/sb2se3_*.csv` exists).

## Sb2Se3 material set (2026-12-21)
Same 24 test geometries and event sequences. The material is now drawn per device from the Sb2Se3 set in
SB2SE3.md, not GSST with swapped kinetics:
- Thermal model checked against Ríos 2022: two predictions pass with one fitted number.
- Bulk crystallization fitted to Lee's NanoDSC peak (nose 730–770 K, 1–10 µs).
- Rim growth bounded by Wu: E 1.0–1.4 eV, u_max 0.05–1 m/s.
- Tabulated optics.

Partial steps, X ±0.1 / R ±0.01 (tf = one step from the truth, ro = 8-step rollout):

| run | partial steps | gain crystal | best compact rule, tf | best compact rule, ro | state replay, tf | median array event |
|---|---|---|---|---|---|---|
| GSST, original kinetics | 513 | 14 % | union 0.90 / 0.76 | union 0.85 / 0.60 | 0.99 / 0.93 | – |
| GSST, slow growth | 520 | 2 % | union 0.97 / 0.85 | union 0.93 / 0.66 | 0.99 / 0.95 | 48 s |
| GSST, fast growth | 491 | 33 % | union 0.79 / 0.60 | scalar 0.72 / 0.51 | 0.98 / 0.90 | 57 s |
| **Sb2Se3** | 424 | **52 %** | overwrite 0.75 / 0.63 | overwrite 0.73 / 0.64 | 0.97 / 0.90 | 97 s |
| Sb2Se3, 19 devices with swing ≥ 0.05 | 317 | | overwrite 0.72 / 0.56 | overwrite 0.70 / 0.56 | 0.97 / 0.87 | |

Union and scalar on Sb2Se3: 0.66 / 0.57 and 0.68 / 0.60 (tf); union rollout 0.56 / 0.54.
On the steps that gain crystal, overwrite scores 0.62 / 0.45 and state replay 0.96 / 0.87.

**Findings.**
- **The case is stronger on Sb2Se3.** Half of partial steps gain crystal. The best compact rule misses X on 25 % and R on 37 % of partial steps, and the error does not grow much over 8 steps (27 % / 36 %). State replay misses 3 % and 10 %.
- **The best rule changes.** In GSST, "union" (amorphous regions add up) was best. In Sb2Se3 "overwrite" is best: a remelted region forgets its history and regrows from the rim. The physics that decides the next state differs by material, so neither rule is a safe default.
- **Robust to the kinetic uncertainty.** The share of steps gaining crystal is 38–67 % in each of the 22 devices that reached partial states. It does not track τ_nose, u_max, E_growth or film thickness (Spearman |ρ| ≤ 0.07). The two thickest films (320–334 nm) never reached a partial state.
- **Reflectance metric.** The Sb2Se3 swing |R_c − R_a| at 1550 nm has a median of 0.176, against 0.323 for GSST, and 5 devices have a swing < 0.03, where R carries almost no information. The relative tolerance (3.1 % of each swing, ~0.005) sits below the error floor of the linear neighbour coupling: state replay and fresh pixels miss it on 31 % and 23 % of steps. For Sb2Se3, report R with the fixed 0.01 tolerance and on devices with swing ≥ 0.05.
- **Both mechanisms contribute.** Crystal gain can come from rim growth or from bulk crystallization of amorphous cells reheated through the 750 K nose. Ríos 2022 tests only the latter (SB2SE3.md §4). The split below reruns the check with one mechanism switched off.

### Mechanism split (2026-12-21)
Same devices and event sequences. `--mech growth` sets the bulk rate to zero (`nuc_scale=0`); `--mech bulk` sets `u_max=0`. The pulse amplitudes are recalibrated per device for each setting, so the event sequences match but the pulses differ.

Partial steps, X ±0.1 / R ±0.01:

| run | partial steps | gain crystal | scalar tf | union tf | overwrite tf | best rule, ro | state replay, tf | regrowth steps: best rule / state |
|---|---|---|---|---|---|---|---|---|
| both | 424 | 52 % | 0.68 / 0.60 | 0.66 / 0.57 | **0.75 / 0.63** | overwrite 0.73 / 0.64 | 0.97 / 0.90 | 0.62 / 0.96 |
| growth only | 435 | 32 % | **0.77 / 0.71** | 0.77 / 0.71 | 0.48 / 0.46 | scalar 0.68 / 0.63 | 0.97 / 0.96 | 0.41 / 0.96 |
| bulk only | 524 | 42 % | 0.77 / 0.62 | 0.67 / 0.52 | **0.82 / 0.68** | overwrite 0.77 / 0.66 | 0.98 / 0.94 | 0.60 / 0.97 |

The "regrowth steps" column scores X only, on the partial steps where X rises by more than 0.02.

The sign of the X error shows where each rule goes wrong. Each entry gives the share of partial steps that the rule predicts more than 0.1 too crystalline / too amorphous:

| run | scalar | union | overwrite |
|---|---|---|---|
| both | 0.01 / 0.31 | 0.00 / 0.33 | 0.07 / 0.18 |
| growth only | 0.03 / 0.20 | 0.01 / 0.21 | **0.40** / 0.12 |
| bulk only | 0.02 / 0.21 | 0.00 / 0.33 | 0.01 / 0.17 |

**Findings.**
- **Either mechanism alone breaks the compact rules.** The best rule trails state replay by 16–22 points in X and 25–27 points in R. On regrowth steps the best rule gets X right only 41–62 % of the time, against 96–97 % for state replay. So the world-model case does not rest on the rim-growth speed, which is the least constrained number in SB2SE3.md. It holds with growth switched off.
- **The mechanisms make history matter in different ways, so they favour different rules.**
  - *Growth only:* a remelted region regrows only from crystal at its border. In a partial pixel that border is often old amorphous material, so overwrite, which regrows the region as if the pixel were fresh, predicts too much crystal on 40 % of steps. Union and scalar keep the old amorphous area and do best.
  - *Bulk only:* the remelted region forgets its past, so overwrite does best. All three rules still predict too little crystal on 17–33 % of steps. Old amorphous cells that are reheated through the nose without melting also crystallize, and none of the rules models that.
  - *Both:* the two error types mix, and the rule that is best on either mechanism alone does worse than when that mechanism acts alone.
- **More crystal gain with both.** 52 % of steps gain crystal with both mechanisms, against 32 % (growth) and 42 % (bulk) alone. A likely reason is that bulk-nucleated grains in old amorphous cells give growth new seeds; the pulses also differ between runs, so the shares are not strictly comparable.
- **Fresh pixels with growth only.** Even on fresh pixels the isolated-pixel response is right on only 93 % / 90 % of steps (99 % / 95 % otherwise). Presumably rim regrowth during the quench is sensitive to the neighbours' heat, which slows the cooling; this was not checked.
- **Consequence.** A hand-built rule commits to a mechanism. The balance between the two is not fixed by the literature for real Sb2Se3, and Ríos 2022 tests only the bulk rate. A model that reads the state map does not have to choose.

**Cost.** Each run took 1.5–1.75 h with 14 workers, and each replay took 10–13 min. The median array event is 97 s with both mechanisms, 111 s with growth only and 130 s with bulk only, against ~50 s for GSST. The step control caps each thermal step by how much material crystallizes in it (`dX_step` in `pcm_sim.Device.run`), whichever mechanism does the crystallizing. The original run (1.4 h with 20 workers, replay ~6 min) is therefore slower than GSST because Sb2Se3 crystallizes during more of each event, not because of growth sub-cycling: the bulk-only run is the slowest of the three.

```bash
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py run --material sb2se3 --out results/world_check_sb2se3 --workers 20
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py replay --material sb2se3 --out results/world_check_sb2se3 --workers 16
python world_check.py analyze --out results/world_check_sb2se3
# mechanism split: add --mech growth (bulk rate off) or --mech bulk (rim growth off) to run and replay
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py run --material sb2se3 --mech growth --out results/world_check_sb2se3_growth --workers 14
```

### Published Sb2Se3 operating windows (2026-12-21)
The runs above keep two GSST settings that lie outside published Sb2Se3 devices:
- films of 50–400 nm, against 20–30 nm in electrically switched Sb2Se3 devices;
- 20 µs pulses, against RESET at 0.4–1 µs (longer RESET pulses fail) and SET at 5–250 µs at low power (MATERIALS.md).

`--protocol pub --tpcm 20 60` reruns the same 24 geometries and Sb2Se3 draws with:
- film thickness log-uniform in 20–60 nm per device;
- event types R (1 µs RESET, 30 %) and Q (0.4 µs RESET, 30 %), aimed as before;
- W (50 µs SET, 40 %) at 0.55–0.95 of the melting onset; 50 µs is Fang 2024's SET width.

The compact models get a SET rule: X_new = X_old + (1 − X_old) M_am cell by cell, where M_am is the isolated pixel's map after the same pulse from fully amorphous. `G.Onset` gained a `t_max` argument so the onset covers 50 µs (default unchanged).

Checks before the run:
- The old protocol reproduces the stored Sb2Se3 result exactly on chain 9 (first event; drive, X, R and all compact predictions differ by 0).
- On four devices, the 50 µs SET from amorphous gives X 0.22–0.57 at 0.55 × onset and ~1 from 0.65–0.75 × onset, and never melts.
- The SET/RESET power ratio is ~0.13–0.19; Sun 2025 gives (4.5 V / 12.5 V)² ≈ 0.13.

Results: 24 devices, 795 fired pixel-steps, 304 of them on partial pixels (38 %, against 55 % in the original Sb2Se3 run). X ±0.1 / R ±0.01, one step from the truth:

| partial steps | n | scalar | union | overwrite | state replay |
|---|---|---|---|---|---|
| RESET | 181 | **0.84 / 0.83** | 0.84 / 0.82 | 0.77 / 0.77 | 1.00 / 1.00 |
| RESET, X went up | 69 | 0.61 / 0.61 | 0.59 / 0.58 | 0.59 / 0.64 | 1.00 / 1.00 |
| RESET, X went down | 76 | 0.97 / 0.96 | 1.00 / 0.97 | 0.91 / 0.88 | 1.00 / 1.00 |
| SET | 123 | 0.97 / 0.95 | 0.97 / 0.95 | 0.97 / 0.95 | 0.97 / 0.96 |
| all | 304 | 0.89 / 0.88 | 0.89 / 0.88 | 0.85 / 0.85 | 0.99 / 0.98 |

Rollouts barely degrade: scalar reaches 0.81 / 0.80 on RESET steps and 0.88 / 0.86 on all partial steps.

RESET on partial pixels, by film thickness (best compact rule vs state replay):

| film | devices | steps | best rule | state | X-up steps: best rule |
|---|---|---|---|---|---|
| 20–30 nm | 8 | 59 | 0.88 / 0.92 | 1.00 / 1.00 | 0.71 / 0.79 (24 steps) |
| 30–45 nm | 11 | 77 | 0.82 / 0.81 | 1.00 / 1.00 | 0.57 / 0.57 (30) |
| 45–60 nm | 5 | 45 | 0.84 / 0.78 | 1.00 / 1.00 | 0.73 / 0.67 (15) |

In the 20–30 nm bin, four of the eight devices reach a partial state on at most two steps; the 59 steps come mostly from the other four.

**Findings.**
- **The gap survives in the published windows, but it is narrower.** History matters when a RESET lands on a partially amorphous pixel and part of the old amorphous region regrows; this happens on 38 % of those steps. There the best compact rule is right on ~60 % of steps and state replay on 100 %. When the RESET only adds amorphous area (42 %), union is right on all of them.
- **SET pulses carry no history beyond the cellwise bulk rule.** All rules match state replay (0.97).
- **Overall, compact rules miss ~4 % of fired steps** (16 % of the 181 RESET steps on partial pixels). In the original Sb2Se3 run they miss ~14 % (25 % of 424).
- **State replay is exact here** (1.00 / 1.00 on RESET steps). In thin films, a single-pixel simulation started from the true map, with neighbours entering only through the linear effective drive, gives the full row result. The useful job for a learned model in this regime is therefore to reproduce that map-level simulation at lower cost. On accuracy, compact rules already get 89 % of partial steps right.
- **RESET leaves regrown crystal.** 1 µs never reaches X ≤ 0.05 within 1.7 × onset (24 of 24 devices), and 0.4 µs only in 4 of 24.
  - On fresh pixels that melt, the whole film usually melts (median unmelted share 0). The residue is crystal that regrew during the quench: a median 41 % of the melted volume at 1 µs and 32 % at 0.4 µs.
  - Checked against Sun 2025's measured thermal transient (SB2SE3.md section 6). On that quench the bulk residue is 1–5 %, consistent with its one-pulse amorphization. These pixels spend 0.35–2.2 µs between 650 and 850 K, 3–16 × longer than Sun's bridge, and at 1.1 × onset a crystalline top layer often survives and regrows the film. The residue is a property of wide strip pixels on a thick BOX.
  - Still open: a wide-area heater with a working 1 µs RESET (Fang 2024) would test this slow-quench regime directly.
  - Narrow pixels (next section): isolated, they quench 2–3 × faster and leave half the residue, but in the row, neighbours fired together slow the quench again, and the history gap does not shrink.
- **Reflectance.** The median swing is 0.104 (0.002–0.275); 18 of 24 devices have a swing ≥ 0.05. The swing depends on the cap as much as on the film thickness.

**Cost.** The run took 0.67 h with 14 workers and the replay 4.3 min with 16. The median array event is 34 s, against 97 s for the original Sb2Se3 run.

```bash
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py run --material sb2se3 --protocol pub --tpcm 20 60 --out results/world_check_sb2se3_pub --workers 14
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py replay --material sb2se3 --tpcm 20 60 --out results/world_check_sb2se3_pub --workers 16
taskset -c 0-7,12-31 python world_check.py analyze --out results/world_check_sb2se3_pub
```

### Narrow pixels (2026-12-22)
`--wrange 1 3 --gaprange 1 3` reruns the published-window check on the same 24 devices: same Sb2Se3 draws, films, event sequences, and drives relative to each device's onset. Pixel width is log-uniform in 1–3 µm and the gap in 1–3 µm, as in Sun 2025's bridges (1–3 µm wide, 1–2 µm apart). The PCM covers 0.6–2.6 µm of each heater.

Results: 795 fired pixel-steps, 277 of them on partial pixels (35 %, against 38 % for the wide pixels). X ±0.1 / R ±0.01, one step from the truth. "Best rule" is the best of scalar / union / overwrite in each row:

| partial steps | wide: n | best rule | state replay | narrow: n | best rule | state replay |
|---|---|---|---|---|---|---|
| RESET | 181 | 0.84 / 0.83 | 1.00 / 1.00 | 166 | 0.77 / 0.75 | 0.97 / 0.97 |
| RESET, X went up | 69 | 0.61 / 0.61 | 1.00 / 1.00 | 69 | 0.49 / 0.48 | 0.94 / 0.94 |
| RESET, X went down | 76 | 1.00 / 0.97 | 1.00 / 1.00 | 72 | 0.94 / 0.92 | 0.99 / 0.99 |
| 0.4 µs RESET | 97 | 0.88 / 0.84 | 1.00 / 1.00 | 88 | 0.81 / 0.77 | 1.00 / 1.00 |
| 1 µs RESET | 84 | 0.83 / 0.88 | 1.00 / 1.00 | 78 | 0.78 / 0.78 | 0.94 / 0.94 |
| SET | 123 | 0.97 / 0.95 | 0.97 / 0.96 | 111 | 0.93 / 0.92 | 0.95 / 0.93 |
| all partial | 304 | 0.89 / 0.88 | 0.99 / 0.98 | 277 | 0.83 / 0.82 | 0.96 / 0.95 |
| fresh pixels | 491 | 1.00 / 0.99 | 1.00 / 0.99 | 518 | 0.97 / 0.97 | 0.97 / 0.97 |

The scalar rule misses X on 4.9 % of fired steps through partial RESETs and on 8.1 % of all fired steps (wide: 3.6 % and 4.4 %). State replay misses 3.4 % (wide: 0.8 %).

**Findings.**
- **Isolated narrow pixels quench faster.** `validate_sun_sb2se3.py --part pub` on 12 of the narrow devices gives these numbers at 1.3 × onset:
  - Time between 650 and 850 K: a median 206 ns for 0.4 µs pulses and 440 ns for 1 µs. For six wide devices it is 375 and 962 ns; per device the narrow version is 1.8–2.7 × shorter at 1 µs. Sun's measured bridge gives 137 ns.
  - Recrystallized share of the melted volume: 0.10 / 0.11, against 0.22 / 0.22 for the wide devices.
  - In the row, X ≤ 0.05 is reached within 1.7 × onset on 5 of 24 devices with 1 µs pulses and 11 of 24 with 0.4 µs (wide: 0 and 4).
  - Fresh pixels that melt through keep a median 14 % of the melted volume (wide: 27 %). Pixels that do not melt through regrow most of it, a median 81 %, as before.
- **The history gap does not shrink.** RESETs that land on a partial pixel and regrow part of its old amorphous region are 42 % of partial RESETs (wide: 38 %). On those steps the best rule is right on 49 % (wide: 61 %).
- **New: neighbours fired together slow the quench.**
  - State replay misses 19 of 65 1 µs RESETs (29 %) when both neighbours fire in the same event, but 2 of 178 with at most one firing neighbour, and 0 of 53 with 0.4 µs. At gaps below 1.5 µm it misses 14 of 33 RESETs (42 %) with both neighbours firing. For the wide pixels it misses 0 of 118 such RESETs.
  - The row ends more crystalline than the replay; the mean X error is −0.06 on 1 µs RESETs with both neighbours firing.
  - Trace check on chain 149 (W 1.6 µm, gap 1.1 µm, event 2, pixel 4, 1.66 × onset): the peak mean PCM temperature is the same, 1090 K in the row and 1084 K alone. After the peak, however, the pixel spends 2.4 µs between 650 and 850 K in the row against 0.78 µs alone, and ends at X = 0.34 against 0.10.
  - Melted-through fresh pixels: with 1 µs pulses the recrystallized share grows with the number of firing neighbours (0.15 / 0.19 / 0.27 for 0 / 1 / 2). It does not grow with 0.4 µs pulses (0.11 / 0.10 / 0.07) or for wide pixels.
  - Why: the linear effective drive matches the temperature at the end of the pulse. Heat from both neighbours crosses a 1–1.5 µm gap in about gap²/D ≈ 1–2.5 µs (D ≈ 1e-6 m²/s for oxide and nitride), so it arrives during the quench and is missing from the single-pixel replay.
- **What this means for the world model.** In a dense row, a pixel's next state depends on its own map and on what its neighbours do in the same event, through the quench. A per-pixel model with linear coupling misses this, even an exact single-pixel simulation from the true map. There a model of the whole row, taking every pixel's state and pulse, is needed for accuracy, not only for cost.
  - With 0.4 µs RESET the pixels stay independent (state replay 1.00), but history still costs the compact rules 19 % of partial RESET steps.
  - A controller that never fires adjacent pixels together, or uses only 0.4 µs RESET, avoids the coupling.
- **Checked against Sun 2025's five-bridge heater** (`validate_sun_crosstalk.py`, SB2SE3.md section 6). Its five bridges (1–3 µm, 1 µm gaps) are always heated together, so the measured data test the coupling directly.
  - The heat model reproduces how the peak is shared between the bridges (ratios 0.87 / 0.74 against 0.86 / 0.72 measured).
  - With the pads in 3D, it reproduces the centre bridge's decay to 1/4 and 1/10 within ~20 %.
  - In 3D, neighbours lengthen the time the centre spends between 650 and 850 K by 18 % for 400 ns pulses peaking at Tm + 20 K, and by 53–61 % for 1 µs at 1100 K. That is at least as much as in the 2D cut (11 % and 28–53 %), so short pixels do not remove the effect.
  - In Sun's thin, air-clad stack the quench stays fast, and the neighbours move the bulk residue only from 1.5 % to 2.3 %.
  - Not tested: Sun measured only with all five on; the neighbours' share comes from the model fitted to the profile and the decay.
- **The strong effect needs a thick cladding.** In this run, state replay misses 15 of 29 1 µs RESETs with both neighbours firing on devices with 500–1000 nm SiN cladding, against 3 of 26 with ≤ 100 nm (all three on one device with 1.06 µm pixels).
  - A thick dielectric above the heaters stores heat and carries it sideways, and Sun's air-clad bridges do not test that.
  - A measured clad array with adjacent pixels fired together would. The pitch should state the effect for clad dense arrays, not for every geometry.

**Cost.** The run took 0.91 h with 8 workers while other jobs held ~19 cores. The replay took 8.9 min. The median array event is 34 s.

```bash
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py run --material sb2se3 --protocol pub --tpcm 20 60 --wrange 1 3 --gaprange 1 3 --out results/world_check_sb2se3_pub_narrow --workers 8
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py replay --material sb2se3 --tpcm 20 60 --out results/world_check_sb2se3_pub_narrow --workers 8
taskset -c 0-7,12-31 python world_check.py analyze --out results/world_check_sb2se3_pub_narrow
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u validate_sun_sb2se3.py --part pub --pubdir results/world_check_sb2se3_pub_narrow --key pub_narrow --chains 39 219 9 129 89 79 179 169 19 149 69 49 --workers 8
# Sun five-bridge check: 2D cases take seconds, a 3D case ~5-8 min and ~3 GB
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u validate_sun_crosstalk.py run --workers 6
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u validate_sun_crosstalk.py run --box 1 2 --fill oxide --fwhm 1000 --workers 4
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u validate_sun_crosstalk.py run --dim 2 --fill oxide --single   # against pcm_sim
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u validate_sun_crosstalk.py run --dim 2 --fine                   # grid check
taskset -c 0-7,12-31 python validate_sun_crosstalk.py analyze
```

## Running
```bash
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py run --devices 24 --workers 12     # ~38 min
OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py replay --devices 24 --workers 12  # ~20 min
python world_check.py analyze
# kinetics sensitivity (same devices, u_max redrawn per device), ~1.3 h each with 6 workers
python -u world_check.py run --workers 6 --out results/world_check_ufast --umax 0.02 0.3
python -u world_check.py replay --workers 6 --out results/world_check_ufast --umax 0.02 0.3
python world_check.py analyze --out results/world_check_ufast     # likewise _uslow with --umax 1e-4 1e-3
```
`results/world_check_v0/` holds the first run, made before the overwrite model was added. It has the
same sequences and the same truth.
