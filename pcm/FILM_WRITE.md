# Writing patterns with several heaters under one PCM film: feasibility check (2026-12-18)

**Status (2026-12-19): stopped.** After reading these results the user chose to drop this direction and pick a new one; the optical test was not run.

**Question.** Can K heaters under one continuous PCM film, driven with chosen amplitudes *and relative timings*, write more independent pattern degrees of freedom than K? If not, the idea reduces to per-heater (pixel) control, which is known, and its few-electrode gradient form was already proposed by the Hu/Gu group (Yang et al., J. Opt. 25, 115102 (2023); Popescu et al., J. Opt. 28, 012501 (2026); see `research_notes/novelty_thermal_writing.md`).

**Answer: mostly no.** Timing adds new directions only in a narrow window where the heat diffusion length during the pulse is about the gap, and there they are 4–10× weaker than the amplitude directions. With weaker coupling the heaters act as independent pixels and timing does nothing. With stronger coupling the melted regions merge and K heaters give fewer than K degrees of freedom.

## Setup (`film_write.py`)
- `FilmArrayDevice`: `pcm_array.ArrayDevice` with one continuous PCM film (and cap) over all heaters, the gaps, and 1 µm beyond the outer heaters. Same heat equation, Joule heating, latent heat and stack as the array model.
- 4 doped-Si strip heaters, 1.5 µm wide, gaps 0.5 or 1.5 µm, 2 µm BOX (AIM-like), GSST 60 or 220 nm. Material: `closed_loop.NOMINAL`. The cross-section is exact for strip heaters (1D gratings, beam steering).
- Constant-power drive (TCR and series resistance off), so the commanded power is the dissipated power.
- `melt_only`: cells above the melt window turn amorphous and nothing recrystallizes. The pattern is read as the melted thickness fraction per film column, from the peak-temperature map. This is continuous in the drive.
- Rectangular pulses (20 ns edges) of width 0.2, 1, 5 or 20 µs.

## Coupling (`film_write.py regime`, `results/film_regime.json`)
Threshold power when all 4 heaters fire together, relative to one heater alone (bisected to 1 %):

| gap | GSST | 0.2 µs | 1 µs | 5 µs | 20 µs |
|---|---|---|---|---|---|
| 1.5 µm | 60 nm | 1.000 | 0.985 | 0.797 | 0.624 |
| 1.5 µm | 220 nm | 1.000 | 0.985 | 0.811 | 0.640 |
| 0.5 µm | 60 nm | 0.977 | 0.837 | 0.584 | 0.468 |
| 0.5 µm | 220 nm | 0.969 | 0.843 | 0.604 | 0.484 |

At 20 µs (both gaps) and at 0.5 µm / 5 µs, the four melted regions merge into one in every sampled write.

## Degrees of freedom (`film_write.py dof`, `results/film_dof.json`)
At 2 random operating points per case (amplitudes 1.0–1.35× the single-heater threshold, delays spread over the pulse width), central secants of the melt-depth profile in each heater's amplitude (±4 % of threshold) and delay (±15 % of the width). Columns are scaled to their sampled ranges (0.35× threshold; one pulse width). Singular values relative to the largest; the first four come mostly from the amplitudes.

| case (gap 1.5 µm) | threshold coupling | amplitude part | extra from timing |
|---|---|---|---|
| 220 nm, 0.2 µs | 0 % | 1.00 / 0.82–0.91 / 0.81–0.90 / 0.70–0.88 | 0.05–0.07 / 0.04–0.06 / 0.03 / 0.02–0.03 |
| 60 nm, 1 µs | 1.5 % | 1.00 / 0.96–1.00 / 0.85–0.87 / 0.42–0.57 | 0.06–0.07 / 0.04–0.06 / 0.04 / 0.01 |
| 60 nm, 5 µs | 20 % | 1.00 / 0.82–0.85 / 0.54–0.66 / 0.33–0.34 | 0.21–0.23 / 0.16 / 0.11–0.15 / 0.08–0.13 |
| 220 nm, 5 µs | 19 % | 1.00 / 0.77–0.82 / 0.70–0.73 / 0.59–0.61 | 0.26–0.28 / 0.12–0.21 / 0.11–0.13 / 0.07–0.08 |

- **Noise floor.** At 0.2 µs the heaters do not interact, so timing cannot matter physically; the 0.05–0.07 found there is the numerical noise of shifting one pulse (adaptive time steps). Shifting all pulses together, which leaves the physics unchanged, gives only 0.001–0.03 and underestimates it.
- **1 µs:** the delay columns are 20 % the size of the amplitude columns, but they point along the amplitude directions: delaying a pulse changes a region's size the way its amplitude does.
- **5 µs (diffusion length ≈ gap):** 1–2 directions clearly above the noise (0.21–0.28, 0.12–0.21), up to 4 marginal ones. These are the only extra degrees of freedom found.
- **Strong coupling** (0.5 µm / 5 µs and every 20 µs case, regime scan without the noise floor): the amplitudes give only 2–4 directions, and 2–3 in most points. Merging costs degrees of freedom.

## Reading
- The heat equation smooths the drive: the film sees at most about one independent feature per diffusion length. Below one diffusion length between heaters, the regions merge; above it, the heaters are independent pixels. Timing helps only in between, and only weakly.
- The literature check adds: the few-electrode gradient concept is the Hu/Gu group's own (steady state, partial crystallization); boundaries between heaters are where the field is flattest, so they are the most sensitive to drive noise; a two-level (melted/unmelted) profile caps first-order grating efficiency near 40 %, and blazing would need graded depth.
- Not done: an optical test (blazed efficiency, non-integer periods). With the extra directions this weak, it was not run.
- Limits: one geometry family (1.5 µm heaters), 2 operating points per case, melt-only physics (no recrystallization or cross-erase), constant-power drive.
