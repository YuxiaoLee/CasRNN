# Sb2Se3 material set for `pcm_sim` (2026-12-21)

Why: the growth-kinetics check (WORLD_CHECK.md) found µs rim regrowth measured for Sb2Se3 but not for
GSST, so the world-model study moves to Sb2Se3. Code: `materials.SB2SE3_LIT`, `sb2se3_lit`,
`sb2se3_tau_low`, `gen_dataset_v2.sample_sb2se3_material`, `device_params_sb2se3`; checks:
`kinetics_sb2se3.py`, `validate_rios_sb2se3.py`. "Read" = full text read; "snippet" = abstract or
search excerpt only.

## 1. Parameters

| quantity | nominal (sampled range) | basis | status |
|---|---|---|---|
| Tm | 883 K (875–893) | 606–610 °C, NanoDSC (Lee, arXiv:2510.14990, Table 1); ~610 °C (Ríos 2022 SI) | read |
| density | 5500 kg/m³, one value for both phases | crystal 5840 (handbook via Aryana OME 2023); ~11 % thickness loss on crystallization (Fang 2022 SI) | read |
| ρc_p crystal | 1.54 MJ/m³K (×0.9–1.1) | 5840 × 263 J/kg/K (Aryana OME 2023) | read |
| ρc_p glass | 1.35 MJ/m³K (×0.9–1.1) | Dulong–Petit 0.260 J/g/K at ~5200 kg/m³. Lawson 2022 used 0.15 J/g/K, below Dulong–Petit; not used | derived |
| ρc_p supercooled liquid | 1.4 × glass (1.2–1.75 ×) | not measured | **assumed** |
| T_F (glass c_p step) | 460 K | no Tg detected before crystallization (Černošková 2014, snippet) | **assumed** |
| k | a 0.22 (0.18–0.25); c 0.72 at RT (0.60–0.80) falling to 0.36 (0.30–0.45) at 573 K; liquid 0.5 (0.2–2, log) | TDTR (Aryana OME 2023); the hot value matches phonon 1/T scaling | read (liquid **assumed**) |
| ΔH fusion | 110 kJ/kg (90–140) | not found (Blachnik 1970/71, Glazov 1971 paywalled). Entropy of fusion 1.2–1.8 R per atom as for Sb2S3 | **estimated** |
| ΔH crystallization | 45 kJ/kg | PCM range 31–65 kJ/kg (Aryana 2023 survey) | **assumed** |
| TBC at PCM interfaces | 30 MW/m²K (10–100, log) | none measured for Sb2Se3 | **assumed** |
| optics, 1550 nm | a 3.42, c 4.14 + 0.135i (tables) | Aryana OME 2023 (digitized). Delaney: a 3.285, c 4.050, k ≈ 0 → n shifts a −0.14–0, c −0.10–0, crystal k × 0–1 | read |
| rim growth | E 1.2 eV (1.0–1.4), u_max 0.3 m/s (0.05–1, log); draws need ≥ 10 µm in 5 min at 433 K | Section 3 | lower bound (Wu); not tested by Ríos |
| bulk crystallization ("nucleation" term) | nose 750 K (730–770) with τ 3 µs (1–10 µs, log); τ(453 K) solved per draw so a 1.2×10⁵ K/s scan peaks at 624 K (614–634) | Sections 3–4 | constrained by Lee + Ríos |

## 2. What the kinetics must reproduce (literature)
- **Rim regrowth at low temperature.** Wu, arXiv:2312.03629, SI Note 3 (read): a laser-written 100 × 100 µm amorphous square in crystalline film, baked at 160 °C for 5 min, grows grains "ranging from 10 to 20 µm" perpendicular to the boundary. This gives u(433 K) ≥ ~3×10⁻⁸ m/s. It is a lower bound, because the grains may have stopped when they met grains nucleated inside the square.
- **Rim regrowth on µs scales.** Lawson, OME 14, 22 (2024) (read): marks of several hundred nm inside crystal fully recrystallize with 10 µs, 12 mW laser pulses, and only partly with < 1 µs pulses. The authors call it "growth-dominated". Pristine film needs ms ("limited by nucleation"). The laser temperature was not measured.
- **Bulk crystallization of melt-quenched film.** Lee 2025 (read), Table 1, pure Sb2Se3 cycled on the NanoDSC chip: Tc 351 °C (624 K) at 1.2×10⁵ K/s, Kissinger 1.2 eV over the scanned rates. That column is the reference for the 10 % Si sample "pre-scanned (the as-deposited sample melted by a scan to 650 °C)" that "shows a reproducible crystallization-melt similar to the undoped sample". The 20 % sample lists its as-deposited scan in a separate column. *Correction:* an earlier draft called the 624 K value a first scan of as-deposited film.
- **As-deposited film.** 493 K at 10 K/min (Ohnishi 1994, snippet). Anneals at 453–473 K for 10 min crystallize pristine films (Wu; Fang 2022).
- **Device windows.** Ríos, PhotoniX 3, 26 (2022) (main text and SI S2, read):
  - RESET of 21 V, 7.8 mA (164 mW) for 400 ns amorphizes; shorter pulses need "significantly" more voltage.
  - The bow-tie heater's "maximum pulse length to trigger partial amorphization was 1 µs at 16.1 V". Beyond ~1 µs "crystallization cannot be completely suppressed during cooling". A different heater ("bridges") fully amorphized at 1.05 µs.
  - SET of 6.2 V, 3 mA (18.6 mW): with 5 µs "smaller hotspots with T > Tx" crystallize small areas; 0.1–1 ms heats the whole cell; full crystallization needs "up to one millisecond".
  - The authors' FEM (Fig. 1e) puts the SET plateau at about 520 K.
  - Wafer: 220 nm SOI from the Lincoln Laboratory 90 nm line. The BOX thickness is not stated.

## 3. Material-level checks (`kinetics_sb2se3.py`)
In pcm_sim the "nucleation" term is the bulk transformation of amorphous cells far from any crystal, dX/dt = k(T)(1 − X). It is a mean-field rate that does not depend on the grid. Its TTT curve has a nose at (T_nose, τ_nose) and passes through τ(453 K).
- **Melt-quenched fit.** τ(453 K) is solved for each nose so that a 1.2×10⁵ K/s scan peaks at Lee's 624 K.

  | nose | τ(453 K) | Kissinger 8e3–1e6 K/s (Lee 1.2 eV) | τ at 520 / 544 / 616 K |
  |---|---|---|---|
  | 650 K, ≤ 10 µs | no fit (peak stays < 624 K) | | |
  | 700 K, ≤ 1 µs | no fit | | |
  | 700 K, 3 µs | 3.3×10⁶ s | 2.9 eV | 20 s / 0.62 s / 0.2 ms |
  | 700 K, 10 µs | 8.9×10³ s | 2.2 eV | 1.2 s / 89 ms / 0.23 ms |
  | 750 K, 1 µs | 986 s | 2.2 eV | 0.51 s / 54 ms / 0.22 ms |
  | 750 K, 3 µs | 66 s | 1.8 eV | 0.14 s / 22 ms / 0.25 ms |
  | 750 K, 10 µs | 4.2 s | 1.4 eV | 37 ms / 9 ms / 0.29 ms |

  The flash-DSC point fixes τ(~620 K) at 0.2–0.3 ms for every admissible nose. Below 600 K the nose choice changes τ by orders of magnitude.
- **Diagnostic.** A single curve through the as-deposited 493 K (10 K/min) and Lee's 624 K needs 2.3–2.6 eV between 10³ and 1.2×10⁵ K/s. The two points describe different amorphous states, so they are not fitted together.
- **Growth.** u(433 K) × 5 min ≥ 10 µm (Wu) rules out E = 1.4 eV unless u_max ≥ 0.3 m/s. At E = 1.2 eV and u_max = 0.3 m/s, a mark of 0.25 µm radius closes in 1–10 µs at any temperature in 675–875 K, which is consistent with Lawson's unmeasured laser temperature. At 600 K, u = 2.7 mm/s.

## 4. Device-level check: Ríos 2022 (`validate_rios_sb2se3.py`)
**Model.** A 2D cross-section across the waveguide:
- a uniform n-doped channel 10 µm wide; 110 nm slab with a 220 nm, 0.5 µm rib;
- 30 nm Sb2Se3, 4 µm wide, on 2 nm native oxide; 15 nm Al2O3 cap; air above.

The power per length is η·P/10 µm. η is fixed by a single fact: the 400 ns amorphization threshold over the rib (over-rib X ≤ 0.5, where X is the crystalline fraction within |x| < 0.25 µm) equals the measured 164 mW. Every other number is a prediction.

| model | ratio P_on(1 µs)/P_on(400 ns) | P_am(1 µs) | over-rib X after RESET (1.1 × onset) at 0.4 / 1 / 2 / 5 / 10 µs | T_SET | SET over-rib X at 5 µs / 100 µs / 1 ms |
|---|---|---|---|---|---|
| **paper** | 0.61–0.66 | 100–108 mW (partial at 16.1 V) | amorphous / partial / not amorphized | FEM ~520 K | small areas / partial / full |
| old nominal (nose 700 K, 1 ms), BOX 1 µm | 0.654 | 104 mW | 0 / 0 / 0 / 0 / 0 | 455 K | 0 / 0 / 0 |
| old nominal, BOX 2 µm | 0.644 | 102 mW | 0 / 0 / 0 / 0 / 0 | 544 K | 0 / 0 / 0 |
| old nominal, BOX 3 µm | 0.644 | 102 mW | 0 / 0 / 0 / 0 / 0 | 616 K | 0 / 0.01 / 0.10 |
| 5 growth variants (E 1.0–2.2 eV, u_max 0.1–3 m/s), BOX 2 | 0.644 | 102 mW | identical to old nominal | 544 K | identical |
| nose 650 K / 1 µs (DSC excludes), BOX 2 | 0.644 | 102 mW | 0.10 / 0.17 / 0.24 / 0.33 / 0.35 | 544 K | 0.10 / 0.16 / 0.64 |
| DSC 750 K / 1 µs, BOX 2 | 0.644 | 102 mW | 0.07 / 0.11 / 0.17 / 0.25 / 0.28 | 544 K | 0.07 / 0.07 / 0.09 |
| DSC 750 K / 3 µs, BOX 2 | 0.644 | 102 mW | 0.02 / 0.04 / 0.07 / 0.10 / 0.11 | 544 K | 0.03 / 0.03 / 0.08 |
| DSC 750 K / 10 µs, BOX 2 | 0.644 | 102 mW | 0.01 / 0.02 / 0.02 / 0.04 / 0.04 | 544 K | 0.01 / 0.02 / 0.13 |
| **DSC 750 K / 1 µs, BOX 3** | 0.644 | 103 mW | 0.07 / 0.11 / 0.17 / 0.30 / 0.39 | 615 K | 0.07 / 0.39 / 1.00 |
| **DSC 750 K / 3 µs, BOX 3** | 0.644 | 102 mW | 0.02 / 0.04 / 0.07 / 0.12 / 0.17 | 616 K | 0.03 / 0.33 / 0.99 |
| DSC 750 K / 10 µs, BOX 3 | 0.644 | 102 mW | 0.01 / 0.02 / 0.03 / 0.05 / 0.06 | 616 K | 0.01 / 0.27 / 0.98 |

η = 1.32 for every BOX and kinetics setting (1.59 with 220 nm Si). The 2D model needs 32 % more power per length than P/10 µm, which is consistent with heat leaving through the ends of the waist (a 3D loss).

**What passes.**
- **Thermal model, two predictions with one fitted number:**
  - the onset ratio is 0.644–0.654 (paper 0.61–0.66);
  - the 1 µs amorphization threshold is 102–104 mW (paper: partial at 16.1 V ≈ 100–108 mW).

  Both hold for any BOX from 1 to 3 µm.
- **Kinetics:** the Lee-consistent bulk curve with a nose of 750 K and 1–3 µs, together with a SET temperature near 615 K, reproduces every Ríos window at once:
  - the 400 ns RESET amorphizes (X 0.02–0.07);
  - the residue left by the quench grows with pulse width (to 0.17–0.39 at 10 µs; τ_nose = 1 µs reaches 0.11–0.16 already at 1 µs);
  - SET leaves the film nearly unchanged at 5 µs, crystallizes it partly at 100 µs and fully at 1 ms.

**What is not settled.**
- *The SET temperature.* Full SET within 1 ms needs ≳ 600 K, because τ(616 K) = 0.2–0.3 ms for every Lee-consistent curve. The 2D model reaches that only with a 3 µm BOX. With 2 µm (544 K) and in the authors' FEM (~520 K), bulk crystallization takes 10–500 ms. Three explanations remain:
  - the device ran hotter than both models (the 2D model already overestimates long-pulse temperature, since it has no spreading along the waveguide);
  - melt-quenched film in the device crystallizes faster at 520–545 K than the NanoDSC film (heterogeneous nucleation at the Si or Al2O3 interfaces);
  - SET proceeds by growth from crystal left at the cell ends, which the cross-section cannot hold. Growing ~3 µm in 1 ms needs u(530 K) ≈ 3 mm/s. The nominal growth gives 0.16 mm/s; only the fast corner of the sampled range (E 1.0 eV, u_max 1 m/s) reaches 2.5 mm/s. Wu's lower bound does not exclude it.
- *Rim growth is untested by Ríos.* In the cross-section the 1.05 × RESET melts the whole 4 µm cell (melt fraction 1.00), so no crystal seeds remain. All five growth variants give identical windows. Growth stays bounded only by Wu (lower bound) and Lawson (laser temperature unknown).
- *The nose time.* The RESET residue favours 1–3 µs, while Lee's Kissinger 1.2 eV favours 10 µs (1.4 eV). The sampled range spans 1–10 µs.

**Changes made.**
- Nominal nucleation moved from (700 K, 1 ms, τ(453 K) 10⁴ s) to (750 K, 3 µs, 66 s).
- The sampler draws T_nose in 730–770 K, τ_nose in 1–10 µs and the DSC peak in 614–634 K, and solves τ(453 K) for each draw (`materials.sb2se3_tau_low`).
- The old nominal reproduced none of the Ríos kinetics: no quench residue, and no SET at any BOX.

## 5. World check with Sb2Se3 (WORLD_CHECK.md, "Sb2Se3 material set")
Same 24 test geometries and event sequences as GSST, with the Sb2Se3 material drawn per device. Results on 424 partial pixel-steps:
- 52 % of steps gain crystal (GSST: 14 %; GSST with pinned fast growth: 33 %).
- The best compact rule (overwrite) gets X right on 75 % and R on 63 % (rollout: 73 % / 64 %).
- State replay gets 97 % / 90 %.
- On the 19 devices whose reflectance swing is ≥ 0.05: overwrite 72 % / 56 %, state replay 97 % / 87 %.
- The crystal-gain share does not track any sampled kinetic parameter.

Mechanism split (rerun with one mechanism off; WORLD_CHECK.md, "Mechanism split"):

| run | gain crystal | best compact rule, tf | state replay |
|---|---|---|---|
| growth only (bulk rate 0) | 32 % | scalar 0.77 / 0.71 | 0.97 / 0.96 |
| bulk only (u_max 0) | 42 % | overwrite 0.82 / 0.68 | 0.98 / 0.94 |
| both | 52 % | overwrite 0.75 / 0.63 | 0.97 / 0.90 |

- Either mechanism alone leaves a 16–22 point gap in X between the best compact rule and state replay. The conclusion therefore does not depend on the rim-growth speed (§4 leaves it untested) or on bulk crystallization alone.
- The best rule flips with the mechanism. With growth only, overwrite predicts too much crystal on 40 % of steps: a remelted region bordered by old amorphous material has no seed. With bulk only, every rule predicts too little crystal, because old amorphous cells reheated through the nose without melting also crystallize.

Published operating windows (WORLD_CHECK.md, "Published Sb2Se3 operating windows"): films of 20–60 nm, RESET at 1 µs / 0.4 µs, SET at 50 µs and 0.55–0.95 × onset.
- On RESET steps that hit partial pixels, the best compact rule scores 0.84 / 0.83 against 1.00 / 1.00 for state replay. When part of the old amorphous region regrows, the best rule drops to ~0.60.
- SET steps carry no history beyond the cellwise bulk rule (all 0.97).
- Overall, compact rules miss ~4 % of fired steps here, against ~14 % in the run above.
- Open: a RESET leaves 32–41 % of the melted volume recrystallized, so full amorphization is not reached within 1.7 × onset. This has not been checked against Fang 2024 or Sun 2025, which report working RESETs at 0.5–1 µs.

Caveat for the runs above: the array geometries keep the GSST film range of 50–400 nm, whereas published Sb2Se3 devices use 20–60 nm films. Thick films are harder to amorphize fully, which favours partial states; the two thickest devices still never reached one.
