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
- A RESET leaves 32–41 % of the melted volume recrystallized, so full amorphization is not reached within 1.7 × onset. Section 6 checks this against Sun 2025's measured quench: it comes from the slow cooling of wide strip pixels, not from kinetics that contradict Sun.

Caveat for the runs above: the array geometries keep the GSST film range of 50–400 nm, whereas published Sb2Se3 devices use 20–60 nm films. Thick films are harder to amorphize fully, which favours partial states; the two thickest devices still never reached one.

## 6. Device-level check: Sun 2025 (`validate_sun_sb2se3.py`)
Sun et al., Nat. Commun. 16, 4291 (2025): main text and SI read; from the authors' data record (DRUM, doi 10.13016/ukb1-uyib) `thermoreflectance.xlsx` read.
- Type I is the Ríos bow-tie (10 µm waist, 30 nm Sb2Se3, 21 V / 400 ns, Lincoln Lab wafers), so section 4 covers it. Sun adds that one pulse fully amorphizes it, and that multi-level crystallization by repeated 3.4 V / 0.1 ms pulses is lost within 2–3 cycles.
- New here is a measured thermal transient: thermoreflectance at the centre of the 3 µm wide, 5 µm long bridge of a Type III heater (220 nm Si, n ≈ 10¹⁹), 11 V / 400 ns (rise 95 ns, fall 80 ns), peak rise 365 K, 50 ns steps.
- The BOX is still not stated. The authors' COMSOL file gives waveguide 500 nm, Si 220 / 110 nm, PCM 30 nm; the layer stack sits in binary geometry files. Their Table S1 lists c_p = 2635 J/kg/K for Sb2Se3, ten times the measured value (not checked whether a typo).

**Model.** One 3 µm strip heater with etched sides, 1 µm of 30 nm Sb2Se3, 30 nm Al2O3, air; BOX 1, 2, 3 µm. The power is fitted to the 365 K peak; every other number is a prediction.

| | rise 10–90 % | decay to 1/2 | to 1/4 | to 1/10 | 800 ns / 10 µs pulse | 95 % of steady |
|---|---|---|---|---|---|---|
| measured | 227 ns | 265 ns | 552 ns | 928 ns | ≥ 0.80 (SI S2) | ~2 µs |
| BOX 1 µm | 298 | 349 | 975 | 1947 | 0.59 | 3.4 µs |
| BOX 2 µm | 298 | 364 | 1324 | > 2.6 µs | 0.40 | 7.2 µs |
| BOX 3 µm | 298 | 364 | 1335 | > 2.6 µs | 0.35 | 8.3 µs |

For BOX 2 and 3 µm the decay does not reach 1/10 within the 3 µs window (0.15 of the peak 2.5 µs after it). An earlier version of this table gave the window end, 2575 ns.

**Thermal.** The cross-section cools more slowly than the device: 1.3 × to half the peak, 1.8–2.8 × in the tail, and it reaches steady state 2–4 × later. A 5 µm bridge loses heat through its ends into the contacts and pads, which a 2D cut cannot hold. The 50 ns LED gate smooths the measurement, so the device is if anything faster. Because the 3D loss dominates, the trace does not fix the BOX. Long strip pixels (the arrays of WORLD_CHECK.md) have no such error.

**Five-bridge check (`validate_sun_crosstalk.py`, 2026-12-22).** Type III's five bridges (1 / 1.5 / 3 / 1.5 / 1 µm, 1 µm gaps) sit in parallel, so the transient above was taken with all five heated at the same areal power density. The authors' thermal image and their 11 V profile across the bridges (sheet "Cross Section profile-400ns-11V") show this.

The check is a linear heat model with pcm_sim's materials and interface resistance. Its 2D version reproduces pcm_sim's single-bridge decay to within 0.003 of the peak, and halving the grid changes the results by 1–2 %. It is run as long strips (2D) and as 5 µm bridges between 220 nm Si pads (3D, pads as in the authors' image, metal not modelled). The gaps are air or oxide, and the BOX is 1, 2 or 3 µm.

| centre bridge, all five heated | to 1/2 | to 1/4 | to 1/10 | peak ratio, 1.5 µm / 3 µm | 1 µm / 3 µm |
|---|---|---|---|---|---|
| measured | 265 ns | 552 ns | 928 ns | 0.86 | 0.72 |
| 3D, oxide gaps, BOX 1 / 2 µm | 156 / 157 | 451 / 481 | 1077 / 1538 | 0.87 | 0.74 |
| 3D, air gaps, BOX 1 µm | 156 | 427 | 1004 | 0.91 | 0.80 |
| 2D, oxide gaps, BOX 1 / 2 µm | 390 / 413 | 1166 / 1875 | 2340 / > 3.5 µs | 0.85 | 0.72 |

Peak ratios use a 0.25 µm Gaussian blur and change by ≤ 0.02 between 0 and 0.25 µm. Measured values come from 0.25 µm bins.
- **Heat sharing between bridges matches.** With oxide in the gaps, the peak ratios match in both 2D and 3D; with air gaps they come out too high. The measured gap values (0.71–0.77 of the centre) are well above the model's (0.4–0.6). The image is converted to temperature with one coefficient, which does not hold over the gaps, so the gaps are not compared.
- **The 3D model gets the measured decay; the 2D cut does not.** The 3D model, with the bridge ends cooled by the pads, gets the decay to 1/4 and 1/10 within ~20 % (BOX 1 µm); 2D is 2–2.5 × slow. The early decay is too fast in 3D (156 against 265 ns); the 50 ns LED gate and the pulse edges are possible causes, not resolved. The 3D model needs 99–105 mW for the 365 K peak; the device drew 153 mW at 11 V, leads and pads included.
- **The neighbours' share of the centre temperature.** In 3D they supply 6 % of it at the peak, 22–33 % 250–500 ns later and 40–44 % after 1 µs; in 2D, 1 %, 4–8 % and 16–17 %. The model infers this split; Sun did not measure a bridge on its own.
- **RESET-like quench**, each trace scaled linearly to its peak (no latent heat). The time between 650 and 850 K after the peak, all five / centre alone:
  - 400 ns, peak at Tm + 20 K: 79 / 67 ns in 3D (+18 %), 210 / 189 ns in 2D (+11 %).
  - 1 µs, peak 1100 K: 165 / 108 ns in 3D (+53 %; BOX 2 µm +61 %), 465 / 364 ns in 2D (+28 %; BOX 2 µm +53 %).
  - The neighbours therefore slow the quench at least as much, relative to the bridge's own decay, in the short 3D bridges as in long strips. Their effect grows with drive and pulse length.
- **In Sun's thin, air-clad stack the absolute effect is small.** With the 3 µs nose, the bulk residue goes from 1.5 % to 2.3 % (3D, 1 µs, 1100 K). The 3D quench through the nose window (67–79 ns) is faster than the measured one (137 ns), because the early decay is too fast.

**Kinetics on the measured quench.** Bulk crystallization integrated along the measured decay, scaled to a peak 20 K above Tm. The whole cell melts, so no crystal seeds remain and bulk crystallization is the only path.

| nose at 750 K | measured decay | model decay, same heater | full 2D RESET at 1.1 × onset, 400 ns / 1 µs |
|---|---|---|---|
| 1 µs | 0.050 | 0.070 | 0.089 / 0.14 |
| 3 µs | 0.019 | 0.027 | 0.034 / 0.056 |
| 10 µs | 0.007 | 0.010 | 0.012 / 0.020 |

- On the measured quench the film spends 137 ns between 650 and 850 K (195 ns on the model's decay). BOX 2 and 3 µm give the same numbers.
- Sun Type I and Ríos amorphize with one 400 ns pulse. The 3 and 10 µs noses leave ≤ 3 %, the 1 µs nose 9 %. Section 4 needs the residue to grow appreciably for 1–10 µs pulses, so the 3 µs nose fits both.

**Where the world-check residue comes from** (WORLD_CHECK.md, published windows). Six of its devices (pixels 5.4–23 µm wide), isolated pixel, RESET at 1.1 / 1.3 / 1.7 × the linear melting-onset estimate:
- At 1.1 × the film often does not melt through. Under a thick SiN top layer (0.26–0.73 µm) only 34–60 % of the film melts; elsewhere a thin top layer can stay crystalline. That crystal regrows through the whole 24–46 nm thickness during the quench: in the pixels that did not melt through, 32–100 % of the melted volume comes back, while bulk crystallization on the same decay explains only 2–20 %.
- At 1.7 × every film melts through, and at 1.3 × all but two thick-SiN pixels with 400 ns pulses (83 % and 93 % melted). The residue (4–46 %) is then mostly bulk crystallization: these pixels spend 0.35–2.2 µs between 650 and 850 K, 3–16 × longer than Sun's measured bridge. A harder drive heats the surroundings and slows the quench, so the residue grows with amplitude. That is why no device reached X ≤ 0.05 within 1.7 × onset.
- The residue therefore reflects the slow quench of wide strip pixels on a micron-thick BOX, not kinetics that contradict Sun. Sun and Ríos use narrow or short heaters and do not test that regime. A wide-area heater with a working 1 µs RESET would (Fang 2024's doped-Si metasurface).
- The same devices with 1–3 µm pixels (`--part pub --key pub_narrow`, 12 devices) spend 1.8–2.7 × less time between 650 and 850 K: a median 206 ns at 0.4 µs and 440 ns at 1 µs, at 1.3 × onset. Their residue halves, to 0.10–0.11 of the melted volume. In a row, however, neighbours fired together slow the quench again (WORLD_CHECK.md, narrow pixels).

**Not tested.**
- Type II multi-level (five 10 × 2 µm bridges; 500–600 ns at 12–12.96 V; at most ~0.23π, which Sun reads as less than a third of the cell switching) needs a cut along the waveguide and the bridge resistance, which is not given.
- Its 250 µs SET at 4.32–4.8 V relies on crystal left between the bridges; it is the same open SET-temperature question as in section 4.
- Loss of levels with cycling (Type I within 2–3 cycles; Type II levels 1 and 2 merge after 19 cycles) needs a nucleation memory the model does not have.
