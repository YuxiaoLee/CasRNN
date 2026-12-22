# PCM material parameters for the simulator: GST, Sb2Se3, Sb2S3, GSST

Literature compilation of 2026-12-10, for calibrating `pcm_sim.py` and for the domain-randomization ranges of dataset v2. Conventions: a/c = amorphous/crystalline. "via X" means the number was seen only as quoted in X. "(abs.)" means abstract only; everything else was read in full text. Source keys are in Section 6.

**Verification status.** The compilation was made by a literature-search agent. Two claims were spot-checked against the cached full texts:
- The GSST TTT nose at ~820 K is stated in the text of arXiv:2307.06216 (data from Vitale22).
- The GSST optical constants come from Zhang19: 1550 nm values from its Supplementary Note 7 table, and dispersion over 0.55–3 µm digitized from its Fig. 5 (`optics/`, est. error ±0.03 in n, ±0.01 in k). The earlier crystalline k ≈ 0.42 came from secondary sources (Lawson24, Fang21) and is replaced by the table's 0.35. Batch spread: crystalline k at 1550 nm 0.15 (250 °C anneal) to 0.48 (350 °C) in US 10,634,938; amorphous n 3.21–3.62.
- The Vitale22 claims (no crystallization under 10 ms, ≥760 K needed for sub-second) could not be checked: only a landing page was cached. They agree in direction with every GSST device SET in Section 4 being ≥11 ms.

## 1. GSST: v1 simulator values against the literature

| quantity | literature | v1 (`pcm_sim.Params`) | source |
|---|---|---|---|
| k (W/m/K) | a 0.20±0.02, c 0.48±0.06; in situ 0.18 → ~0.65 above ~280 °C | agrees | Aryana21 |
| density, cp | ρ a 5270, c 5530 kg/m³. ρc_p a 1.5±0.1, c 1.8±0.1 MJ/m³K, so c_p ≈ 285 / 325 J/kg/K. Popescu24's model uses 270 / 325 | ρ 6200, c_p 240 (ρc_p 1.49 for both). The crystalline ρc_p is ~20 % low | Aryana21, Popescu24 SI |
| c_p above Tg | 528 J/kg/K is derived from GST enthalpies, not measured | assumed | Aryana23 |
| Tm | re-amorphizes above ~890–900 K | 873 K, ~20–30 K low | Vitale22, Sun25 |
| ΔH fusion | not measured; 147 kJ/kg is GST's value | borrowed | Popescu24 SI |
| Tx | ~453 K onset in slow in-situ heating; at 595 K it takes ~60 s | – | Aryana21, Vitale22 |
| kinetics | Ea ≈ 3.2 eV; nucleation-dominated. TTT nose ~820 K. Nothing crystallizes in under 10 ms; sub-second crystallization needs ≥760 K. Device SETs run 25 ms (50 × 0.5 ms) to 1 s; 500 ms at a simulated 550–630 K | nose 740 K with τ ≈ 60 µs, ~170× faster than the measured minimum. 0.3 s at 573 K fits ZhangY21 but not Vitale22. The 2 cm/s growth cap has no source. A search on 2026-12-20 found no GSST growth velocity at any temperature (WORLD_CHECK.md, growth-kinetics check) | Vitale22, 2307.06216, Zhang19, ZhangY21, Sun25 |
| n + ik at 1550 nm | a 3.32 + 1.7×10⁻⁴i; c 5.08 + 0.35i (Δn 1.76). Anneal spread c k 0.15–0.48, a n 3.21–3.62 | c 5.10 + 0.002i, ~175× too little loss | Zhang19 SI Note 7; US 10,634,938 |
| TBC | c-GSST/Al2O3 20 MW/m²K | 100 (as modelled in Aryana23) | Aryana21 |

**Effect of the crystalline loss on reflectance** (Aryana stack: 875 nm SiN / 25 nm Al2O3 / 210 nm GSST / 30 nm SiO2 / 180 nm Si / 3 µm BOX; uniform X, room temperature; `calibrate.py optics`):

| optics | R(X) at 1550 nm, X = 0, 0.1, …, 1 | R(1) − R(0) |
|---|---|---|
| v1: c 5.10 + 0.002i, no dispersion | 0.349 0.329 0.320 0.331 0.369 0.439 0.531 0.629 0.717 0.786 0.834 | +0.485 |
| secondary sources: c 5.0 + 0.42i | 0.349 0.299 0.254 0.222 0.212 0.225 0.259 0.304 0.349 0.386 0.410 | +0.060 |
| Zhang19 table, 1550 nm constants | 0.345 0.301 0.264 0.243 0.244 0.269 0.313 0.365 0.415 0.454 0.476 | +0.131 |
| Zhang19 dispersion + tabulated stack | 0.348 0.296 0.251 0.223 0.221 0.249 0.299 0.359 0.416 0.462 0.488 | +0.140 |
| same, 250 °C anneal (k 0.15) | 0.348 0.311 0.280 0.262 0.265 0.293 0.344 0.410 0.478 0.539 0.587 | +0.239 |
| same, 350 °C anneal (k 0.48) | 0.348 0.292 0.247 0.228 0.248 0.302 0.374 0.443 0.494 0.518 0.502 | +0.154 |

With literature loss R(X) is U-shaped at 1550 nm: R(0) ≈ R(0.7), so a single 1550 nm reading cannot tell a partly amorphized film from a crystalline one near the dip. The camera-band comparison with Aryana23 is in `CALIBRATION.md` §4: the tabulated constants give a 3–11 % drop where Aryana23 measured ~23 %.

## 2. Other materials

### 2a. Ge2Sb2Te5
| quantity | value | condition | source |
|---|---|---|---|
| k (W/m/K) | a 0.19–0.20 (0.15 ultrathin). fcc 0.42–0.63 at RT, 0.42→0.91 at 140–300 °C. hcp 1.0–1.8 at RT (~0.9 electronic), 1.1→2.0 at 310–400 °C | TDTR or photothermal, 100–350 nm | Battaglia10, Li23 (abs.), Reifenberg07, Lee13, AryanaO23, Aryana21b |
| k, liquid | not measured; Wiedemann–Franz gives ≈5 (1.7–10.5) | σ_l = 2000 S/cm at Tm, or ρ_l = 0.21–1.26 mΩ·cm | Crespi14, Cil13 (agent's arithmetic) |
| density (kg/m³) | a 5870, fcc 6270, hcp 6390; liquid 5830 (893 K) → 5610 (1293 K) | XRR; oscillating cup | Njoroge02 (abs.), Schumacher16 |
| c_p | 212 J/kg/K, all solid phases, 20–400 °C (221/223 a/c) | – | Reifenberg08 via Battaglia10; AryanaO23 |
| Tm | 889 K film, 898 K bulk; 877±35 K in a cell | DSC 10 K/min | Sherchenkov09, Sebastian14 |
| ΔH fusion | 129 kJ/kg (14.7 kJ per mol of atoms); alternatives 101 or 146 | DSC | Kalb03 via Sebastian14; Senkader04 and Zhao22 via arXiv:2304.03109 |
| ΔH cryst | 12–16 kJ/kg (a→fcc). Aryana23's 31 is not traced to a primary source | DSC | Sherchenkov09 |
| Tg | 383 K (m ≈ 90) vs 472 K (m = 140, doped GST) | – | Orava12 via Marcorini25; Sebastian14 |
| Tx | ≈413 K (→fcc), ≈583 K (→hcp). Tp 411–443 K at 0.008–6.7 K/s; ~650 K at 4×10⁴ K/s | resistance; flash DSC | Friedrich00 (abs.), OravaA12 |
| Ea | 2.24±0.11 eV; 2.36±0.14 eV, Arrhenius up to 10⁶ K/s; 2.7±0.1 eV | Kissinger | Friedrich00, Zhao22 (abs.), Nozard21 (abs.) |
| nucleation | nucleation-dominated, heterogeneous at surfaces. Steady-state rate Ea 3.50 eV, incubation Ea 2.74 eV (~420 K). JMAK n 3→1 | AFM; isothermal | Kalb05 (abs.), OravaA12, LaFata09 (abs.) |
| growth | u_max ≈ 1.5–1.7 m/s at ~700 K (0.78 Tm); peak at 752±4 K in a doped-GST cell. Glass branch: Ea 3.01 eV, u∞ 2.4×10²⁴ m/s (≤540 K) | MD; ultrafast DSC on nanoparticles; ns laser, where 1.7 m/s is the detection limit | Ronneberger18, ChenB17, Behrens19, Sebastian14 |
| device SET | onset 140 ns, full 180 ns at 3.5 V (~50 mW) | 30 nm, P++ heater | ZhangH19 |
| n + ik at 1550 nm | a 3.89 + 0.02i, c 6.63 + 1.09i. Spread: a 3.25–3.9 (k 0.02–0.08); c k 1.09–1.23, or 0.40–0.85 after 160–350 °C anneals. 1310 nm: not found | ellipsometry | Zheng18, AryanaO23, Xu18 |
| TBC (MW/m²K) | GST/SiO2 ≈36. By phase: a ≈20, fcc 11–200 (T-dependent), hcp 8–10. GST/SiNx: a 7.5, fcc 40. GST/Al2O3: not found | Raman on devices; photothermal; review table | Yalon17, Battaglia10, arXiv:2605.28336 SI |

The Reifenberg07 k values already include interface resistance; do not add TBC on top of them.

### 2b. Sb2Se3
| quantity | value | condition | source |
|---|---|---|---|
| k (W/m/K) | a 0.22; c 0.72 at RT after a 320 °C anneal, but 0.36 while hot (220–320 °C) | TDTR, ~330 nm | AryanaO23 |
| density, c_p | c 5840 kg/m³, 263 J/kg/K; amorphous not found | handbook | AryanaO23, citing Pashinkin08 |
| Tm | 879–890 K | NanoDSC; bulk | Lee25, Delaney20, Sun25 |
| ΔH fusion, ΔH cryst, liquid properties | not found | | |
| Tg | not detected | DSC/TMA | Cernoskova14 (abs.) |
| Tx | 473 K (anneal); 493 K at 10 K/min (as-deposited); 624 K at 1.2×10⁵ K/s (film cycled on the NanoDSC chip, i.e. melt-quenched) | – | Delaney21, Ohnishi94 (abs.), Lee25 |
| Ea | 1.2 eV | Kissinger, NanoDSC, cycled film | Lee25 |
| kinetics | Slow crystallizer from pristine film: a few nuclei, then growth (~300 ms for a full spot at 12 mW). Marks of several hundred nm inside crystal fully regrow with 10 µs pulses at 12 mW, partially with <1 µs pulses, so the mean rim speed is ≈0.02–0.4 m/s (checked 2026-12-20, WORLD_CHECK.md). Vitrifies at ~10⁸ K/s quench | laser, 25–200 nm | Lawson22, Lawson24 |
| device times | SET partial at 5 µs, full at 50–250 µs (Ríos: up to 1 ms). RESET 0.4–1 µs; longer pulses fail | doped-Si heaters, 20–30 nm | Ríos22, Fang24, Sun25 |
| bulk TTT (simulator) | Lee's 624 K peak fixes τ(~620 K) at 0.2–0.3 ms and excludes noses at ≤ 700 K faster than ~3 µs. Ríos 2022 is reproduced with a nose of 750 K, 1–3 µs, if the SET runs near 615 K (3 µm BOX in a 2D model); at the authors' FEM ~520 K the SET would take 10–500 ms (checked 2026-12-21, SB2SE3.md) | – | Lee25, Ríos22 |
| n + ik at 1550 nm | a 3.285, c 4.050, k < 10⁻⁵ (another fit gives c k 2.1×10⁻⁴). Δn 0.74–0.77 at 1550, 0.82 at 1310 | – | Delaney20 via Delaney21, AryanaO23, Ríos22, Faneca21 |
| TBC | not found | | |

### 2c. Sb2S3
| quantity | value | condition | source |
|---|---|---|---|
| k (W/m/K) | a 0.21; c 0.74 at RT, 0.45 at 320 °C; intrinsic a/c 0.2/0.4 | TDTR, 241–275 nm; thickness series | AryanaO23, ChenR23 |
| density, c_p | a 4150, c 4640 kg/m³; c_p 353–368 J/kg/K | – | AryanaO23; Johnson81 via Fang21 |
| Tm, ΔH fusion | 813–823 K; 40.6 kJ/mol ≈ 120 kJ/kg | – | Gutiérrez22, Dong19; Johnson81 via ChenR23 SI |
| Tg | 491 K; fragility m 68–73 | DSC/flash DSC | Hoff25 |
| Tx | 516–573 K, depending on method and rate | – | Wu25, Fang21, Delaney20 |
| Ea | 2.72±0.07 eV (0.03–3.3 K/s); 1.32±0.05 eV (10³–7.5×10³ K/s) | Kissinger | Hoff25 |
| mechanism, growth | Thick films: growth-dominated. 30 nm capped film: Ea 3.58 eV, Avrami n ≈ 10, nucleation-dominated. Growth 1–3 nm/s at 493–508 K; 40–275 nm/s near 523 K | isothermal; TEM | Hoff25, Teo22, Wu25, Bentata25 |
| device times | First SET needs 200 ms (500 µs fails); later partial SETs at 100 µs. RESET 150–550 ns. Laser SET 78 ns (19 nm film) | PIN heater, 20 nm | ChenR23, Dong19 |
| n + ik at 1550 nm | a 2.712, c 3.308, k ≈ 0, but c k ≈ 0.05 in a 100 nm film. Δn 0.60–0.90. At 1310: Δn 0.58, c k 0.03 | – | Delaney20, Fang21, Faneca21, AryanaO23, ChenR23 SI |
| TBC | Au/Sb2S3 10–60 MW/m²K; to oxides not found | FDTR | Isotta25 |

Other materials: the only quick datum is GeTe u_max = 3.5 m/s at 0.79 Tm (ChenB17b). GeTe, Sb2Te3 and In3SbTe2 were not researched further.

## 3. Most uncertain parameters

1. **Liquid k.** Not measured for any of the four. GST is 1.7–10.5 W/m/K from Wiedemann–Franz; GSST is hypothesized to drop to ~0.2. That span controls melt-pool uniformity.
2. **Supercooled-liquid c_p, and ΔH fusion for GSST and Sb2Se3.** Not measured; GST's values are borrowed.
3. **Kinetics outside GST.** There is no u(T) for GSST or Sb2Se3, and Sb2S3 is measured only up to 523 K. First crystallization is 10³–10⁴× slower than regrowth from a crystalline rim (Sb2S3 200 ms vs 100 µs; Sb2Se3 ~300 ms vs 10 µs), so model both.
4. **TBC.** GST spans 8–200 MW/m²K depending on phase and temperature. GSST has one value; Sb2X3 has none.
5. **Ea falls at fast heating** (Sb2S3 2.7 → 1.3 eV). Use fast-scan values for µs pulses.

## 4. Domain-randomization ranges

| parameter | literature span | suggested range |
|---|---|---|
| k_a | 0.15–0.29 | 0.12–0.35 W/m/K |
| k_c at RT / at 300–400 °C | 0.4–1.8 / 0.36–2.0 | 0.3–2.2 (log) |
| k_liquid | 0.2 (hypothesized) to ~5 (estimated) | 0.2–8 (log) |
| density | 4150–6390 | 4000–6600 kg/m³ |
| ρc_p, solid | 1.24–1.8 MJ/m³K | 1.1–2.0 |
| c_p jump above Tg | 0 to +120 % (modelled) | ×1.0–2.5 |
| Tm | 813–900 K | 790–930 K |
| ΔH fusion | 101–147 kJ/kg | 80–170 kJ/kg |
| ΔH cryst | 12–31 kJ/kg | 0–40 |
| Tg | 383–491 K | 370–520 K |
| Tx, slow or isothermal | 411–595 K | 400–620 K |
| Ea | 1.2–3.6 eV | 1.0–3.8 eV |
| temperature of fastest crystallization | 700–752 K (GST only); ~820 K GSST | 0.72–0.95 Tm |
| shortest crystallization time | 0.1–0.2 µs GST; 5–250 µs Sb2Se3; 0.1–200 ms Sb2S3; ≥10 ms GSST | 10 ns–1 s (log) |
| u_max | 1.5–1.7 m/s GST, 3.5 GeTe, others unknown | 10⁻⁵–4 m/s (log) |
| critical quench rate | ~10⁸ K/s suffices for GSST and Sb2Se3; ~10¹⁰ quoted for GST | 10⁷–10¹⁰ K/s |
| n_a / k_a at 1550 nm | 2.71–3.9 / 0–0.08 | 2.5–4.4 / 0–0.12 |
| n_c / k_c at 1550 nm | 3.31–6.63 / 0–1.23 | 3.0–7.0 / 0–1.4 |
| TBC, PCM/oxide | 8–200 measured; 100–500 modelled | 5–500 MW/m²K (log) |

The GSST nose (~820 K ≈ 0.92 of its ~890 K melting point) lies above the GST range, so the nose range here is widened to 0.95 Tm.

## 5. Validation targets

1. **Nobile23: thermal only.**
   - Stack: 19×40 µm² n-doped heater in 140 nm Si on a 1 µm BOX, under 31/17/10 nm SiO2/GST/SiO2.
   - 4.8 µs at 265 mW gives τ_heat 0.98 µs and τ_cool 0.85 µs at the centre.
2. **Vitale22: GSST kinetics and melt threshold.**
   - Stack: 50 nm GSST, 30 µm square, on a 100 µm n++ 220 nm SOI heater (~60 Ω), 10 nm Al2O3. Temperatures are Raman-calibrated; steady state in ~12 µs.
   - Amorphization: any 1 µs–1 ms pulse that reaches ≥890 K (1 µs needs 37.1 V).
   - Crystallization: needs ≥10 ms and ≥760 K.
3. **Popescu24: thick GSST, sister platform to Aryana23.**
   - Stack: 370 nm GSST, 140 µm film, on a 200 µm heater of 157 nm doped Si (42 Ω/□) on a 1.01 µm BOX; Al2O3 + 310 nm SiNx cap.
   - RESET: 45 V, 10 µs. SET: 200 ms priming pulses at 10→16 V, then 18 V for 1 s.
   - Result: >5.5 dB transmission contrast.
   - The arXiv version of Aryana23 does not state its BOX, and the v1 validation fitted 3 µm. This sister platform uses ~1 µm.
4. **Sun25: GSST vs Sb2Se3 on one doped-Si heater.**
   - Thermoreflectance: 11 V for 400 ns gives +365 K; 80 % of peak at ~800 ns; peak → Tx cooling in 180 ns (their model: 115 ns).
   - GSST: 15.5, 16 and 16.3 V for 400 ns give 2.7, 8.1 and 8.5 µm amorphous lengths. SET 6 V for 400 ms.
   - Sb2Se3: RESET 12–12.96 V for 500–600 ns; SET 4.32–4.8 V for 250 µs.
5. **ZhangH19: GST thresholds vs pulse width, time-resolved 1550 nm.**
   - Stack: 30 nm GST + ITO on a 1 µm P++ strip (~250 Ω), 2 µm BOX.
   - RESET at 20 ns: partial at 11–11.6 V, full at 11.8 V, ablation at 12 V. Nothing under 16 ns.
   - SET at 3.5 V: onset at 140 ns, full at 180 ns.

Runners-up:
- **Fang24** (Sb2Se3, doped-Si metasurface, 3 µm BOX, free-space 1550 nm): RESET 11.6 V / 1 µs / 1.9 µJ; SET 3.6 V / 50 µs / 11.1 µJ.
- **ZhangY21** (250 nm GSST, metal heater, reflectance): RESET 20–23 V / 5 µs; SET <12 V / 500 ms.

## 6. Sources

Aryana21 Nat Commun 10.1038/s41467-021-27121-x · Aryana21b Nat Commun 10.1038/s41467-020-20661-8 · Aryana23 Small 10.1002/smll.202304145 · AryanaO23 Opt Mater Express 10.1364/OME.503178 · Battaglia10 JAP 10.1063/1.3284084 · Behrens19 ACS AMI 10.1021/acsami.9b16111 · Bentata25 arXiv:2504.16603 · Cernoskova14 J Therm Anal Calorim 118:105 · ChenB17 JPCC 10.1021/acs.jpcc.6b11707 · ChenB17b Cryst Growth Des 10.1021/acs.cgd.7b00259 · ChenR23 Nat Commun 10.1038/s41467-023-39180-3 · Cil13 IEEE TED 10.1109/TED.2012.2228273 · Crespi14 IEEE EDL 10.1109/LED.2014.2320967 · Delaney20 Adv Funct Mater 10.1002/adfm.202002447 · Delaney21 Sci Adv 10.1126/sciadv.abg3500 · Dong19 Adv Funct Mater 10.1002/adfm.201806181 · Fang21 Adv Opt Mater 10.1002/adom.202002049 · Fang24 ACS Nano 10.1021/acsnano.4c00340 · Faneca21 arXiv:2101.11127 · Friedrich00 JAP 10.1063/1.373041 · Gutiérrez22 iScience 10.1016/j.isci.2022.104377 · Hoff25 Adv Phys Res 10.1002/apxr.202500005 · Isotta25 Adv Funct Mater 10.1002/adfm.202517850 · Johnson81 J Chem Thermodyn 10.1016/0021-9614(81)90063-X · Kalb03 JAP 10.1063/1.1540227 · Kalb05 JAP 10.1063/1.2034655 · LaFata09 JAP 10.1063/1.3093915 · Lawson22 J Opt 10.1088/2040-8986/ac5ece · Lawson24 Opt Mater Express 10.1364/OME.509434 · Lee13 APL 10.1063/1.4807141 · Lee25 arXiv:2510.14990 · Li23 JAP 10.1063/5.0142536 · Marcorini25 J Chem Phys 10.1063/5.0282855 · Njoroge02 JVST A 10.1116/1.1430249 · Nobile23 ACS Photonics 10.1021/acsphotonics.3c00620 · Nozard21 AIP Adv 10.1063/5.0058586 · Ohnishi94 J Jpn Inst Met 10.2320/jinstmet1952.58.5_576 · Orava12 Nat Mater 10.1038/nmat3275 · OravaA12 APL 10.1063/1.4748881 · Popescu24 Adv Mater 10.1002/adma.202400627 · Reifenberg07 APL 10.1063/1.2784169 · Reifenberg08 IEEE EDL 10.1109/LED.2008.2003012 · Ríos22 PhotoniX 10.1186/s43074-022-00070-4 · Ronneberger18 MRS Commun 10.1557/mrc.2018.131 · Schumacher16 Sci Rep 10.1038/srep27434 · Sebastian14 Nat Commun 10.1038/ncomms5314 · Senkader04 JAP 10.1063/1.1633984 · Sherchenkov09 J Optoelectron Adv Mater 11:26 · Sun25 Nat Commun 10.1038/s41467-025-59399-6 · Teo22 arXiv:2106.01169 · Vitale22 Adv Photonics Res 10.1002/adpr.202200202 · Wu25 arXiv:2502.11247 · Xu18 RSC Adv 10.1039/c8ra01382a · Yalon17 Sci Rep 10.1038/s41598-017-14498-3 · Zhang19 Nat Commun 10.1038/s41467-019-12196-4 · ZhangH19 ACS Photonics 10.1021/acsphotonics.9b00819 · ZhangY21 Nat Nanotechnol 10.1038/s41565-021-00881-9 · Zhao22 Adv Mater Interfaces 10.1002/admi.202200429 · Zheng18 Opt Mater Express 10.1364/OME.8.001551 · arXiv:2307.06216 (microheater test platform, GSST TTT nose)
