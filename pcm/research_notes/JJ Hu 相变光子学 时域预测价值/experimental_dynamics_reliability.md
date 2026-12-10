# Experimental dynamics and reliability of electrically switched PCM photonic devices (groups other than J. Hu's), 2019–2026

> Scope: microheater (doped Si, PIN, metal), ITO and graphene heaters; free-space pixels and waveguide devices. Papers led by other groups but with Juejun Hu as a co-author are included and marked **(Hu co-author)**. Papers led by Hu's group appear only as comparison points. "Full text read" means I read the paper text (arXiv, NSF PAR or repository PDF). "Abstract/snippet only" means I saw only the abstract or a search excerpt, so those numbers are less certain.

## 1. Time-resolved switching: who measured optical or electrical transients during RESET/SET, how, and on what timescales

### Takeaway
Few electrically switched PCM photonic papers record what happens *during* a pulse. Most read the optical state *between* pulses with a power meter, a spectrum sweep or a camera frame, usually with 1–2 s between pulses. The transients that have been measured are: heater heating and cooling of about 0.1–1 µs for doped-Si heaters (two-stage, ~3–60 µs, for a 100 µm Pt heater); an optical "dead time" of about 0.2–0.4 µs after ns pulses on GST; and crystallization that takes ns–µs for GST but ms to s for Sb2S3, for the first SET of Sb2Se3, and for large GSST pixels.

### Cited Findings
**A. Optical transmission recorded during electrical pulses (waveguide devices)**
- Oxford (Bhaskaran; Pernice and Youngblood co-authors), Zhou et al., *Nat. Commun.* 14, 2887 (2023). GST on a boron-implanted SOI waveguide microheater. They used a 50 ns, 7 V amorphization ("Write") pulse and a 200 ns, 3 V crystallization ("Erase") pulse. 90% of the output went to a high-speed photodetector (Newport 1811-FC) and a "fast-sampling oscilloscope" (Tektronix TDS7404) to capture the thermo-optic response; the paper's text does not state the bandwidth. During a pulse, the detector signal "first drops due to thermo-optical effect", reaches a minimum at the end of heating, then rises to a new equilibrium. Post-excitation dead times were **232 ns (Write) and 356 ns (Erase)**, and a full operation takes **282 ns and 556 ns** (full text read) — [arXiv 2304.14302](https://arxiv.org/pdf/2304.14302); [Nat. Commun. PDF](https://www.nature.com/articles/s41467-023-38473-x.pdf)
- UW (Majumdar), Fang et al., *Nat. Nanotechnol.* 17, 842 (2022) **(Hu co-author)**. Graphene heaters with GST or Sb2Se3. The "transient response of the switching was characterized using a **150 MHz fast photoreceiver** (Supplementary Fig. 9)". The main cycling data are transmission readings taken between pulses spaced **2 s** apart (full text read; I did not see the SI figure) — [UW PDF](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/Roger_Graphene_PCM_Nat_Nano.pdf)
- GWU (Sorger), Meng et al., *Light Sci. Appl.* 12, 189 (2023) **(Hu co-author)**. GSSe with W/WTi side heaters. They recorded a "real-time normalized optical power transmission trace" whose falling edge is at the µs level. The extinction-ratio change keeps evolving after the last setting pulse: **0.2 dB is reached after 0.5 ms, but a 6 dB change needs 500 ms**, a non-linear dependence that the authors tie to the PCM area being transformed (full text read) — [arXiv 2203.13337](https://arxiv.org/pdf/2203.13337)
- Southampton ORC (Gardes and Zeimpekis), Shoaa et al., *Opt. Express* 33(19), 41423 (2025). n-doped polysilicon heater with Sb2Se3 on SiN, giving a 0.43π phase shift (abstract only) — [eprints](https://eprints.soton.ac.uk/509794/). According to its listing, the accompanying public dataset holds the "temporal response under SET and RESET pulses", with an oscilloscope capturing the optical output (search-derived listing; I could not open the README, which returned 403) — [dataset record](https://eprints.soton.ac.uk/504626)

**B. Heater or film temperature transients**
- UMD (Ríos), with UConn (Pavlidis) doing thermoreflectance: Sun et al., *Nat. Commun.* 16, 4291 (2025) **(Hu co-author)**. They used **transient thermoreflectance imaging (TTI)**: a CCD with a pulsed 780 nm LED (625 nm on the PCM) and lock-in averaging, giving "**≈150 nm/pixel**" spatial and "**≈50 ns**" temporal resolution. Heaters were driven by a pulsed-IV system at 10% duty cycle. Measured results:
  - An 11 V, 400 ns pulse (95 ns rise, 80 ns fall) raised the heater by **365 K, to ~658 K**.
  - Cooling from the peak to the crystallization temperature took **115 ns in experiment versus 180 ns in the model**.
  - The surface reached 80% of its maximum temperature after **~800 ns** and steady state for pulses longer than **~2 µs**.
  - The highest temperature TTI could measure reliably was **800 K**, so melting could not be imaged.
  - A 14.5 V pulse melted the Si heater.

  (Preprint full text read) — [NSF PAR preprint](https://par.nsf.gov/servlets/purl/10531873); [Nat. Commun.](https://www.nature.com/articles/s41467-025-59399-6)
- Pitt (Youngblood), Nobile et al., *ACS Photonics* (2023), "Time-Resolved Temperature Mapping Leveraging the Strong Thermo-Optic Effect in Phase-Change Materials" **(Ríos and Hu co-authors)**. The thermometer is the volatile thermo-optic reflectance of crystalline GST, probed with a 637 nm CW laser (520 µW, ~10 µm spot). The receiver was a photodetector with a **200 MHz** transimpedance amplifier and an oscilloscope (Rigol MSO8204). They claim "sub-10 ns" resolution, but amplifier noise limited them in practice to **1 µs** pulses.
  - Doped-Si heater (19 × 40 µm²): **τ_heat = 815 ± 139 ns, τ_cool = 843 ± 159 ns**, against simulated values of 823 ± 45 ns and 843 ± 35 ns.
  - Pt heater (100 × 100 µm²): double-exponential response, with a fast pair of 4.64 µs (heating) and 2.76 µs (cooling) and a slow, substrate-related pair of 60.0 µs and 31.2 µs.
  - The method works only below GST melting (~600 °C) and only for crystalline GST.

  (Full text read via Europe PMC) — [PMC10588450](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10588450/)

**C. Optical pump–probe of material kinetics (not electrical, but sets the timescales)**
- Southampton (Muskens), Lawson et al., *J. Opt.* 24, 064013 (2022). Sb2Se3 films were written with a 488 nm pump and read with a 980 nm CW probe. "**Vitrification dynamics in the nanosecond range**", crystallization "**on millisecond time scales**", which is about 5 orders of magnitude slower. Amorphous marks were several hundred nm across (abstract read) — [arXiv 2111.13182](https://arxiv.org/abs/2111.13182). The detection chain was photodiode → low-noise amplifier → oscilloscope (Picoscope 5244D) with **200 MHz bandwidth and 1.75 ns rise time** (search excerpt of the full text) — [eprints PDF](https://eprints.soton.ac.uk/467619/1/Lawson_2022_J._Opt._24_064013.pdf)

**D. Event-level monitoring between pulses (the common case)**
- NASA Langley and MIT, Garud et al., *pss RRL* 18, 2400177 (2024) **(Hu co-author; Aryana co-first author)**. 180 nm GSST patterns on 150 × 150 and 200 × 200 µm² doped-Si heaters (MIT Lincoln Lab). A SWIR camera (FLIR A6262, 600–1700 nm, 800 nm long-pass filter) takes **one image before each pulse**. Heater resistance is followed with a multimeter, and the pulse shape is checked with an oscilloscope. Pulses:
  - Amorphization pulses are "on the order of **10 µs**" at **40–50 V**.
  - Crystallization pulses last **0.5–1 s**.
  - Optional priming is **six 200 ms pulses** ramping from 10 V up to the crystallization voltage.

  (Full text read) — [NSF PAR copy](https://par.nsf.gov/servlets/purl/10525094); [DOI](https://doi.org/10.1002/pssr.202400177); [arXiv 2404.14220](https://arxiv.org/pdf/2404.14220)
- UW, Chen et al., *Nat. Commun.* 14, 3465 (2023). The static transmission was read with a power meter (Keysight 81634B), and the "time traces" are taken at the pulse rate, with pulses 1 s apart (full text read) — [arXiv 2301.00468](https://arxiv.org/pdf/2301.00468)
- UW, the NEO-PGA preprint (2025), uses the same approach: a power-meter reading after each pulse, with pulses 1 s apart "to allow thermal stabilization". The authors say the spacing "can be readily decreased to ~1 ms" (full text read) — [arXiv 2506.18592](https://arxiv.org/pdf/2506.18592)
- Georgia Tech (Adibi), Abdollahramezani et al., *Nat. Commun.* 13, 1696 (2022). GST metasurface on a 12 × 12 µm², 50 nm W heater. Reflectance at 1640 nm was measured only between pulses; no time-resolved data, and the "few kHz" speed is a projection. Pulses were a 1.7 V, 200 µs double-exponential SET and a 3.8 V, 200 ns RESET with ~10 ns edges. The ~790 °C peak temperature and ~10 °C/ns cooling rate come only from COMSOL (full text read via ar5iv) — [ar5iv 2104.10381](https://ar5iv.labs.arxiv.org/html/2104.10381)

**E. Typical SET/RESET pulse conditions reported (electrical)**

| Material / heater | RESET (amorphize) | SET (crystallize) | Source |
|---|---|---|---|
| GST / B-implanted Si waveguide heater | 50 ns, 5.2–7 V (5.2–8.8 nJ) | 200 ns, 3 V (6.9 nJ) | [Zhou 2023](https://arxiv.org/pdf/2304.14302) |
| GST / graphene | 400 ns, 5 V | 100 µs + 120 µs trailing edge, 3 V | [Fang 2022](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/Roger_Graphene_PCM_Nat_Nano.pdf) |
| Sb2Se3 / graphene (ring) | 400 ns, 6.4–6.8 V | 100 µs + 120 µs trailing edge, 4 V | [Fang 2022](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/Roger_Graphene_PCM_Nat_Nano.pdf) |
| Sb2S3 / Si PIN | 1–3 × 150–500 ns, 7.5–9.6 V (device-dependent) | 2–3 × 200 ms, 1.6–2.7 V; first SET needs >0.5 ms, later ~100 µs | [Chen 2023](https://arxiv.org/pdf/2301.00468) |
| Sb2S3 / Si PIN (Intel 300 mm) | 500 ns, 7–14.7 V (three pulses in the directional coupler) | 200 ms at 3–5.5 V; 3 × 2 ms at 3.3 V in the 52,600-event endurance run | [Chen 2024 npj](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Intel_Large_Scale.pdf) |
| Sb2Se3 / Si PIN (nanostructured) | 400 ns, 2.83 V (33 nJ) | 1.5 ms, 1.28 V (25 µJ); ~80 µs after a few thousand cycles | [Dutta 2026](https://arxiv.org/pdf/2604.08637) |
| Sb2Se3 / Si PIN (NEO-PGA) | 400 ns, 7.9 V | 5 ms, 2.9 V | [Chen 2025](https://arxiv.org/pdf/2506.18592) |
| Sb2Se3 / doped-Si nanowires (SLM) | 1 µs, 11.6 V, 8 ns trailing edge (1.9 µJ) | 50 µs + 30 µs trailing edge, 3.6 V (11.1 µJ) | [Fang/Chen ACS Nano 2024](https://www2.ee.washington.edu/research/amlab/Papers_Journals/Rui_ACS_Nano_SLM.pdf) |
| Sb2Se3 / doped-Si bridges (UMD) | 500–600 ns, 12–12.96 V | 250 µs, 4.32–4.8 V | [Sun 2025](https://par.nsf.gov/servlets/purl/10531873) |
| GSST 30 nm / n-doped Si (AMF foundry) | 10 µs, 5.28–7.32 V (partial) | 10 ms, 4.32 V | [Sun 2025](https://par.nsf.gov/servlets/purl/10531873) |
| GSST 180 nm / 200 µm doped-Si pixel | ~10 µs, 40–50 V | 0.5–1 s (plus priming) | [Garud 2024](https://par.nsf.gov/servlets/purl/10525094) |
| Sb2Se3 / Si PN-junction ring (SJTU) | 360–500 ns, 10 V | 1 ms, 3 V | [Yang 2025](https://pic.sjtu.edu.cn/Upload/Paper/25.1.2%20Yang%20Xing-Phox.pdf) |
| Sb2Se3 / Si (Zhejiang BEOL, 200 mm foundry) | 500 ns, 7.15 V | 100 ms, 2.25 V | [Wei 2024](https://arxiv.org/pdf/2308.15723) |
| GST / W heater metasurface | 200 ns, 3.8 V | 200 µs, 1.7 V | [Abdollahramezani 2022](https://ar5iv.labs.arxiv.org/html/2104.10381) |
| Sb2Se3 / ITO on SiN | 20 µs (endurance) or 40 µs, 15.4 V (multilevel). This is my reading: the paper calls the short pulse "SET". | 600 µs, or 80 µs per step in gradual crystallization, 10.4 V. The RESET power is 0.0035 W/µm in the main text but 0.035 W/µm in the SI, and the energy figures also conflict. | [Yu 2026](https://arxiv.org/html/2604.11649v1) |

- Sb2S3 crystallization by electrical heating is slow, and the first crystallization is hardest. The authors could not crystallize with a 500 µs pulse "up to the material ablation voltage level". After the first long anneal, later crystallizations took "several hundreds of µs" (full text read) — [Chen 2023](https://arxiv.org/pdf/2301.00468)

### Inferences
- Detector bandwidths of 150–200 MHz and TTI's 50 ns frames match the scale of the 0.1 µs grid in this project's dataset. ns-scale structure, such as the 8 ns trailing edges, would need a finer grid.
- In the two papers that recorded in-pulse transmission (Zhou 2023, Nobile 2023), the signal during the pulse is dominated by the **volatile thermo-optic response**, not by the phase change. A forecasting task that must separate "temperature" from "phase" in the first 10 µs of an optical trace therefore addresses a real measurement ambiguity.
- In a 0–50 µs window, experiments show **RESET + quench** (pulses of 50 ns–10 µs) and heater thermal relaxation (~1 µs for small doped-Si heaters, tens of µs for large metal heaters). Most **SET pulses in practice are 50 µs to 1 s long**, and for large GSST pixels like Garud's, the platform the user's simulator is validated against, they are 0.5–1 s. A 50 µs window therefore cannot contain a complete SET event for realistic GSST pixels unless the crystallization physics differs from experiment.
- The ~0.8 µs heating and cooling constants from Nobile and the Sun TTI transients are measured targets that the simulator's thermal response could be checked against.

### Gaps
- I found no electrically switched GSST free-space pixel with a **time-resolved 1550 nm reflectance** trace recorded during the pulse. Garud images between pulses only, and Adibi measured at 1640 nm between pulses only.
- Fang 2022's transient (Supplementary Fig. 9) and Zhou 2023's oscilloscope traces: I did not read the SI. The exact sample rates and the transient shapes in numbers are unverified, and Zhou does not state the receiver or oscilloscope bandwidth in the text I read.
- Southampton's oscilloscope SET/RESET dataset (Shoaa 2025): its contents come from a repository listing seen through search, not opened.
- Brongersma (Stanford), Wang et al., *Nat. Nanotechnol.* 16, 667 (2021): an electrically switched GST antenna confirmed by TEM. Snippets gave no transient or cycle data — [arXiv 2008.12903](https://arxiv.org/pdf/2008.12903)

## 2. What is observable and what is not (heater resistance, on-chip optical monitoring, internal phase or temperature field)

### Takeaway
What experimenters observe is the optical output, either a single-port power or a camera image, plus the drive voltage and current. The **internal phase distribution is never observed during switching**. It is inferred afterwards from microscope colour, Raman, IR or SWIR camera contrast, SEM, AFM or EDS (TEM in a few cases). The temperature field can be mapped only **below about 600–800 K**: by TTI on the heater surface, by GST thermo-optic thermometry, or by steady-state Raman. None of these reach the melt.

### Cited Findings
- **Heater resistance is measured, but as a health and calibration signal, not as a calibrated in-pulse thermometer:**
  - Sun 2025 measured the average current of each 400 ns pulse with a pulsed-IV system. The doped-Si heater stays at **550–600 Ω below 7 V** and rises to **900–1200 Ω** at higher voltage, a non-linear response "typical of single-doped silicon heaters" — [Sun preprint](https://par.nsf.gov/servlets/purl/10531873)
  - Erickson et al., *Opt. Mater. Express* 13, 1677 (2023) **(Ríos and Hu co-authors)**, fit Raman temperature to T = T0 + aV + bV² "to account for both Joule heating and temperature-dependent device resistance" — [NSF PAR](https://par.nsf.gov/servlets/purl/10451260)
  - Garud 2024 logged heater resistance over the whole cycling run. Near the end it "decreased slightly but then increased drastically … due to the damage to the heater" — [Garud](https://par.nsf.gov/servlets/purl/10525094)
  - Yu 2026: the ITO heater's resistance rose by **~40% after ~40 M cycles**, and the pulse voltage was raised to keep peak power constant — [arXiv 2604.11649](https://arxiv.org/html/2604.11649v1)
- **Temperature field, measured:**
  - TTI, at 50 ns and 150 nm/pixel, gives heater-surface temperature only and is reliable only up to 800 K. The authors note that oxide cladding on foundry chips "could introduce thin film interference" that degrades TTI, so they used uncladded test heaters. Hotspot maps showed a 0.6 µm off-centre shift, attributed to metal-pad heat sinking — [Sun preprint](https://par.nsf.gov/servlets/purl/10531873)
  - GST thermo-optic thermometry works below ~600 °C and only in crystalline GST, because the thermo-optic response during amorphization differs. Its spatial resolution is limited by the 4.7 µm probe FWHM — [Nobile 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10588450/)
  - Raman thermometry (Horiba XploRA, 250 µW probe) is a steady-state technique with the heater held under DC bias — [Erickson 2023](https://par.nsf.gov/servlets/purl/10451260)
- **Phase state, measured after the fact:**
  - Sun 2025 measured amorphous-domain lengths of **2.7, 8.1 and 8.5 µm** in a GSST cell after 400 ns pulses of 15.5, 16 and 16.3 V, using optical-microscope colour, and confirmed the phase by Raman — [Sun preprint](https://par.nsf.gov/servlets/purl/10531873)
  - Garud's SWIR maps of ΔR = |R_cryst − R_amor| show the switched area evolving and delamination spreading — [Garud](https://par.nsf.gov/servlets/purl/10525094)
  - The UW SLM used IR camera images to see which pixels had switched — [ACS Nano 2024](https://www2.ee.washington.edu/research/amlab/Papers_Journals/Rui_ACS_Nano_SLM.pdf)
  - SEM and AFM were used to find heater damage — [Erickson 2023](https://par.nsf.gov/servlets/purl/10451260)
  - Post-cycling SEM of PCM islands — [Dutta 2026](https://arxiv.org/pdf/2604.08637)
  - EDS showed indium depletion in failed ITO heaters — [Yu 2026](https://arxiv.org/html/2604.11649v1)
  - TEM lattice fringes were used to confirm switching of single GST antennas — [Wang/Brongersma 2021](https://arxiv.org/pdf/2008.12903)
- **On-chip monitoring:**
  - Phase-change MRR transceivers from SJTU reuse the ring's PN junction as heater, modulator and in-resonator photodetector. The authors propose using that photocurrent as a real-time power monitor for feedback — [Yang 2025 PhotoniX](https://pic.sjtu.edu.cn/Upload/Paper/25.1.2%20Yang%20Xing-Phox.pdf)
  - NEO-PGA explicitly notes "the lack of in-circuit monitors" and used external power meters — [arXiv 2506.18592](https://arxiv.org/pdf/2506.18592)
- Reported confounders in the optical readout:
  - Fang 2022 needed a TEC because "temperature-induced drift of the resonance wavelength" caused a gradual increase in transmission over cycling — [Fang 2022](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/Roger_Graphene_PCM_Nat_Nano.pdf)
  - In Zhou 2023, the errors came from photodetection noise (**0.74–1.07%**) and light-source power drift (**1.82–4.31%**) — [Zhou 2023](https://arxiv.org/pdf/2304.14302)
  - In Chen 2023, fibre misalignment caused a ~1 dB loss excursion near event 500 — [Chen 2023](https://arxiv.org/pdf/2301.00468)
- Comparison point (Hu group): Popescu et al., "An Open-Source Multi-functional Testing Platform for Optical Phase Change Materials" (2023), describes a foundry-compatible Si microheater platform "for in situ measurement of structural, kinetic, optical, and thermal properties". Ríos, Aryana and Kim are co-authors (abstract only) — [arXiv 2307.06216](https://arxiv.org/abs/2307.06216)

### Inferences
- A forecasting task that hides the internal phase map matches experimental reality. The realistic inputs are drive V(t) and I(t), from which R(t) follows, plus one or a few optical channels. Free-space pixels can add a camera frame per event. TTI-style heater temperature exists only for **repetitive, lock-in-averaged** pulses, so it cannot follow individual stochastic switching events.
- Using the heater resistance as an in-pulse thermometer through its TCR seems to be an untapped observable. Pulsed-IV systems already record the current waveform, and Sun's 550→1200 Ω change shows a strong temperature signal. Learning the mapping from R(t) to T(t) is a plausible need. This is my inference: I found no paper that uses it this way.

### Gaps
- I found no in-situ observation of melt-front or crystal-growth dynamics during electrical switching of a photonic PCM cell: no time-resolved TEM, X-ray or Raman.
- No study calibrated heater TCR and used it to reconstruct the temperature transient of a PCM photonic device.

## 3. Multilevel programming: levels, accuracy, stochasticity, schemes, time to program

### Takeaway
Electrical multilevel operation now spans 4 to about 65 *reliably* distinguishable levels, with up to 284 "resolvable" ones. The schemes have converged on four types: (i) amplitude or width modulation of partial-amorphization pulses, (ii) trains of identical pulses, (iii) deterministic spatial schemes (many heaters, or engineered hotspots), and (iv) **closed-loop program-and-verify**. Open-loop repeatability is a few percent, and closed-loop reaches ~0.1%. Lab programming of one level is slow because pulses are spaced by seconds.

### Cited Findings
| Group / paper | Levels | Scheme | Precision / repeatability | Source |
|---|---|---|---|---|
| UW, Chen *Nat. Commun.* 2023 (Sb2S3, PIN) | **32 (5-bit)** | Near-identical 550 ns pulses at 9.65–9.85 V, number of pulses chosen dynamically | **0.50 ± 0.16 dB/step**; SD 0.16 dB over 5 repeats; identical pulses give stepwise levels | [arXiv 2301.00468](https://arxiv.org/pdf/2301.00468) |
| UW, NEO-PGA 2025 (Sb2Se3, PIN, MZI meshes) | Quasi-continuous, both directions | Closed-loop program-and-verify: read power, then send an amorphization or crystallization pulse and adapt its voltage | **~0.1% error** at a −15 dB target, against **~3.1%** open-loop (SD/mean over 3 cycles; open-loop 50 steps of 0.01 V) | [arXiv 2506.18592](https://arxiv.org/pdf/2506.18592) |
| UW, Fang *Nat. Nanotech.* 2022 (graphene) | 14 phase levels (Sb2Se3); 8 transmission levels ~1 dB apart; 7 (GST) | Monotonic RESET amplitude 5.5→6.4 V, 0.1 V steps, 400 ns | "Not entirely deterministic" over 5 iterations | [UW PDF](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/Roger_Graphene_PCM_Nat_Nano.pdf) |
| UW, Chen *npj Nanophotonics* 2024 (Sb2S3, Intel 300 mm) | 2^N from N segments (4 shown) | N interleaved PIN heaters, each segment fully switched | "Deterministic"; small SD over 5 repeats | [UW PDF](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Intel_Large_Scale.pdf) |
| UW/Stanford SLM, ACS Nano 2024 (Sb2Se3) | 10 | Switching meta-molecules one at a time | "Deterministic"; averaged over 9 cycles | [ACS Nano PDF](https://www2.ee.washington.edu/research/amlab/Papers_Journals/Rui_ACS_Nano_SLM.pdf) |
| Oxford, Zhou *Nat. Commun.* 2023 (GST) | **18 (>4-bit)** | PAM: 17 Write pulses of 50 ns stepping 6.8→5.2 V, then one Erase | Shown over 3 cycles; each cell "needs to be calibrated independently due to fabrication error"; multiplication SD ≤ 0.007 | [arXiv 2304.14302](https://arxiv.org/pdf/2304.14302) |
| GWU, Meng *LSA* 2023 (GSSe, WTi) **(Hu co-author)** | 16 (4-bit) | 15 heater pairs along one waveguide, each fully switching a segment (N+1 levels) | 0.75 dB/state, 12 dB total | [arXiv 2203.13337](https://arxiv.org/pdf/2203.13337) |
| UMD, Sun *Nat. Commun.* 2025 (Sb2Se3, GSST) **(Hu co-author)** | 7 repeatable levels over 27 cycles (published abstract); preprint shows 6–7 | Hotspot-engineered multi-bridge heaters plus pulse energy, so partial amorphization covers a set area | With flat hotspots, multilevel "disappear[s] within 2–3 full cycles"; with engineered hotspots, the first 3 cycles show "conditioning" and "the first two levels merged after 19 switching cycles" | [preprint](https://par.nsf.gov/servlets/purl/10531873); [published abstract via search](https://ideas.repec.org/a/nat/natcom/v16y2025i1d10.1038_s41467-025-59399-6.html) |
| Southampton ORC, Yu 2026 (Sb2Se3/ITO on SiN) | **284 resolvable** over ~27 dB (0.095 dB/step); **65 reliably distinguishable** | Gradual crystallization with repeated pulses | SD 0.057–0.127 dB; symbol error rate ~1.2×10⁻² at 65 levels | [arXiv 2604.11649](https://arxiv.org/html/2604.11649v1) |
| Zhejiang U./Westlake, Wei *Nat. Commun.* 2024 (BEOL, 200 mm foundry) | 36 (>5-bit) for Sb2Se3 MRR with 0.01 V steps; 7 or 13 arbitrary states for GSS4T1 (">7-bit" claimed for gradual modulation) | PVAFD (vary amplitude) or PVDFA (vary duration, 1 µs resolution, durations <100 ms) | Steps finer than 0.01 V "poses a significant challenge" | [arXiv 2308.15723](https://arxiv.org/pdf/2308.15723) |
| SJTU (L. Zhou), Yang *PhotoniX* 2025 (Sb2Se3 on PN-junction MRR) | Quasi-continuous over one FSR | 10 V pulses, width 360→447 ns in **1 ns steps** | **~10 pm** resonance resolution; resonance "does not return to the initial state due to the stochastic nature of the phase transition … local non-stoichiometry"; the target is approached "by a sequence of small pulses" | [SJTU PDF](https://pic.sjtu.edu.cn/Upload/Paper/25.1.2%20Yang%20Xing-Phox.pdf) |
| Georgia Tech (Adibi), Abdollahramezani 2022 (GST/W) | 4 intermediate + 2 end states (~20% crystallization steps) | Consecutive fixed-length, lower-voltage pulses | ±7.5% CI in the absorptive state ("non-homogeneous crystallization"); ±1% in the reflective state | [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.10381) |
| Georgia Tech (Adibi), Taghinejad *Opt. Express* 29, 20449 (2021) (GST/ITO bridges) | "Virtually any intermediate crystalline state" | Pulse assignment | Not quantified in the abstract | [arXiv 2003.04097](https://arxiv.org/pdf/2003.04097) |
| Zhejiang/Westlake, Wei *Adv. Photonics* 5, 046004 (2023) | 5-bit storage plus ns volatile modulation (PIN-diode MRR) | Not checked | Sources disagree on whether the PCM is Sb2Se3 or Sb2S3 | [SPIE AP](https://proceedings.spiedigitallibrary.org/journals/advanced-photonics/volume-5/issue-04/046004/Electrically-programmable-phase-change-photonic-memory-for-optical-neural-networks/10.1117/1.AP.5.4.046004.full) |

- **Closed-loop programming (Garud et al., NASA Langley + MIT, pss RRL 2024) (Hu co-author).**
  - Feedback signal: the mean reflectance of the PCM-covered area in a SWIR frame captured before each pulse.
  - Update rule: linear fits over 14 switching events (7 cycles) decide the next step, and the voltage moves by **0.25 V** at most. The step was chosen small "to stop damage before it propagates".
  - Stability check: the mean is tested for flatness over 28 events before the contrast target is raised.
  - Damage check: it tracks the "healthy switchable area" in pixels.
  - Validation: the algorithm reproduced a human operator's decisions on a 300-event manual run, then ran autonomously to >13,000 events.

  (Full text read) — [Garud](https://par.nsf.gov/servlets/purl/10525094)
- **Sources of stochasticity reported:**
  - Partial crystallization through nucleation is inherently random, so Sun 2025 moved to amorphizing a defined area instead — [Sun](https://par.nsf.gov/servlets/purl/10531873)
  - Sb2S3 has "two (or more) crystalline phases", so a single pulse gives "large state-to-state variations". Three identical pulses per switch were used to suppress this — [Chen 2023](https://arxiv.org/pdf/2301.00468)
  - Local non-stoichiometry — [Yang 2025](https://pic.sjtu.edu.cn/Upload/Paper/25.1.2%20Yang%20Xing-Phox.pdf)
  - The path to a given level differs from cycle to cycle even when the final level is reached — [NEO-PGA](https://arxiv.org/pdf/2506.18592)
- **Time to program a level:**
  - Device-level operations can be sub-µs (282 ns Write and 556 ns Erase for GST) — [Zhou 2023](https://arxiv.org/pdf/2304.14302)
  - Lab protocols space pulses by **1 s** ([Chen 2023](https://arxiv.org/pdf/2301.00468); [NEO-PGA](https://arxiv.org/pdf/2506.18592)) or **2 s** ([Fang 2022](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/Roger_Graphene_PCM_Nat_Nano.pdf); [SLM 2024](https://www2.ee.washington.edu/research/amlab/Papers_Journals/Rui_ACS_Nano_SLM.pdf))
  - SET steps take 1 ms ([SJTU](https://pic.sjtu.edu.cn/Upload/Paper/25.1.2%20Yang%20Xing-Phox.pdf)) to 200 ms ([Chen 2023](https://arxiv.org/pdf/2301.00468)). In GSSe, reaching a 6 dB level takes 500 ms ([Meng 2023](https://arxiv.org/pdf/2203.13337))
  - The UW SLM's two-step programming (crystallize everything, then amorphize selected pixels) costs up to **28.7 µJ** of excess energy in the worst case — [ACS Nano 2024](https://www2.ee.washington.edu/research/amlab/Papers_Journals/Rui_ACS_Nano_SLM.pdf)
- Simulation-only: Dwivedi et al. (INL Lyon, CNRS CROMA, CEA-Leti), arXiv Dec 2025. A segmented TiN heater with GeSe is predicted to give "hundreds of well-spaced phase levels". In the simulation, different points of the film cross melting at **594–824 ns** under the same pulse (full text read; no experiment) — [arXiv 2512.18800](https://arxiv.org/pdf/2512.18800)

### Inferences
- The clearest practical need is a model of the pulse-to-level map that depends on **the device and its history**, so that program-and-verify needs fewer iterations. Each iteration currently costs ~1 s, and open-loop error is ~3%. A forecaster that predicts the final level from the early part of an event could enable early stopping or "predict, then verify". This is my inference, consistent with NEO-PGA and Garud.
- Because levels drift with cycling (conditioning, merging levels), models trained on a single cycle will not transfer. Event-chain context, which the user's dataset already has, is necessary.

### Gaps
- Number of iterations and wall-clock time per programmed level in NEO-PGA: not stated in the text I read.
- I found no study that measured long-term **drift of intermediate levels** in electrically programmed devices (see Section 4).
- Wei 2023 (*Adv. Photonics*): material and level statistics not verified.
- The published Sun 2025 version gives "27 cycles × 7 levels" per its abstract, but I read only the July 2024 preprint, which reports 25+ cycles and ~200 events over 8 days.

## 4. Endurance, drift and aging: cycle counts, failure modes, variability

### Takeaway
Electrical endurance has gone from about 10³ cycles (2020–2023) to **10⁵–10⁸ cycles** in 2023–2026 preprints. The improvements came from passivated heaters, PCM patterning or segmentation, and wide-bandgap PCMs. The dominant failure modes are delamination, dewetting or ablation of continuous films, and **heater failure** (contact electromigration, PIN contact damage, W oxidation, ITO breakdown). Cycling is non-stationary: devices "condition" over the first tens to thousands of cycles, and the SET pulse needed shrinks. Long-term drift of the optical state has barely been measured.

### Cited Findings
**Cycle counts by heater and material (electrical unless noted)**

| Heater / PCM | Cycles or events | Notes | Source |
|---|---|---|---|
| Si PIN / Sb2Se3, 11 tapered islands on a ring | **>10⁸ cycles** (stopped before failure) | 1 continuous film ~3×10⁵; 11 non-tapered islands >4×10⁷; state checked at "logarithmically sampled intervals"; 3 devices per geometry | [Dutta 2026 (UW) (Hu co-author)](https://arxiv.org/pdf/2604.08637) |
| ITO (80 nm) / Sb2Se3 20 nm on SiN | **>1.4×10⁸ cycles** | Phase efficiency settles near 0.004 rad/µm after ~1 M cycles; fails by ITO breakdown; optics measured "only after a predefined number of electrical cycles" | [Yu 2026 (Southampton ORC + AUTh)](https://arxiv.org/html/2604.11649v1) |
| WTi + 600 nm Al2O3 / GSSe 30 nm | **5×10⁵** (heaters still working) | Bare W heaters failed at **10⁴** cycles from oxidation and deformation | [Meng 2023 (GWU) (Hu co-author)](https://arxiv.org/pdf/2203.13337) |
| Si PIN / Sb2S3 (Intel 300 mm wafer) | **52,600 events (26,300 cycles)**; ">5000 events with little degradation" | | [Chen 2024 npj (UW)](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Intel_Large_Scale.pdf) |
| Doped Si, 200 µm / GSST 180 nm line patterns | **>13,000 events** | Mixed blanket-film device: 7,000 events with spreading delamination | [Garud 2024 (NASA) (Hu co-author)](https://par.nsf.gov/servlets/purl/10525094) |
| Segmented Sb2Se3 switch (SJTU) | ~10⁴ cycles | Yang et al., *Adv. Funct. Mater.* 33, 2304601 (2023), as cited by Dutta 2026; not opened | [Dutta 2026 ref. 78](https://arxiv.org/pdf/2604.08637) |
| n-poly-Si / Sb2Se3 on SiN | 7,900 cycles of extinction-ratio data in the public dataset | Search-derived listing, unverified | [Southampton record](https://eprints.soton.ac.uk/504626) |
| Graphene / GST; Graphene / Sb2Se3 | 1,500 events; 2,000 events (">1,000 cycles") | Pulses 2 s apart | [Fang 2022 (UW) (Hu co-author)](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/Roger_Graphene_PCM_Nat_Nano.pdf) |
| Si PIN / Sb2S3 | >1,600 events | No significant degradation | [Chen 2023 (UW)](https://arxiv.org/pdf/2301.00468) |
| BEOL doped Si / GSS4T1; Sb2Se3 | 1,500 cycles; 500 events | 200 mm foundry chips | [Wei 2024 (Zhejiang)](https://arxiv.org/pdf/2308.15723) |
| Doped-Si nanowires / Sb2Se3 SLM | ~1,000 transitions | | [ACS Nano 2024 (UW/Stanford)](https://www2.ee.washington.edu/research/amlab/Papers_Journals/Rui_ACS_Nano_SLM.pdf) |
| Doped-Si bridges / Sb2Se3 | 25–27 cycles × 6–7 levels (~200 events over 8 days) | | [Sun 2025 (UMD)](https://par.nsf.gov/servlets/purl/10531873) |
| B-implanted Si / GST | 100 cycles (SI) | | [Zhou 2023 (Oxford)](https://arxiv.org/pdf/2304.14302) |
| W / GST metasurface | 50-cycle statistics | | [Adibi 2022](https://ar5iv.labs.arxiv.org/html/2104.10381) |
| Heater only (no PCM): doped Si vs PIN | **10⁷ pulses** at each width (1 µs, 10 µs, 1 ms; 50% duty) | PIN p++ contact damaged after the 1 ms set; doped heater undamaged | [Erickson 2023 (Pitt) (Ríos and Hu co-authors)](https://par.nsf.gov/servlets/purl/10451260) |
| *Optical (laser) switching*, Sb2Se3 film | **10⁷ cycles at 20 kHz** | Muskens group (abstract only) | [Lawson OME 2024](https://arxiv.org/pdf/2310.10252) |
| *Optical*, Sb2Se3 layers up to 200 nm | >10⁶ cycles | Blundell et al., *ACS Photonics* 12, 1382 (2025) (snippet only) | [eprints PDF](https://eprints.soton.ac.uk/501269/1/blundell-et-al-2025-ultracompact-programmable-silicon-photonics-using-layers-of-low-loss-phase-change-material-sb2se3.pdf) |

- Dutta 2026 states the earlier electrical record as "~10⁵ cycles", citing Meng 2023. Their conclusion's phrase "record-high endurance in the level of billion cycles" goes beyond their data, which show ~10⁸ — [arXiv 2604.08637](https://arxiv.org/pdf/2604.08637)

**Failure modes (observed)**
- **Delamination of blanket films.** Blanket GSST films delaminate and the "damage spreads to the other areas". Line and dot patterns resist this because the Al2O3/SiN cap bonds directly to the heater between patterns, "acting as pillars" — [Garud 2024](https://par.nsf.gov/servlets/purl/10525094)
- **Metal-contact electromigration** ("blackened regions") ended Garud's 13,000-event run, signalled by a drastic rise in heater resistance — [Garud 2024](https://par.nsf.gov/servlets/purl/10525094)
- **PIN-heater contact damage.** The p++ terminal was damaged at high temperature and current density, and AFM showed "the contact edge has completely delaminated". PIN heaters also varied much more from device to device than doped heaters — [Erickson 2023](https://par.nsf.gov/servlets/purl/10451260)
- **W heater oxidation and deformation** under fast thermal cycling. Moving to WTi with Al and a 600 nm Al2O3 cap fixed it — [Meng 2023](https://arxiv.org/pdf/2203.13337)
- **ITO heater electrical breakdown** with "localized conductive paths and indium depletion (EDS)". The authors attribute failure to the heater, not the PCM. Early-cycle variation (first ~1 M cycles) is attributed to stress and fatigue in the SiO2 cladding — [Yu 2026](https://arxiv.org/html/2604.11649v1)
- **Ablation.** In Sb2S3 with PIN heaters, ablation appears **1–1.2 V above the minimum amorphization voltage, and 0.5–0.7 V above the minimum crystallization voltage**, a narrow process window — [Chen 2024 npj](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Intel_Large_Scale.pdf). Ablation is also cited for high-voltage amorphizing pulses in [Sun 2025](https://par.nsf.gov/servlets/purl/10531873)
- **Elemental segregation and dewetting.** Dutta 2026 lists "delamination, dewetting, and elemental segregation" as limits and argues that smaller islands reduce stress and thermal gradients. Their own evidence is post-cycling SEM only — [arXiv 2604.08637](https://arxiv.org/pdf/2604.08637)
- **Loss of switchable volume.** In Sun 2025, levels merge after 19 cycles, and "less than a third of the PCM cell volume is switching reversibly" — [Sun](https://par.nsf.gov/servlets/purl/10531873). Incomplete amorphization or "thermal reflow" makes the a-Sb2S3 cross-port vary from −15 to −35 dB — [Chen 2023](https://arxiv.org/pdf/2301.00468)

**Conditioning and non-stationarity**
- In Sb2S3, the first SET needs more than 0.5 ms (a 500 µs pulse would not crystallize even at the ablation voltage). After the first long anneal, "several hundreds of µs" suffice — [Chen 2023](https://arxiv.org/pdf/2301.00468)
- In Sb2Se3, crystallization pulses shorten from 1.5 ms to ~80 µs "after the initial few thousand cycles", with "minor variations … first ~10–20 cycles" — [Dutta 2026](https://arxiv.org/pdf/2604.08637)
- Fang 2022 saw a ~0.5 dB contrast improvement around the 600th event with the pulse unchanged, attributed to "conditioning" — [Fang 2022](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/Roger_Graphene_PCM_Nat_Nano.pdf)
- In Garud's run, the switched area grew to >90% by about event 200, held steady, and then shrank as damage spread from event 399 onwards. The authors note PCMs "can experience drifts in their properties as they undergo thousands of switching cycles", which the closed loop corrects — [Garud 2024](https://par.nsf.gov/servlets/purl/10525094)

**Retention and drift of programmed levels**
- Sb2S3 stayed nonvolatile for more than 77 days — [Chen 2023](https://arxiv.org/pdf/2301.00468)
- Optically programmed GST (Ríos et al., *Sci. Adv.* 2019, Oxford/Münster/Exeter): "no measurable drift for up to 10⁴ s of constant measurement", attributed to the crystalline phase dominating the optical response (search excerpt) — [arXiv 1801.06228](https://arxiv.org/pdf/1801.06228)

**Variability between cycles and between devices**
- Zhou 2023 calibrated each cell separately because of heater fabrication error — [Zhou 2023](https://arxiv.org/pdf/2304.14302)
- AMF foundry heaters measured 420–450 Ω (n-doped) and 5.5–6 kΩ (p-doped) — [Sun 2025](https://par.nsf.gov/servlets/purl/10531873)
- Meng's chosen voltage range "takes into consideration the fabrication variability of micro-heaters" — [Meng 2023](https://arxiv.org/pdf/2203.13337)
- The W patch's resistance varied randomly — [Adibi 2022](https://ar5iv.labs.arxiv.org/html/2104.10381)
- PIN heaters showed "a large degree of randomness" in I–V — [Erickson 2023](https://par.nsf.gov/servlets/purl/10451260)

### Inferences
- In the long-endurance reports, the **heater** fails first. Heater resistance and optical-contrast trends (Garud's regression logic) are therefore the natural signals for health monitoring and remaining-life prediction, an ML need where the user's time-series models could help. This is my inference.
- Non-stationary switching kinetics (shrinking SET pulses, conditioning) are not captured by a simulator with fixed nucleation and growth parameters. A realistic dataset could add slow, cycle-dependent drift in kinetics, heater resistance and switchable volume.

### Gaps
- Most endurance data are **sampled**: log-spaced in Dutta, optical checks every N cycles in Yu. No study publishes every cycle's waveform at 10⁶ or more cycles.
- I found no systematic study of **drift over time of electrically programmed intermediate levels** in GSST, Sb2Se3 or Sb2S3 photonic devices, beyond binary nonvolatility checks (Chen 2023).
- TEM or EDS evidence of segregation in Sb2Se3 photonic devices after electrical cycling: cited as a mechanism (Dutta 2026) but not shown in the documents I read.
- The SJTU segmented-Sb2Se3 paper (~10⁴ cycles) and HUST work (Xia et al., *ACS Photonics* 11, 723 (2024), cited by Dutta 2026) were not opened.

## 5. Arrays and crosstalk: large-scale PCM arrays and thermal crosstalk

### Takeaway
Electrically programmed PCM photonic systems are still **small**. Outside Hu's group, the largest independently addressed sets I found are 17 SLM pixels, Sb2Se3 MZI meshes with up to 7 programmed MZIs (forming a 4×4 circuit-switch fabric), and a 4-ring WDM transceiver. Thermal crosstalk is reported mainly as a **SET (crystallization) problem**: the threshold is low (~200 °C) and pulses are long. Groups work around it by sequencing (crystallize everything, then amorphize selected elements) or by spacing segments ~1 µm apart. Melt-quench amorphization is described as crosstalk-free.

### Cited Findings
- **UW/Stanford Sb2Se3 SLM (ACS Nano 18, 11245 (2024))**
  - 17 independently wired meta-molecules (pixels) at 1.8 µm pitch, driven through doped-Si nanowire heaters.
  - Using crystallization to switch a single channel produced "large crosstalk", attributed to "longer crystallization pulses … more severe thermal dispersion" and the low crystallization threshold (~200 °C, against ~620 °C for amorphization).
  - Hence the two-step scheme (crystallize all, then amorphize selected pixels). The proposed remedies are thermal isolation by 2D-material layers or BOX undercut.

  (Full text read) — [ACS Nano PDF](https://www2.ee.washington.edu/research/amlab/Papers_Journals/Rui_ACS_Nano_SLM.pdf)
- **UW 300 mm platform:** Sb2S3 segments were "separated by 1 µm" to avoid thermal crosstalk, and interleaved heaters were given opposite polarity "to reduce unwanted crosstalk". The authors state that electrically controlled PCM PICs "are still either in a single-device level … or a very small scale" — [Chen 2024 npj](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Intel_Large_Scale.pdf)
- **NEO-PGA (UW, 2025):** Sb2Se3 circulating meshes (1 × 2 rectangular MZI meshes implementing a 4 × 4 optical circuit-switch fabric; programmed MZIs are labelled up to M7), a forward-only mesh and coupled rings. While Ring 2 was programmed, "the resonance of Ring 1 is unperturbed", which the authors take as validating crosstalk-free operation. Optical routing crosstalk was below −25 dB on most ports. Reversible phase shift was limited to ~0.23π — [arXiv 2506.18592](https://arxiv.org/pdf/2506.18592)
- **SJTU four-channel MRR WDM transceiver (PhotoniX 2025):** Sb2Se3 on the PN junctions; 100 Gbps OOK per ring, 400 Gbps in total; modulation and detection essentially unchanged by the PCM — [SJTU PDF](https://pic.sjtu.edu.cn/Upload/Paper/25.1.2%20Yang%20Xing-Phox.pdf). The journal reference is given as both "6, 16" ([Dutta ref. 83](https://arxiv.org/pdf/2604.08637)) and "6, 17" (search listing); this is unresolved.
- **Oxford photonic-electronic dot-product engine (2023):** electrically programmed GST weights used for parallel multiplication and edge detection in a CNN; four photodetection channels are reported — [arXiv 2304.14302](https://arxiv.org/pdf/2304.14302)
- **Zhejiang BEOL (2024):** PCMs added post-process to 200 mm foundry chips without changing the PDK library. This supports array-scale manufacturability, though the reported devices are individual — [arXiv 2308.15723](https://arxiv.org/pdf/2308.15723)
- **Garud 2024:** chips carry arrays of patterned PCM devices on 150–200 µm heaters, but these are pixels, not individually addressed elements — [Garud](https://par.nsf.gov/servlets/purl/10525094)
- **Adibi 2022:** a 17×17 meta-atom array on one W heater, all switched together — [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.10381)
- **Nikdast (Colorado State)** with Shafiee, Charbonnier, Yao and Pasricha: *J. Opt. Microsyst.* 4(3), 031208 (2024). A *systematic simulation and design study* of PCM–silicon-photonics co-integration for photonic memory, stating that PCM devices can offer low thermal crosstalk with zero static power. No experimental crosstalk data (snippet only) — [SPIE PDF](https://spiedigitallibrary.org/journals/journal-of-optical-microsystems/volume-4/issue-03/031208/Programmable-phase-change-materials-and-silicon-photonics-co-integration-for/10.1117/1.JOM.4.3.031208.pdf)
- **Comparison point (Hu group):** a 2D pixel-addressable mid-IR transmissive SLM. It uses BEOL PCMs on foundry Si microheater arrays with multilayer interconnects and per-pixel Si diode selectors against sneak paths (arXiv Nov 2025; *Nat. Commun.* version reportedly 2026; snippet only) — [arXiv 2511.03583](https://arxiv.org/pdf/2511.03583)

### Inferences
- A model that predicts the temperature rise in neighbouring cells during **long SET pulses** addresses the crosstalk problem these papers actually report. RESET crosstalk is generally reported as negligible.
- Electrically addressed arrays outside Hu's group number a few to ~17 elements, so array-level datasets are small. Simulation-generated array data fills a real gap but cannot yet be checked against large-array measurements.

### Gaps
- I found no measured, quantitative crosstalk-versus-distance study (temperature or phase shift on a neighbour as a function of pitch) for PCM heaters in non-Hu work. The SLM paper's quantitative data are in an SI I did not read (Figs. S9–S10).
- For Pernice (Münster/Heidelberg), I found no 2023–2026 electrically programmed PCM array paper he led. His electrical work appears as co-authorship (Zhou 2023, Farmakidis 2019); his PCM tensor-core work (2021) used optical programming. The search coverage is limited.
- I did not find the Southampton SiN paper's crosstalk statement about parasitic phase shifts in neighbouring SiN devices beyond a search excerpt.

## 6. Data volume, devices per study, and public datasets

### Takeaway
A typical paper reports **one to a few devices per configuration** and **tens to a few thousand switching events** per device, read as one static value per event. Endurance runs of 10⁵ to 10⁸ cycles are sparsely sampled. Recorded in-pulse waveforms are rare. Public data exist but are small: one Southampton dataset that reportedly includes oscilloscope SET/RESET transients, a UMD raw-data plus thermoreflectance bundle, and a Southampton optical-endurance set. **I found no labelled, large-scale dataset of switching transients.**

### Cited Findings
- Events per device:
  - [Sun 2025](https://par.nsf.gov/servlets/purl/10531873): ~200 events over 8 days.
  - [Zhou 2023](https://arxiv.org/pdf/2304.14302): 3 multilevel cycles, 100 binary cycles, 784 multiplications.
  - [Fang 2022](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/Roger_Graphene_PCM_Nat_Nano.pdf): 1,500 and 2,000 events.
  - [Chen 2023](https://arxiv.org/pdf/2301.00468): 1,600 events.
  - [Chen 2024](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Intel_Large_Scale.pdf): 52,600 events.
  - [Garud 2024](https://par.nsf.gov/servlets/purl/10525094): **>13,000 events, each with a SWIR image**. This is the largest per-event, image-resolved record I found, and it is on the same GSST/doped-Si pixel platform as the user's simulator.
  - [Meng 2023](https://arxiv.org/pdf/2203.13337): 5×10⁵ bi-state cycles.
  - [Dutta 2026](https://arxiv.org/pdf/2604.08637) and [Yu 2026](https://arxiv.org/html/2604.11649v1): ~10⁸ cycles, sampled.
- Devices per study:
  - Erickson measured "only two devices of each doping level", plus groups of four PIN devices — [Erickson 2023](https://par.nsf.gov/servlets/purl/10451260)
  - Dutta reports error bars over three devices per taper length — [Dutta 2026](https://arxiv.org/pdf/2604.08637)
  - Adibi's switching results come from a single meta-switch — [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.10381)
  - Garud repeated the run on "another similar pad" (SI) — [Garud](https://par.nsf.gov/servlets/purl/10525094)
- **Public data and code:**
  - UMD DRUM, "Data and simulation files" for the hotspot paper (Sun and Lian, 2025): COMSOL .mph, Lumerical .fsp, `all_raw_data.opj` (224.6 MB), `thermoreflectance.xlsx` (1.29 MB); licence CC BY-NC-SA 3.0 US — [DRUM record](https://drum.lib.umd.edu/items/e9cc664b-c9dd-4e54-8cf3-872ffdd7bd86/full)
  - Southampton DOI 10.5258/SOTON/D3606 (July 2025, for Shoaa et al. *Opt. Express* 2025). Reportedly contains spectra over three cycles, "temporal response under SET and RESET pulses" captured by oscilloscope, and extinction ratio over **7,900 cycles** at ~22 °C (search-derived; README not opened, 403) — [record](https://eprints.soton.ac.uk/504626)
  - Southampton DOI 10.5258/SOTON/D2790, the dataset for Lawson et al. *OME* 2024, optical switching beyond 10⁶ cycles — [record](https://eprints.soton.ac.uk/488408/)
  - NEO-PGA simulation code: `github.com/charey6/self-configurablePIC-simulation` (stated in the paper; not checked) — [arXiv 2506.18592](https://arxiv.org/pdf/2506.18592)
  - Garud: the algorithm source is "in Note S4" on GitHub (not checked). The data are "available from the corresponding author upon reasonable request" — [Garud](https://par.nsf.gov/servlets/purl/10525094)

### Group coverage summary (2019–2026, emphasis 2023–2026)
| Group | Key papers (year) | Heater / PCM | Informs |
|---|---|---|---|
| Ríos (UMD) | Sun *Nat. Commun.* 2025 (with Pavlidis, UConn); co-author on Erickson 2023 and Nobile 2023 | Doped-Si bridges; Sb2Se3, GSST; AMF foundry | TTI transients, deterministic multilevel, conditioning, DRUM data |
| Majumdar (UW: Fang, Chen, Zheng, Dutta, Tara) | Fang *Nat. Nanotech.* 2022; Chen *Nat. Commun.* 2023; Chen *npj Nanophoton.* 2024; Fang/Chen *ACS Nano* 2024; NEO-PGA 2025; Dutta 2026 | Graphene, PIN, doped-Si nanowires; GST, Sb2S3, Sb2Se3 | 5-bit operation, program-and-verify, 10⁸ endurance, SLM crosstalk |
| Youngblood (Pitt) | Erickson *OME* 2023; Nobile *ACS Photonics* 2023; co-author on Zhou 2023 and Sun 2025 | Doped vs PIN Si, Pt; GST thermometry | Heater endurance (10⁷ pulses), µs thermal time constants |
| Bhaskaran (Oxford) | Zhou *Nat. Commun.* 2023; Farmakidis *Sci. Adv.* 2019 (plasmonic nanogap GST, electrically and optically addressable) | B-implanted Si; GST | Transients during pulses (dead times), 4-bit PAM — [Farmakidis](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6884412/) |
| Pernice (Münster/Heidelberg) | Co-author on the Oxford papers | — | No electrically programmed lead paper found (gap) |
| Nikdast (CSU) | *JOM* 2024 systematic study | Simulation | Crosstalk and loss design, not experimental |
| NASA Langley (Kim, Aryana) + MIT | Garud *pss RRL* 2024 | Doped-Si 150–200 µm pixels; GSST | Closed-loop camera feedback, 13k events, delamination |
| Adibi (Georgia Tech) | Abdollahramezani *Nat. Commun.* 2022; Taghinejad *OE* 2021 | W, ITO; GST | Metasurface multilevel; no transients |
| Muskens (Southampton) | Lawson *J. Opt.* 2022, *OME* 2024; Blundell *ACS Photonics* 2025 | Optical switching; Sb2Se3 | ns amorphization vs ms crystallization; 10⁷ optical cycles |
| Gardes/Zeimpekis (Southampton ORC) | Shoaa *OE* 2025; Yu arXiv 2026 | n-poly-Si, ITO on SiN; Sb2Se3 | 1.4×10⁸ cycles, 65 levels, public transient dataset |
| Sorger (GWU) | Meng *LSA* 2023 | W/WTi; GSSe | 5×10⁵ cycles, heater oxidation, slow optical settling |
| Lin/Li (Zhejiang U., Westlake) | Wei *Nat. Commun.* 2024; Wei *Adv. Photonics* 2023 | BEOL on 200 mm foundry chips; Sb2Se3, GSS4T1 | 36 levels, PWM, 1,500 cycles |
| L. Zhou (SJTU) | Yang *PhotoniX* 2025; Yang *AFM* 2023 (cited); Wu *Nanophotonics* 2022 (GST Fabry–Pérot, Si heater) | PN-junction MRR; Sb2Se3 | ~10 pm trimming, stochastic, 4-ring transceiver — [Wu 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11501755/) |
| Brongersma (Stanford) | Wang *Nat. Nanotech.* 2021 | Ag strip; GST antennas | TEM after switching |
| CEA-Leti/CNRS (Pavanello) | Dwivedi arXiv 2025 | TiN segmented heater; GeSe | Simulation only |

### Inferences
- Real per-device datasets are smaller than the user's simulated corpus by orders of magnitude, and they mostly hold one static value per event. The user's simulator can provide **dense, labelled transients with the hidden phase map**, which experiments cannot. The two public sets with real time-domain or thermoreflectance data (Southampton D3606 and UMD DRUM) are the natural sim-to-real validation targets. This is my inference.

### Gaps
- I could not open the Southampton dataset READMEs (403). The sampling rate, record length and number of transient waveforms in D3606 are unverified.
- I found no Zenodo or Figshare datasets of PCM photonic switching, and no community benchmark.
- Chinese groups beyond ZJU/Westlake and SJTU (for example HUST, Peking University, Tsinghua) were not covered in depth. Xia et al. 2024 (HUST, ACS Photonics) is known only from a citation.
