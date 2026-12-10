# Juejun (JJ) Hu group (MIT DMSE) and phase-change-material (PCM) photonics, 2019–2026 (emphasis 2021–2026)

## Which materials and device types have they demonstrated, with years, venues and key figures of merit?

### Takeaway
The Hu group (with Tian Gu as co-PI) built its PCM programme on its own low-loss alloy GSST (Ge2Sb2Se4Te1, 2019). From 2021 it moved to electrothermally switched devices on doped-Si (SOI) microheaters: reflective metasurfaces on metal heaters (2021), Sb2Se3 waveguide phase shifters on 90-nm foundry SOI (2022), large-area (150–200 µm) transmissive GSST metasurfaces/filters (2024), and a 6×6 diode-selected, crossbar-addressed mid-IR spatial light modulator on AIM Photonics wafers (Nat. Commun. 2026). Most graphene, PIN, multilevel-waveguide and visible-Sb2S3 results that carry Hu's name are led by collaborators (Majumdar/UW, Ríos/UMD, Youngblood/Pitt, Sorger/GWU), with Hu as a co-author.

### Cited Findings
**How the inventory was built and how authorship was checked**
- The inventory comes from OpenAlex's disambiguated author record for Juejun Hu (A5111985787; ORCID 0000-0002-7233-3918). It holds 337 works since 2019, and 121 of them match PCM keywords. Tian Gu's record (A5040744605) was also searched. Every item below shows Hu and/or Gu in its author list. Tags: **[Hu-led]** means an MIT Hu/Gu-group first author with Hu or Gu as last or corresponding author. **[Collab-led]** means another PI's group leads and Hu is a co-author. — [OpenAlex works query](https://api.openalex.org/works?filter=author.id:A5111985787,from_publication_date:2019-01-01); [arXiv author query](https://export.arxiv.org/api/query?search_query=au:%22Juejun+Hu%22)
- PCM-keyword works per year in OpenAlex: 2019: 12, 2020: 11, 2021: 17, 2022: 20, 2023: 16, 2024: 24, 2025: 6, 2026: 15. The low 2025 count may be an indexing lag. — [OpenAlex works query](https://api.openalex.org/works?filter=author.id:A5111985787,from_publication_date:2019-01-01)

**Materials**
- **GSST (Ge2Sb2Se4Te1)**, the group's flagship O-PCM, was introduced in Zhang et al., Nat. Commun. 10, 4279 (2019) [Hu-led]. An MIT thesis from the lab reports broadband low loss over 1–18.5 µm and Δn = 2.0. — [Zhang 2019](https://doi.org/10.1038/s41467-019-12196-4); [MIT DSpace thesis](https://dspace.mit.edu/entities/publication/255645ed-a818-4575-aee3-a160fd2f93b4)
- **Sb2Se3** has Δn ≈ 0.77 with "vanishingly small losses" at 1550 nm. It is used for phase-only waveguide devices (Ríos et al., PhotoniX 2022). **Sb2S3** is used in later heater and meta-grating designs (Opt. Lett. 2026; visible metasurface, UW-led). **GST-225** appears mainly in modeling and comparison studies (Aryana OME 2023; SPIE 2024). **GSSe (Ge2Sb2Se5)** appears in Sorger-led photonic memory (LSA 2023). — [Ríos 2022 arXiv](https://arxiv.org/abs/2105.06010); [Popescu OL 2026](https://doi.org/10.1364/ol.597158); [Aryana OME 2023](https://doi.org/10.1364/ome.503178); [Meng LSA 2023](https://doi.org/10.1038/s41377-023-01213-3)
- Material and property studies:
  - GSST thermal conductivity, specific heat and boundary conductance from room temperature to 400 °C. Hopkins/UVA-led; Hu co-author. — [Aryana Nat. Commun. 2021](https://doi.org/10.1038/s41467-021-27121-x)
  - Optical constants of GST, Sb2Se3 and Sb2S3 over 0.3–40 µm, with TDTR thermal conductivity up to 320 °C. Sb2Se3 and Sb2S3 thermal conductivity rises about 4× on crystallization. Hopkins-led. — [Aryana OME 2023](https://doi.org/10.1364/ome.503178)
  - Solution-processed GSST and Sb2Se3. UCF/Richardson-led. — [Kang Sci. Rep. 2024](https://doi.org/10.1038/s41598-024-69045-8); [Wiedeman OME 2024](https://doi.org/10.1364/ome.542387); [Sharma JOM 2024](https://doi.org/10.1117/1.jom.4.3.031203)
  - Si–Sb2Se3 nanocomposites. Ríos/UMD-led. — [Lee AOM 2026](https://doi.org/10.1002/adom.202503389)

**Device demonstrations and figures of merit, chronological**

| Year / venue | Device (tag) | Material, heater | Key figures of merit | Source |
|---|---|---|---|---|
| 2021 (online 2020), Adv. Photonics Res. 2, 2000034 | Graphene-heater switching [Hu-led; Ríos first author, then an MIT postdoc] | GSST on undoped-graphene microheater, Si3N4 platform | 4 crystallinity levels, tracked in real time by in-situ Raman. Amorphization: 7.5 V, 13 µs, 111.8 ± 14.3 nJ. Crystallization: 6 V, 20 ms (1.5 ms trailing edge), 110.4 ± 14.0 µJ. Includes a 3D model of current saturation, and neural-network-designed GSST meta-atoms with 2π phase coverage | [arXiv 2007.07944](https://arxiv.org/abs/2007.07944); [DOI](https://doi.org/10.1002/adpr.202000034) |
| 2021, Nat. Commun. 12, 1225 | Reconfigurable all-dielectric metalens [Gu/Hu-led] | GSST meta-atoms | Focusing efficiency >20% in both states; switching contrast ratio 29.5 dB | [arXiv 1911.12970](https://arxiv.org/abs/1911.12970); [DOI](https://doi.org/10.1038/s41467-021-21440-9) |
| 2021, Nat. Nanotechnol. 16, 661 | Electrically reconfigurable reflective metasurface [Hu-led] | GSST meta-atoms on a metal heater that also acts as the reflector | Absolute reflectance contrast 40% at 1.49 µm. ΔR/R up to 400% at 1.43 µm. "Half-octave" spectral tuning. Quasi-continuous multistate tuning set by crystallization pulse voltage. Cycle-to-cycle variation 3.5% over 40 cycles. Aperture up to 0.4 × 0.4 mm. Crystallization: 500 ms, <12 V. Amorphization: 20–23 V, 5 µs (see Gaps). Heater temperature 550–630 K (crystallization) and 1020 K (amorphization). Beam-steering demonstration | [arXiv 2008.06659](https://arxiv.org/abs/2008.06659); [DOI](https://doi.org/10.1038/s41565-021-00881-9) |
| 2021, ACS Photonics | Transient (one-shot) tap couplers for wafer-level testing [Hu-led] | O-PCM on Si and SiN | Turned "off" by a 280 °C wafer anneal, leaving 0.01 dB residual loss | [DOI](https://doi.org/10.1021/acsphotonics.1c00374) |
| 2021, Laser Photonics Rev. | Nonlinear MWIR metasurface [Collab-led: Razzari, INRS] | GSST cylinders | 30-fold third-harmonic-generation enhancement | [DOI](https://doi.org/10.1002/lpor.202000373) |
| 2021 CLEO/Europe, IPC | Foundry heater arrays [Hu-led, Ríos first] | GSST and Sb2Se3 on doped-SOI heaters from a 90-nm foundry | Reversible switching of transmissive metasurfaces and waveguide devices | [IPC 2021](https://doi.org/10.1109/ipc48725.2021.9593078); [CLEO/EU 2021](https://doi.org/10.1109/cleo/europe-eqec52157.2021.9541979) |
| 2022, PhotoniX 3, 26 | Ultra-compact nonvolatile phase shifter [Hu last author; Ríos and Du co-first; the arXiv lists Ríos, Du and Vitale as contacts] | Sb2Se3 on a doped-Si waveguide heater (n ≈ 4×10¹⁸ cm⁻³, ~1 kΩ), 200-mm wafers, 90-nm CMOS foundry | 0.09π/µm; 0.3 dB/π insertion loss (about 0.2 dB/π excess). Amorphization: 21 V on the device (10.8 V set on the generator), 7.8 mA, 400 ns. Crystallization: 6.2 V (3.2 V set), 3 mA, 0.1–1 ms. Thermal decay about 400 ns. The longest pulse that still amorphizes is about 1 µs. MZI switched 250 events (125 cycles); extinction ratio 15 dB, or 22 dB in time-domain measurements. One-step partial amorphization with 800–1050 ns pulses at 388 nJ, compared with 176 nJ full amorphization plus 4–38 µJ partial crystallization | [arXiv 2105.06010](https://arxiv.org/abs/2105.06010); [DOI](https://doi.org/10.1186/s43074-022-00070-4) |
| 2022, Adv. Photonics Res. | Sputtered GSST on FDSOI heaters [Collab-led: Vitale, MIT Lincoln Laboratory; Hu last author] | GSST, Raman | No qualitative change in the Raman spectrum over 1000 cycles. After several hundred cycles recrystallization is less complete, attributed to dewetting during amorphization. GSST-coated Si MZI | [DOI](https://doi.org/10.1002/adpr.202200202) |
| 2022, Adv. Opt. Mater. | Reconfigurable parfocal zoom metalens [Gu last author, Hu co-author] | PCM (mid-IR embodiment) | 10× parfocal zoom | [DOI](https://doi.org/10.1002/adom.202200721) |
| 2022, Nat. Nanotechnol. 17, 842 | Graphene-heater PCM silicon photonics [Collab-led: Majumdar, UW; Hu co-author] | Sb2Se3 on graphene | Switching energy density 8.7 aJ nm⁻³; >1000 cycles (figures as summarized in the 2025 thermal review) | [DOI](https://doi.org/10.1038/s41565-022-01153-w); [Aryana review, NSF PAR](https://par.nsf.gov/servlets/purl/10624940) |
| 2023, Light Sci. Appl. | Multilevel photonic RAM [Collab-led: Sorger, GWU; Hu co-author] | GSSe, dual microheaters | 4-bit memory; 0.2 dB/µm modulation; 0.12 dB total insertion loss; about 0.5 million cycles | [DOI](https://doi.org/10.1038/s41377-023-01213-3) |
| 2023, Nano Lett. | Racetrack resonator with independent coupling and phase control [Collab-led: Majumdar; Hu co-author] | Sb2Se3, 33-µm unit | Insertion loss about 0.36 dB; extinction ratio about 15 dB; >50 nm bandwidth; >1000 cycles across nine switches | [DOI](https://doi.org/10.1021/acs.nanolett.3c03353) |
| 2024, Adv. Mater. 2400627 | Electrically reconfigurable transmissive metasurface filter [first author Popescu (MIT); Hu second-to-last; H. J. Kim (NASA) last] | ~370 nm GSST fishnet on a doped-SOI heater (42 Ω/□), 200 × 200 µm device; the arXiv text says the effective switching area is 120 × 120 µm | 5.5 dB transmission contrast near 1.43 µm. 1250 cycles before accelerated degradation. Amorphization: 45 V, 10 µs. Crystallization: priming pulses of 200 ms rising 10→16 V, then 18 V for 1 s | [arXiv 2312.10468](https://arxiv.org/abs/2312.10468); [DOI](https://doi.org/10.1002/adma.202400627) |
| 2024, pss RRL | Adaptive-pulse endurance study [NASA-led, H. J. Kim corresponding; Hu and Gu co-authors] | 180 nm GSST; 150 and 200 µm doped-Si heaters | >13,000 switching events with line-patterned GSST (details in Q2/Q6) | [arXiv 2404.14220](https://arxiv.org/abs/2404.14220); [DOI](https://doi.org/10.1002/pssr.202400177) |
| 2024, Adv. Opt. Mater. 2402751 | Failure mechanisms and endurance [Hu-led] | 180 nm GSST dot arrays; 20 nm ALD Al2O3 plus 800 nm sputtered SiNx; 150 × 150 µm SOI heater | About 67,500 cycles, ended by failure of the Al contact. Previous record for this configuration: 1,250 | [arXiv 2409.12313](https://arxiv.org/abs/2409.12313); [DOI](https://doi.org/10.1002/adom.202402751) |
| 2024, J. Opt. Microsystems | Slot-waveguide 2×2 switch, design only [Hu-group: Dao, Hu, Soref] | PCM with single-layer graphene heater | Simulated crosstalk down to −24 dB at 1550 nm; >55 nm bandwidth at 0.3 dB insertion loss | [arXiv 2405.07809](https://arxiv.org/abs/2405.07809); [DOI](https://doi.org/10.1117/1.jom.4.3.031204) |
| 2025, Nat. Commun. 16 | Deterministic multilevel switching through hotspot-engineered heaters [Collab-led: Ríos, UMD; Hu co-author] | Sb2Se3 or GSST on foundry doped-Si heaters | 7 repeatable levels, each over 27 cycles; transient thermoreflectance imaging (TTI) | [arXiv 2407.00059](https://arxiv.org/abs/2407.00059); [DOI](https://doi.org/10.1038/s41467-025-59399-6) |
| 2026, Nat. Commun. 17, 8393 | **2D pixel-addressable transmissive mid-IR SLM** [Hu-led] | 220 nm GSST "fishnet" guided-mode-resonance metasurface, with BEOL integration on AIM Photonics Active Silicon (220 nm Si, 2 µm BOX) | 6×6 array at 400 µm pitch; 60 × 20 µm switched area per pixel. Each pixel's heater is in series with a Si PIN diode selector, and two BEOL metal layers form the crossbar. Amorphization: 25.5 V, 13 µs. Crystallization: 18 V, 11 ms; the same pulses work for every pixel. Contrast 5.1 dB at 2.585 µm (15 dB designed). Stable for about 16,700 of 19,000 monitored cycles, then delamination | [arXiv 2511.03583](https://arxiv.org/abs/2511.03583); [DOI](https://doi.org/10.1038/s41467-026-75346-5); [group page](https://web.mit.edu/~hujuejun/www/publications.shtml) |
| 2026, Adv. Mater. | Nanostructured (tapered and segmented) PCM [Collab-led: Majumdar; Hu co-author] | Sb2Se3 on Si waveguide | About 0.1 dB/π with tapers. Tapers plus segments: about 0.5 dB/π, about 70% modulation, <5 V actuation, **>10⁸ cycles** | [arXiv 2604.08637](https://arxiv.org/abs/2604.08637); [DOI](https://doi.org/10.1002/adma.202522895) |
| 2026, Adv. Opt. Mater. | Visible transmissive metasurface [Collab-led: Majumdar; Hu co-author] | 20 nm Sb2S3, ultrathin doped-Si heater | Resonance at 610 nm; 16 nm tuning range | [arXiv 2509.02748](https://arxiv.org/abs/2509.02748); [DOI](https://doi.org/10.1002/adom.71094) |
| 2026, Opt. Lett. | "Lossless" resistive micro-heater meta-grating, design [Hu-led, with Silvaco co-authors] | 10 nm Sb2S3 on doped Si, with the optical mode engineered away from the lossy doped region | 2π phase tuning near 1.53 µm at >85% efficiency (simulated) | [DOI](https://doi.org/10.1364/ol.597158) |
| 2026, arXiv 2606.08318 | Inverse-designed heater [Collab-led: Majumdar; Dao and Hu co-authors] | Sb2S3 on silicon-on-sapphire | Thermal gradient cut from 110 K to 25 K at about 1000 K. A ~18 × 14 µm Sb2S3 area switched with a 26 × 26 µm heater: 10× more active area | [arXiv 2606.08318](https://arxiv.org/abs/2606.08318) |

- Earlier (2019–2021) Hu-co-authored GSST memory work led by Sorger (GWU): a GSST "artificial synapse" and multilevel photonic memory. — [ACES J. 2021](https://doi.org/10.47037/2020.aces.j.351192); [arXiv 1912.02221](https://arxiv.org/abs/1912.02221)
- Conference items without full papers: CLEO 2024 "GSST-based reconfigurable on-chip metasurface NIR filter" (Popescu…Kim); SPIE 2024 "Scaling up PCM-based devices…" (GST and GSST at tens of µm); SPIE 2026 "2D addressable mid-IR metasurface SLM". — [CLEO 2024](https://doi.org/10.1364/cleo_fs.2024.ftu4g.2); [SPIE 2024](https://doi.org/10.1117/12.2692982); [SPIE 2026](https://doi.org/10.1117/12.3091262)
- Heater types used across the group's papers: metal (reflective, 2021); doped-Si SOI built at MIT Lincoln Laboratory, 90-nm/200-mm, ~1 µm BOX, 155 nm Si; Al contacts with Ti/TiN liners (2021–2024); AIM Photonics doped-Si with PIN-diode selectors (2026); graphene (2021 with Ríos; 2022 Majumdar-led). PIN heaters were studied in Youngblood-led work (2023). No ITO-heater device paper with Hu as author was found. — [Garud arXiv](https://arxiv.org/abs/2404.14220); [Popescu 2024 arXiv](https://arxiv.org/abs/2409.12313); [SLM arXiv](https://arxiv.org/abs/2511.03583); [Erickson OME 2023](https://doi.org/10.1364/ome.488564)

### Inferences
- Hu-led device work has moved from single-element proofs (2021–2022) to large-area free-space pixels (150–200 µm heaters, 2023–2024) and then to addressable arrays (2026). Its main target is now scalable, pixelated, foundry-made metasurfaces (SLMs, filters, varifocal optics). Waveguide multilevel and endurance records increasingly come from collaborators (Ríos, Majumdar).
- Typical drive conditions for the user's geometry class (GSST on a 150–200 µm doped-Si heater): RESET 25–50 V for 10–15 µs; SET 11 ms to 1 s, sometimes with 200 ms priming pulses. In the large free-space devices, the SET process lies far outside a 0–50 µs simulation window. Only RESET and the following quench and cool-down fall inside it.

### Gaps
- Nat. Nanotechnol. 2021 amorphization pulse: the arXiv text extraction reads "5 s, 20–23 V", described as a "short, high-voltage" pulse. The µ was evidently lost in extraction, so it should read 5 µs, but this was not checked against the published PDF. The heater metal was not identified in the text I extracted.
- The metalens paper's (Nat. Commun. 2021) switching method (furnace/hot plate vs. electrical) and operating wavelength were not checked.
- 2025 coverage may be incomplete: OpenAlex lists only 6 PCM items. Conference talk lists (CLEO/SPIE/MRS 2025–2026) were not checked exhaustively.
- "Million-event, single-pulse arbitrary access of PCM-silicon photonic devices" (SPIE 2025; Majumdar-led, Hu co-author) has no public abstract, and no matching full paper was found. — [SPIE 2025](https://doi.org/10.1117/12.3066151)

## What switching studies have they published (modeling, reliability, multilevel, uniformity, crosstalk, speed, energy)?

### Takeaway
Reliability is the group's dominant switching theme from 2022 to 2026. That work covers an endurance review, failure mechanisms by TEM, encapsulation and patterning design rules, and adaptive pulse control, and endurance of large-area GSST rose from about 50 to about 1,250 to about 13,000 to about 67,500 cycles. It is backed by thermal modeling (Aryana Small 2023), thermomechanics (2026) and heater inverse design (2024–2026). Multilevel and partial programming is studied mostly through heater temperature-profile engineering, either in-group (PhotoniX 2022) or Ríos-led (Nat. Commun. 2025). Speed and energy are treated as limited by the heater's thermal time constant (1–10 µs in SOI).

### Cited Findings
**Thermal and electrothermal modeling**
- **Aryana et al., Small 19, 2304145 (2023)** [first author Aryana, NASA LaRC; Hu last author]. Three effects that earlier models often ignored: enthalpy of fusion, the heat-capacity jump at the glass transition, and the thermal conductivity of liquid PCM. Also covers switching-energy scaling and why these effects matter in photonics but not in nanoscale memory. The model "adopted a doped Si micro-heater design similar to that reported by Rios et al." Experiment: 140 × 140 µm GSST on a 200 × 200 µm heater, 40–50 Ω, with 36–44 V needed for amorphization. — [arXiv 2305.14145](https://arxiv.org/abs/2305.14145); [DOI](https://doi.org/10.1002/smll.202304145)
- **APL perspective (2021)** [Hu-led]. A doping-optimized 220-nm SOI waveguide heater has a simulated thermal decay of 160 ns for a 4.5 V/1 µs pulse and 35 ns for an 8 V/25 ns pulse, both with 10 ns edges. The 8 V pulse draws 15.5 mA, which "may pose a challenge for integration with electronic drivers." The heater's insertion loss is 0.042 dB for a 6 µm π shifter. — [APL 2021 PDF](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/APL_Perspective_JJ.pdf); [DOI](https://doi.org/10.1063/5.0054114)
- **Open-source platform paper (2023)**. COMSOL transient model of the SOI heater, using measured temperature-dependent doped-Si conductivity. Fitted thermal decay constants: 7.2 µs (100 µm heater, 3 µm BOX), 7.1 µs (200 µm heater, 3 µm BOX) and **1.9 µs (100 µm heater, 1 µm BOX)**. Amorphization was simulated with a top-hat pulse of 32 V for 12 µs. Crystallization was modeled as steady state because its pulse is much longer than the heater time constant. — [arXiv 2307.06216](https://arxiv.org/abs/2307.06216); [DOI](https://doi.org/10.1002/smsc.202300098)
- **Thermomechanics (arXiv, Dec 2026)** [KAIST-led, H. J. Kim; Hu co-author]. Finite-element model coupling electrothermal, phase-transition and mechanical behavior of a multilayer GSST device, including crystallization shrinkage and thermal-expansion mismatch. Patch, grating, fishnet and pillar geometries show similar interface traction. The authors attribute the better endurance of patterned films to "anchoring regions that interrupt the delamination path." Residual stress in the PCM strongly alters normal traction. — [arXiv 2612.00602](https://arxiv.org/abs/2612.00602)
- **Thermal-transport review (Adv. Mater. 2025)** [Hopkins-led; Hu and Gu co-authors]. "Reliability of PCM-based optical components is not yet on par with that of storage-class devices," partly because of the difficulty of keeping temperature uniform "as the device size exceeds a few micrometers." — [DOI](https://doi.org/10.1002/adma.202414031); [NSF PAR](https://par.nsf.gov/servlets/purl/10624940)
- **Scaling-up study (SPIE 2024)**. Modeling and experiment on GST and GSST at tens of µm, noting that large devices need "significant thermal energy density." — [SPIE 2024](https://doi.org/10.1117/12.2692982)

**Reliability and endurance**
- **Endurance review**: Martin-Monier, …, Hu, OME 12, 2145 (2022) [Hu-led]. "Current PCM-based photonic devices show limited endurance." Gives design rules for cycling durability. The APL 2021 perspective summarizes the rules as: (1) single-phase system, (2) minimal volume change, (3) temperature uniformity, (4) encapsulation design. — [DOI](https://doi.org/10.1364/ome.456428); [APL 2021 PDF](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/APL_Perspective_JJ.pdf)
- **Endurance timeline in large-area free-space devices**:
  - About 50 cycles for the 2021 metal-heater metasurface (NASA MRS 2023 slides; the 2024 transmissive paper also cites "approximately 50 cycles" for metal-heater devices).
  - 1,250 cycles: transmissive metasurface, 2024.
  - >13,000 events: Garud, 2024.
  - About 67,500 cycles: failure-mechanisms paper, 2024.
  - About 16,700 cycles: SLM pixel, 2026.
  - Talk-level claims: ">50,000" and "over 57,000" cycles (2023 conference manuscript); "over 60,000 cycles" (MRS Fall 2023 slides).
  - Sources: [NASA MRS slides](https://ntrs.nasa.gov/api/citations/20230016595/downloads/MRS%20Fall%20Meeting%20Slides_STRIVES.pdf); [arXiv 2312.10468](https://arxiv.org/abs/2312.10468); [arXiv 2404.14220](https://arxiv.org/abs/2404.14220); [arXiv 2409.12313](https://arxiv.org/abs/2409.12313); [arXiv 2511.03583](https://arxiv.org/abs/2511.03583); [NTRS "Learning from failure"](https://ntrs.nasa.gov/api/citations/20230000814/downloads/Learning%20from%20failure%20--%20boosting%20cycling%20endurance%20of%20optical%20phase%20change%20materials_r2.pdf)
- **Five failure mechanisms** (Popescu et al., AOM 2024) [Hu-led]:
  1. Encapsulation failure. PECVD SiNx releases hydrogen and forms pinholes; this was fixed with sputtered, hydrogen-free SiNx over ALD Al2O3. A 10 nm Al2O3 cap on 45 nm GSST failed, leading to PCM volatilization.
  2. Delamination, either PCM from heater (in unpatterned patches, within a few to a few hundred cycles; confirmed by TEM) or encapsulation from heater at anchoring points (after thousands to tens of thousands of cycles).
  3. Dewetting of molten PCM. 2–4 µm dots are "practically immune."
  4. Metal-contact failure: Al diffuses through the Ti/TiN barrier and shorts the heater, for example after 18,000+ cycles. Together with encapsulation delamination, this is one of the two dominant limits.
  5. Elemental segregation by incongruent melting: Ge/Se-rich and Sb/Te-rich phases cause gradual "optical drift" over thousands of cycles. Separately, the as-deposited through-thickness composition gradient homogenizes within about 100 cycles, which explains the "burn-in."

  A homogenizing pulse (33 V, 30 µs, against the normal 33 V, 15 µs) temporarily restores contrast, so periodic "reset/homogenization pulses" may be needed. — [arXiv 2409.12313](https://arxiv.org/abs/2409.12313)
- Earlier evidence: Vitale et al. (2022) found that after several hundred cycles recrystallization became less complete, attributed to dewetting that compromised the capping layer. The transmissive paper (2024) found Ge-rich regions near the heater, Ge migration away from it, and TEM-confirmed delamination at the PCM–heater interface after 375 cycles. — [Vitale APR 2022](https://doi.org/10.1002/adpr.202200202); [arXiv 2312.10468](https://arxiv.org/abs/2312.10468)
- Collaborator-led heater reliability: Erickson et al. (OME 2023; Youngblood-led, Hu co-author) compared n-doped resistive and PIN Si heaters. Both reach similar peak temperatures by Raman thermometry, but the PIN devices showed damage. — [DOI](https://doi.org/10.1364/ome.488564)
- The NASA MRS 2023 slides list "Using AC bias voltage" as a countermeasure to metal-contact electromigration. — [NASA MRS slides](https://ntrs.nasa.gov/api/citations/20230016595/downloads/MRS%20Fall%20Meeting%20Slides_STRIVES.pdf)

**Multilevel and partial programming**
- Two kinds of intermediate state (APL 2021). Non-uniform heating, as in laser switching, gives a moving phase boundary. Uniform heating of a nucleation-dominated PCM gives crystalline precipitates dispersed in an amorphous matrix. — [APL 2021 PDF](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/APL_Perspective_JJ.pdf)
- In the 2021 metasurface, GSST is nucleation-dominated, so intermediate states are spatially uniform mixtures reached by changing the crystallization-pulse voltage ("quasi-continuous multistate tuning"). The paper reports a crystalline volume fraction for each intermediate state. — [arXiv 2008.06659](https://arxiv.org/abs/2008.06659)
- One-step partial amorphization using a five-"bridge" heater and 800–1050 ns pulses at 10.8 V (generator setting). Switching between full crystalline and one intermediate state was shown over three cycles. — [Ríos PhotoniX arXiv](https://arxiv.org/abs/2105.06010)
- Ríos-led (Hu co-author): electrical multilevel switching "relied on the stochastic nucleation process… with low demonstrated repeatability." Engineering the heater hotspot (Type III heaters with bridges of different widths, 400 ns pulses) gives 7 levels × 27 cycles. — [arXiv 2407.00059](https://arxiv.org/abs/2407.00059)
- Pavlidis/Ríos-led (Hu co-author): sub-1 µs pulses give "well-defined multilevel temperature profile responses" and about 13× lower energy; doped regions under 6 µm maximize temperature and quench rate. — [IEEE TED 2026](https://doi.org/10.1109/ted.2026.3667672); [ITherm 2024](https://doi.org/10.1109/itherm55375.2024.10709548)

**Uniformity, scaling and crosstalk**
- The 2021 metasurface used curved heater boundaries to flatten the in-plane temperature profile. Thermal non-uniformity "preclude[s] precise multistate tuning" and creates "hot spots" during amorphization. — [arXiv 2008.06659](https://arxiv.org/abs/2008.06659)
- Garud 2024: "larger PCM regions tend to require higher switching voltages"; the switched area peaked at about 50% (mixed-geometry device) and above 90% (line-only device). — [arXiv 2404.14220](https://arxiv.org/abs/2404.14220)
- SLM 2026: without selectors, "sneak-path currents already consume more power than the addressed pixel in a modest 4×4 array." The authors state that with selectors the architecture "can scale to megapixel arrays." One pulse set gave reliable switching on all 36 pixels, and a line-scan shows "minimal pixel-to-pixel variation." — [arXiv 2511.03583](https://arxiv.org/abs/2511.03583)
- The JSTQE 2024 limits paper gives bounds on "optical loss, crosstalk, energy consumption, and phase-tuning precision." Authors: Li, Yun, Xu, Zhang, Lin, Zhang, Hu, Gu. — [DOI](https://doi.org/10.1109/jstqe.2024.3360526)

**Speed and energy**
- Switching is asymmetric. Amorphization speed is "only bound by thermal time constant" and is largely independent of composition; crystallization speed is set by the PCM's crystallization kinetics (SPIE 2022 manuscript). — [NTRS "New PCMs for active photonics"](https://ntrs.nasa.gov/api/citations/20220012104/downloads/STRIVES_New%20phase%20change%20materials%20for%20active%20photonics.pdf)
- Doped-Si SOI heaters have a thermal decay time of 1–10 µs, "limiting the practically attainable PCM switching speed to the same level." PCMs that crystallize in under tens of ns "may find limited applications in photonics." — [APL 2021 PDF](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/APL_Perspective_JJ.pdf)
- The Nat. Photonics 2023 review's comparison table, read from the arXiv preprint, lists for chalcogenide PCMs:
  - index change 3.3 (GST) and 1.8 (GSST);
  - endurance ">5 × 10⁵";
  - failure modes "elemental segregation; cyclic strain";
  - 200 ns rise and 300 ns fall times;
  - speed limited by crystallization speed;
  - potential challenge: "high voltage."

  — [arXiv 2205.14193](https://arxiv.org/abs/2205.14193); [DOI](https://doi.org/10.1038/s41566-022-01099-4)

### Inferences
- Endurance is the group's main switching problem. For their own large-area GSST devices it is limited by morphology, mechanics and contacts (delamination, dewetting, Al electromigration) and by slow optical drift from segregation. It is not limited by the thermal transient of a single event.
- Several of these mechanisms change gradually over many cycles: burn-in over about 100 cycles, drift over thousands, damage spreading from delamination seeds, rising heater resistance before failure. That makes them **cycle-indexed** time series, which suits sequence models, but on a different axis from the user's 0–50 µs intra-event trajectories.
- The user's 3 µm BOX assumption may not match the hardware. The MIT Lincoln Laboratory heater wafers used in Garud 2024 and Popescu 2024 have about 1 µm BOX, and the transmissive-metasurface simulation uses a 1.01 µm BOX. The group's own model gives a thermal decay of 1.9 µs at 1 µm BOX against 7.1–7.2 µs at 3 µm. If the Aryana Small device was built on the same wafers (not confirmed), a 3 µm BOX emulator would cool about 3–4× too slowly. That affects quench rate and amorphous fraction.

### Gaps
- Pixel-to-pixel thermal crosstalk (temperature rise in neighboring pixels) was not quantified in any Hu-led text I read. The SLM paper reports optical uniformity, not thermal crosstalk.
- The numerical bounds in JSTQE 2024 (loss, crosstalk, energy, phase precision) were not accessed; only the abstract.
- The full text of the 2022 OME endurance review was not accessed. Its design rules are quoted from the APL 2021 summary.
- The GSST time–temperature–transformation (TTT) diagram (Vitale et al. APR 2022) was seen only as a nose temperature of about 820 K reported in the platform paper. The incubation-time values were not extracted. — [arXiv 2307.06216](https://arxiv.org/abs/2307.06216)

## What do they measure during and after switching, at what time resolution, and over how many cycles and devices?

### Takeaway
Hu-led experiments are almost entirely **per-event, quasi-static** measurements: SWIR/visible camera images taken before each pulse, micro-FTIR or laser transmission spectra after switching, Raman for phase fraction and steady-state temperature, heater resistance over cycles, and ex-situ TEM/EDS. Pulse shapes are logged on an oscilloscope, but none of these papers reports in-situ optical transients during a pulse. Sub-µs time-resolved thermal measurements come from collaborators: Youngblood (thermo-optic probe, sub-10 ns) and Pavlidis/Ríos (transient thermoreflectance imaging, 0.2–10 µs pulses). Studies typically follow one to a few devices for 10²–10⁵ cycles.

### Cited Findings
**Electrical drive and recording**
- Garud 2024: function generator (Agilent 33220A) plus DC supply (Keysight E36232A) through a MOSFET switch, giving up to 60 V. "A multimeter and oscilloscope were used to monitor the resistance of the heater as well as the pulse shape." Heater resistance is plotted against cycle; it "decreased slightly but then increased drastically" when the heater was damaged. — [arXiv 2404.14220](https://arxiv.org/abs/2404.14220)
- Open-source platform: Keithley 2200-60-2 DC source; Agilent 33250A driving a transistor gate with 5 ns rise/fall. Waveforms were recorded on a Tektronix DPO 2014 at three points in the circuit, and ringing was observed. Up to 30 s delay between pulses "to allow for complete heat removal." — [arXiv 2307.06216](https://arxiv.org/abs/2307.06216)
- Aryana Small 2023: incremental 10 µs pulses at 30 s intervals; reflectance unchanged up to 42 V, decreasing above it, plateauing at 45.5 V; about 23% reflectance change on full amorphization. Measured with a FLIR A6262 SWIR camera, 600–1700 nm band. — [arXiv 2305.14145](https://arxiv.org/abs/2305.14145)

**Optical, per switching event**
- Garud 2024: FLIR A6262 SWIR camera with an 800 nm long-pass filter, Navitar zoom and 10× objective. "Prior to sending each pulse, an image of the device is captured." The contrast ΔR (crystalline minus amorphous) is computed per camera pixel; a pixel counts as "switching" at ΔR ≥ 100 counts. Ideal-case contrast is nearly 50% at the camera band. — [arXiv 2404.14220](https://arxiv.org/abs/2404.14220)
- Failure paper and platform: AmScope AF205 autofocus color camera at 40×. Optical contrast is tracked with a "differential mean analysis" (DMA) metric over R/G/B channels after background subtraction. The MATLAB code for automated image capture and high-voltage pulsing is public. — [arXiv 2409.12313](https://arxiv.org/abs/2409.12313); [arXiv 2307.06216](https://arxiv.org/abs/2307.06216); [GitHub cp649/On-Chip-SOI-PCM-Cycling](https://github.com/cp649/On-Chip-SOI-PCM-Cycling)
- Transmissive metasurface: in-house micro-FTIR with external MCT detector (1.25–4 µm), spectra over 100 cycles, plus SWIR-camera imaging "after each switching event." — [arXiv 2312.10468](https://arxiv.org/abs/2312.10468)
- SLM: tunable Firefly M2 mid-IR laser at 2.585 µm; Telops IR SPARK M150 camera; MATLAB-synchronized image capture; supplementary videos of dynamic pixel switching. Figure source data are on Zenodo (files for Fig. 2, Fig. 3, Fig. S1b and Fig. S4b). — [arXiv 2511.03583](https://arxiv.org/abs/2511.03583); [Zenodo dataset](https://doi.org/10.5281/zenodo.20563554)
- Nat. Nanotechnol. 2021: reflectance spectra on a microscope-coupled spectrometer calibrated to a gold mirror. During quasi-continuous tuning, spectra were taken in situ with a supercontinuum laser; imaging used a Xenics SWIR camera. — [arXiv 2008.06659](https://arxiv.org/abs/2008.06659)
- PhotoniX 2022: waveguide transmission and interferograms after each pulse, and a 22 dB extinction ratio "in time domain measurements" (Supplementary S4). — [arXiv 2105.06010](https://arxiv.org/abs/2105.06010)

**Structural, thermal, ex situ**
- Raman: Renishaw inVia, 785 nm, 50×, 0.96 µm optical resolution.
  - The GSST Ge–6Se peak at 120 cm⁻¹ is used to fit the crystalline fraction.
  - The Si Raman shift gives the heater temperature with "± 10 °C accuracy," at steady state only.
  - The authors note ultrafast Raman thermometry at sub-ns scale as possible, but did not demonstrate it.
  - Isothermal experiments on the heater array give a TTT diagram with a nose near 820 K.

  — [arXiv 2307.06216](https://arxiv.org/abs/2307.06216)
- In-situ Raman in real time was used to follow 4 crystallinity levels in the graphene-heater work. — [arXiv 2007.07944](https://arxiv.org/abs/2007.07944)
- Ex situ: cross-sectional TEM/STEM, EDS line-scans and maps, HR-TEM with Fourier transforms (KAIST co-authors Bae and Lee), SEM, and high-energy backscattered SEM to see PCM retraction through the cap. — [arXiv 2409.12313](https://arxiv.org/abs/2409.12313)

**Time-resolved thermal measurements (collaborator-led, Hu co-author)**
- Nobile et al., ACS Photonics 2023 (Youngblood/Pitt-led). Thermo-optic reflectance mapping of a 17 nm GST pixel on Pt and doped-Si heaters with a 637 nm CW probe (520 µW), a 200 MHz transimpedance amplifier and an oscilloscope, "allowing the thermal dynamics to be resolved with sub-10 ns temporal" resolution. Spatial resolution is limited by the 4.7 µm probe FWHM. — [arXiv 2210.08142](https://arxiv.org/abs/2210.08142); [DOI](https://doi.org/10.1021/acsphotonics.3c00620)
- Transient thermoreflectance imaging (Pavlidis/UConn with Ríos/UMD). CCD-based with a pulsed 780 nm LED and lock-in averaging; ≈410 nm spatial resolution; pulse widths from 0.2 to 10 µs; cooling curves compared with simulation, e.g. for a 16 V, 500 ns pulse. — [ITherm 2024](https://doi.org/10.1109/itherm55375.2024.10709548); [arXiv 2407.00059](https://arxiv.org/abs/2407.00059); [IEEE TED 2026](https://doi.org/10.1109/ted.2026.3667672)
- The IEEE TED 2026 paper argues that sub-µs temperature distributions are "not readily obtainable through computational methods" and need "high temporal and spatial resolution techniques." — [IEEE TED 2026](https://doi.org/10.1109/ted.2026.3667672)

**Cycle counts and number of devices per study**
- 40 cycles (Nat. Nanotechnol. 2021). 125 cycles (MZI, PhotoniX 2022). 1000 cycles (Vitale 2022). 1,250 cycles on one device, plus 100-cycle FTIR (transmissive 2024).
- Garud 2024: 300 events on device 1, 7,000 on device 2, >13,000 on a line-pattern device, repeated "for another similar pad."
- Failure paper: one optimized device to about 67,500 cycles, with example devices at 26,346 and 18,000+ cycles. Platform paper: 6,865 cycles (partial failure) and >10,000 cycles. SLM: one pixel monitored for 19,000 cycles, with an array demo of 36 pixels.
- Collaborator-led: 7 levels × 27 cycles (Sun 2025); >1000 cycles across nine switches (Fang 2023); about 0.5 million (Meng 2023); >10⁸ (Dutta 2026).
- Sources: [arXiv 2008.06659](https://arxiv.org/abs/2008.06659); [arXiv 2105.06010](https://arxiv.org/abs/2105.06010); [Vitale 2022](https://doi.org/10.1002/adpr.202200202); [arXiv 2312.10468](https://arxiv.org/abs/2312.10468); [arXiv 2404.14220](https://arxiv.org/abs/2404.14220); [arXiv 2409.12313](https://arxiv.org/abs/2409.12313); [arXiv 2307.06216](https://arxiv.org/abs/2307.06216); [arXiv 2511.03583](https://arxiv.org/abs/2511.03583); [arXiv 2407.00059](https://arxiv.org/abs/2407.00059); [Fang 2023](https://doi.org/10.1021/acs.nanolett.3c03353); [Meng 2023](https://doi.org/10.1038/s41377-023-01213-3); [arXiv 2604.08637](https://arxiv.org/abs/2604.08637)

### Inferences
- The signals the Hu group actually records match the user's "measurable signals" only in part:
  - Applied voltage waveform: oscilloscope traces exist, but appear to be used for pulse-shape verification only.
  - Heater resistance: per cycle, from a multimeter, not resolved within a pulse.
  - Optical response: per event, imaged before or after the pulse, not during it.
- Neither a 1550 nm reflectance transient nor a heater-temperature trace over 0–50 µs within a single event is measured in Hu-led work. The closest are collaborator TTI and thermo-optic setups, which have so far been applied mainly to heaters or GST pixels, not to GSST switching events.
- An intra-event forecast task ("first 10 µs → rest of event") therefore has no direct experimental counterpart in their workflow. RESET pulses last 10–15 µs and the optical state is read afterwards. A reframing closer to their data would be: from the drive waveform plus heater current or resistance during the RESET pulse, predict the **final** amorphized fraction or reflectance contrast after the event.
- Their data volumes are cycle-indexed: thousands to tens of thousands of images per device, per-cycle resistance, and per-cycle contrast (e.g. 19,000 cycles of SLM-pixel transmission, whose figure data appear to be on Zenodo). These are natural training data for drift and failure forecasting.

### Gaps
- No Hu-led paper was found that reports intra-pulse optical reflectance or transmission transients of a switching GSST device, or time-resolved heater current or resistance during a pulse.
- The contents of the Zenodo "Figure 3 data.xlsx" (862 KB) could not be checked: the download returned an error. That it holds the 19,000-cycle transmission series is inferred from the Fig. 3e caption.
- The supplementary notes describing the Garud algorithm (Supporting Note 02) and the repeat device (Note 04) were not accessed.

## Who are their key collaborators?

### Takeaway
The core PCM consortium is MIT (Hu and Gu) together with MIT Lincoln Laboratory (heater wafers and processing), UCF CREOL (GSST source materials and processing), NASA Langley (H. J. Kim, K. Aryana; Kim moved to KAIST by 2026), and Draper Laboratory. Other partners: UVA/Hopkins (thermal properties); Ríos at UMD with Pavlidis at UConn (multilevel switching, TTI); Majumdar at UW (waveguide endurance, visible metasurfaces); Youngblood at Pitt (heater thermometry); Sorger at GWU (photonic memory); UMass Lowell (DNN design); KAIST (TEM); and industry (Lockheed Martin, RMD Inc., Silvaco). The Air Force funds through AFOSR grants and an SBIR contract; no AFRL-affiliated co-authors were found.

### Cited Findings
- **Tian Gu** (MIT MRL/DMSE) is co-PI and co-corresponding on most Hu-led PCM papers. He is first author of the Nat. Photonics 2023 review and last author of the metalens and zoom-metalens papers. — [Gu Nat. Photon. 2023](https://doi.org/10.1038/s41566-022-01099-4); [Shalaginov 2021](https://doi.org/10.1038/s41467-021-21440-9); [Yang 2022](https://doi.org/10.1002/adom.202200721)
- **NASA Langley**:
  - Hyun Jung Kim is last or corresponding author of the transmissive metasurface and Garud papers. She is listed at KAIST Aerospace Engineering on the 2026 arXiv preprints.
  - Kiumars Aryana (UVA PhD, then NASA postdoc) is first author of Small 2023 and the 2025 review.
  - Also William Humphreys and Parth Garud (Georgia Tech, NASA intern).
  - Space work: MISSE-14 flew PCMs outside the ISS from 2021 (Kim et al., npj Microgravity 2024).

  — [arXiv 2404.14220](https://arxiv.org/abs/2404.14220); [arXiv 2612.00602](https://arxiv.org/abs/2612.00602); [npj Microgravity 2024](https://doi.org/10.1038/s41526-024-00358-8)
- **MIT Lincoln Laboratory**: Steven Vitale, Christopher Roberts, Paul Miller, Paul Robinson, Vladimir Liberman, Jeffrey Chou. The doped-Si heaters were "fabricated at the MIT Lincoln Laboratory Microelectronics Laboratory" (200 mm SOI). Vitale is first author of APR 2022. — [arXiv 2409.12313](https://arxiv.org/abs/2409.12313); [Vitale 2022](https://doi.org/10.1002/adpr.202200202)
- **UCF CREOL**: Kathleen Richardson, Myungkoo Kang (later Alfred University) and Rashi Sharma prepared GSST bulk and source materials and studied solution processing. — [arXiv 2511.03583](https://arxiv.org/abs/2511.03583); [Kang 2024](https://doi.org/10.1038/s41598-024-69045-8)
- **Draper Laboratory**: Dennis Callahan, Sarah Geiger, Michael Moebius; Brian Mills is an MIT student on a Draper Fellowship/Scholar award. — [arXiv 2307.06216](https://arxiv.org/abs/2307.06216); [OME 2022 review](https://doi.org/10.1364/ome.456428)
- **Carlos Ríos** (MIT postdoc, now UMD): first author of the graphene (APR 2021) and PhotoniX 2022 papers and last author of the platform paper. His UMD group leads multilevel work with Ichiro Takeuchi (UMD) and Georges Pavlidis (UConn, TTI). — [arXiv 2105.06010](https://arxiv.org/abs/2105.06010); [arXiv 2407.00059](https://arxiv.org/abs/2407.00059)
- **Arka Majumdar** (UW): co-author of the APL 2021 perspective and the AOP 2026 review. He leads the Hu-co-authored graphene, racetrack, nanostructured-endurance and visible-metasurface papers. Rui Chen (Majumdar's former student) is listed at MIT on the 2026 SLM paper. — [APL 2021](https://doi.org/10.1063/5.0054114); [Dutta 2026](https://doi.org/10.1002/adma.202522895); [OpenAlex works](https://api.openalex.org/works?filter=author.id:A5111985787,from_publication_date:2019-01-01)
- **Nathan Youngblood and Feng Xiong** (Pitt): heater comparison and time-resolved temperature mapping. — [Erickson 2023](https://doi.org/10.1364/ome.488564); [Nobile 2023](https://doi.org/10.1021/acsphotonics.3c00620)
- **Patrick Hopkins** (UVA): GSST thermal conductivity, PCM optical and thermal constants, the thermal-transport review. — [Aryana 2021](https://doi.org/10.1038/s41467-021-27121-x); [Aryana 2025](https://doi.org/10.1002/adma.202414031)
- **Volker Sorger** (GWU): GSST and GSSe photonic memories. — [Meng 2023](https://doi.org/10.1038/s41377-023-01213-3)
- **UMass Lowell** (Hualiang Zhang, Sensong An, Clayton Fowler): DNN metasurface design, including the active GSST filter. — [An 2022](https://doi.org/10.1515/nanoph-2022-0152)
- **Industry**:
  - Lockheed Martin: Clara Rivero-Baleine (Nat. Nanotechnol. 2021; Nat. Photonics 2023).
  - Radiation Monitoring Devices Inc.: Oleg Maksimov and Harish Bhandari (SLM 2026; SPIE 2025).
  - Silvaco: Thomas Jokinen and David Horn (Opt. Lett. 2026).
  - Booz Allen Hamilton: Matthew Julian (Adv. Mater. 2024).

  — [OpenAlex works](https://api.openalex.org/works?filter=author.id:A5111985787,from_publication_date:2019-01-01)
- **Others**: Hongtao Lin (Zhejiang University) and Junying Li on the JSTQE 2024 limits paper; Richard Soref (Dao JOM 2024); Robert Simpson and Joel Yang (SUTD; opinion, OME 2022); Luca Razzari and Roberto Morandotti (INRS; THG); Jing Kong (MIT; graphene); Eric Pop (Stanford; Fang 2022). — [OpenAlex works](https://api.openalex.org/works?filter=author.id:A5111985787,from_publication_date:2019-01-01)
- **Kimerling**: the SLM paper thanks "Prof. Lionel C. Kimerling for access to characterization instruments." No PCM paper with Kimerling as co-author was found in 2021–2026. — [arXiv 2511.03583](https://arxiv.org/abs/2511.03583)
- **Funding**:
  - AFOSR: FA9550-22-1-0456 and FA9550-22-1-0532.
  - Air Force SBIR: FA2394-23-C-5076 (SLM).
  - NSF: 2132929 and 2329088 (Future of Semiconductors, FuSe).
  - DARPA: EXTREME (HR00111720029) and a Young Faculty Award (D18AP00070).
  - NASA, via ORAU; National Research Foundation of Korea.
  - Hu is also a co-author of the DARPA ATOM programme overview (2024).

  — [arXiv 2511.03583](https://arxiv.org/abs/2511.03583); [arXiv 2409.12313](https://arxiv.org/abs/2409.12313); [arXiv 2312.10468](https://arxiv.org/abs/2312.10468); [APL 2021 PDF](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/APL_Perspective_JJ.pdf); [ATOM 2024](https://doi.org/10.1117/12.3015512)
- **Attribution checks**:
  - Mahdi Nikdast (Colorado State) shares only one work with Hu since 2019: the 100-author "Roadmap on Neuromorphic Photonics" (arXiv 2025). None of Nikdast's PCM device papers has Hu as an author.
  - Sun et al., Nat. Commun. 2025 is Ríos-led.
  - Fang et al., Nat. Nanotechnol. 2022 and Dutta et al., Adv. Mater. 2026 are Majumdar-led.
  - Meng et al., LSA 2023 is Sorger-led.

  — [Roadmap](https://doi.org/10.48550/arxiv.2501.07917); [OpenAlex works](https://api.openalex.org/works?filter=author.id:A5111985787,from_publication_date:2019-01-01)

### Inferences
- Any time-resolved data closest to the user's prediction tasks would most likely come from the Ríos/Pavlidis TTI line or the Youngblood thermo-optic line, not from the Hu lab itself. Hu-led data are cycle-level images and spectra.
- NASA/KAIST (Kim) leads the work closest to control and automation (adaptive pulses, transient thermal inverse design, thermomechanics, a "reliability assessment framework" talk at SPIE 2026). That group may be the most natural partner for model-based pulse control.

### Gaps
- No AFRL-affiliated co-author was found. The Air Force role appears to be funding only, through AFOSR and SBIR.
- Current group membership (students and postdocs) was not obtained; the group site's member list was not parsed. — [group site](https://web.mit.edu/~hujuejun/www/publications.shtml)
- The affiliations of Kevin Tibbetts and Mark Polking (AOP 2026 and ATOM co-authors) were not verified.

## What open problems, limitations and future directions do they state explicitly?

### Takeaway
Across perspectives, reviews and papers from 2021 to 2026, the group repeatedly names the same problems:
- endurance, both for large-area devices and against SLM-class requirements;
- temperature non-uniformity in large heaters (hot spots, partial switching, segregation, delamination);
- repeatable multilevel control without stochastic nucleation;
- high switching voltage and current that CMOS drivers cannot supply;
- heater-limited speed and passive-matrix frame rate;
- heater and BOX optical loss;
- foundry integration;
- trial-and-error pulse and heater design that calls for automated co-design.

### Cited Findings
- **APL 2021 perspective** [Hu-led]:
  - "Cycle lifetime or endurance of PCMs in photonic devices remains to be validated or improved." Only Sb7Te3 has shown >1.5 × 10⁸ cycles.
  - "The high voltage and current required for amorphization… are not compatible with most CMOS transistor drivers and result in a large transient power consumption."
  - "The multiscale, multi-physics nature of PCM-enabled active photonic devices further warrants a holistic coupled electro-thermo-optical co-design framework."
  - Foundry integration is "an essential technical milestone."
  - "Optical constants are not constant": they depend on processing and heat treatment.
  - A "thickness barrier" on speed: GST-225's critical cooling rate of about 10⁹ °C/s limits reversible switching to roughly 150 nm thickness.

  — [APL 2021 PDF](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/APL_Perspective_JJ.pdf)
- **Failure-mechanisms paper (2024)**:
  - "Limited endurance or cycling lifetime is however increasingly becoming a bottleneck."
  - "A device switching at video frame rates (24 Hz) will hit one million cycles in just 11.6 hours!"
  - Switching volume is about 10⁴× larger than in high-endurance small devices, which raises every failure risk.
  - Endurance is "presently limited by failure of the Al metal contacts"; refractory contacts are proposed.
  - Periodic homogenization pulses may be needed against drift.

  — [arXiv 2409.12313](https://arxiv.org/abs/2409.12313)
- **Garud 2024**:
  - "Optimizing the switching parameters of PCM devices and maintaining their stable operation over thousands of cycles with minimal variation can be challenging."
  - Pulse optimization "has largely relied on a trial-and-error process necessitating significant human intervention."
  - PCMs "can experience drifts" that must be compensated.
  - Uniform switching across PCM geometries of different sizes is a challenge "particularly relevant for… beam-focusing metasurfaces."

  — [arXiv 2404.14220](https://arxiv.org/abs/2404.14220)
- **SLM 2026**:
  - Endurance "still falls short of the lifetimes achieved by existing SLM technologies." The authors argue the limit is not intrinsic: GST has reached 10⁸ cycles optically, and "our recent work (to be published) has demonstrated over 10⁷ cycles in PCM-integrated waveguides using electrically driven heaters." Inverse-designed heaters are expected to help.
  - Buried-oxide absorption beyond about 7.5 µm and doped-Si loss limit long-wave IR operation.
  - "Switching speed is ultimately limited by the heater thermal time constant, and can be engineered to reach the microsecond regime for both amorphization and crystallization."
  - "Passive-matrix addressing… restricts frame rates"; this "will require pixel-level transistor integration."
  - Low fill factor in the prototype; an unmasked background.

  — [arXiv 2511.03583](https://arxiv.org/abs/2511.03583)
- **Nat. Photonics 2023 review** [Gu, Kim, Rivero-Baleine, Hu]: commercial success hinges on contrast, loss, speed, endurance, volatility and technology/manufacturing readiness. For PCMs the table lists failure by "elemental segregation; cyclic strain," speed limited by "crystallization speed," and "high voltage" as the challenge. — [arXiv 2205.14193](https://arxiv.org/abs/2205.14193); [DOI](https://doi.org/10.1038/s41566-022-01099-4)
- **Thermal review (2025)**: photonic switching volumes are "orders of magnitude larger" than in memory, which "introduces several thermal challenges that can lead to premature device failure." The review aims to extend the switched area "beyond several tens of microns." There is "growing demand for a better understanding of material performance… at larger length scales, involving systems beyond thousands of atoms and nanoseconds in duration." — [NSF PAR](https://par.nsf.gov/servlets/purl/10624940)
- **Small 2023**: scaling to microns brings "slower heat dissipation, greater atomic migration, higher power consumption, and potential delamination." — [arXiv 2305.14145](https://arxiv.org/abs/2305.14145)
- **J. Opt. 2026 perspective** [Hu-led]: continuously tunable phase-gradient metasurfaces "remain challenging due to the complexity of device control architectures, especially when compared to binary or discretely tunable systems." It proposes inverse-design-based thermal profile shaping and pixel-level control. — [DOI](https://doi.org/10.1088/2040-8986/ae3019)
- **Transient thermal inverse design (2026)** [KAIST-led, Hu co-author]: conventional heater design "relies largely on iterative trial and error involving numerous full-scale thermal simulations." Transient spatial control "has been explored far less," and temperature-dependent properties couple geometry, current and transient response. — [arXiv 2611.08098](https://arxiv.org/abs/2611.08098)
- **Collaborator-led statements with Hu as co-author**:
  - Electrical multilevel switching relies on stochastic nucleation, which "hinders the repeatability of multi-level states" (Sun 2025).
  - Electrically controlled PCM devices are "plagued by high insertion loss and low endurance," typically about 10⁵ cycles (Dutta 2026).
  - Non-uniform heater profiles "severely restrict the active switching area" (Tara 2026).

  — [arXiv 2407.00059](https://arxiv.org/abs/2407.00059); [arXiv 2604.08637](https://arxiv.org/abs/2604.08637); [arXiv 2606.08318](https://arxiv.org/abs/2606.08318)
- **AOP 2026 review** ("The changing face of phase change photonics", Xu…Ríos, Majumdar, Hu; Adv. Opt. Photon. 18(2), 285): the abstract says it identifies "challenges that PCM photonics need to address." The NSF PAR copy is embargoed until June 2027. — [DOI](https://doi.org/10.1364/aop.566688); [NSF PAR record](https://par.nsf.gov/biblio/10718921-changing-face-phase-change-photonics); [MIT MRL](https://mrl.mit.edu/node/405)
- **Talks**:
  - SPIE 2024 "where are the limits?" (Li and Hu) analyzes performance bounds on loss, crosstalk, energy and multilevel operation (per search snippet).
  - CLEO 2023 "Long Live O-PCMs": improvements "based on limiting PCM dewetting, protective layer delamination, and elemental migration."

  — [SPIE 2024](https://nanolithography.spiedigitallibrary.org/conference-proceedings-of-spie/13113/1311305/Nonvolatile-photonics-based-on-phase-change-materials--where-are/10.1117/12.3026861.full); [CLEO 2023](https://doi.org/10.1364/cleo_si.2023.sth1o.5)

### Inferences
- Problems a switching simulator or emulator could address directly:
  - temperature uniformity and switched-area prediction for heater and pulse design (they cite trial-and-error and costly full simulations);
  - choosing pulse amplitude and width to reach a target contrast without overheating (Garud);
  - partial-amorphization and multilevel targeting, where pulse energy or width maps to a level;
  - drive voltage and current reduction studies.
- Problems an intra-event time-series model is poorly placed to address: the dominant reliability failures (delamination, Al electromigration, hydrogen pinholes) are mechanical or chemical and unfold over 10³–10⁴ cycles. Predicting them needs cycle-history models, ideally with mechanical state, not 50 µs thermal-optical trajectories.

### Gaps
- The challenge lists in the AOP 2026 review and the quantitative bounds in JSTQE 2024 could not be read; both full texts were inaccessible.
- No talk video or slides from Hu himself (2024–2026) were found. The two NASA-hosted slide decks and manuscripts (2022–2023) are the closest.

## Has the group or its collaborators done ML, data-driven modeling, closed-loop control or inverse design related to PCM switching?

### Takeaway
Yes, but not data-driven time-series modeling of switching dynamics. Their closed-loop example is a rule-based, camera-feedback voltage controller (Garud et al., 2024; NASA-led, Hu co-author) that updates pulses every 14 events. Inverse design targets heaters (steady-state 2024; transient 2026) and optics (DNN and S-matrix metasurface design; neural-network meta-atoms; poles-and-zeros design). No paper found uses ML surrogates or sequence models of electrothermal switching or of cycling drift.

### Cited Findings
- **Closed-loop adaptive pulse optimization** (Garud et al., pss RRL 2024; Kim corresponding; Hu and Gu co-authors). A GUI/MATLAB loop takes a SWIR image before each pulse and computes ΔR per camera pixel and the "healthy switchable area." It fits linear regressions (y = m₁x + m₂) to reflectance trends and "updates the pulse parameters every 14 switching events, or 7 cycles," changing the voltage "by only 0.25 V." It also checks that the mean reflectance is flat before pushing for a larger ΔR toward a user-set target, and lowers the voltage when it detects damage.
  - The logic was first checked offline against a human operator's decisions ("the computer mimicked the human decisions at each 14th switching event closely and erred on the side of caution").
  - It then ran a line-pattern device for >13,000 events and caught slow drifts that "would be difficult for a human" to detect.

  — [arXiv 2404.14220](https://arxiv.org/abs/2404.14220)
- The 2024 failure paper states the algorithm "provides a facile route enabling automated, dynamic adjustment of the pulse parameters without human intervention." It was "not implemented" there; pulses were adjusted by hand during the 67,500-cycle run. — [arXiv 2409.12313](https://arxiv.org/abs/2409.12313)
- **Thermal inverse design of heaters**:
  - Dao and Hu (J. Appl. Phys. 2024; FiO 2024): optimizes a binary resistivity map for prescribed **steady-state** temperature profiles. It "does not entail extensive iterative simulations of the entire heater structure."
  - Huang, Zhang, Dao, Hu, Kim (arXiv Nov 2026): extends this to **pulsed/transient** heating "within one closed design loop." It reduces non-uniformity more than 20×, cancels the gradient of a heater in series with a diode, and produces prescribed linear gradients.
  - Tara, Dao, Hu, Majumdar (arXiv 2026): experimental inverse-designed doped heater (see Q1).

  — [arXiv 2409.02262](https://arxiv.org/abs/2409.02262); [FiO 2024](https://doi.org/10.1364/fio.2024.jw4a.63); [arXiv 2611.08098](https://arxiv.org/abs/2611.08098); [arXiv 2606.08318](https://arxiv.org/abs/2606.08318)
- **Optical inverse design and ML for PCM metasurfaces**:
  - An et al., Nanophotonics 2022 [Hu last author]: deep learning for forward modeling and inverse design of embedded active metasurfaces, combined with scattering-matrix optimization. Example: a continuously tunable GSST mid-IR bandpass filter on a Si heater between DBRs, with ~10 nm passband, Q ~10² and OD ≥ 3.
  - Ríos et al., APR 2021: "neural-network-designed GSST meta-atoms" with 2π coverage.
  - Popescu et al., J. Opt. 2026: "direct search optical inverse design" for phase-gradient tuning, and "thermal profile shaping via patterned doping."
  - Zhang, Kim, Kim, Hu (arXiv 2026): pole/zero inverse design that optimizes the Kerker condition "across a continuum of refractive-index states" of a PCM metasurface.

  — [An 2022](https://doi.org/10.1515/nanoph-2022-0152); [arXiv 2007.07944](https://arxiv.org/abs/2007.07944); [J. Opt. 2026](https://doi.org/10.1088/2040-8986/ae3019); [arXiv 2610.17587](https://arxiv.org/abs/2610.17587)
- **ML for materials discovery**: the DARPA ATOM overview (2024; Hu co-author) notes that PCMs and nickelates, "integrated with machine learning to accelerate insights into new materials, show initial promise." The 2025 thermal review cites ML interatomic potentials and DFT/ML screening as routes to larger-scale PCM modeling. — [ATOM 2024](https://doi.org/10.1117/12.3015512); [NSF PAR](https://par.nsf.gov/servlets/purl/10624940)
- **Data infrastructure**: open-source cycling hardware and software (MATLAB scripts for "automated image collection and high voltage pulse application to O-PCM devices"), proposed for "high-throughput screening" with combinatorial deposition. The SLM figure data are on Zenodo. The NASA MRS 2023 slides list a "PCM-net database" without details. — [GitHub](https://github.com/cp649/On-Chip-SOI-PCM-Cycling); [arXiv 2307.06216](https://arxiv.org/abs/2307.06216); [Zenodo](https://doi.org/10.5281/zenodo.20563554); [NASA MRS slides](https://ntrs.nasa.gov/api/citations/20230016595/downloads/MRS%20Fall%20Meeting%20Slides_STRIVES.pdf)

### Inferences
- The group already works in the loop "measure per-cycle optical response → adjust next pulse." Their controller is a hand-designed regression over 14-event windows with fixed 0.25 V steps. A learned model that predicts next-cycle contrast, drift or imminent damage from cycle history (images, resistance, pulse settings) would upgrade a tool they already use and name as needed. That would be a cycle-domain forecasting task.
- Their inverse-design work is limited by the cost of transient electrothermal simulation ("numerous full-scale thermal simulations"). A fast, validated emulator of pulse → temperature field → amorphized fraction (the user's emulator task) could serve as a surrogate inside heater or pulse inverse design and model-predictive pulse selection. This is the clearest fit for µs-scale time-domain prediction, provided it outputs spatial uniformity and the final phase map, not only 1550 nm reflectance.
- Two calibration mismatches with the user's simulator should be fixed before pitching it as useful:
  - BOX thickness: their MIT LL heater wafers are about 1 µm; the user assumes 3 µm.
  - GSST crystallization kinetics: their measured TTT nose is near 820 K; the user's phenomenological nose is at 740 K. Their device SET pulses (ms to s) also suggest much slower crystallization at heater temperatures of 550–630 K than a 0–50 µs window can capture.

### Gaps
- No Hu-group or collaborator publication was found that trains ML surrogates on electrothermal or phase-change simulations, or sequence models on cycling data. This is a negative search result, not proof of absence; internal or unpublished work (e.g. the "reliability assessment framework" talk, SPIE 2026, no abstract) may exist. — [SPIE 2026](https://doi.org/10.1117/12.3112736)
- The Dao and Hu J. Appl. Phys. 2024 DOI was not retrieved; it is cited through arXiv and OpenAlex.
