# Phase-change and non-volatile reconfigurable photonics, 2020–2026: open problems, materials, calls for modeling/ML, and application metrics in reviews, roadmaps and perspectives

Verification tags used below:
- **[full text]**: read and keyword-searched in the full text during this session. This applies to the iScience 2023 roadmap, the Science Bulletin 2023 perspective, the ACS Photonics 2022 perspective, the Nature Photonics 2023 review (accepted manuscript), the APL Materials 2023 review, the Aryana 2023 thermal-modeling paper, the 2024 Active Metamaterials Roadmap, and the abstracts and introductions of the Dutta 2026 and Schüler 2026 preprints.
- **[abstract only]**, **[snippet only]**: only the abstract, a search snippet or a secondary write-up was seen.
- **[unverified]**: inferred or from memory.

Per-material property values are deliberately left out. The one exception is a cooling-rate discrepancy, flagged in Q3, because it bears on model-parameter uncertainty.

## Q1. Which reviews, roadmaps and perspectives exist (2020–2026), and what challenges do they list?

### Takeaway
Since 2022 a tight cluster of perspectives and roadmaps has appeared. The authors come mostly from the UW (Majumdar), MIT (Hu/Gu), UMD (Ríos), Pitt/Oxford/Münster (Youngblood, Bhaskaran, Pernice), RWTH (Wuttig) and Exeter (Wright) groups. They converge on the same blockers for **electrically programmed** PCM photonics:
- device endurance far below the ~10⁹ "commercial" target;
- optical loss;
- **non-deterministic multilevel programming**, blamed on stochastic nucleation and melt-quench variability;
- device-to-device and cycle-to-cycle variation;
- pulse conditions that have to be found by **trial and error close to the damage threshold**;
- heater co-design (hot spots, voltage);
- foundry/PDK integration and system-level scale-up.

Crystallization (SET) speed and energy appear as limits for computing and dynamic uses. The UW group, however, explicitly dismisses switching speed as unimportant for "set-and-forget" uses, so the importance of speed depends on the application.

### Cited Findings

**Inventory of reviews, roadmaps and perspectives (chronological)**
- 2020: Abdollahramezani et al., "Tunable nanophotonics enabled by chalcogenide phase-change materials" (Nanophotonics), a review of PCM metasurfaces and PICs [listing only, not read] — [arXiv](https://arxiv.org/pdf/2001.06335)
- 2022: Martin-Monier, Popescu, Ranno, Mills, Geiger, Callahan, Moebius, **Hu**, "Endurance of chalcogenide optical phase change materials: a review," Optical Materials Express 12(6), 2145–2167. It covers the parameters that affect crystallization and re-amorphization, failure mechanisms, and design rules for cycling durability [abstract only] — [OUCI record](https://ouci.dntb.gov.ua/works/4Lgvx2w7)
- 2022: Chen, Fang, Miller, Rarick, Fröch, …, Majumdar, "Opportunities and Challenges for Large-Scale Phase-Change Material Integrated Electro-Photonics," ACS Photonics perspective (DOI 10.1021/acsphotonics.2c00976; received June 2022) [full text] — [PDF](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- 2023: Fang, Chen, Tara, Majumdar, "Non-volatile phase-change materials for programmable photonics," Science Bulletin perspective (DOI 10.1016/j.scib.2023.03.034; volume and pages not verified) [full text] — [PDF](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
- 2023: Youngblood, Ríos, Pernice, Bhaskaran, "Integrated optical memristors," **Nature Photonics** 17, 561–572, a review [full text of the accepted manuscript] — [Nature](https://www.nature.com/articles/s41566-023-01217-w); [accepted manuscript](https://par.nsf.gov/servlets/purl/10427371)
- 2023: Fang, Chen, Tossoun, Cheung, Liang, Majumdar, "Non-volatile materials for programmable photonics," **APL Materials** 11, 100603, a review comparing PCMs, ferroelectrics, memristive oxides, magneto-optics and flash [full text] — [DOI](https://doi.org/10.1063/5.0165309); [PDF](https://par.nsf.gov/servlets/purl/10473670)
- 2023: Prabhathan et al. (with sections by Wuttig, Hu, Majumdar, Losurdo, Gholipour, Richardson, Eggleton, Miao and others), "Roadmap for phase change materials in photonics and beyond," **iScience** 26, 107946 [full text] — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438); [PDF](https://lamarr.ece.uw.edu/research/amlab/Papers_Journals/PCM_Roadmap_iScience.pdf). Its section topics are:
  - optical behaviour from the visible to THz;
  - property design of chalcogenide PCMs (Wuttig, Müller);
  - tunable plasmonics;
  - THz;
  - PCMs for integrated photonics (Popescu, Mills, Gu, **Hu**);
  - Sb₂S₃ devices (Losurdo);
  - programmable Si photonics (Fang, Chen, Majumdar);
  - chalcogenide PICs (Lai, Merklein, Eggleton);
  - an ultrafast all-optical switch (Tong … Miao);
  - reconfigurable PCM metasurfaces (Mandal, Cui, Sheikh Ansari, Bhingardive, Gholipour);
  - multi-material engineering (Kang, Richardson);
  - electro-thermal conversion and storage. **Caution:** this last section is about latent-heat thermal-storage "PCMs", a different material class. Any literature-mined corpus must separate the two meanings of "PCM".
- 2023: "A Survey on Optical Phase-Change Memory: The Promise and Challenges" (IEEE Access). Its snippet lists write endurance and bit-width limits as bottlenecks for photonic in-memory computing [snippet only] — [IEEE accepted manuscript](https://ieeexplore.ieee.org/ielaam/6287639/10005208/10032491-aam.pdf)
- 2024: Shekhar, Bogaerts, Chrostowski, Bowers, Hochberg, Soref, Shastri, "Roadmapping the next generation of silicon photonics," Nature Communications 15, 751. A general silicon-photonics roadmap with only a short passage on PCMs [full text of arXiv version] — [Nature](https://www.nature.com/articles/s41467-024-44750-0); [arXiv](https://www.arxiv.org/pdf/2305.15820)
- 2024: "The 2024 Active Metamaterials Roadmap" (J. Phys. D: Appl. Phys.). Section 10 is "Phase change material based active and reconfigurable optical metasurfaces," from Exeter (C. D. Wright, J. Shields) and ICMAB Barcelona; co-author names partly inferred from e-mail addresses [full text] — [arXiv](https://arxiv.org/pdf/2411.09711)
- 2024: "Versatile spaceborne photonics with chalcogenide phase-change materials" (npj Microgravity). Its snippet says PCMs "have recently shown a high degree of space radiation tolerance" [snippet only] — [Nature](https://www.nature.com/articles/s41526-024-00358-8)
- 2025: Huang, Lee, **Takeuchi**, **Ríos Ocampo**, "Optical Phase Change Materials," **Annual Review of Materials Research** 55, 255–283 [abstract only] — [NSF PAR](https://par.nsf.gov/biblio/10633780-optical-phase-change-materials); [Annual Reviews](https://www.annualreviews.org/content/journals/10.1146/annurev-matsci-080522-094849)
- 2025: physica status solidi (RRL) special issue "Phase-Change and Ovonic Materials (Sixth Edition)." The editorial notes that GST's telecom-band absorption motivates lower-loss alternatives [snippet only] — [Wiley](https://onlinelibrary.wiley.com/doi/10.1002/pssr.202500218)
- 2026: Xu, Chen, Sun, Roberts, Tibbetts, Polking, Popescu, Gu, Ríos Ocampo, Majumdar, **Hu**, "The changing face of phase change photonics." It covers material design principles, processing, device integration and "industry-standard foundry manufacturing," and "identif[ies] challenges that PCM photonics need to address." The venue (Advances in Optics and Photonics 18(2), 285) is **inferred from a link**, and the full text is embargoed on NSF PAR until June 2027 [abstract only] — [MIT MRL](https://mrl.mit.edu/node/405); [NSF PAR](https://par.nsf.gov/biblio/10718921-changing-face-phase-change-photonics)
- 2026: "A review of phase-change display: materials, architectures, driving, and applications" (Springer) [snippet only; the page needs authentication] — [Springer](https://link.springer.com/article/10.1007/s44519-026-00021-7)

**Overall framing**
- The roadmap's stated outlook: "the forthcoming phase of research must focus on advancing energy efficiency, switching speed, and switching repeatability within these platforms" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- Science Bulletin lists six open questions:
  - extending operation to visible wavelengths;
  - endurance "ideally > 10⁹ cycles";
  - "How to achieve a deterministic multilevel operation?";
  - 2π phase shift;
  - foundry fabrication;
  - "How to control a large 2D array of phase-change pixels/switches individually?"

  — [Fang et al., Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
- ACS Photonics names the main limitations as "high optical loss, binary modulation, low endurance, and difficulty identifying accurate phase change conditions" — [Chen et al., ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- The Nature Photonics review says system-level research is held back by "the lack of understanding of material's failure mechanisms, and the low yield and complex fabrication … exacerbated by the lack of infrastructure and a 'master plan'". It adds that most optical memristors "have been reported on the level of one or few devices" — [Youngblood et al., Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)

**Endurance**
- From the integrated-photonics section (Popescu, Mills, Gu, Hu):
  - "the endurances of PCM photonic devices often remain in the level of a few thousands or even less … far from the intrinsic lifetime of these materials."
  - "a device that switches only once every minute over a two-year period already entails an endurance of 10⁶."
  - A half-million-cycle record (Meng et al.) shows promise "through judicious engineering of the heater geometry and material as well as capping layer."
  - "systematic studies on various failure modes … will be essential."

  — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- From the programmable-Si-photonics section (Fang, Chen, Majumdar): "commercial products normally require cyclability of >1 billion cycles, the highest endurance demonstrated in silicon photonic devices is only half a million cycles at high driving voltage (>10V)" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- Science Bulletin's account of why photonic devices fail more:
  - The photonic switching volume is "around five to six orders of magnitude larger than in electronic memory."
  - This makes failure mechanisms dominant that matter little in electronic memory: "surface oxidation, drastic volume change, elemental segregation, and dewetting in the molten state."
  - It states: "the best record in electrical switching so far has been 5000 cycles in PIC."

  **Conflict:** the roadmap and ACS Photonics cite over half a million cycles (external heaters at high voltage). The two figures probably refer to different device classes; this is not resolved — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf); [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- Electrical switching needs a heater at or above the PCM melting temperature, "which causes thermal fatigue and eventual damage to the device." The review points out that optically switched PCMs reach more cycles than electrically switched ones and calls "energy efficiency and cyclability in electrically programmable phase-change photonics … an outstanding challenge" — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)
- Recent device results:
  - GSST in an electrothermal (on-chip-type) configuration: "Limited endurance … is however increasingly becoming a bottleneck." Design rules derived from failure analysis raised endurance to ">67,000 cycles" [abstract only] — [Popescu et al., arXiv 2024](https://arxiv.org/abs/2409.12313v1)
  - Sb₂S₃ on Intel's 300-mm platform: >5,000 switching events [abstract only] — [Chen et al., npj Nanophotonics 2024](https://par.nsf.gov/biblio/10538288). The same group later reported up to 50,000 [snippet only] — [SPIE 2024](https://journals.spiedigitallibrary.org/conference-proceedings-of-spie/PC13110/PC131101H/Toward-large-scale-nonvolatile-electrically-programmable-photonics-with-deterministic-multilevel/10.1117/12.3028727.full)
  - Sb₂Se₃: tapering and segmentation gave "record high endurance greater than 100 million cycles" at "< 5V," validating the hypothesis that low endurance comes from "large programming volumes" — [Dutta, …, Hu, Majumdar, Adv. Mater. 2026 / arXiv 2604.08637](https://arxiv.org/pdf/2604.08637); [Wiley](https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/adma.202522895)
- Melt-quench is the weak point for metasurfaces:
  - "One of the major points of instability in phase change metasurfaces is the melt-quench transition"; avoiding it "will yield higher endurance devices with lower drift" — [iScience roadmap 2023, metasurface section](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - Amorphisation is "possibly [the] most testing" design constraint for PCM metasurfaces — [2024 Active Metamaterials Roadmap](https://arxiv.org/pdf/2411.09711)

**Switching speed (especially SET/crystallization) and energy**
- From the property-design section (Wuttig, Müller): "The crystallization speed is crucial for PCMs, since this process is the time limiting step" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- Nature Photonics 2023 on crystallization energy and speed:
  - "the energies associated with crystallization limit their efficiencies to >1 nJ."
  - "an optical memristor with sub-10 ns switching speeds (for both WRITE and ERASE operations) has yet to be demonstrated in a single platform."
  - Fast updating matters "where the stored weight array requires retraining or the size of the matrix operation exceeds the physical number of photonic memory cells."
  - The field needs to move "beyond the 10 MHz speed limit we have identified."

  — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)
- APL Materials: "The switching time of PCMs is also relatively slow in photonics, which prevents them from high-speed operation" — [APL Mater. 2023](https://par.nsf.gov/servlets/purl/10473670)
- The 2024 Active Metamaterials Roadmap on the loss–speed trade-off: GSST, Sb₂S₃ and Sb₂Se₃ "have crystallisation speeds much lower than that of Ge₂Sb₂Te₅ … which relaxes, considerably, thermal design constraints, though at the cost of slower switching capabilities (of the microsecond order)." Where "large endurance and fast switching speeds are required … fast crystallisers, such as GST, will be required" — [2024 Active Metamaterials Roadmap](https://arxiv.org/pdf/2411.09711)
- Multi-material section (Kang, Richardson): "lingering issues such as cycling degradation and low quenching speed of both traditional and alternative PCMs have been a bottleneck limiting their acceptance" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- Example of slow SET in thick GSST metasurfaces: 250-nm GSST was switched with 5 µs (amorphization) and 200 ms (crystallization) pulses, "at the cost of limited cyclability (40 cycles)" — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
- Crystallization needs the PCM held between Tg and Tm "for a long time (hundreds of ns or longer)" — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- **Counter-view (same UW group):**
  - "traditional switching metrics, like switching speed, may not be appropriate… improving PCM switching speed has little or no significance in practical applications" — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
  - "temporal response or the switching times of PCM-based programmable units are of little significance"; "a GHz modulator with an endurance of 10¹⁰ would only last 10 s" — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- Silicon-photonics roadmap: PCMs "suffer from IL and significant dynamic power consumption, rendering them suited to only selected applications where sporadic phase shift is needed." It presents NOEMS as the more attractive next-generation phase shifter — [Shekhar et al., Nat. Commun. 2024 (arXiv)](https://www.arxiv.org/pdf/2305.15820)

**Optical loss**
- From the programmable-Si-photonics section:
  - GST-based Si photonics "still suffers from high insertion loss (IL) (>1dB)."
  - Wide-bandgap PCMs reduce IL below 1 dB, "but achieving <0.1dB IL and >30 dB ER simultaneously proves to be more difficult."

  — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- "The loss must be reduced below 0.01 dB per device to be useful in large-scale PICs" — [APL Mater. 2023](https://par.nsf.gov/servlets/purl/10473670)
- In the visible, "Sb₂S₃ is the only candidate, whose transparency window only partially covers the visible range" — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
- Loss attributed to "electromagnetic scattering in the interface"; tapering suppressed insertion loss by ~94% — [Dutta et al. 2026](https://arxiv.org/pdf/2604.08637)

**Multilevel precision and determinism**
- From the programmable-Si-photonics section:
  - "analog or multilevel operation of electrically tunable PCM devices remains elusive."
  - Fourteen levels with a graphene heater is "still far less than what has been achieved using optical switching and suffers from large state variations."
  - Proposed workarounds: segmented heaters (n heaters for n+1 binary-switched levels), or multi-pulse growth-dominated Sb₂S₃. Of the latter it says "deterministic operation may require complex pulse engineering."

  — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- ACS Photonics on why electrical intermediate states are unreliable:
  - "only two states (complete amorphous or crystalline phase) can be reliably produced."
  - "each time an amorphization event is triggered, the stochastic melt-quench process results in a slightly different amorphous state… the PCM ends up with a stochastic partial crystalline phase."

  — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- Science Bulletin on multilevel control:
  - "there has not been an effective solution for the optical state variation caused by the non-deterministic phase transition. For many applications, such as SLMs and optical computing, precise control of the optical levels is necessary."
  - Segmentation needs N−1 control signals for N levels, which is impractical for 2D free-space arrays: "A simple solution for the multilevel control of a 2D array of phase-change pixels will be a promising future research direction."

  — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
- From the Sb₂S₃ section (Losurdo):
  - Bit depth in Sb₂S₃ couplers "appears to be limited by the crystallization stochasticity."
  - Her group's study, however, "revealed that it is not a matter of stochasticity but of the spherulitic and inverted spherulitic crystals that depend on local temperature." This suggests the levels are temperature-history-determined and therefore predictable in principle.

  — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- An ideal optical memristor should "store and address intermediate states in a deterministic and continuous manner," with "a linear, precise, and semicontinuous response" — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)
- Deterministic multilevel today means fully switching unequal Sb₂S₃ segments, i.e. "quasi-continuous" tuning [abstract only] — [Chen et al., npj Nanophotonics 2024](https://par.nsf.gov/biblio/10538288)

**Uniformity, variability and reproducibility**
- From the integrated-photonics section (Hu group):
  - Film deposition with "large-area (wafer-scale) uniformity and batch-to-batch reproducibility ought to be validated."
  - "Device-to-device and cycle-to-cycle variations of switching parameters should be mitigated." The former likely comes from "variations of PCM material quality or contact and other parasitic resistances of micro-heaters." The latter, "detrimental to multilevel or analogue operation … could be correlated with stochastic nucleation."

  — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- From the metasurface section: researchers are exploring "switching protocols and mechanisms … to confine and reduce elemental migration … [to reduce] drift and noise associated with repeated switching events." In metasurfaces the problem "is compounded as transitions over relatively large micron-scale lateral areas" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)

**Heater design and thermal management**
- ACS Photonics devotes a section to "Difficulty Identifying Phase Change Conditions":
  - "the amorphization condition can be close to the device damaging threshold"; a Si waveguide was damaged at ~0.3 V above the amorphization voltage.
  - Simulations attribute the damage to "local hotspots at the edge of the waveguide, due to current crowding."
  - "the phase change condition is not universal … any change in the substrate or the cladding requires reoptimizing the heating conditions."
  - "identifying the accurate phase change conditions requires trials and errors … the conditions must be identified on several separate testing devices before being applied on large-scale PICs."

  — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- From the programmable-Si-photonics section:
  - Reaching <1 V "requires the co-optimization of microheaters both electrically and thermally"; the PIN doping profile, concentration, location and slab thickness "all need to be carefully designed."
  - Thick capping reduces heat loss "but will lead to trade-off in switching speed."
  - Hot spots arise from "non-uniform doping or uneven surfaces, and the higher temperature at the heater center."

  — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- "the trade-off between losses for metals in the proximity of the waveguide or long thermal constants for the metal heater far from the active material has been a continuing challenge" — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)
- "thermal management plays a critical role in improving the performance of PCM-based devices, especially as their length scales increase" — [Aryana et al., Small 2023 (arXiv)](https://arxiv.org/pdf/2305.14145)
- For metasurfaces, Au and Ag diffuse into chalcogenides at switching temperatures, and Al risks melting or deformation — [2024 Active Metamaterials Roadmap](https://arxiv.org/pdf/2411.09711)

**CMOS/foundry integration and scaling to arrays**
- "no commercial silicon photonics foundry has supported PCMs so far." Back-end-of-line (BEOL) deposition is the short-term route, "but opening windows in the oxide cladding … can be a challenging task at the wafer scale" — [APL Mater. 2023](https://par.nsf.gov/servlets/purl/10473670)
- Foundry compatibility is harder than assumed: contamination risks "are extremely difficult to evaluate." Selenium in new PCMs is "highly volatile and toxic," which disadvantages them against GST. The authors suggest dedicating a line to PCM photonics — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
- The roadmap proposes a staged path into a foundry process design kit (PDK) and notes that "introducing new PCMs into silicon photonics foundry will be more challenging" than GST for memory at Intel and IBM — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- The metasurface section calls "an end-to-end PDK for standardized widespread development of phase change metasurface based technologies … a global necessity" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- First foundry-scale step: Sb₂S₃ was added by BEOL to Intel 300-mm wafers with no change to the foundry process [abstract only] — [Chen et al., npj Nanophotonics 2024](https://par.nsf.gov/biblio/10538288)
- "no electrically controlled PCM demonstrations currently exist in a system level due to the challenges … such as the high loss" — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)

### Inferences
- Across reviews, the most-repeated blockers are, in order: endurance, multilevel determinism and variability, loss, and foundry integration. Pulse-condition finding and heater co-design come next. SET speed is contested: it is central for computing and dynamic metasurfaces (Wuttig, Youngblood et al., Wright) and irrelevant for trimming and routing (Majumdar group).
- Endurance has moved fast, from ~10 cycles in early electrical work to 10⁴–10⁵ (2023–2024) and >10⁸ (2026, Sb₂Se₃, nanostructured). Endurance may therefore stop being the gating issue sooner than determinism, variability and system-level scale-up, which remain largely unsolved.
- The Hu group's own emphasis (roadmap section, OME 2022 endurance review, Popescu 2024, Aryana 2023, the "changing face" 2026 review) is on **failure mechanisms, variability, accurate thermal modeling and foundry manufacturing**. A time-domain prediction pitch to that group should map onto those four themes.

### Gaps
- No 2023–2026 PCM-photonics review turned up in **Nature Reviews Materials, Nature Materials, Light: Science & Applications or Laser & Photonics Reviews** in this session's searches. This may reflect search limits rather than absence, and should be checked directly on the journal sites.
- Not checked: Bogaerts et al., "Programmable photonic circuits," Nature 2020, and Zhang/Ríos/Hu et al., "Myths and truths about optical phase change materials," Appl. Phys. Lett. 2021. Both are believed to exist [unverified in this session].
- The challenge list of the 2026 "changing face" review and the body of the 2025 Annual Review were not accessible; they may be the most current statements.
- The IEEE Access survey and the 2026 display review were seen only as snippets.

## Q2. Which PCMs are in active photonic use, what trade-offs do reviews state, how fast is the set growing, and is there a discovery push a cross-material model could serve?

### Takeaway
The core set in device work is small:
- **GST** (and Ge₃Sb₂Te₆): high contrast, fast, well characterised, but lossy in the VIS/NIR;
- **GSST**: IR-transparent amorphous phase, slower crystallization;
- **Sb₂Se₃**: lowest telecom loss, phase-only, but stoichiometry and secondary-phase degradation;
- **Sb₂S₃**: the only visible-range option, but Sb segregation;
- niche: **GeTe** and **Sb₂Te₃** (fast crystallizers), **In₃SbTe₂** (metallic crystalline phase for IR), and the ML-discovered **Ge₄Sb₆Te₇**.

Reviews explicitly ask to "expand the materials library," for "high-throughput stoichiometric engineering," and for ML-based property correlation. The bottleneck they name, however, is the **lack of characterization of switching kinetics, switching limits and endurance for the new alloys**, not a shortage of candidate compositions.

### Cited Findings
- **GST**:
  - "Classical Ge-Sb-Te (GST) alloys are characterized by strong optical absorption due to their small bandgap"; its loss prevents phase-only modulation — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - Most PCM metasurfaces use GST because it "is well characterised and has a high contrast," but its absorption "is non-negligible in the visible and near-infrared" — [2024 Active Metamaterials Roadmap](https://arxiv.org/pdf/2411.09711)
  - GST's toxicity is "very well-studied," a foundry advantage over Se-based PCMs — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
- **GSST (Ge₂Sb₂Se₄Te₁)**:
  - "a notable new addition to the O-PCM family"; Se substitution increases the bandgap and reduces free-carrier absorption, giving negligible amorphous-state absorption beyond 1.2 µm — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)
  - Selenium substitution reduces loss, but Te–Se alloys crystallize more slowly — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - "a common optical PCM tailored for infrared photonic applications" — [Popescu et al. 2024](https://arxiv.org/abs/2409.12313v1)
- **Sb₂Se₃**:
  - Low loss in both states in the C and O bands, suited to phase-only modulation; used with graphene heaters — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - The multi-material section reports it degrades over multiple cycles: "a slight deviation from the stoichiometry … can easily form undesirable secondary phases," and local heating causes "voids and local non-stoichiometry … ultimately causing cycling inconsistency" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - Its use in non-volatile programmable Si photonics was established by Delaney et al. (Sci. Adv. 2021) — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8208718/)
  - Highest endurance to date (>10⁸) in a nanostructured device — [Dutta et al. 2026](https://arxiv.org/pdf/2604.08637)
  - Optical switching beyond 10⁶ cycles [title only] — [arXiv 2310.10252](https://arxiv.org/pdf/2310.10252)
- **Sb₂S₃**:
  - Earth-abundant, non-toxic, and low-loss in the NIR and part of the visible.
  - "A major challenge … is its stability": Sb segregates above ~300 °C, "causing a drift in the response."
  - Also used for holographic displays and visible/NIR routers and beam steerers.

  — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - The only visible-range candidate — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
  - Chosen for the Intel 300-mm BEOL demonstration — [Chen et al. 2024](https://par.nsf.gov/biblio/10538288)
- **GeTe and Sb₂Te₃**: fast crystallization tied to metavalent bonding; Sb₂Te₃ is named as the fastest crystallizer and used for visible plasmonics — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- **The bonding-type trade-off**: metavalent PCMs "show higher modulation of refractive index and … faster crystallization dynamics compared to covalent PCMs, but with higher optical losses" — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371). Separately, a figure of merit across GST, GSST, Sb₂S₃, Sb₂Se₃, GeTe and GSSe shows "PCMs generally exhibit larger absorption losses as the refractive index contrast increases" — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- **In₃SbTe₂ (IST)**: becomes metallic on crystallization across the whole IR, avoiding the near-IR limit that the bandgap imposes on conventional PCMs; resonant metallic nanostructures can be written, modified and erased directly by laser — [Heßler et al., Nat. Commun. 2021](https://www.nature.com/articles/s41467-021-21175-7). A 2025 follow-up programmed large-area IR beam-shaping metasurfaces on a commercial direct-laser-writing system [snippet only] — [Conrads et al., Nat. Commun. 2025](https://publications.rwth-aachen.de/record/1011750/files/1011750.pdf)
- **Ge₃Sb₂Te₆**: listed in the roadmap's material survey alongside GST-225, the GSST series, Ge₂Sb₂Se₅, Sb₂S₃, Sb₂Se₃ and VO₂ — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438). It is used in 2026 laser-programmed nanoantenna metasurfaces — [Schüler et al. 2026](https://arxiv.org/pdf/2603.20901)
- **Ge₄Sb₆Te₇ (GST-467), an ML-discovered material**:
  - Found by CAMEO, a closed-loop Bayesian active-learning system run on X-ray diffraction measurements of composition spreads, with "a 10-fold reduction in experiments" — [Kusne et al., Nat. Commun. 2020 (arXiv)](https://arxiv.org/pdf/2006.06141)
  - The search objective was the largest amorphous–crystalline optical-bandgap difference. Reported to beat GST-225 in optical contrast in a side-by-side photonic device [secondary source] — [Springer Nature community post](https://communities.springernature.com/posts/closed-loop-autonomous-experimentation-discovers-cutting-edge-phase-change-memory-material)
  - Cited in the Nature Photonics review as an ML route to new O-PCMs — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)
  - Now used for multilevel photonic neural inference on SOI [snippet only] — [arXiv 2512.19105 (Dec 2025)](https://arxiv.org/html/2512.19105v1)
- **Explicit pushes to expand the materials set**:
  - The 2025 review says O-PCM development has been mostly "empirical and device-driven." It argues for "a holistic understanding and codesign of O-PCMs" to close knowledge gaps and "expand the materials library" [abstract only] — [Huang, Lee, Takeuchi, Ríos Ocampo, Annu. Rev. Mater. Res. 2025](https://par.nsf.gov/biblio/10633780-optical-phase-change-materials)
  - From the metasurface section: "the wide adoption of high throughput stoichiometric engineering techniques for the identification of precise compositions that exhibit low loss and favorable switching dynamics is essential." New alloys have been introduced, "although further characterization of switching limits and endurance on these alloys is a necessity." For GSST, SbS and SbSe, "switching speed limits, endurance cycling, grain sizes and chemical/environmental stability are yet to be fully understood" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - From the property-design section: "it is important to identify chalcogenides which crystallize rapidly," and "identifying correlations for relevant material properties is one of the most pressing needs for material scientists" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - "the exploration/discovery of novel PCM alloys specifically designed for integration in metasurface architectures is desirable" — [2024 Active Metamaterials Roadmap](https://arxiv.org/pdf/2411.09711)
  - Large-scale PICs need "very low-loss PCMs with bandgap energy in the ultraviolet range" — [APL Mater. 2023](https://par.nsf.gov/servlets/purl/10473670)
  - "It is also worth investigating when the phase-change properties of the material cease to exist as the material bandgap keeps increasing, which can be modelled using density functional theory and molecular dynamics" — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
  - One of four "areas in most need of improvement" is "Exploring new nonvolatile materials with high switching speeds… The best platform for optical memristor technology is still an open question" (this also covers non-PCM materials) — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)

### Inferences
- **Loss versus SET speed is structural.** It follows from bonding type: low-loss covalent PCMs crystallize slowly. The GSST, Sb₂Se₃ and Sb₂S₃ regime the user simulates (µs-to-ms SET) is exactly the one the reviews identify as slow-but-low-loss. That makes SET-duration prediction and early termination natural value targets for these materials.
- **Growth of the material set is slow.** Roughly one new widely adopted photonic PCM family has appeared every one to two years (GSST, then Sb₂S₃/Sb₂Se₃, then IST and GST-467). Each new material is then used across many device stacks: heater type, cladding, thickness, geometry.
- ACS Photonics states that switching conditions are "not universal" and must be re-optimized whenever the substrate or cladding changes. A model that generalizes **across stacks and geometries for four to six materials** therefore matches stated pain points better than a "foundation model across many materials."
- A cross-material dynamics model could serve the discovery push only if conditioned on kinetic and thermal descriptors. Reviews say exactly those descriptors (switching limits, kinetics, grain size) are poorly characterized for new alloys. Training data would therefore have to come from a physics simulator whose kinetic parameters for new materials are themselves uncertain, which risks building a model of the assumptions rather than of the materials.
- A more defensible cross-material angle is **inverse use**: infer kinetic parameters from measured time-domain signals, such as reflectance and temperature transients during switching. This would address the roadmap's "further characterization of switching limits … is a necessity." It is an inference, not a stated request.

### Gaps
- No source gives a quantitative count or timeline of how many PCMs are in photonic use; the growth-rate statement above is an inference from introduction dates in the cited works.
- No review was found that explicitly asks for a cross-material *switching-dynamics* model. The ML calls concern compositions and properties (see Q3).

## Q3. Where do reviews explicitly call for better modeling, in-situ monitoring, closed-loop control, or ML/AI?

### Takeaway
- **Modeling:** explicit and strong calls exist. They include coupled thermal–optical–electronic frameworks "for precise design of the temporal switching dynamics" (iScience roadmap), extending understanding to "non-isothermal and non-equilibrium conditions" and "complex pulsing schemes" (Wuttig), the observation that prior thermal models omit important terms (Aryana/Hu 2023), and the complaint that pulse conditions are found by trial and error and are not transferable (ACS Photonics 2022).
- **ML/AI:** the explicit calls target **materials discovery and property correlation**, metasurface inverse design, and (generically) "actuation routines." None targets switching-dynamics prediction.
- **In-situ monitoring and closed-loop control:** none of the five full-text reviews contains an explicit call for in-situ state monitoring or feedback-controlled programming of PCM devices (keyword search covered feedback, closed-loop, real-time, monitor, verify and calibrate). This is open whitespace, but also an unstated demand.

### Cited Findings

**Modeling and simulation**
- From the metasurface section (Mandal, Cui, Sheikh Ansari, Bhingardive, Gholipour):
  - "Switching dynamics, modulation contrasts, drift and endurance are a strong function of not just the material platform, but also the device architecture … there is a necessity to develop precise theoretical and simulation frameworks … that couple thermal, optical, and electronic physics for precise design of the temporal switching dynamics of such devices."
  - The outlook adds "Multiphysics modeling and simulation platforms."

  — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- From the property-design section (Wuttig, Müller): understanding must be extended "to more complex situations occurring in devices, which include interface effects, stoichiometric variation, aging, stress relaxation, extensive cycling, nano size effects, complex pulsing schemes with consideration also of non-isothermal and non-equilibrium conditions" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- Aryana, …, Gu, **Hu** (Small 2023):
  - "Although significant efforts have been devoted to accurate simulation of PCM-based devices … three important aspects … have often evaded prior models": enthalpy of fusion, the heat-capacity change at the glass transition, and liquid-phase thermal conductivity.
  - These "have long been overlooked in electronic PCM memories but only become important in photonics."
  - "the ability to accurately characterize the amorphization process is equally–if not more–important."
  - The modeled device is "a doped Si micro-heater design similar to that reported by Rios et al." The authors monitored reflectivity with a SWIR camera during successive amorphization pulses for validation.

  — [arXiv 2305.14145](https://arxiv.org/pdf/2305.14145); [NSF PAR](https://par.nsf.gov/biblio/10535040)
- ACS Photonics 2022:
  - "identifying the accurate phase change conditions requires trials and errors."
  - Conditions are "not universal"; changing the substrate or cladding "requires reoptimizing the heating conditions."
  - Conditions "must be identified on several separate testing devices before being applied on large-scale PICs."
  - Simulations were needed to explain hot-spot damage from current crowding.

  — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- From the programmable-Si-photonics section: deterministic multilevel tuning by multi-pulse partial crystallization "may require complex pulse engineering" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- From the Sb₂S₃ section: crystallization outcomes depend on "spherulitic and inverted spherulitic crystals that depend on local temperature." This argues for temperature-history-resolved kinetics models — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- From the multi-material section: ab-initio molecular dynamics is used to estimate quenching kinetics (self-diffusivity under ultrafast cooling), framing low quenching speed as a bottleneck — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- A 2026 RWTH/AMO preprint (with Wuttig and Taubner) on Ge₃Sb₂Te₆ under metallic nanoantennas:
  - "the complex crystallization kinetics of PCMs in the vicinity of metallic meta-atoms have not been studied yet."
  - It uses "A self-consistent multiphysics model, including electromagnetic, thermal, and phase-transition processes" to "enable the optimization of the laser parameters and the geometry."

  — [Schüler et al., arXiv 2603.20901](https://arxiv.org/pdf/2603.20901)
- Systematic failure-mechanism studies leading to "design rules" are called for and pursued — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438); [Popescu et al. 2024](https://arxiv.org/abs/2409.12313v1)
- A parameter-uncertainty symptom: reviews quote GST critical cooling rates that differ by roughly 10× — about 1 K/ns in [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf) and [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf), versus about 10 K/ns in the [2024 Active Metamaterials Roadmap](https://arxiv.org/pdf/2411.09711) and [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371). Even the best-studied PCM's kinetic thresholds are quoted inconsistently.

**ML/AI**
- "the concepts of machine learning and property classification could help to solve this task," meaning the identification of property correlations — [iScience roadmap 2023, property-design section](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- The roadmap summary highlights "deep learning-based metasurface design" and "leveraging emerging technologies like deep learning for metasurface design and development" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- "The use of machine learning and improvements in modelling and simulation are identified across several domains as routes to providing improved designs and actuation routines to achieve the desired performance for these complex systems" (a cross-cutting statement in the roadmap introduction). It also describes a workflow in which "Finite Element Models validated on experiments are then used to calibrate faster Reduced Order Models … creating a dataset of solutions to learn from," for the mechanical-metamaterials domain — [2024 Active Metamaterials Roadmap](https://arxiv.org/pdf/2411.09711)
- ML for discovery: the review cites Kusne et al.'s ML-found GST-467 — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371). The underlying work is a closed-loop autonomous experiment with Bayesian active learning — [Kusne et al. 2020](https://arxiv.org/pdf/2006.06141)
- "High throughput stoichiometric engineering" is called "essential" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)

**In-situ monitoring and closed-loop control (found only indirectly)**
- Science Bulletin, ACS Photonics, APL Materials, Nature Photonics and the iScience roadmap contain no explicit call for in-situ state monitoring or closed-loop programming of PCM devices [keyword search of the full texts, this session]. The nearest statements:
  - post-fabrication "calibrations … can be accomplished within a few switching events" — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
  - "combines both optical and electrical readout in the same memory cell" (for electronic-PCM/photonic hybrids) — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)
  - for all-optical PCM switches, "the need for a mature, matched laser control system … ensuring the stable phase transition cycles of the PCM, and improving the durability" — [iScience roadmap 2023, all-optical switch section](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- **Terminology caution:** in PCM-metasurface writing, "in-situ switching" means on-device switching with embedded micro-heaters, not monitoring — [2024 Active Metamaterials Roadmap](https://arxiv.org/pdf/2411.09711)
- The community frames the *absence* of control loops as an advantage. Thermo-optic crosstalk compensation algorithms "require additional software and complex control circuits," whereas PCMs, which need a high threshold to switch, "are unaffected by such thermal crosstalk" — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- Closed-loop and ML control exist in adjacent (thermo-optic) programmable photonics:
  - A 2025 preprint distinguishes open-loop calibration tables from "closed-loop approaches, where the working point of the PIC is monitored through internal or external photodetectors." It uses an ML model trained on in-situ-sampled data to pre-set phase-shifter powers on a thermally tuned mesh [snippet only] — [arXiv 2508.20882](https://arxiv.org/html/2508.20882)
  - In-situ backpropagation training of a photonic neural network used on-chip power monitoring [snippet only] — [Science 2023](https://www.science.org/doi/10.1126/science.ade8450)
  - Silicon-photonic systems already use "Monitoring PDs … for control and stabilization of wavelength, phase shift and temperature" — [Shekhar et al. 2024 (arXiv)](https://www.arxiv.org/pdf/2305.15820)

### Inferences
- The strongest documented demand that a time-domain model serves is **replacing trial-and-error pulse-condition search**. A model mapping pulse to heater T(t), crystalline fraction X(t) and reflectance R(t), and transferable across stacks (substrate, cladding, heater doping, thickness), answers ACS Photonics' "not universal … requires reoptimizing" and the roadmap's call for coupled frameworks for "temporal switching dynamics."
- A validated electrothermal + kinetics + optics simulator built on the Aryana-style doped-Si-heater configuration is itself aligned with the Hu-group modeling agenda. Fast ML surrogates of it would make the design sweeps the roadmap asks for practical.
- **Forecasting an event from its first 10 µs** has no explicit request in the reviews. It maps onto stated problems, though:
  - amorphization windows close to the damage threshold, so early abort could prevent destructive overshoot;
  - slow SET pulses of µs to ms in GSST, Sb₂Se₃ and Sb₂S₃, where early verification could shorten programming;
  - non-deterministic multilevel states, where a "predict-and-correct" program-and-verify loop could give deterministic levels without segmented heaters.

  It should be pitched as enabling a capability the field has not yet asked for, and as an alternative to the hardware workaround (segmented heaters) the field currently prefers.
- The value of deterministic surrogates for multilevel work depends on capturing **cycle-to-cycle stochasticity**. Reviews attribute variation either to stochastic nucleation (Hu group, ACS Photonics) or to temperature-determined spherulitic growth (Losurdo). Either way, the model should output distributions or uncertainty, and should condition on cycle history and prior amorphous state, since ACS Photonics notes that each melt-quench "results in a slightly different amorphous state".
- Endurance and failure prediction is what reviews value most, but it needs degradation physics: segregation, voids, dewetting, heater fatigue. A single-event simulator does not contain these, so time-domain models can contribute only via proxies, such as peak-temperature and overshoot statistics that relate to the failure modes identified.

### Gaps
- It could not be checked whether the 2026 "changing face" review or the 2025 Annual Review (co-authored by Takeuchi, a CAMEO co-author) explicitly calls for ML, autonomous experimentation, or closed-loop programming; full texts were inaccessible.
- No PCM-specific closed-loop, program-and-verify photonic programming paper was found in this session's searches. That does not prove none exists.
- No review mentions ML surrogates of electrothermal switching or time-series forecasting of PCM switching; the absence is confirmed only for the five full-text reviews.

## Q4. Application drivers and the metrics that matter for each (to judge which prediction tasks have value)

### Takeaway
PCM photonics is pulled by:
- set-and-forget programmable PICs (trimming, routing, meshes);
- optical neural network (ONN) inference and in-memory computing;
- free-space metasurfaces (beam steering/LiDAR, varifocal lenses, SLMs, holography);
- displays and AR;
- optical memory;
- cryogenic/quantum and space photonics.

Required metrics diverge sharply. Trimming and routing need only ~10³ cycles but ultra-low loss and precise levels. ONN inference tolerates low endurance but needs precise, deterministic analog levels. ONN training, LiDAR and displays need 10⁹–10¹⁰ cycles, fast low-energy updates and, for computing, sub-10 ns WRITE and ERASE, which PCMs do not deliver today.

### Cited Findings
- **Overall framing**: PCM metasurfaces serve both "dynamically active" uses (modulation, beam steering, display) and "reconfigurability, where the functionality is switched from time to time" (optical computing, filtering, reconfigurable lensing) — [2024 Active Metamaterials Roadmap](https://arxiv.org/pdf/2411.09711)
- **Trimming and calibration of PICs**: once post-fabrication calibration is done, "any further adjustments will hardly be required … an endurance of 1000 cycles will be more than enough, which has already been reported" — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
- **Programmable PICs and optical programmable gate arrays (OPGA, the optical analogue of an FPGA)**:
  - Requirements: "switching voltage must be reduced to CMOS level (<1V)"; "<0.1dB IL and >30 dB ER simultaneously"; multilevel operation; ">1 billion cycles" for commercial products; foundry compatibility — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - Loss "below 0.01 dB per device" for large-scale PICs. PCMs fit "applications that only require infrequent switching, such as photonic RAM, trimming photonic resonators, optical routing in PICs, and inference for optical neural networks" — [APL Mater. 2023](https://par.nsf.gov/servlets/purl/10473670)
  - Target systems: quasi-arbitrary unitary transforms, nonblocking switching fabrics, redundancy, multipurpose PICs, ONNs and quantum simulation, but "no electrically controlled PCM demonstrations currently exist in a system level" — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
  - PCMs suit "only selected applications where sporadic phase shift is needed" — [Shekhar et al. 2024](https://www.arxiv.org/pdf/2305.15820)
- **Optical neural networks and in-memory computing**:
  - "If used purely for inference, a low endurance may be sufficient. However, for general purpose computing, the weights need to be constantly updated, and very high endurance comparable to the phase-change electronic memory will likely to be necessary" — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
  - The ideal optical memristor "simultaneously optimizes retention time, programming speed, cyclability, precision, and modulation depth." Programming speed should be "close to GHz," with all transitions taking equal time. Retention should be "over decades," operating power "a few mW or less," and voltage "sub-5V." "Computing approaches are performance demanding and thus optical memristors with a linear, precise, and semicontinuous response, long-retention, and large cyclability are necessary."
  - PCMs have the highest storage density but ">1 nJ" crystallization energy, and fast updates are needed for retraining and time-multiplexed weights.

  — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)
  - Endurance figures (10³ to a few 10³) "can already fulfill the demand of … reconfigurable optical neural networks with offline training" — [iScience roadmap 2023, Hu group section](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - Work published in 2026 frames PCM photonics around AI, in-memory computing and the "memory wall" — [Dutta et al. 2026](https://arxiv.org/pdf/2604.08637)
  - The ML-discovered GST-467 is being applied to multilevel non-volatile neural inference [snippet only] — [arXiv 2512.19105](https://arxiv.org/html/2512.19105v1)
- **Spatial light modulators**:
  - Non-volatile SLMs avoid liquid-crystal "phase jitter and pixel crosstalk."
  - For static beam shaping at 10 reconfigurations a day, "an endurance of 10⁴ cycles will lead to a lifetime of almost 3 years."
  - Free-space modulation needs full 2π phase, which requires thick PCM that "can no longer hit the critical cooling rate for amorphization."
  - Per-pixel multilevel control of 2D arrays remains unsolved.

  — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
- **LiDAR and beam steering**:
  - "Ranging requires constant scanning of the laser beam; hence very high endurance (>10⁹) will be necessary" — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
  - "display … and light detecting and ranging (LIDAR) … applications also require slow (∼100 Hz to 1 kHz) but low-energy modulation" — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
  - Sb₂S₃ is proposed for reprogrammable visible and NIR beam steerers — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- **Displays and AR/VR**:
  - Displays refresh at >60 Hz, so "high endurance (>10¹⁰) may be needed to operate up to 5 years" — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
  - "A transparent PCM in the entire visible range can unlock several emerging applications from augmented/virtual reality (AR/VR) display to quantum photonics" (for example, AR pixel dimming) — [Sci. Bull. 2023](https://labs.ece.uw.edu/amlab/Papers_Journals/Roger_Perspective_Science_Bulletin.pdf)
  - PCM color displays are presented as using less energy "even lower than commercial e-paper" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
  - A 2026 review covers phase-change displays (materials, architectures, driving, applications) [snippet only] — [Springer 2026](https://link.springer.com/article/10.1007/s44519-026-00021-7)
- **Optical memory**: non-volatility is defined as "expected > 10 years of retention time" — [APL Mater. 2023](https://par.nsf.gov/servlets/purl/10473670). Storage density, extinction ratio, switching energy and speed cannot yet all be maximized at once by any single technology — [Nat. Photon. 2023](https://par.nsf.gov/servlets/purl/10427371)
- **General switching specifications**: "a device that switches only once every minute over a two-year period already entails an endurance of 10⁶" — [iScience roadmap 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10579438)
- **Cryogenic and quantum**: PCMs "can be efficiently tuned even at cryogenic temperatures" or "programmed at room temperature before putting in a cryogenic environment" — [ACS Photonics 2022](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Perspective.pdf)
- **Space**: reconfigurable optics for space (JWST is cited as motivation) — [Aryana et al. 2023](https://arxiv.org/pdf/2305.14145). PCMs show "a high degree of space radiation tolerance" [snippet only] — [npj Microgravity 2024](https://www.nature.com/articles/s41526-024-00358-8)

### Inferences
Value of the user's prediction tasks against stated needs. The "stated need" column is sourced above; the "fit" judgements are the author's.

| Stated need (source) | Prediction task that addresses it | Fit |
|---|---|---|
| Pulse conditions found by trial and error, near the damage threshold, not transferable across substrate/cladding (ACS Photonics 2022) | Pulse → T_heater(t), X(t), R(t) surrogate generalizing across stacks; inverse pulse design | **Strong** |
| Coupled thermal–optical–electronic frameworks for "temporal switching dynamics" (iScience roadmap 2023); accurate thermal modeling (Aryana/Hu 2023) | Validated simulator plus fast surrogate for design sweeps (heater doping, capping, thickness) | **Strong** |
| Deterministic multilevel; "complex pulse engineering"; precise levels for SLMs and computing (roadmap; Sci. Bull.; Nat. Photon.) | Final-state (X, R) prediction with uncertainty; pulse-train design; predict-and-verify | **Strong if stochasticity and history are modeled; weak if deterministic only** |
| Low switching voltage and energy; heater co-design; hot spots (roadmap; Nat. Photon.) | Energy-optimal pulse shaping; peak-temperature and overshoot prediction | Moderate |
| Slow SET for low-loss PCMs; fast weight updates for ONN training (Wright 2024; Nat. Photon. 2023) | Minimum-SET-time prediction; early-termination forecasts from the first µs | Moderate (valuable for ONN training and dynamic metasurfaces; irrelevant for trimming) |
| Endurance and failure modes; device-to-device and cycle-to-cycle variation (Hu group, roadmap; Nat. Photon.) | Degradation-aware forecasting | Weak with the current simulator (no segregation, void or dewetting physics); needs measured cycling data |
| Closed-loop or in-situ-monitored programming | Early-event forecasting and program-and-verify | No stated demand. It is an opportunity, but has to be argued from first principles |
| Expanding the materials library; high-throughput discovery (Annu. Rev. 2025; roadmap; Active Metamaterials Roadmap 2024) | Cross-material dynamics model | Weak to moderate. Better framed as cross-stack generalization over four to six materials, plus inverse kinetic-parameter extraction |

- Application relevance by metric:
  - **Trimming and routing** (most mature, 10³ cycles suffice): value is end-state accuracy and first-time-right programming, not time-resolved dynamics.
  - **ONN inference and SLMs**: value is precise, deterministic levels and array-scale programming. This is where predicted pulse-to-level maps and predict-and-verify loops matter most.
  - **ONN training, LiDAR and displays**: these demand speed, energy and 10⁹–10¹⁰ cycles. Time-domain modeling matters most here, but these uses are furthest from what PCMs can currently do.

### Gaps
- No review gives an application-specific required **number of levels**; the Nature Photonics review asks only for "deterministic and continuous" states. Concrete bit-depth targets for ONNs or SLMs were not found.
- No review gives an explicit **energy-per-switch target**. The nearest are the ">1 nJ" PCM limit and the "few mW, sub-5 V" ideal in Nature Photonics 2023, and "<1 V" in the iScience roadmap.
- No funding-program or industry document stating concrete PCM-photonics needs was retrieved. A UVA national-security report on advanced optical materials (Dec 2025) appeared in a search but was not read.
- The display review (2026) and the IEEE Access survey were not read in full, so display-specific driving and grayscale requirements and memory bit-width requirements remain unverified.
