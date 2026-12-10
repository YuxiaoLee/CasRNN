# Modeling, ML and control of phase-change-material (PCM) switching (photonic and electronic, 2018–2026): what exists, and what gaps a time-domain neural surrogate could fill

Conventions. Research done 2026-12-10 with web search and full-text or abstract reads. Each work is logged as **In** (inputs) / **Out** (outputs) / **Data** (size and source) / **Time-resolved?** / **Validation, cost** where the source allowed. **[UNVERIFIED]** marks claims taken only from search-result summaries or abstracts that I could not check against the full text. In these notes "PCM" means chalcogenide phase-change materials (GST, GSST, Sb2Se3, Sb2S3 and similar). A separate, unrelated ML literature uses "PCM" for latent-heat thermal-storage materials (see Q2), so do not cite it as prior art.

---

## Q1. Physics-based multiphysics models of PCM photonic switching (electrothermal + JMAK/CNT, phase-field, cellular automata, kMC); open-source tools; validation and cost

### Takeaway
Most published photonic-PCM simulators fall into three groups:
- **1D optical-thermal models of laser switching.** These resolve temperature and melting at picosecond resolution but do not simulate recrystallization kinetics. Examples: Resl et al. 2024 (open-source Python) and Laprais et al. 2024 (in-house MATLAB).
- **Cellular-automata kinetics with effective-medium optics,** also for laser switching (Wang/Simpson 2021).
- **Thermal-property-focused models of microheater devices** (Aryana et al. 2023).

Kinetics-rich models (multi-phase-field coupled to electrothermal solvers, and device-scale ML-potential molecular dynamics) are concentrated in electronic PCM memory. I found no open-source, validated, time-resolved simulator for electrically (microheater) driven photonic PCM that combines electrothermal, crystallization-kinetics and optics. Only one source reported compute cost (Resl: "seconds").

### Cited Findings

#### Photonic PCM, laser-driven
- **Resl, Hingerl, Gutierrez, Losurdo, Cobet, "Optimizing laser-induced phase transformations in Sb2S3 thin films: Simulation framework and experiments," J. Appl. Phys. 136, 173108 (published 5 Nov 2024).** Affiliations: JKU Linz, U. Cantabria, CNR-ICMATE Padova. — [Resl et al. 2024, JAP full text](https://iris.cnr.it/retrieve/3f11100e-8f95-477b-8fa8-854a251fa4cd/Resl%20et%20al%202024_Optimizing%20laser-induced%20phase%20transformation...%5bLosurdo%5d.pdf); [DOI](https://doi.org/10.1063/5.0224152)
  - **Model:** Abeles transfer-matrix optics plus a 1D finite-element heat equation, solved by iterative forward-stepping. At each step the absorbed power is computed from interference, the temperature is updated, and the temperature-dependent optical and thermal properties are recomputed. Latent heat of melting is smoothed into the heat capacity. A local molten fraction f_l(z,t) is an erf of (T−Tm), with Tm = 823 K for Sb2S3. — [same source](https://iris.cnr.it/retrieve/3f11100e-8f95-477b-8fa8-854a251fa4cd/Resl%20et%20al%202024_Optimizing%20laser-induced%20phase%20transformation...%5bLosurdo%5d.pdf)
  - **In:** film stack (film thickness 9–250 nm plus 400 nm of substrate simulated), laser fluence, picosecond pulse duration (binary on/off temporal profile), wavelength, and temperature-dependent n, k (from ellipsometry) and Cp. **Out:** electric-field and absorbed-power profiles, T(z,t), molten fraction, reflectivity contrast, and a high-resolution fluence × thickness "parameter map". **Time-resolved?** Yes: 0.05 ps time step and 0.5 nm grid. By default only the heating phase (pulse length) is run; cooling can be added by extending the run. **Data:** physics model; validation data come from experiments. — [same source](https://iris.cnr.it/retrieve/3f11100e-8f95-477b-8fa8-854a251fa4cd/Resl%20et%20al%202024_Optimizing%20laser-induced%20phase%20transformation...%5bLosurdo%5d.pdf)
  - **Cost:** "the simulations run in seconds, allowing us to fit less known parameters, like the PCM melt's absorption coefficient, to experimental data." **Validation:** picosecond-laser amorphization, spectroscopic ellipsometry, and Raman. Raman gives a "semiquantitative estimate of the amorphous fraction as a function of laser fluence, which is qualitatively consistent with the simulation predictions." — [same source](https://iris.cnr.it/retrieve/3f11100e-8f95-477b-8fa8-854a251fa4cd/Resl%20et%20al%202024_Optimizing%20laser-induced%20phase%20transformation...%5bLosurdo%5d.pdf)
  - **Open source:** the framework is "implemented … as a Python script to enable fast and open-source simulations." Its Ref. 25 is "J. Resl, GitHub Repository (2024), see https://github.com/city-ships/pulsewise". I did not visit the repository, so its license and maintenance status are unknown. — [same source](https://iris.cnr.it/retrieve/3f11100e-8f95-477b-8fa8-854a251fa4cd/Resl%20et%20al%202024_Optimizing%20laser-induced%20phase%20transformation...%5bLosurdo%5d.pdf)
  - **Kinetics:** the paper invokes Avrami (JMAK) kinetics when analysing recrystallization. Text fragments mention Avrami parameters at 255–270 °C extrapolated toward the melting point. In the extracted text, recrystallization is not part of the stepped simulator. [Partly verified: text extraction was fragmentary.] — [same source](https://iris.cnr.it/retrieve/3f11100e-8f95-477b-8fa8-854a251fa4cd/Resl%20et%20al%202024_Optimizing%20laser-induced%20phase%20transformation...%5bLosurdo%5d.pdf)
- **Laprais, Zrounba, …, Cueff, "Reversible single-pulse laser-induced phase change of Sb2S3 thin films: multi-physics modeling and experimental demonstrations," Adv. Opt. Mater. 12(28) (Oct 2024); arXiv 2405.02249; DOI 10.1002/adom.202401214.** — [arXiv abstract](https://arxiv.org/abs/2405.02249)
  - **Model:** 1D transfer-matrix optics at 532 nm and normal incidence (a re-implementation), sequentially coupled to a 1D heat equation solved with "MATLAB's partial differential equation solver" (MATLAB 2023a). The two stages are re-run after each structural update. Lateral heat flow and thermal boundary resistances are neglected; latent heat is handled by adjusting Cp just below Tm. — [arXiv HTML](https://arxiv.org/html/2405.02249v1)
  - **Amorphization and recrystallization:** amorphization is decided by a melting-temperature threshold (the run stops as soon as Tm is reached anywhere in the PCM). Recrystallization is not simulated; an Avrami/grain-growth expression is cited only qualitatively. — [arXiv HTML](https://arxiv.org/html/2405.02249v1)
  - **In:** fluence, a fixed 500 ps pulse, wavelength (532 nm; 660 and 700 nm in a side study), and the stack (e.g., Si / 42 nm Sb2S3 / 30 nm SiO2). **Out:** absorbed power and T vs depth, maximum PCM temperature every 10 ps, amorphized depth. **Time-resolved?** Temperature yes; phase kinetics no. **Validation:** optical microscopy, TEM cross-sections, colorimetry; the authors attribute TEM discrepancies to the 1D simplifications. **Cost:** not reported. — [arXiv HTML](https://arxiv.org/html/2405.02249v1)
  - **Findings:** energy windows for reversible switching; polycrystallinity and anisotropy shift the power thresholds; partial recrystallization achieved. The model is described as "in-house"; I found no code release [UNVERIFIED]. — [arXiv abstract](https://arxiv.org/abs/2405.02249)
- **Wang, Ning, Lu, Bosman, Simpson (2021), "A scheme for simulating multi-level phase change photonics materials" (arXiv 2107.02035).** — [arXiv](https://arxiv.org/abs/2107.02035)
  - **Model:** Gillespie cellular-automata phase-transition kinetics plus effective-medium theory plus Fresnel equations.
  - **In:** laser-heating conditions. **Out:** microstructure evolution and multi-level optical response during laser heating; motivated by all-optical neural networks. **Time-resolved?** Implied (the model tracks switching during heating) but not explicit on the abstract page.
  - **Validation:** compared with nanosecond-laser switching experiments, for both optical response and microstructure. **Cost:** not reported.
  - Journal not named on the arXiv page; possibly npj Computational Materials [UNVERIFIED].
- **Schüler, Conrads, Chen, Jäckering, Meyer, Wuttig, Taubner, Chigrin (arXiv 2603.20901, Mar 2026).** A "self-consistent multiphysics model" (electromagnetic, thermal and phase-transition) for laser-induced crystallization of Ge3Sb2Te6 next to metallic dimer nanoantennas. It is compared with experiments to explain the resonance shift. The abstract does not name the kinetics model, solvers or cost. — [arXiv](https://arxiv.org/abs/2603.20901)
- **Time-resolved switching measurements (a validation-data analog).** Nanosecond-to-millisecond pump-probe measurements of reversible switching in 30 nm Sb2Se3 films with a 980 nm probe (arXiv 2111.13182) [UNVERIFIED: from search summary]. — [arXiv](https://arxiv.org/pdf/2111.13182)

#### Photonic PCM, electrically (microheater) driven
- **Aryana, Kim, Popescu, Vitale, Bae, Lee, Gu, Hu, "Toward Accurate Thermal Modeling of Phase Change Material-Based Photonic Devices," Small 19(50) (Dec 2023), DOI 10.1002/smll.202304145.**
  - Three effects "have often evaded prior models" yet strongly affect device thermal and phase-transition behaviour: the enthalpy of fusion, the heat-capacity change at the glass transition, and the thermal conductivity of the liquid.
  - The paper uses switching-energy scaling to explain why these effects were negligible in electronic PCM memories but matter in photonics.
  - The abstract page does not state the solver, parameter values or validation method.
  — [NSF PAR record](https://par.nsf.gov/biblio/10535040)
- **Mohammad, Nikoufard, Abdolghaderi, Sci. Rep. (May 2024).** Multiphysics simulation of a GST cylindrical-waveguide optical switch; simulation only. Solver and kinetics details [UNVERIFIED]. — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11087545/)
- **"Designing fast & efficient electrically driven phase change photonics using foundry compatible waveguide-integrated microheaters."** A simulation-based microheater design paper. Authors, year and method [UNVERIFIED]. — [NSF PAR record](https://par.nsf.gov/biblio/10531159)
- **Popescu et al., "An Open-Source Multifunctional Testing Platform for Optical Phase Change Materials," Small Science, DOI 10.1002/smsc.202300098.** A doped-SOI microheater test platform; the complete hardware design and software are open-sourced and it can be made in standard silicon foundries. It is an experimental platform, not a simulator, but is relevant as a data source. Year [UNVERIFIED; DOI suggests 2023–2024]. — [MIT PDF](https://www.mit.edu/people/hujuejun/My%20Papers/Journal%20Papers/An%20Open-Source%20Multifunctional%20Testing%20Platform%20for%20Optical%20Phase%20Change%20Materials.pdf)

#### Electronic PCM and RF switches (kinetics-rich continuum models)
- **Phase-field + electrothermal for intermediate states.** A phase-field model coupled to an FEM electrothermal solver (Joule heating, heat diffusion) simulates intermediate resistance states of PCM for neuromorphic computing (Solid-State Electronics, 2022). — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0038110122003148)
- **Multi-phase-field models (MPFM) for Ge-rich GST.** A self-consistent MPFM coupled to a phase-aware electrothermal solver (arXiv 2309.03768, 2023), and a full coupling of MPFM with an electrothermal model for memory operations (Miquel, STMicroelectronics, arXiv 2409.06463, 2024). — [arXiv 2309.03768](https://arxiv.org/pdf/2309.03768); [arXiv 2409.06463](https://arxiv.org/html/2409.06463v1)
- **Phase-field for RF switches (SISPAD 2025).** The phase-field method is used "for the first time" to simulate the switching dynamics of PCM RF switches [UNVERIFIED: search snippet]. — [SISPAD 2025 paper](https://in4.iue.tuwien.ac.at/pdfs/sispad2025/SISPAD2025_088.pdf)

#### Atomistic ML-potential MD (time-resolved at fs–ns, atomistic scale)
- **Zhou, Zhang, Ma, Deringer (arXiv 2207.14228, 2022; reported in Nature Electronics 2023 [venue mapping UNVERIFIED]).**
  - A "universal, compositionally flexible" ML potential for flagship Ge–Sb–Te PCMs (GAP-based per search summary [UNVERIFIED]).
  - Simulates a 40×20×20 nm³ device-scale model under non-isothermal heating, with multiple thermal cycles, cumulative SET and iterative RESET.
  - Only qualitative cost claims; training-set size not on the abstract page.
  — [arXiv](https://arxiv.org/abs/2207.14228); [Nature Electronics](https://www.nature.com/articles/s41928-023-01030-x)
- **Zhou, Thomas du Toit, Elliott, Zhang, Deringer (arXiv 2502.08393, Feb 2025).** "Ultra-fast" atomic-cluster-expansion (ACE) potentials enable full-cycle device-scale simulations, including crystallization ("zeroes" to "ones"), covering the whole programming cycle for cross-point devices and a mushroom-cell neuromorphic case. — [arXiv](https://arxiv.org/abs/2502.08393)
- **Abou El Kheir & Bernasconi (Adv. Electron. Mater. 2025; arXiv 2501.07384).**
  - A DeePMD neural-network potential for Ge2Sb2Te5 allows multimillion-atom simulations of the SET process at device-relevant length and time scales.
  - Shows that nucleation competes with growth from the crystal/amorphous rim, and the outcome depends on the temperature profile set by the programming protocol.
  - Electrons are not modelled, so heat is carried by phonons only.
  — [arXiv](https://arxiv.org/abs/2501.07384)
- **GAP model for GST at ~10^6 atoms.** A "computationally efficient machine-learned model for GST" (GAP) simulating systems of about 10^6 atoms (arXiv 2411.08194, 2024) [UNVERIFIED: search summary]. — [arXiv](https://arxiv.org/html/2411.08194v1)
- **Sb–Te crystallization.** ML potentials used for large-scale crystallization simulations of Sb–Te PCMs (J. Mater. Chem. C 12, 3897, 2024) [UNVERIFIED: search summary]. — [RSC](https://pubs.rsc.org/tc/article-abstract/12/11/3897/835534/Revealing-the-crystallization-dynamics-of-Sb-Te?redirectedFrom=fulltext)

### Inferences
- The modeling hierarchy runs from 1D optical-thermal models (seconds, no kinetics), through cellular-automata and phase-field kinetics (mesoscale), to ML-potential MD (atomistic, ns, HPC). A 2D electrothermal + kinetics + thin-film-optics model of an electrically driven photonic device over µs (our simulator) sits in a sparsely populated middle tier. Releasing it, or its dataset, would itself be a contribution.
- Photonic-PCM model validation is mostly end-state and post-mortem (microscopy, TEM, Raman, colorimetry), not time-resolved traces. A surrogate benchmarked on time-resolved reflectance would exceed common practice, but no public time-resolved benchmark dataset appears to exist.
- Fast physics models already exist for laser switching (Resl: seconds per 1D run). A neural surrogate's speed advantage must be argued against 2D/3D electrothermal + kinetics models, whose cost no source I found reported.
- Aryana 2023 implies that predictions are sensitive to latent heat, ΔCp at Tg and liquid conductivity. Simulator-generated training sets should randomize these parameters if the surrogate is to transfer across materials and devices.

### Gaps
- **Cost:** no source I accessed reports wall-clock cost for 2D/3D COMSOL-type electrothermal + JMAK/CNT simulations of photonic PCM devices. Any cost comparison is unverified.
- **COMSOL + JMAK/CNT with time-trace validation:** I did not verify a specific 2021–2026 photonic-PCM paper that couples COMSOL electrothermal models with JMAK or classical-nucleation-theory kinetics and validates time traces. The approach is commonly assumed, but I did not confirm an example.
- **Kinetic Monte Carlo:** I found no kinetic Monte Carlo model of PCM device switching from 2021–2026.
- **Unchecked details:** the Wang/Simpson 2021 journal, Laprais code availability, and the pulsewise repository's license.
- **Resl and Laprais are distinct papers.** A search-result summary conflated them. Resl et al. is JAP 136, 173108 (2024) by a JKU-led team; Laprais et al. is Adv. Opt. Mater. (2024) by Cueff and co-workers. Verified from the Resl PDF and the Laprais arXiv page.

---

## Q2. ML surrogates and digital twins of PCM devices (NNs, PINNs, neural operators, GPs, RL/BO for pulse design): inputs, outputs, data, time resolution

### Takeaway
I found no published neural-network, PINN, neural-operator or Gaussian-process surrogate that predicts device-level PCM switching (temperature, crystalline fraction, optical state) as a time series from the drive pulse, in photonics or in electronic PCM. Data-driven PCM work instead falls into five clusters:
- atomistic ML interatomic potentials;
- statistical device models fitted to large measured populations (IBM, >10,000 devices);
- architecture-level NN predictors of write latency, energy or endurance;
- BO/GP-style autonomous materials discovery;
- static ML design of PCM metasurfaces.

The nearest methodological analog is time-resolved NN surrogates of phase-field microstructure evolution (LSTM, DeepONet, FNO). No RL or BO pulse-design work for PCM was found.

### Cited Findings

#### PCM-specific data-driven models
- **IBM statistical PCM model: Nandakumar, Le Gallo, Boybat, Rajendran, Sebastian, Eleftheriou, "A phase-change memory model for neuromorphic computing," J. Appl. Phys. (2018).**
  - **In:** programming-pulse sequence and current state. **Out:** distributions of cumulative conductance evolution and conductance drift.
  - **Data:** characterization of 10,000 devices.
  - **Time-resolved?** Per pulse, plus drift over time (statistical, not mechanistic).
  - **Use:** simulate training of spiking and non-spiking networks.
  — [Zenodo preprint](https://zenodo.org/records/1492261)
- **"Phase-Change Memory Models for Deep Learning Training and Inference" (2019).** Statistical models from more than 10,000 devices capture the state-dependent, variable conductance update, conductance drift and read noise. — [EPFL Infoscience](https://infoscience.epfl.ch/handle/20.500.14299/169702)
- **IBM AIHWKit.**
  - Programming noise is modelled from the standard deviation of iteratively programmed conductances measured on hardware.
  - Read noise is attributed mainly to 1/f noise.
  - Drift arises from structural relaxation and is modelled as a function of log elapsed time.
  - A global drift-compensation step rescales the analog tile outputs.
  — [AIHWKit docs](https://aihwkit.readthedocs.io/en/0.6.0/pcm_inference.html)
- **ML-PCM (arXiv 2512.00026, Dec 2025).** An NN predicts write latency, energy and endurance from real-time operating conditions and device characteristics, for write optimization. It reports endurance MAPE = 0.0073%, which looks implausibly small and deserves scrutiny. Data source and size not checked. Not time-resolved device physics. — [arXiv](https://arxiv.org/pdf/2512.00026)
- **Autonomous PCM-materials discovery: Lee, Liang, Kim, McDannald, Ríos Ocampo, Kusne, Takeuchi (arXiv 2605.18033, May 2026).**
  - **In:** composition in the Mn–Sb–Te ternary. **Out:** structure (XRD, via NMF) and electrical resistance (the PCM figure of merit).
  - **Model:** a multi-output model fusing XRD and resistance data through a co-regionalization kernel, with a probabilistic posterior.
  - **Result:** candidates and structure–property relations found within 25 closed-loop iterations; the authors claim a 7× speed-up.
  - Does not model switching dynamics.
  — [arXiv](https://arxiv.org/abs/2605.18033)
- **Atomistic ML potentials** (GAP, ACE, DeePMD; details in Q1) are the only ML models of PCM switching *dynamics* found. They are time-resolved at the atomic scale (ns), not device-level pulse-to-optics surrogates. — [Zhou et al.](https://arxiv.org/abs/2207.14228); [Abou El Kheir & Bernasconi](https://arxiv.org/abs/2501.07384)
- **ML using PCM as hardware.** Example: programmable diffractive deep networks built from Sb2Se3 metasurfaces, rewritten by direct laser writing, where meta-atom rod lengths are the learnable parameters (Sci. Rep. 2025). The ML uses PCM as hardware; it does not model switching. — [Sci. Rep.](https://www.nature.com/articles/s41598-025-19638-8)

#### Methodological analog: NN surrogates of phase-field kinetics (time-resolved)
- **npj Comput. Mater. (DOI 10.1038/s41524-020-00471-8, ~2020–2021).** Phase-field microstructures are reduced to a low-dimensional representation and forecast with TSMARS and LSTM time-series models. — [npj Comput. Mater.](https://www.nature.com/articles/s41524-020-00471-8)
- **Oommen et al. (2022).** A convolutional autoencoder plus DeepONet learns two-phase microstructure evolution in latent space. — [arXiv 2204.07230](https://arxiv.org/pdf/2204.07230); [Sandia](https://sandia.gov/research/publications/details/learning-two-phase-microstructure-evolution-using-neural-operators-and-auto-2022-09-02)
- **Bonneville et al. (2024).** A U-shaped adaptive FNO maps the phase-field state at t to a later time and explores multi-step "leaps" (liquid-metal dealloying). — [arXiv 2406.17119](https://arxiv.org/html/2406.17119v2)
- **PVD thin-film phase-field surrogate (2023).** A U-Net neural operator with temporal conditioning. Errors grow over long autoregressive rollouts from new initial conditions; the authors propose a hybrid surrogate + phase-field solver. — [arXiv 2312.05410](https://arxiv.org/html/2312.05410v1)
- **Peivaste et al. (2025).** An FNO trained on Allen–Cahn (Fan–Chen) grain-growth simulations predicts long-term evolution and generalizes to finer grids. — [arXiv 2503.14568](https://arxiv.org/html/2503.14568v1)
- **PFNet (2026).** A physics-informed neural operator that learns conditional evolution operators for phase-field dynamics, aiming to transfer across initial conditions and parameters without retraining. — [arXiv 2605.07279](https://arxiv.org/pdf/2605.07279)
- **Thermal-surrogate template.** An NN surrogate for junction temperature and hotspot position in 3D HBM chiplets, trained on sampled thermal simulations (cross-domain example). — [arXiv 2503.04049](https://arxiv.org/pdf/2503.04049)

#### Acronym collision: thermal-storage "PCMs" (not chalcogenide switching)
- NN surrogates for latent-heat PCM heat sinks in electronic packages; reported to need about 250 data sets at minimum. — [arXiv 2104.14433](https://arxiv.org/pdf/2104.14433)
- A 2025 review of ANNs for thermal-storage PCMs notes that the sharp latent-heat release at the phase front makes training stiff. This caution likely transfers to surrogates of melting and crystallization [UNVERIFIED: search summary]. — [MDPI review](https://www.mdpi.com/2504-477x/10/11/606)

### Inferences
- The emulator task (drive pulse → T(t), crystalline fraction X_c(t), R_1550(t) over 0–50 µs) appears unoccupied. The closest work is statistical per-pulse conductance models (IBM) and atomistic MD (ns, nm). The forecast task (finish an event from its first 10 µs with the phase map hidden) also has no PCM precedent.
- Phase-field surrogate studies flag the main risks for our forecast task: error accumulation in autoregressive rollouts and generalization to new initial conditions. Hybrid surrogate + solver schemes are an established mitigation. Direct multi-step ("leap") prediction is an alternative.
- The IBM population models show that the electronic-PCM community values distributional, variability-aware prediction. A photonic surrogate with uncertainty estimates would match that practice and suit program-and-verify use.
- Latent-heat stiffness (from the thermal-storage-PCM review) suggests that melt and recrystallization events will be the hardest segments to learn. Errors should be reported per regime: heating, melt, quench, recrystallization.

### Gaps
- No PINN, neural-operator or GP surrogate for PCM *device* switching was found. No Bayesian-optimization or RL pulse design for PCM was found either: a targeted search returned only patents on iterative multilevel programming and BO used for composition discovery.
- No "digital twin" of a PCM photonic device was found.
- CAMEO (Kusne et al., Nat. Commun. 2020) is a Bayesian active-learning loop reported to have discovered a Ge–Sb–Te composition for photonic switching. It is widely cited, but I did not re-verify it here.
- Training-set sizes and data sources for the GST ML potentials and for ML-PCM were not verified.

---

## Q3. Closed-loop, feedback or model-predictive programming (photonic PCM; program-and-verify in electronic PCM and IBM in-memory computing): models and controllers used

### Takeaway
Closed-loop programming of photonic PCM is recent and heuristic.
- **Garud et al. (pss RRL 2024)** adjust drive-voltage amplitudes from one SWIR reflectance image per switching event, using thresholds and linear regression. There is no physics or ML model in the loop.
- **Majumdar's group (NEO-PGA, 2025)** uses closed-loop program-and-verify for multi-bit Sb2Se3. Their 2024 work instead avoided feedback by quantizing geometry.

In electronic PCM in-memory computing, iterative program-and-verify is standard. IBM's gradient-descent-based programming (GDP) minimizes the array's matrix-vector-multiply (MVM) error directly instead of verifying cell by cell. Drift is handled by global or reference-cell compensation. I found no model-predictive control (MPC) or other dynamic-model-based controller for PCM switching.

### Cited Findings
- **Garud, Aryana, Popescu, Vitale, Sharma, Richardson, Gu, Hu, Kim, "Robust Electrothermal Switching of Optical Phase-Change Materials through Computer-Aided Adaptive Pulse Optimization," pss RRL 18(11), 2400177 (Nov 2024), DOI 10.1002/pssr.202400177; arXiv 2404.14220.** — [arXiv HTML](https://arxiv.org/html/2404.14220v1); [arXiv abstract](https://arxiv.org/abs/2404.14220); [NSF PAR record](https://par.nsf.gov/biblio/10525094)
  - **Device:** 180 nm GSST on doped-Si SOI microheaters (155 nm Si, 1 µm BOX). Heaters are 150×150 and 200×200 µm. PCM patterns: 40×40 µm blanket film, 40×3 and 40×2 µm lines, and 2 µm dot arrays. — [arXiv HTML](https://arxiv.org/html/2404.14220v1)
  - **Sensor:** a SWIR camera (FLIR A6262, 600–1700 nm, 800 nm long-pass filter). One image is taken after each switching event, not during the pulse. **Actuators:** the crystallization and amorphization voltage amplitudes; pulse widths and intervals are user inputs. Priming uses 6 × 200 ms pulses ramping up from 10 V. — [arXiv HTML](https://arxiv.org/html/2404.14220v1)
  - **Controller:**
    - linear regression on reflectance trends every 14 events;
    - 0.25 V voltage steps, chosen "so that it is sufficiently small to stop damage before it propagates";
    - once switching is consistent (flat mean over 28 events), amplitudes are raised until a user-set ΔR target is met;
    - damage is detected from the count of switching pixels (ΔR ≥ 100 counts).
    
    There is no physics or ML model in the loop; the logic was first checked against a human operator's decisions. — [arXiv HTML](https://arxiv.org/html/2404.14220v1)
  - **Outcomes:** the blanket film lasted 7,000 events (failed by delamination). Line patterns exceeded 13,000 events on a 200×200 µm heater. Failure modes were delamination and electromigration of the metal contacts. **Data:** one image per event; data available on request. — [arXiv HTML](https://arxiv.org/html/2404.14220v1)
  - **Motivation:** "PCMs can experience drifts in their properties as they undergo thousands of switching cycles." Pulse settings "are dependent on the geometry of the microheaters as well as its neighboring materials." Manual testing is "prone to human error." — [arXiv HTML](https://arxiv.org/html/2404.14220v1)
- **NEO-PGA: Chen, Tang, Dutta, Tara, Ye, Fang, Majumdar (arXiv 2506.18592, Jun 2025).**
  - "Precise, multi-bit, low-loss tuning" of Sb2Se3 "using a closed-loop, 'program-and-verify' method."
  - Applied to electrically reconfigurable PCM silicon-photonic gates on a 300 mm platform (circulating and forward MZI meshes).
  - The abstract does not give the verify signal, number of levels or iteration count. A search summary says it cites Garud et al. as its closed-loop reference [UNVERIFIED].
  — [arXiv](https://arxiv.org/abs/2506.18592)
- **Chen et al., npj Nanophotonics (2024), DOI 10.1038/s44310-024-00009-6: deterministic multilevel tuning without analog feedback.**
  - Sb2S3 segments are set fully amorphous or fully crystalline. An asymmetric directional coupler with two unequal-length segments gives 5 or 8 equally spaced levels, depending on configuration.
  - On-chip Si PIN-diode heaters switch in under a millisecond; >5,000 switching events.
  - Loss ~0.0044 dB/µm; phase shift ~0.012π/µm.
  — [UW PDF](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Intel_Large_Scale.pdf); [NSF PAR record](https://par.nsf.gov/biblio/10538288)
- **IBM gradient-descent-based programming (GDP; Büchel et al., IEDM 2022; arXiv 2305.16647).**
  - Minimizes the MVM error directly by gradient descent with synthetic random inputs.
  - Significantly lower MVM error than conventional cell-by-cell iterative programming, and no need for high-resolution ADCs to read small cell conductances during programming.
  - +1.26% experimental ResNet-9 accuracy on two PCM-based in-memory-computing cores in 14 nm CMOS; the authors checked that the gain is retained while the devices drift.
  — [arXiv](https://arxiv.org/abs/2305.16647v1); [IBM Research](https://research.ibm.com/publications/gradient-descent-based-programming-of-analog-in-memory-computing-cores); [Zenodo](https://zenodo.org/records/12621438)
- **GDP follow-up (ISCAS 2025).** SGD with synthetic random inputs. The optimal hyperparameters are "agnostic to the weights being programmed," so the method deploys across cores without fine-tuning [UNVERIFIED: search summary]. — [IBM Research](https://www.research.ibm.com/publications/programming-weights-to-analog-in-memory-computing-cores-by-direct-minimization-of-the-matrix-vector-multiplication-error)
- **Program-and-verify has limits.** Iterative program-and-verify reduces device variability but does not remove it (Politecnico di Torino, combined hardware/software drift and variability mitigation). — [PoliTo](https://iris.polito.it/retrieve/handle/11583/2976687/632794)
- **Antolini et al., IEEE OJ-SSCS (2024).** Hardware drift compensation by tracking reference-cell conductance in a 90 nm embedded-PCM array; 512×512 MVM accuracy 97.4%, falling by <3% over time in the worst case. — [DOAJ](https://doaj.org/article/410dac993f694d3ba1f6f8a8600151c0)
- **Univ. Bologna.** "Close-to-analog" PCM programming that accumulates ADC readouts iteratively during the verify phase. — [Unibo PDF](https://cris.unibo.it/retrieve/90c04c5a-7f1b-483d-94a7-688f8804efd9/High-Precision_Close-to-Analog_Programming_of_PCM_Cells_as_Devices_for_AiMC_Edge-AI.pdf)
- **IBM Zurich multi-level storage.** Resistance drift and low-frequency noise are the extra read-side challenges; iterative programming handles the write side. — [IBM report RZ3947](https://dominoweb.draco.res.ibm.com/reports/RZ3947.pdf)

### Inferences
- Every controller found is model-free (thresholds, regression, verify loops) or optimizes a static end metric (GDP). None uses a dynamic model of the switching transient. A forecaster that predicts the final state from the first ~10 µs would enable *within-event* correction, such as truncating or extending the pulse, or early abort before damage. This niche is open, but it needs fast in-situ optical sensing: Garud imaged after each event, and verify loops measure between pulses.
- GDP's lesson for photonics: optimizing the system-level objective (for example a mesh transfer matrix) beats per-device targets. A differentiable per-cell switching surrogate is the prerequisite for doing this in PCM photonic meshes.
- Garud's failure modes (delamination, electromigration, cycle-to-cycle drift) mean a surrogate trained on pristine-device physics will become biased over device life. Online or adaptive fine-tuning from verify data would be needed for closed-loop use.

### Gaps
- NEO-PGA's verify signal, number of levels and iteration count were not verified (full text not read).
- No MPC, RL or Bayesian-optimization controller for PCM switching was found.
- I did not verify whether IBM's production in-memory-computing chips use GDP or classical program-and-verify by default.

---

## Q4. Inverse design of drive pulses or heater geometry for target multilevel states

### Takeaway
Multilevel states in PCM photonics are set either by empirically tuning pulse count, width and amplitude, or by geometric quantization (segmented PCM, sub-cells, hotspot-engineered heaters). Simulation is used for forward parameter sweeps, such as Resl's fluence × thickness map, not formal inverse design. I found no Bayesian-optimization, RL, adjoint or surrogate-gradient inverse design of drive waveforms for target multilevel optical states.

### Cited Findings
- **Resl et al. 2024: forward-sweep design.** A high-resolution fluence × film-thickness parameter map identifies the film thickness and fluence that maximize energy efficiency, melting effectiveness and quench rate while keeping high reflectivity contrast. **In:** fluence, thickness. **Out:** melting metrics and contrast. Time-resolved underneath. — [Resl et al. 2024](https://iris.cnr.it/retrieve/3f11100e-8f95-477b-8fa8-854a251fa4cd/Resl%20et%20al%202024_Optimizing%20laser-induced%20phase%20transformation...%5bLosurdo%5d.pdf)
- **"Microheater hotspot engineering for spatially resolved and repeatable multi-level switching in foundry-processed phase change silicon photonics," Nat. Commun. (2025).**
  - The Sb2Se3 patch is split into sub-cells to limit material reflow, using a bowtie-shaped microheater with a forward-biased silicon p-i-n diode.
  - >10,000 reversible cycles; 6-bit multilevel states set by electrical pulse programming.
  - [UNVERIFIED: search summary; full text behind a login. Whether the heater was designed by simulation or optimization is unknown.]
  — [Nat. Commun.](https://www.nature.com/articles/s41467-025-59399-6); [MIT PDF](http://web.mit.edu/hujuejun/www/My%20Papers/Journal%20Papers/Microheater%20hotspot%20engineering%20for%20spatially%20resolved%20and%20repeatable%20multi-level%20switching%20in%20foundry-processed%20phase%20change%20silicon%20photonics.pdf)
- **Yu, Chakraborty, …, Pleros, Gardes (arXiv 2604.11649, Apr 2026; submitted to Nature Photonics).** Sb2Se3 on SiN with transparent ITO micro-heaters on an 8-inch wafer-scale process. Multilevel operation "beyond 6 bits" by tailoring pulse widths; "exceeding 140 million switching cycles"; 25 dB extinction ratio. The abstract mentions no modeling for pulse or heater design. — [arXiv](https://arxiv.org/abs/2604.11649)
- **Comparison table in the same paper.** A graphene-heater Sb2Se3 device (3.5-bit, ~1,500 cycles, 3 dB extinction) versus a doped-Si device (6-bit, 10,000 cycles, 20 dB) [UNVERIFIED: search summary]. — [PMC version](https://pmc.ncbi.nlm.nih.gov/articles/PMC13651611/)
- **MIT doped-Si Sb2Se3 phase shifters ("Ultra-compact nonvolatile photonics based on electrically reprogrammable transparent phase change materials").** Intermediate states come from partial recrystallization controlled by pulse number and width; partial amorphization by varying pulse width from 800 to 1050 ns [UNVERIFIED: search summary; venue and year not checked]. — [MIT PDF](https://web.mit.edu/mys/www/articles/Ultra-compact%20nonvolatile%20photonics%20based%20on%20electrically%20reprogrammable%20transparent%20phase%20change%20materials_arxiv.pdf)
- **Advanced Photonics 5(4), 046004 (2023), "Electrically programmable phase-change photonic memory for optical neural networks with nanoseconds in situ training capability."** Pulse amplitude and duration set the multilevel states. A 2 µs pulse lowers the partial-amorphization voltage to about 5.3 V, and the slowest operation is limited by crystallization [UNVERIFIED: search summary]. — [SPIE](https://www.spiedigitallibrary.org/journals/advanced-photonics/volume-5/issue-04/046004/Electrically-programmable-phase-change-photonic-memory-for-optical-neural-networks/10.1117/1.AP.5.4.046004.full)
- **Geometry-quantized levels.** Chen et al. 2024 (npj Nanophotonics) get deterministic levels from unequal-length binary segments (see Q3). — [UW PDF](https://labs.ece.uw.edu/amlab/Papers_Journals/Rui_PCM_Intel_Large_Scale.pdf)
- **Online amplitude search.** Garud et al. 2024 search amplitudes online rather than doing inverse design (see Q3). — [arXiv HTML](https://arxiv.org/html/2404.14220v1)

### Inferences
- Pulse design today is enumeration over a few knobs (count, width, amplitude). A differentiable emulator would allow optimization of full waveform *shapes* (for example pre-heat plus a controlled quench tail) toward a target crystalline fraction or reflectance, under energy, peak-temperature and damage constraints. I found nothing like this.
- Geometry quantization (segments, sub-cells) is the photonics community's workaround for irreproducible analog partial crystallization. A surrogate that quantifies the *predictability* of partial states could show when analog multilevel is viable and when quantization is needed.
- Pulses in these devices range from ~1 µs (MIT, 800–1050 ns) to ms-scale priming (Garud). A 0–50 µs simulation window covers sub-µs to tens-of-µs pulses, but would need extension or rescaling for long crystallization pulses.

### Gaps
- No paper doing inverse design of heater geometry with crystallization kinetics in the loop was found; only forward simulation and empirical designs.
- The design method behind the 2025 hotspot-engineering paper was not verified.

---

## Q5. Electronic PCM (PCRAM) results that transfer: drift models and forecasting, compact models, ML for read/write, prediction from early signals

### Takeaway
PCRAM offers transferable results:
- mature drift physics: log-time / power-law structural relaxation, validated over ~10 decades of time and 160–420 K;
- compact models, now including the shape of the amorphous mark;
- statistical variability models from >10,000 devices;
- several drift-compensation schemes.

I found no ML model that forecasts a PCM cell's long-term behaviour from its early signals; the closest are NAND-flash early-life endurance classifiers. Photonic PCM switches much larger volumes, where latent heat and liquid conductivity matter more (Aryana 2023), so electronic compact models cannot be reused directly.

### Cited Findings
- **Le Gallo, Krebs, Zipoli, Salinga, Sebastian, "Collective structural relaxation in phase-change memory devices," Adv. Electron. Mater. (2018).** A structural-relaxation kinetics model linked to electrical transport. It reproduces the logarithmic time evolution over about 10 decades of time and 160–420 K. **In:** temperature and time history. **Out:** resistance and transport parameters vs time. **Time-resolved?** Yes, over log-time. — [IBM preprint](https://www.zurich.ibm.com/erc-projestor/resources/IBM_Preprint_Y2018_legallo_AEM.pdf)
- **Power-law drift R = R0·(t/t0)^ν.** The common phenomenological form. A projected-PCM study (Sci. Rep. 2020, DOI 10.1038/s41598-020-64826-3) models both drift and how resistance depends on the phase configuration. — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7237438/)
- **"A device-level compact model for mushroom-type phase change memory" (arXiv 2508.05641, 2025).** Accounts for the shape of the amorphous mark, which the authors argue is needed to predict drift; Verilog-A implementation provided. — [arXiv](https://arxiv.org/html/2508.05641v1)
- **IBM statistical models** (>10,000 devices; drift vs log time; 1/f read noise; programming noise): see Q2. — [Zenodo](https://zenodo.org/records/1492261); [AIHWKit](https://aihwkit.readthedocs.io/en/0.6.0/pcm_inference.html)
- **Materials route to low drift.** Suppressing structural relaxation in nanoscale antimony to enable ultralow-drift PCM. — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10477879/)
- **Drift's impact on NN inference.** About 1% accuracy loss for MLP and CNN models when using measured drift characteristics (IEEE, 2019). — [IEEE Xplore](https://ieeexplore.ieee.org/document/8753712/)
- **Drift exploited.** A 39 nm 1 Gb PCM array with "spontaneous sparse learning" that uses drift during training (Nat. Commun. 2021). — [Nat. Commun.](https://www.nature.com/articles/s41467-020-20519-z)
- **Early-signal ML for memory reliability.** An IEEE Access 2021 NAND-flash system classifies whether a sector will pass or fail an ECC threshold at a target program/erase level, using early-life data. I found no PCM equivalent. — [DOAJ](https://doaj.org/article/80274b70c9ca43afbe723930c694608e); [Univ. Limerick](https://pure.ul.ie/en/publications/an-early-life-nand-flash-endurance-prediction-system/)
- **Kinetics-rich PCRAM simulators** (phase-field and multi-phase-field electrothermal; device-scale ML-potential MD): see Q1. — [arXiv 2409.06463](https://arxiv.org/html/2409.06463v1); [arXiv 2501.07384](https://arxiv.org/abs/2501.07384)
- **Why photonics differs (Aryana 2023).** Switching-energy scaling explains why latent heat, ΔCp at Tg and liquid conductivity were overlooked in electronic PCM but matter in photonic devices. — [NSF PAR record](https://par.nsf.gov/biblio/10535040)

### Inferences
- Physics drift laws (log-time, power-law) are strong baselines. Any "forecast from early signals" claim should be benchmarked against them, and against simple regression baselines in general.
- What transfers to photonics is the *methodology* of PCRAM practice (population statistics, distributional prediction, verify loops, system-level objectives such as GDP), not its compact models.
- Forecasting has two time scales. The **intra-event** version (finish a switching event from its first 10 µs) is our forecast task. The **inter-event** version (predict endurance, drift or failure from early cycles, as in NAND/battery-style early-life prediction) is an open gap for PCM. Garud's cycle-to-cycle drift and damage data show the need.

### Gaps
- No ML forecaster of PCM resistance drift (or photonic-PCM optical drift) from early reads was found.
- A search summary mentions an IBM "integrated drift model" that predicts I–V at any time (Karunaratne, Le Gallo et al., TCAS-II). Not verified.
- Whether amorphous Sb2Se3 or GSST shows optical-constant drift analogous to resistance drift was not researched here.

---

## Q6. "Foundation models" and pretrained multi-material / multi-device models (photonics, materials science, device physics): do any exist for device dynamics; data scale and diversity; evidence of transfer

### Takeaway
Pretrained "foundation" models exist in four neighbouring areas:
- **PDE solution operators.** Poseidon is pretrained on fluid dynamics; 9 of its 15 downstream tasks involve physics unseen in pretraining, and the authors report strong generalization to them.
- **Chaotic dynamical systems.** Panda (~20,000 synthetic systems, zero-shot; performance scales with the number of *distinct* systems) and DynaMix.
- **Atomistic materials.** MACE-MP-0, trained on Materials Project data. Fine-tuning a MACE-based model on a chalcogenide (Cr-intercalated Sb2Te3) improved kinetic properties but risked catastrophic forgetting.
- **Nanophotonic geometry–spectrum mapping.** MOCLIP and others; a 2026 review calls such models "domain-specific".

I found no pretrained model for device dynamics: not for PCM switching, memristors, or other driven device transients.

### Cited Findings
- **Poseidon (Herde, Raonić, Rohner, Käppeli, Molinaro, de Bézenac, Mishra; arXiv 2405.19101; NeurIPS 2024).**
  - A multiscale operator transformer with time-conditioned layer norms, allowing continuous-in-time evaluation.
  - Pretrained on a "diverse, large scale dataset" of fluid-dynamics equations; evaluated on 15 downstream tasks.
  - "Generalizes very well to new physics that is not seen during pretraining"; performance scales with model and data size.
  - Models and datasets are open-sourced.
  — [arXiv](https://arxiv.org/abs/2405.19101); [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/84e1b1ec17bb11c57234e96433022a9a-Abstract.html)
- **Poseidon details from the full text** (per search summary): 9 of the 15 downstream tasks involve PDEs or physical processes not seen in pretraining, and the model is "up to multiple orders of magnitude more sample efficient" than a task-specific neural operator (Fig. 1) [UNVERIFIED]. — [arXiv HTML](https://arxiv.org/html/2405.19101v2)
- **Rollout reliability of PDE foundation models** is now benchmarked separately from one-step accuracy [title-level only]. — [arXiv 2610.31935](https://arxiv.org/pdf/2610.31935)
- **Panda (Lai, Bao, Gilpin; ICLR 2026; arXiv 2505.13755).**
  - **Data:** ~20,000 synthetic chaotic ODE systems discovered by an evolutionary algorithm.
  - Zero-shot forecasting of unseen systems. Although trained only on low-dimensional ODEs, it zero-shot forecasts high-dimensional PDEs.
  - Reports a neural scaling law in the *number of distinct dynamical systems* seen in training.
  — [arXiv](https://arxiv.org/html/2505.13755v2); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10010755)
- **DynaMix (arXiv 2505.13192).** Pretrained with sparse teacher forcing and delay embeddings on a curated corpus of low-dimensional chaotic and cyclic systems. The authors report better dynamical-systems reconstruction than Chronos and Panda with ~0.1% of the parameters (self-reported). — [arXiv](https://arxiv.org/pdf/2505.13192)
- **"Zero-Shot Long-Term Forecasting in Foundation Models for Non-Autonomous Dynamical Systems" (arXiv 2611.41148, 2026).** Relevant because PCM switching is a *driven* (non-autonomous) system. Content not checked [title-level]. — [arXiv](https://arxiv.org/pdf/2611.41148)
- **MACE-MP-0 (arXiv 2401.00096)** [title-level]. A fine-tuning study (arXiv 2506.07401) finds:
  - MACE-MP-0 is robust in MD, but its accuracy for atomic interactions and energy landscapes is limited;
  - its Materials Project training data are mostly inorganic crystals, skewed toward oxides;
  - fine-tuning on task data improves accuracy and sometimes beats training from scratch.
  — [MACE-MP-0](https://arxiv.org/pdf/2401.00096v1); [U-MLIP fine-tuning study](https://arxiv.org/html/2506.07401v1)
- **Clancy et al. (arXiv 2509.00090, 2025).** Fine-tuning MACE-based foundation models on Cr-intercalated Sb2Te3, a PCM-related chalcogenide, "dramatically improves kinetic property prediction but can induce catastrophic forgetting of long-range physics." — [arXiv](https://arxiv.org/html/2509.00090v1)
- **Device-scale PCM MD uses bespoke potentials,** not universal foundation potentials. — [Zhou et al.](https://arxiv.org/abs/2207.14228); [ACE 2025](https://arxiv.org/abs/2502.08393); [DeePMD 2025](https://arxiv.org/abs/2501.07384)
- **Yang, Liu, Fu, Zhou, Kempa, Anzellotti, Naughton, "Machine Learning to Foundation Models: AI for Nanophotonic Modeling and Scientific Discovery" (arXiv 2608.21612, Aug 2026).**
  - "Current foundation models remain domain-specific"; "current systems remain limited in scope and physical grounding."
  - Calls for multimodal models that connect geometry, materials, spectra, EM fields, fabrication data, experiments and literature.
  - The abstract does not mention active or time-domain devices.
  — [arXiv](https://arxiv.org/abs/2608.21612)
- **MOCLIP (arXiv 2511.18980).** A CLIP-style contrastive model that maps metasurface structure and spectra into a shared latent space for large-scale nanophotonic inverse design. Data scale [UNVERIFIED]. — [arXiv](https://arxiv.org/pdf/2511.18980)
- **Optical quantum-state foundation model (arXiv 2512.18801).** Pretrained on homodyne measurement data; few-shot transfer to property-prediction tasks. — [arXiv](https://arxiv.org/html/2512.18801)
- **Photonic sim-to-real transfer.** Pretraining an NN on synthetic data from a less accurate analytical model reduces the prediction error for optical matrix multipliers when measurement data are scarce. — [arXiv 2211.16038](https://arxiv.org/pdf/2211.16038)

### Inferences
- A "foundation model across PCM materials" for switching dynamics would be first of its kind. The closest templates are:
  - Poseidon-style operator pretraining with time conditioning;
  - Panda-style pretraining on many distinct synthetic systems (diversity rather than sample count);
  - sim-to-real fine-tuning (optical matrix multipliers).
- Panda's scaling law in the number of distinct systems suggests that diversity should come from varying material and device parameters (kinetic parameters, n/k, Tm, Tg, latent heat, liquid conductivity, film and heater geometry, drive pulses), not only from more pulses on a few materials. A simulator can generate this.
- With only a handful of real PCMs (GST, GSST, Sb2Se3, Sb2S3, …), any cross-material claim is really a few-shot transfer claim. It needs whole-material held-out tests and comparison against a model trained from scratch on that material.
- Chalcogenide fine-tuning of interatomic potentials shows catastrophic forgetting. Similar problems should be expected when adapting a switching model to a new PCM; frozen-backbone or replay strategies should be planned.
- PCM switching is a driven (non-autonomous) system, so the emulator framing (pulse → response) matches a newer foundation-model frontier (arXiv 2611.41148). The forecast framing matches the Panda/DynaMix zero-shot forecasting line, which used general time-series models (Chronos, TimesFM) as baselines.

### Gaps
- No pretrained model for device dynamics (PCM, memristor, semiconductor transient) was found.
- Not verified in this session:
  - Poseidon's pretraining dataset size and model sizes;
  - the size of MACE-MP-0's training set (MPtrj);
  - details of MPP (Multiple Physics Pretraining) and Walrus, which a search summary mentioned (autoregressive transformer pretraining across heterogeneous physics; Walrus covering 19 scenarios);
  - OptoGPT, a thin-film inverse-design foundation model.
- Battery early-life cycle-life prediction (e.g., Severson et al., Nat. Energy 2019) is a well-known analog for "forecast from early signals" and cross-chemistry transfer. I did not re-verify it here.
