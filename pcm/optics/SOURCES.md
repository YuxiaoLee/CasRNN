# Optical constants for the PCM pixel stack: sources

Every CSV uses the same format: `wavelength_um,n,k`, a 5 nm grid, and complex index n + ik with k > 0 meaning loss. Each file opens with a `#` header that gives the full provenance.

None of the GSST or Sb2Se3 papers publish a tabulated spectrum, source data or dispersion-model parameters. Their "data available on request" files could not be obtained. **All four PCM tables are therefore DIGITIZED from published figures.** Reading errors are given per file. The passive layers come from tabulated literature data or Sellmeier fits, taken from refractiveindex.info (CC0, git commit e6d15e36).

## Files and values

| file | source | status | range (µm) | 1550 nm | 2585 nm |
|---|---|---|---|---|---|
| `gsst_amorphous.csv` | Zhang et al., Nat. Commun. 10, 4279 (2019), doi:10.1038/s41467-019-12196-4, Fig. 5a (n from the main panel, k from the inset) | digitized; k above 1.0 µm is interpolated or extrapolated (see note) | 0.560–3.000 | 3.318 + 1.7e-4i | 3.218 + 1.7e-4i (k extrapolated) |
| `gsst_crystalline.csv` | Zhang 2019, Fig. 5b | digitized | 0.555–3.000 | 5.071 + 0.350i | 4.750 + 0.117i |
| `gsst_crystalline_anneal250C_US10634938.csv` | US 10,634,938 B2 (Hu, Gu, Zhang, Li, Fang), FIG. 5A/5B, curve "250 °C" | digitized | 1.035–3.000 | 4.814 + 0.151i | 4.507 + 0.039i |
| `gsst_crystalline_anneal350C_US10634938.csv` | same patent figure, curve "350 °C" | digitized | 1.100–3.000 | 5.603 + 0.478i | 5.313 + 0.176i |
| `sb2se3_amorphous.csv` | Aryana et al., Opt. Mater. Express 13, 3277 (2023), doi:10.1364/OME.503178, Fig. 3(b), "Amor" | digitized; k = 0 from 0.95 µm up (below figure resolution) | 0.500–3.000 | 3.419 + 0i | 3.329 + 0i |
| `sb2se3_crystalline.csv` | Aryana 2023, Fig. 3(b), "300 °C" (1 h) | digitized | 0.555–3.000 | 4.137 + 0.135i | 3.955 + 0.068i |
| `si.csv` | Green 2008 (0.50–1.45 µm) + Li 1980 at 293 K (1.45–3.0 µm, n only) | tabulated | 0.500–3.000 | 3.476 + 0i | 3.436 + 0i |
| `sio2.csv` | Malitson 1965 fused-silica Sellmeier | fitted model | 0.500–3.000 | 1.444 | 1.428 |
| `al2o3.csv` | Zhukovsky 2015 ALD, 120 °C (≤1.69 µm) + Kischkat 2012 sputtered (>1.69 µm) | tabulated | 0.500–3.000 | 1.614 + 0i | 1.605 + 4e-4i |
| `sinx.csv` | Beliaev 2022 PECVD SiNx (≤1.688 µm) + Luke 2015 stoichiometric LPCVD Si3N4 Sellmeier (>1.688 µm) | tabulated + fitted | 0.500–3.000 | 1.990 | 1.964 |

The digitized values are checked against primary tables where one exists:

- **Zhang 2019 SI, Supplementary Note 7** (λ = 1.55 µm) gives a-GSS4T1 = 3.32 + 0.00017i and c-GSS4T1 = 5.08 + 0.35i. The digitized values reproduce both: 3.318 and 5.071 + 0.350i. The same table gives GST-225 a = 4.69 + 0.19i and c = 8.03 + 1.88i.
- **Amorphous GSST k:**
  - Above about 1 µm it is below the resolution of the figure.
  - From 1.00 to 1.55 µm the file interpolates log-linearly to the SI value of 1.7e-4.
  - From 1.55 µm on, k is held at 1.7e-4. **This is an extrapolation.**
  - The patent gives 1.8 ± 1.2e-4 at 1550 nm, from waveguide cut-back.
- **Amorphous Sb2Se3 k:**
  - It is written as 0 from 0.95 µm on, because this is the figure-resolution floor of about 0.02.
  - Tamura et al., arXiv:2609.23599 state k < 1e-5 near 1550 nm, citing their refs 27 and 28.

## Disagreements between sources

### Crystalline GSST at 1550 nm

| source | n | k | notes |
|---|---|---|---|
| Zhang 2019 SI, Note 7 table | 5.08 | 0.35 | Thermally evaporated. The anneal of the optical sample is not stated; other samples in the paper were annealed at 300 °C for 30 min. |
| US 10,634,938 B2, text | — | "about 0.42" | Patent text gives FOM 4.2 at 1550 nm. No anneal is stated. |
| US 10,634,938 B2, FIG. 5, 250 °C anneal | 4.81 | 0.15 | digitized |
| US 10,634,938 B2, FIG. 5, 350 °C anneal | 5.60 | 0.48 | digitized |
| MDPI Crystals 16(9), 578 (2026) | 5.02 | 0.42 | Sputtered, 50 nm, Tauc-Lorentz fit, FOM 4.41. A Se-rich variant gives k = 0.17. Values were read from the paper's text and figures; no tables are published. |
| Lawson 2024 / Fang 2021, cited in `pcm/MATERIALS.md` | 5.0 | 0.42 | **Secondary citation; not re-verified here.** |

The current simulator value is 5.10 + 0.002i. Its k is too small by a factor of about 100 relative to every source.

Anneal temperature dominates the scatter:

- The patent states that "reducing the annealing temperature from about 350 °C to about 250 °C ... can significantly lower the optical losses".
- In its FIG. 5, k(1550) falls from 0.48 to 0.15 and n falls from 5.60 to 4.81, so Δn shrinks as well.
- Conductivity falls from 18 to 0.39 S/cm.
- The patent prints "FOMs ... after annealing at 350 °C and 250 °C are about 46 and 9.1". This assignment appears reversed relative to its own k curves.
- The 350 °C k curve also has a kink at 2.2–2.4 µm. The kink is in the figure itself.

For the pixel model:

- Use `gsst_crystalline.csv` (Zhang) as the default.
- Use the two patent files as the low-loss and high-loss bounds for a partly or fully annealed cell.

### Amorphous GSST n at 1550 nm

| source | n |
|---|---|
| Zhang 2019 | 3.32 |
| Patent FIG. 5 (amorphous curve) | 3.62 |
| MDPI 2026 (sputtered) | 3.21 + 0.01i |

The spread is about ±0.2 between deposition batches and methods.

### Sb2Se3 at 1550 nm

| source | amorphous | crystalline | notes |
|---|---|---|---|
| Aryana 2023 (these files) | 3.42 + ~0i | 4.14 + 0.13i | The paper states Δn = 0.74. |
| Delaney 2020, as quoted in Delaney 2021 Sci. Adv. 7, eabg3500 | 3.285 | 4.050 | Near-zero loss in both phases. **Delaney 2020 itself was not accessible, so these numbers are verified only through the 2021 citation.** |

The main conflict is crystalline k: 0.13 here against about 0 in Delaney. Crystalline k depends on grain structure and anneal.

- Teo et al., Opt. Mater. Express 12, 606 (2022) publish a tabulated n,k xlsx for 200 nm PLD Sb2Se3 annealed at 250 °C.
  - It is figshare Dataset 1, doi:10.6084/m9.figshare.17306813, CC BY 4.0.
  - figshare refused automated download from this machine. **Download it manually; it would replace the digitized Sb2Se3 files with tabulated data.**

## Passive layers: caveats

- **Si.** This is intrinsic Si. The heater is doped Si, so free-carrier absorption and dispersion must be added for the actual doping (Drude, e.g. Soref–Bennett). This matters most at 2.585 µm.
- **SiO2.** These are fused-silica values. Thermal oxide or BOX is typically within about 0.005. OH absorption near 2.7 µm is not included.
- **Al2O3.** The ALD and sputtered segments join with a step of about +0.006 at 1.69 µm. The device ALD (about 150 °C) can differ by ±0.03 depending on deposition temperature.
- **SiNx.** These are PECVD or stoichiometric values, n ≈ 1.99 at 1550 nm. The device cap is reactive-sputtered SiNx, and Si-rich sputtered SiN reaches n = 2.46 (Kischkat 2012). N–H and Si–H absorption is not included. Measure the cap if the reflectance is sensitive to it.

## Thermo-optic data (not in the CSVs)

**GSST**

- Acharjee, Huang, Ríos Ocampo, CLEO 2025, doi:10.1364/CLEO_SI.2025.SS195_7.
  - The abstract reports "a thermo-optic coefficient of 3.228×10⁻⁴ ± 1.879×10⁻⁶ K⁻¹". The abstract was verified.
  - The phase, wavelength and method are not stated in the abstract, and the full text was not accessible.
  - It is most likely amorphous GSST measured near 1550 nm on a ring, and may be the waveguide dn_eff/dT rather than the material dn/dT. **Treat it as unverified.**
- No GSST dk/dT was found anywhere.

**Sb2Se3**

- Tamura et al., arXiv:2609.23599: sputtered Sb2Se3 about 29 nm thick on Si rings, measured at 1550 nm.
  - Crystalline dn/dT is about 1e-3 K⁻¹ at 300 K and falls below 1e-5 K⁻¹ at 4 K. These figures were verified in the paper's text.
  - Amorphous values appear only in a figure (Fig. 6) and are not tabulated.
- Zaini et al., Adv. Opt. Mater. 2025, doi:10.1002/adom.202500922, report dn/dT and dk/dT for GST, Sb2Te3, Sb2S3 and Sb2Se3. **The paper was not accessible, so the values were not read.**

**Sb2S3 (for scale only; values seen in search snippets, not verified)**

- Faneca 2022: about 3.4e-4 (amorphous) and 0.1e-4 (crystalline).
- Fang, arXiv:2101.04316: −3.11e-4 and −7.28e-5.
