# pcm_sim validation against Aryana et al., Small 19, e2304145 (2023)

The paper is arXiv:2305.14145, a 2D COMSOL model of a GSST pixel on a doped-Si microheater.

Reproduce with:

```
taskset -c 0-7,12-31 python -u validate_aryana.py --stage all
python plot_validation.py
```

This writes `validation/aryana_results.json` and `validation/aryana_validation.png`.

![validation](validation/aryana_validation.png)

## Set-up

The stack, the thermal properties and the 100 MW/m²K boundary conductance at every interface are taken from the paper's Table 1 and Sec. 2–3:

- 875 nm SiNx / 25 nm Al2O3 / 210 nm GSST / 30 nm SiO2 / 180 nm Si heater
- Tm = 600 °C
- ΔHf = 147 kJ/kg
- Cp of 240 J/kg/K below T_F = 200 °C and 528 J/kg/K above it
- far boundaries at 24 °C; insulating top
- PCM width = 0.7 × heater width

The 2D power is per unit heater length: 140 mW/µm = 1.4e5 W/m, which is about 28 W for the 200 µm heater. "Amorphized" means the GSST volume that ever exceeded Tm, as defined in the paper.

These inputs are not given in the paper:

| Input | Value used | Source |
|---|---|---|
| BOX thickness | **3 µm** | Chosen from a 1–5 µm sweep. The paper gives none. |
| GSST thermal conductivity | 0.20 W/m/K amorphous and liquid. Crystalline: 0.48 W/m/K, rising to 0.65 W/m/K between 180 and 280 °C. | Measured values from the paper's ref. 50 (Aryana et al., Nat. Commun. 12, 7187, 2021). |
| Cp above T_F | Validation runs use the paper's phase-blind Cp(T). | The dataset uses a phase-aware Cp (the crystal stays at 240), which is energy-consistent with recrystallization. It moves the 86 % power from 142.0 to 138.6 mW/µm. |
| Pulse | 10 µs with 10 ns edges | — |
| Heater edges | Etched, oxide fill | — |
| Drive | Constant power | — |

## Results at a 3 µm BOX

| Check | Paper | pcm_sim |
|---|---|---|
| Power for 86 % amorphized, 200 µm heater | 140 mW/µm | **142.0 mW/µm** (+1.4 %) |
| Max temperature at 140 mW/µm | "about 1000 K" | 1016 K |
| GSST max temperature at end of pulse | 947 K (130 mW/µm assumed) | **950 K** |
| Temperature difference across the GSST layer | ~104 K | 101 K (centre column), 107 K (whole layer) |
| Latent heat neglected, 130 mW/µm | "nearly 18 %" overestimate | **+18.6 points** (42.6 → 61.2 %) |
| Constant Cp = 240 J/kg/K | over-predicts | over-predicts: 42.6 → 54.2 %, 950 → 969 K |
| Higher liquid k (0.2 → 1.0 W/m/K, a GST-like trend) | GST gives more amorphization and a smaller gradient | 42.6 → 70.7 %, gradient 101 → 56 K |
| 1.5 µm heater, equal amorphization | 3 mW/µm, against 1 mW/µm from linear scaling | **3.13 mW/µm**, 2.93× linear |
| Linear scaling holds | above ~30 µm | ratio 1.04 at 30 µm, ≤ 1.01 from 50 µm |
| Grid refinement (2× finer) | — | 78.6 → 78.0 %, 1016 → 1017 K |

The melted fraction rises steeply with power. At exactly 140 mW/µm the simulator gives 78.6 %, and it reaches 86 % at 142 mW/µm. If the threshold for counting a region as melted is lowered by 5 K, as a COMSOL mushy zone can effectively do, the fraction at 140 mW/µm is 95.7 %.

**Experimental consistency check (rests on an assumed TCR).** The paper's measured switching voltages are 36–44 V, with no change up to 42 V and a plateau at 45.5 V. That is about 20 % above its own constant-power result: 140 mW/µm corresponds to about 35.5 V at 45 Ω. A constant-voltage drive with a heater TCR of 1e-3 /K, typical for n++ Si, accounts for this gap. The simulator then predicts melting onset at 36–41 V and full amorphization at 41–46 V for R0 = 40–50 Ω.

## What is not validated

- **Crystallization kinetics.** Nucleation is CNT-shaped and growth runs from crystalline neighbours. The paper does not model either. The rates are phenomenological: τ = 0.3 s at 300 °C and 10 ms at 800 K, the nose is at 740 K with τ ≈ 60 µs, and the growth speed is 2 cm/s at most. They are not fitted to GSST data.
- **Optics.** The GSST optical constants are assumed: 3.30 + 1e-4i amorphous and 5.10 + 2e-3i crystalline at 1550 nm, with no dispersion. Liquid GSST uses the amorphous index. The paper's measured ~23 % reflectance change is over a 0.6–1.7 µm camera band and is not reproduced.
- **Electrical model.** The heater TCR is an assumption, with no measured value in the paper. It is fixed at 1e-3 /K, and there is no current crowding or contact resistance.
