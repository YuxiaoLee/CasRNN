### freeform_data_deembed20fs.mat, de-embedded by 20 fs (simulation time = window + 20 fs)

10000 test traces. CNN spectra: freeform_data_deembed20fs_geo_cnn.npz (cross-fitted CNNs from the images). FD-PINN + geometry = the FD-PINN (no poles) whose correction also sees the CNN's spectrum; Gaussian fusion = the CNN's spectrum updated with the window through the exact operator. Ridge = the report's per-channel ridge.

Geometry only, no simulation: R² 0.312 on the target, S(f) NMSE 0.1173, block NMSE 0.635 / 0.968 / 0.995 / 0.975.

R² = 1 − MSE / MSE(predict zero) on the fixed target y[400:1200] (40–120 fs):

| Window (fs) | Simulation (fs) | ridge (report) | FD-PINN, poles | FD-PINN, no poles | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.040 | 0.057 | 0.063 | 0.288 | 0.325 |
| 7.5 | 27.5 | 0.054 | 0.083 | 0.086 | 0.284 | 0.327 |
| 10.0 | 30.0 | 0.074 | 0.129 | 0.130 | 0.294 | 0.326 |
| 12.5 | 32.5 | 0.084 | 0.150 | 0.149 | 0.300 | 0.325 |
| 15.0 | 35.0 | 0.091 | 0.170 | 0.170 | 0.311 | 0.331 |
| 17.5 | 37.5 | 0.112 | 0.204 | 0.206 | 0.330 | 0.330 |
| 20.0 | 40.0 | 0.138 | 0.289 | 0.294 | 0.378 | 0.350 |
| 22.5 | 42.5 | 0.257 | 0.400 | 0.398 | 0.447 | 0.394 |
| 25.0 | 45.0 | 0.389 | 0.528 | 0.527 | 0.545 | 0.481 |
| 27.5 | 47.5 | 0.516 | 0.637 | 0.638 | 0.642 | 0.557 |
| 30.0 | 50.0 | 0.625 | 0.723 | 0.724 | 0.726 | 0.635 |
| 32.5 | 52.5 | 0.703 | 0.793 | 0.795 | 0.793 | 0.704 |
| 35.0 | 55.0 | 0.767 | 0.841 | 0.842 | 0.842 | 0.765 |
| 37.5 | 57.5 | 0.816 | 0.877 | 0.880 | 0.880 | 0.812 |
| 40.0 | 60.0 | 0.854 | 0.903 | 0.906 | 0.905 | 0.847 |

S(f) NMSE over the untapered band (305–450 THz), stopping at the window: plain truncation, or the recorded trace completed up to y[1200]:

| Window (fs) | Simulation (fs) | Truncation | ridge (report) | FD-PINN, poles | FD-PINN, no poles | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.9815 | 0.2837 | 0.2434 | 0.2434 | 0.1020 | 0.0954 |
| 7.5 | 27.5 | 0.9616 | 0.2567 | 0.2153 | 0.2155 | 0.0960 | 0.0891 |
| 10.0 | 30.0 | 0.9234 | 0.2063 | 0.1658 | 0.1659 | 0.0864 | 0.0815 |
| 12.5 | 32.5 | 0.8793 | 0.1543 | 0.1237 | 0.1241 | 0.0772 | 0.0744 |
| 15.0 | 35.0 | 0.8179 | 0.1190 | 0.0965 | 0.0962 | 0.0677 | 0.0659 |
| 17.5 | 37.5 | 0.7224 | 0.0975 | 0.0767 | 0.0765 | 0.0589 | 0.0602 |
| 20.0 | 40.0 | 0.5810 | 0.0808 | 0.0589 | 0.0583 | 0.0496 | 0.0529 |
| 22.5 | 42.5 | 0.4411 | 0.0591 | 0.0459 | 0.0459 | 0.0416 | 0.0461 |
| 25.0 | 45.0 | 0.3231 | 0.0468 | 0.0348 | 0.0348 | 0.0334 | 0.0386 |
| 27.5 | 47.5 | 0.2320 | 0.0366 | 0.0267 | 0.0265 | 0.0263 | 0.0332 |
| 30.0 | 50.0 | 0.1758 | 0.0286 | 0.0206 | 0.0205 | 0.0203 | 0.0277 |
| 32.5 | 52.5 | 0.1363 | 0.0230 | 0.0155 | 0.0154 | 0.0155 | 0.0227 |
| 35.0 | 55.0 | 0.1072 | 0.0183 | 0.0121 | 0.0120 | 0.0121 | 0.0184 |
| 37.5 | 57.5 | 0.0847 | 0.0148 | 0.0096 | 0.0093 | 0.0094 | 0.0150 |
| 40.0 | 60.0 | 0.0668 | 0.0119 | 0.0078 | 0.0075 | 0.0076 | 0.0124 |

S(f) error of FD-PINN + geometry relative to FD-PINN, no poles: -58% to +1% across the windows.
Window needed to match plain truncation at 40.0 fs (S(f) NMSE 0.0668): ridge (report) 21.5 fs, FD-PINN, poles 18.8 fs, FD-PINN, no poles 18.7 fs, FD-PINN + geometry 15.2 fs, Gaussian fusion 14.7 fs.
Check: the Gaussian update with the population prior (no geometry) lands within 0.070 of ridge's R² at every window.

