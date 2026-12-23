### freeform_data_deembed20fs.mat, de-embedded by 20 fs (simulation time = window + 20 fs), training seed 44

10000 test traces. CNN spectra: freeform_data_deembed20fs_geo_cnn_s44.npz (cross-fitted CNNs from the images). FD-PINN + geometry = the FD-PINN (no poles) whose correction also sees the CNN's spectrum; Gaussian fusion = the CNN's spectrum updated with the window through the exact operator. Ridge = the report's per-channel ridge.

Geometry only, no simulation: R² 0.281 on the target, S(f) NMSE 0.1294, block NMSE 0.671 / 0.974 / 0.997 / 0.977.

R² = 1 − MSE / MSE(predict zero) on the fixed target y[400:1200] (40–120 fs):

| Window (fs) | Simulation (fs) | ridge (report) | FD-PINN, poles | FD-PINN, no poles | FD-PINN, no poles, this seed | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.040 | 0.057 | 0.063 | 0.064 | 0.265 | 0.295 |
| 10.0 | 30.0 | 0.074 | 0.129 | 0.130 | 0.129 | 0.274 | 0.297 |
| 20.0 | 40.0 | 0.138 | 0.289 | 0.294 | 0.288 | 0.360 | 0.327 |
| 40.0 | 60.0 | 0.854 | 0.903 | 0.906 | 0.905 | 0.904 | 0.840 |

S(f) NMSE over the untapered band (305–450 THz), stopping at the window: plain truncation, or the recorded trace completed up to y[1200]:

| Window (fs) | Simulation (fs) | Truncation | ridge (report) | FD-PINN, poles | FD-PINN, no poles | FD-PINN, no poles, this seed | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.9815 | 0.2837 | 0.2434 | 0.2434 | 0.2433 | 0.1097 | 0.1045 |
| 10.0 | 30.0 | 0.9234 | 0.2063 | 0.1658 | 0.1659 | 0.1659 | 0.0923 | 0.0896 |
| 20.0 | 40.0 | 0.5810 | 0.0808 | 0.0589 | 0.0583 | 0.0589 | 0.0514 | 0.0560 |
| 40.0 | 60.0 | 0.0668 | 0.0119 | 0.0078 | 0.0075 | 0.0076 | 0.0076 | 0.0129 |

S(f) error of FD-PINN + geometry relative to FD-PINN, no poles: -55% to +1% across the windows.
S(f) error of FD-PINN + geometry relative to the FD-PINN trained with the same seed: -55% to +1% across the windows where both ran.
Window needed to match plain truncation at 40.0 fs (S(f) NMSE 0.0668): ridge (report) 22.0 fs, FD-PINN, poles 18.8 fs, FD-PINN, no poles 18.7 fs, FD-PINN, no poles, this seed 18.8 fs, FD-PINN + geometry 15.5 fs, Gaussian fusion 16.2 fs.
Check: the Gaussian update with the population prior (no geometry) lands within 0.018 of ridge's R² at every window.

