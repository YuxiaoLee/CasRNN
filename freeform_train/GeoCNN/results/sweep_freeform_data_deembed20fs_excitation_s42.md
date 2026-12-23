### freeform_data_deembed20fs.mat, de-embedded by 20 fs (simulation time = window + 20 fs), training seed 42, operator built from the data (excitation)

10000 test traces. CNN spectra: freeform_data_deembed20fs_geo_cnn_excitation_s42.npz (cross-fitted CNNs from the images). FD-PINN + geometry = the FD-PINN (no poles) whose correction also sees the CNN's spectrum; Gaussian fusion = the CNN's spectrum updated with the window through the exact operator. Ridge = the report's per-channel ridge.

Geometry only, no simulation: R² 0.325 on the target, S(f) NMSE 0.1164, block NMSE 0.619 / 0.977 / 0.997 / 0.977.

R² = 1 − MSE / MSE(predict zero) on the fixed target y[400:1200] (40–120 fs):

| Window (fs) | Simulation (fs) | ridge (report) | FD-PINN, poles | FD-PINN, no poles | FD-PINN, no poles, this seed | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.040 | 0.057 | 0.063 | 0.063 | 0.312 | 0.339 |
| 10.0 | 30.0 | 0.074 | 0.129 | 0.130 | 0.131 | 0.316 | 0.341 |
| 20.0 | 40.0 | 0.138 | 0.289 | 0.294 | 0.295 | 0.388 | 0.365 |
| 40.0 | 60.0 | 0.854 | 0.903 | 0.906 | 0.907 | 0.906 | 0.849 |

S(f) NMSE over the untapered band (305–450 THz), stopping at the window: plain truncation, or the recorded trace completed up to y[1200]:

| Window (fs) | Simulation (fs) | Truncation | ridge (report) | FD-PINN, poles | FD-PINN, no poles | FD-PINN, no poles, this seed | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.9815 | 0.2837 | 0.2434 | 0.2434 | 0.2430 | 0.0986 | 0.0942 |
| 10.0 | 30.0 | 0.9234 | 0.2063 | 0.1658 | 0.1659 | 0.1664 | 0.0843 | 0.0811 |
| 20.0 | 40.0 | 0.5810 | 0.0808 | 0.0589 | 0.0583 | 0.0583 | 0.0490 | 0.0524 |
| 40.0 | 60.0 | 0.0668 | 0.0119 | 0.0078 | 0.0075 | 0.0074 | 0.0075 | 0.0122 |

S(f) error of FD-PINN + geometry relative to FD-PINN, no poles: -59% to -0% across the windows.
S(f) error of FD-PINN + geometry relative to the FD-PINN trained with the same seed: -59% to +1% across the windows where both ran.
Window needed to match plain truncation at 40.0 fs (S(f) NMSE 0.0668): ridge (report) 22.0 fs, FD-PINN, poles 18.8 fs, FD-PINN, no poles 18.7 fs, FD-PINN, no poles, this seed 18.7 fs, FD-PINN + geometry 14.3 fs, Gaussian fusion 14.4 fs.
Check: the Gaussian update with the population prior (no geometry) lands within 0.016 of ridge's R² at every window.

