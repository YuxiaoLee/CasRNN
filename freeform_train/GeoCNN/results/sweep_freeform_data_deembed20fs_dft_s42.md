### freeform_data_deembed20fs.mat, de-embedded by 20 fs (simulation time = window + 20 fs), training seed 42, operator built from the data (dft)

10000 test traces. CNN spectra: freeform_data_deembed20fs_geo_cnn_dft_s42.npz (cross-fitted CNNs from the images). FD-PINN + geometry = the FD-PINN (no poles) whose correction also sees the CNN's spectrum; Gaussian fusion = the CNN's spectrum updated with the window through the exact operator. Ridge = the report's per-channel ridge.

Geometry only, no simulation: R² 0.318 on the target, S(f) NMSE 0.1120, block NMSE 0.623 / 0.998 / 0.998 / 0.976.

R² = 1 − MSE / MSE(predict zero) on the fixed target y[400:1200] (40–120 fs):

| Window (fs) | Simulation (fs) | ridge (report) | FD-PINN, poles | FD-PINN, no poles | FD-PINN, no poles, this seed | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.040 | 0.057 | 0.063 | 0.041 | 0.234 | 0.341 |
| 10.0 | 30.0 | 0.074 | 0.129 | 0.130 | 0.085 | 0.262 | 0.350 |
| 20.0 | 40.0 | 0.138 | 0.289 | 0.294 | 0.254 | 0.387 | 0.375 |
| 40.0 | 60.0 | 0.854 | 0.903 | 0.906 | 0.899 | 0.898 | 0.852 |

S(f) NMSE over the untapered band (305–450 THz), stopping at the window: plain truncation, or the recorded trace completed up to y[1200]:

| Window (fs) | Simulation (fs) | Truncation | ridge (report) | FD-PINN, poles | FD-PINN, no poles | FD-PINN, no poles, this seed | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.9815 | 0.2837 | 0.2434 | 0.2434 | 0.2611 | 0.1141 | 0.0896 |
| 10.0 | 30.0 | 0.9234 | 0.2063 | 0.1658 | 0.1659 | 0.1803 | 0.0918 | 0.0795 |
| 20.0 | 40.0 | 0.5810 | 0.0808 | 0.0589 | 0.0583 | 0.0628 | 0.0506 | 0.0533 |
| 40.0 | 60.0 | 0.0668 | 0.0119 | 0.0078 | 0.0075 | 0.0081 | 0.0082 | 0.0121 |

S(f) error of FD-PINN + geometry relative to FD-PINN, no poles: -53% to +9% across the windows.
S(f) error of FD-PINN + geometry relative to the FD-PINN trained with the same seed: -56% to +1% across the windows where both ran.
Window needed to match plain truncation at 40.0 fs (S(f) NMSE 0.0668): ridge (report) 22.0 fs, FD-PINN, poles 18.8 fs, FD-PINN, no poles 18.7 fs, FD-PINN, no poles, this seed 19.4 fs, FD-PINN + geometry 15.3 fs, Gaussian fusion 14.3 fs.
Check: the Gaussian update with the population prior (no geometry) lands within 0.017 of ridge's R² at every window.

