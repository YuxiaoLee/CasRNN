### freeform_data.mat, training seed 42, operator built from the data (excitation)

10000 test traces. CNN spectra: freeform_data_deembed20fs_geo_cnn_excitation_s42.npz (cross-fitted CNNs from the images). FD-PINN + geometry = the FD-PINN (no poles) whose correction also sees the CNN's spectrum; Gaussian fusion = the CNN's spectrum updated with the window through the exact operator. Ridge = the report's per-channel ridge.

Geometry only, no simulation: R² 0.822 on the target, S(f) NMSE 0.1164, block NMSE 0.114 / 0.619 / 0.977 / 0.997.

R² = 1 − MSE / MSE(predict zero) on the fixed target y[400:1200] (40–120 fs):

| Window (fs) | Simulation (fs) | ridge (report) | FD-PINN, poles | FD-PINN, no poles | FD-PINN, no poles, this seed | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|---|---|
| 40.0 | 40.0 | 0.895 | 0.918 | 0.918 | 0.919 | 0.927 | 0.919 |

S(f) NMSE over the untapered band (305–450 THz), stopping at the window: plain truncation, or the recorded trace completed up to y[1200]:

| Window (fs) | Simulation (fs) | Truncation | ridge (report) | FD-PINN, poles | FD-PINN, no poles | FD-PINN, no poles, this seed | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|---|---|---|
| 40.0 | 40.0 | 0.5808 | 0.0667 | 0.0509 | 0.0507 | 0.0505 | 0.0450 | 0.0494 |

S(f) error of FD-PINN + geometry relative to FD-PINN, no poles: -11% to -11% across the windows.
S(f) error of FD-PINN + geometry relative to the FD-PINN trained with the same seed: -11% to -11% across the windows where both ran.
Block NMSE of the target (200 samples each): FD-PINN, poles 0.008 / 0.596 / 0.929 / 0.903; FD-PINN, no poles, this seed 0.008 / 0.589 / 0.930 / 0.903; FD-PINN + geometry 0.007 / 0.519 / 0.925 / 0.904; Gaussian fusion 0.010 / 0.562 / 0.947 / 0.902.
Check: the Gaussian update with the population prior (no geometry) lands within 0.013 of ridge's R² at every window.

