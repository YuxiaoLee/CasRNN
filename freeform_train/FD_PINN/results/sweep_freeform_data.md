### freeform_data.mat

10000 test traces. Ridge = the report's per-channel ridge, as utils/window_sweep.py fits it; linear start = the PINN before training (whitened least squares).

R² = 1 − MSE / MSE(predict zero) on the fixed target y[400:1200] (40–120 fs):

| Window (fs) | Simulation (fs) | Ridge | Linear start | FD-PINN, poles | FD-PINN, no poles |
|---|---|---|---|---|---|
| 40.0 | 40.0 | 0.895 | 0.905 | 0.918 | 0.918 |

S(f) NMSE over the untapered band (305–450 THz), stopping at the window: plain truncation, or the recorded trace completed up to y[1200] by each model:

| Window (fs) | Simulation (fs) | Truncation | Ridge | Linear start | FD-PINN, poles | FD-PINN, no poles |
|---|---|---|---|---|---|---|
| 40.0 | 40.0 | 0.5808 | 0.0667 | 0.0608 | 0.0509 | 0.0507 |

