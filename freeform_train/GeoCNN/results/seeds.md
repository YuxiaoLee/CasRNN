### freeform_data_deembed20fs.mat, de-embedded by 20 fs (simulation time = window + 20 fs)

Mean ± standard deviation over training seeds 42, 43, 44 (10000 test traces each). Ridge and truncation do not depend on the seed.

Geometry only, no simulation: R² 0.280 ± 0.001, S(f) NMSE 0.1294 ± 0.0003.

R² = 1 − MSE / MSE(predict zero) on the fixed target y[400:1200]:

| Window (fs) | Simulation (fs) | Ridge | FD-PINN, no poles | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.040 | 0.064 ± 0.001 | 0.267 ± 0.002 | 0.293 ± 0.002 |
| 10.0 | 30.0 | 0.074 | 0.130 ± 0.001 | 0.273 ± 0.001 | 0.296 ± 0.001 |
| 20.0 | 40.0 | 0.138 | 0.291 ± 0.003 | 0.362 ± 0.001 | 0.327 ± 0.000 |
| 40.0 | 60.0 | 0.854 | 0.906 ± 0.000 | 0.905 ± 0.001 | 0.844 ± 0.003 |

S(f) NMSE over the untapered band: plain truncation stops at the window, the others complete the recorded trace. The last column is the change of FD-PINN + geometry against the FD-PINN with the same seed:

| Window (fs) | Simulation (fs) | Truncation | Ridge | FD-PINN, no poles | FD-PINN + geometry | Gaussian fusion | Change, + geometry |
|---|---|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.9815 | 0.2837 | 0.2433 ± 0.0001 | 0.1094 ± 0.0003 | 0.1045 ± 0.0003 | -55% ± 0% |
| 10.0 | 30.0 | 0.9234 | 0.2063 | 0.1658 ± 0.0003 | 0.0921 ± 0.0002 | 0.0892 ± 0.0005 | -44% ± 0% |
| 20.0 | 40.0 | 0.5810 | 0.0808 | 0.0586 ± 0.0003 | 0.0512 ± 0.0002 | 0.0560 ± 0.0001 | -13% ± 0% |
| 40.0 | 60.0 | 0.0668 | 0.0119 | 0.0076 ± 0.0000 | 0.0076 ± 0.0000 | 0.0126 ± 0.0002 | +1% ± 0% |

### freeform_data.mat

Mean ± standard deviation over training seeds 42, 43, 44 (10000 test traces each). Ridge and truncation do not depend on the seed.

Geometry only, no simulation: R² 0.802 ± 0.000, S(f) NMSE 0.1294 ± 0.0003.

R² = 1 − MSE / MSE(predict zero) on the fixed target y[400:1200]:

| Window (fs) | Simulation (fs) | Ridge | FD-PINN, no poles | FD-PINN + geometry | Gaussian fusion |
|---|---|---|---|---|---|
| 40.0 | 40.0 | 0.895 | 0.918 ± 0.000 | 0.924 ± 0.000 | 0.914 ± 0.001 |

S(f) NMSE over the untapered band: plain truncation stops at the window, the others complete the recorded trace. The last column is the change of FD-PINN + geometry against the FD-PINN with the same seed:

| Window (fs) | Simulation (fs) | Truncation | Ridge | FD-PINN, no poles | FD-PINN + geometry | Gaussian fusion | Change, + geometry |
|---|---|---|---|---|---|---|---|
| 40.0 | 40.0 | 0.5808 | 0.0667 | 0.0509 ± 0.0001 | 0.0469 ± 0.0001 | 0.0533 ± 0.0001 | -8% ± 0% |

