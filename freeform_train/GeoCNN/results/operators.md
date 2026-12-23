### freeform_data_deembed20fs.mat, de-embedded by 20 fs

Training seed 42; missing operators: none. Geometry only, no simulation: exact: R² 0.279, S(f) NMSE 0.1297, excitation: R² 0.325, S(f) NMSE 0.1164, dft: R² 0.318, S(f) NMSE 0.1120.

R² on the fixed target y[400:1200] (change against the exact operator):

| Window (fs) | Method | exact operator | excitation | dft |
|---|---|---|---|---|
| 5.0 | FD-PINN, no poles | 0.063 | 0.063 (-0.000) | 0.041 (-0.022) |
| 5.0 | FD-PINN + geometry | 0.268 | 0.312 (+0.044) | 0.234 (-0.034) |
| 5.0 | Gaussian fusion | 0.293 | 0.339 (+0.045) | 0.341 (+0.048) |
| 10.0 | FD-PINN, no poles | 0.130 | 0.131 (+0.001) | 0.085 (-0.045) |
| 10.0 | FD-PINN + geometry | 0.274 | 0.316 (+0.042) | 0.262 (-0.012) |
| 10.0 | Gaussian fusion | 0.294 | 0.341 (+0.046) | 0.350 (+0.055) |
| 20.0 | FD-PINN, no poles | 0.294 | 0.295 (+0.001) | 0.254 (-0.040) |
| 20.0 | FD-PINN + geometry | 0.362 | 0.388 (+0.026) | 0.387 (+0.025) |
| 20.0 | Gaussian fusion | 0.327 | 0.365 (+0.039) | 0.375 (+0.048) |
| 40.0 | FD-PINN, no poles | 0.906 | 0.907 (+0.001) | 0.899 (-0.006) |
| 40.0 | FD-PINN + geometry | 0.905 | 0.906 (+0.001) | 0.898 (-0.007) |
| 40.0 | Gaussian fusion | 0.844 | 0.849 (+0.005) | 0.852 (+0.008) |

S(f) NMSE of the completed trace over the untapered band (change against the exact operator):

| Window (fs) | Method | exact operator | excitation | dft |
|---|---|---|---|---|
| 5.0 | FD-PINN, no poles | 0.2434 | 0.2430 (-0%) | 0.2611 (+7%) |
| 5.0 | FD-PINN + geometry | 0.1092 | 0.0986 (-10%) | 0.1141 (+4%) |
| 5.0 | Gaussian fusion | 0.1048 | 0.0942 (-10%) | 0.0896 (-15%) |
| 10.0 | FD-PINN, no poles | 0.1659 | 0.1664 (+0%) | 0.1803 (+9%) |
| 10.0 | FD-PINN + geometry | 0.0921 | 0.0843 (-8%) | 0.0918 (-0%) |
| 10.0 | Gaussian fusion | 0.0892 | 0.0811 (-9%) | 0.0795 (-11%) |
| 20.0 | FD-PINN, no poles | 0.0583 | 0.0583 (+0%) | 0.0628 (+8%) |
| 20.0 | FD-PINN + geometry | 0.0512 | 0.0490 (-4%) | 0.0506 (-1%) |
| 20.0 | Gaussian fusion | 0.0561 | 0.0524 (-7%) | 0.0533 (-5%) |
| 40.0 | FD-PINN, no poles | 0.0075 | 0.0074 (-1%) | 0.0081 (+8%) |
| 40.0 | FD-PINN + geometry | 0.0076 | 0.0075 (-1%) | 0.0082 (+8%) |
| 40.0 | Gaussian fusion | 0.0126 | 0.0122 (-3%) | 0.0121 (-4%) |

### freeform_data.mat

Training seed 42; missing operators: none. Geometry only, no simulation: exact: R² 0.801, S(f) NMSE 0.1297, excitation: R² 0.822, S(f) NMSE 0.1164, dft: R² 0.834, S(f) NMSE 0.1120.

R² on the fixed target y[400:1200] (change against the exact operator):

| Window (fs) | Method | exact operator | excitation | dft |
|---|---|---|---|---|
| 40.0 | FD-PINN, no poles | 0.918 | 0.919 (+0.001) | 0.913 (-0.005) |
| 40.0 | FD-PINN + geometry | 0.924 | 0.927 (+0.003) | 0.924 (-0.001) |
| 40.0 | Gaussian fusion | 0.914 | 0.919 (+0.005) | 0.921 (+0.006) |

S(f) NMSE of the completed trace over the untapered band (change against the exact operator):

| Window (fs) | Method | exact operator | excitation | dft |
|---|---|---|---|---|
| 40.0 | FD-PINN, no poles | 0.0507 | 0.0505 (-0%) | 0.0548 (+8%) |
| 40.0 | FD-PINN + geometry | 0.0468 | 0.0450 (-4%) | 0.0481 (+3%) |
| 40.0 | Gaussian fusion | 0.0533 | 0.0494 (-7%) | 0.0500 (-6%) |

