Fixed target: original 67-147 fs. Windows are measured from the de-embedded zero; total simulation time = window + shift.

| Total sim time (fs) | Window (fs): 0 fs / 20 fs / 27 fs | R²: 0 fs / 20 fs / 27 fs | S(f) NMSE, OLS completion: 0 fs / 20 fs / 27 fs | S(f) NMSE, truncation |
|---|---|---|---|---|
| 35 | 35.0 / 15.0 / 8.0 | 0.068 / 0.055 / 0.032 | 0.1037 / 0.1198 / 0.1561 | 0.8179 |
| 40 | 40.0 / 20.0 / 13.0 | 0.080 / 0.063 / 0.062 | 0.0654 / 0.0808 / 0.0760 | 0.5809 |
| 45 | 45.0 / 25.0 / 18.0 | 0.132 / 0.110 / 0.079 | 0.0457 / 0.0469 / 0.0532 | 0.3231 |
| 50 | 50.0 / 30.0 / 23.0 | 0.328 / 0.302 / 0.263 | 0.0276 / 0.0287 / 0.0306 | 0.1758 |
| 55 | 55.0 / 35.0 / 28.0 | 0.585 / 0.546 / 0.524 | 0.0167 / 0.0183 / 0.0191 | 0.1072 |
| 60 | 60.0 / 40.0 / 33.0 | 0.736 / 0.713 / 0.704 | 0.0110 / 0.0118 / 0.0122 | 0.0668 |
| 67 | 67.0 / 47.0 / 40.0 | 0.855 / 0.838 / 0.833 | 0.0065 / 0.0071 / 0.0073 | 0.0350 |

Truncation keeps the same recorded trace in every file, so one column (the mean) is shown; the files differ by at most 2.9e-04 (window ends rounded to a sample, shifted files resampled).
Energy in the wrapped start of the trace (recorded, but not a regression input): 0 fs: 0.00%, 20 fs: 0.13%, 27 fs: 1.82%.
