### freeform_data_deembed20fs.mat, de-embedded by 20 fs (simulation time = window + 20 fs), training seed 42

Gaussian fusion with a per-structure scale; 10000 test structures, calibrated on 5000 validation structures.

Calibration: Spearman's rank correlation between each structure's predicted and actual S(f) error, and the S(f) NMSE of the fixed window (summed as in the tables):

| Window (fs) | Simulation (fs) | Spearman, test | Spearman, validation | Spearman, test, learned calibration | nu0 | Calibration factor | S(f) NMSE, fixed window |
|---|---|---|---|---|---|---|---|
| 5.0 | 25.0 | 0.806 | 0.811 | 0.814 | 200 | 1.03 | 0.1048 |
| 7.5 | 27.5 | 0.796 | 0.802 | 0.808 | 200 | 1.03 | 0.0980 |
| 10.0 | 30.0 | 0.789 | 0.798 | 0.803 | 200 | 1.05 | 0.0892 |
| 12.5 | 32.5 | 0.787 | 0.793 | 0.802 | 200 | 1.03 | 0.0809 |
| 15.0 | 35.0 | 0.780 | 0.785 | 0.793 | 200 | 1.04 | 0.0710 |
| 17.5 | 37.5 | 0.790 | 0.786 | 0.791 | 200 | 1.09 | 0.0644 |
| 20.0 | 40.0 | 0.765 | 0.770 | 0.780 | 200 | 1.02 | 0.0561 |
| 22.5 | 42.5 | 0.747 | 0.749 | 0.760 | 200 | 1.05 | 0.0476 |
| 25.0 | 45.0 | 0.743 | 0.744 | 0.747 | 200 | 1.01 | 0.0406 |
| 27.5 | 47.5 | 0.720 | 0.721 | 0.735 | 200 | 1.04 | 0.0335 |
| 30.0 | 50.0 | 0.705 | 0.696 | 0.716 | 200 | 0.94 | 0.0284 |
| 32.5 | 52.5 | 0.703 | 0.697 | 0.719 | 200 | 1.08 | 0.0236 |
| 35.0 | 55.0 | 0.685 | 0.677 | 0.718 | 200 | 1.04 | 0.0190 |
| 37.5 | 57.5 | 0.680 | 0.672 | 0.722 | 200 | 1.02 | 0.0150 |
| 40.0 | 60.0 | 0.681 | 0.674 | 0.711 | 200 | 1.06 | 0.0127 |

Stopping rule: each structure stops at the first window whose predicted S(f) error is under the threshold, or at the last window. The fixed window reaching the same S(f) NMSE is interpolated; the oracle stops on the actual error:

| Threshold | Gaussian: mean simulation (fs) | S(f) NMSE | Saved (fs) | Learned calibration: mean simulation (fs) | S(f) NMSE | Saved (fs) | Under threshold | Oracle: mean simulation (fs) | Oracle: S(f) NMSE |
|---|---|---|---|---|---|---|---|---|---|
| 0.0111 | 59.7 | 0.0129 | 0.1 | 58.5 | 0.0139 | 0.2 | 43% | 56.9 | 0.0141 |
| 0.0128 | 59.1 | 0.0133 | 0.1 | 57.7 | 0.0147 | 0.1 | 49% | 56.0 | 0.0148 |
| 0.0149 | 58.3 | 0.0141 | 0.1 | 56.7 | 0.0159 | 0.2 | 54% | 55.0 | 0.0158 |
| 0.0172 | 57.2 | 0.0154 | 0.1 | 55.4 | 0.0175 | 0.4 | 57% | 53.8 | 0.0171 |
| 0.0200 | 55.8 | 0.0172 | 0.3 | 54.0 | 0.0196 | 0.6 | 60% | 52.4 | 0.0188 |
| 0.0232 | 54.2 | 0.0195 | 0.5 | 52.4 | 0.0222 | 0.8 | 62% | 50.8 | 0.0210 |
| 0.0268 | 52.4 | 0.0225 | 0.7 | 50.6 | 0.0253 | 1.0 | 64% | 49.1 | 0.0237 |
| 0.0311 | 50.5 | 0.0260 | 0.8 | 48.6 | 0.0292 | 1.0 | 64% | 47.3 | 0.0270 |
| 0.0361 | 48.4 | 0.0301 | 0.8 | 46.5 | 0.0337 | 0.9 | 64% | 45.4 | 0.0310 |
| 0.0418 | 46.2 | 0.0351 | 0.7 | 44.3 | 0.0390 | 1.2 | 64% | 43.4 | 0.0355 |
| 0.0484 | 43.9 | 0.0409 | 1.0 | 42.0 | 0.0450 | 1.4 | 64% | 41.3 | 0.0410 |
| 0.0561 | 41.4 | 0.0476 | 1.1 | 39.6 | 0.0516 | 1.7 | 65% | 39.1 | 0.0469 |
| 0.0651 | 38.7 | 0.0555 | 1.5 | 37.2 | 0.0588 | 1.9 | 66% | 36.9 | 0.0535 |
| 0.0754 | 35.7 | 0.0646 | 1.7 | 34.9 | 0.0660 | 2.0 | 68% | 34.8 | 0.0605 |
| 0.0874 | 32.7 | 0.0747 | 1.3 | 32.8 | 0.0733 | 1.6 | 70% | 32.8 | 0.0678 |
| 0.1013 | 30.0 | 0.0843 | 1.4 | 30.8 | 0.0807 | 1.8 | 74% | 31.0 | 0.0749 |

Saved = the fixed window that reaches the same S(f) NMSE, minus the mean simulation time (positive = the rule needs less simulation). Under threshold = the share of structures whose actual error ends under the threshold, with the learned calibration.

Mean predicted (learned calibration) and actual S(f) error in each tenth of the test structures, sorted by predicted error:

| Tenth | 5 fs: predicted / actual | 10 fs: predicted / actual | 20 fs: predicted / actual |
|---|---|---|---|
| 1 | 0.0435 / 0.0444 | 0.0360 / 0.0371 | 0.0222 / 0.0226 |
| 2 | 0.0603 / 0.0616 | 0.0503 / 0.0511 | 0.0310 / 0.0322 |
| 3 | 0.0731 / 0.0766 | 0.0611 / 0.0651 | 0.0377 / 0.0392 |
| 4 | 0.0851 / 0.0878 | 0.0712 / 0.0739 | 0.0438 / 0.0459 |
| 5 | 0.0974 / 0.0996 | 0.0817 / 0.0845 | 0.0505 / 0.0531 |
| 6 | 0.1109 / 0.1145 | 0.0934 / 0.0969 | 0.0579 / 0.0606 |
| 7 | 0.1264 / 0.1289 | 0.1072 / 0.1089 | 0.0670 / 0.0696 |
| 8 | 0.1459 / 0.1459 | 0.1245 / 0.1257 | 0.0780 / 0.0771 |
| 9 | 0.1730 / 0.1678 | 0.1490 / 0.1438 | 0.0945 / 0.0904 |
| 10 | 0.2343 / 0.2212 | 0.2064 / 0.1913 | 0.1341 / 0.1243 |

