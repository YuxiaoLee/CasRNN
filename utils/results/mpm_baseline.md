# Harmonic inversion (matrix pencil) vs ridge vs networks on the real FDTD sets (2026-12-19)

`utils/mpm_baseline.py` (run from the repo root): per trace, fit damped exponentials to the end of the
prefix and extrapolate; fit start and SVD threshold picked on 300 train traces. Same windows and scaling
as training. The implementation recovers a synthetic 4-mode signal to NMSE 2e-27.

| Set (window) | predict 0 | matrix pencil | ridge | best network (log) |
|---|---|---|---|---|
| Dielectric [100:300]→[300:1700], ×1000 | 0.787 | 0.223 | 0.0195 | 0.0013 BA_SegRNN / 0.0023 SegRNN |
| New_Dielectric [100:500]→[500:2500], ×1000 | 1.137 | 0.960 | 0.0433 | 0.0170 BA_PatchTST |
| Graphene [0:150]→[150:600], ×100 | 11.3 | 11.3 (predicts 0) | 1.24 | 0.138 BA_RNN |

Why harmonic inversion fails here: every prefix still contains the source-driven part (New_Dielectric
and Graphene end at or just after the pulse). Fitted on the free ring-down of the *true* Dielectric
trace instead (300 test traces), it extrapolates well:

| fit window | NMSE on the rest up to 1700 |
|---|---|
| [100:300] (the task prefix) | 0.30 |
| [300:500] | 0.012 |
| [300:700] | 0.0035 |
| [500:900] | 0.0018 |
| [700:1100] | 0.0007 |

The networks reach NMSE ≈ 0.002–0.003 on [300:1700] from the prefix ending at 300; harmonic inversion
needs the simulation to run to ~900 for the same error. On this data the learned model's real
advantage over the classical method is about 3× less simulated time, and it comes entirely from not
having to wait for the source to end.
