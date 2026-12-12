# pcm/: time-domain prediction of phase-change (PCM) switching

This module extends the Cas_RNN time-domain forecasting work from static metasurfaces to a **reconfigurable** photonic element: a GSST pixel on a doped-Si microheater. The structure itself changes while the device is driven. The optical response is quasi-static (fs–ps), but the switching trajectory is not:

Joule heating → temperature field → melting / quench / recrystallization → reflectance

That trajectory is a nonlinear, history-dependent time series on ns–µs scales. It is the learning target here.

| File | What it does |
|---|---|
| `pcm_sim.py` | 2D finite-volume electrothermal and phase-change simulator with transfer-matrix optics (see the docstring) |
| `validate_aryana.py`, `plot_validation.py`, `VALIDATION.md` | Comparison with the COMSOL results of Aryana et al., Small 19, e2304145 (2023) |
| `gen_dataset.py` | Dataset generator: chains of switching events, uniform 0.1 µs grid |
| `train_pcm.py`, `run_lc.sh` | Baselines and sequence models (GRU, TCN, Transformer, channel-independent PatchTST with and without the drive), emulator and forecast tasks, learning curve |
| `plot_results.py` | Example-event, learning-curve and prediction figures; forecast errors split by drive after 10 µs; lookup check of test-set similarity |
| `RESULTS.md` | Dataset v1, learning curve (dataset size), model comparison, how alike the test events are, failure modes, Transformer data scaling, out-of-distribution tests |
| `materials.py`, `calibrate.py`, `CALIBRATION.md` | Literature GSST parameter set; stage-0 calibration against measurements (kinetics, thermal transients, RESET voltages, optics) |
| `gen_dataset_v2.py` | Dataset v2: randomized device stacks and GSST parameters, drive families, initial states, quasi-static SET between events; V/I and camera-band channels |
| `optics/` | n, k tables (0.5–3 µm) for GSST, Sb2Se3 and the stack materials, with sources (`optics/SOURCES.md`) |
| `train_v2.py`, `run_v2.sh`, `v2_table.py` | v2 tasks (design surrogate, early decision, observability), linear Green's-function baseline, held-out splits; result tables |
| `train_chain.py` | Multi-event model: earlier pulses on the same device as context, for the next pulse and the hidden parameters |
| `closed_loop.py` | Closed-loop multilevel and full-RESET programming with the early-decision and multi-event models, against open loop and a simulator oracle |
| `program_verify.py` | Trial-and-verify multilevel programming (pulse, read, retry): model-free bisection against model-guided strategies |
| `pulse_knobs.py` | Simulator-only comparison of programming knobs (pulse end time, amplitude at 20 / 5 / 2 / 0.5 µs): tolerance window against device spread |
| `decision_rules.py` | Rules for turning a predicted X(end time) curve into one pulse, scored on the `pulse_knobs.py` windows without new simulations |
| `bayes_program.py` | The design surrogate as a forward model: averaged over prior draws of the hidden parameters, updated on readouts in a trial loop |
| `RESULTS_v2.md` | Dataset v2 results: surrogate vs linear baseline, held-out regions, early decision, what the sensors can infer, multi-event inference, closed-loop and trial-and-verify programming, programming knobs, decision rules |
| `MATERIALS.md` | Literature parameters for GST, Sb2Se3, Sb2S3 and GSST; where the v1 GSST inputs disagree; ranges for v2 |
| `reports/` | Literature survey (Chinese): what Hu's group and the field need from time-domain prediction |

Data go in `data/` and checkpoints in `checkpoints/`. Both are git-ignored (`*.npz`, `*.pt`).

Use the `pytorch` conda env, and pin to the stable cores:

```
PY=~/miniconda3/envs/pytorch/bin/python
taskset -c 0-7,12-31 $PY -u validate_aryana.py --stage all
taskset -c 0-7,12-31 $PY -u gen_dataset.py table
taskset -c 0-7,12-31 $PY -u gen_dataset.py gen --chains 5000 --workers 26
$PY gen_dataset.py merge
./run_lc.sh lc        # learning curve
./run_lc.sh compare   # model comparison
PAR=5 ./run_lc.sh pst # PatchTST variants and fp32 Transformer controls
taskset -c 0-7,12-31 $PY -u calibrate.py all                 # stage-0 calibration
taskset -c 0-7,12-31 $PY -u gen_dataset_v2.py gen --chains 3500 --workers 26   # data/v2, ~75 min
$PY gen_dataset_v2.py merge && $PY gen_dataset_v2.py stats
./run_v2.sh design    # surrogate, anchored vs free head, five held-out splits
./run_v2.sh early     # early decision with four sensor sets
./run_v2.sh observe   # observability with five sensor sets
taskset -c 0-7,12-31 $PY -u train_chain.py --save [--no_xf]   # multi-event model (tag with --tag c1)
$PY v2_table.py       # tables in RESULTS_v2.md
taskset -c 0-7,12-31 $PY -u closed_loop.py run --devices 120   # needs the early, design and chain checkpoints
taskset -c 0-7,12-31 $PY -u program_verify.py --devices 120   # after closed_loop.py
taskset -c 0-7,12-31 $PY -u pulse_knobs.py --devices 120      # simulator only, ~1 h on 24 workers
taskset -c 0-7,12-31 $PY -u decision_rules.py                 # after pulse_knobs.py
taskset -c 0-7,12-31 $PY -u bayes_program.py --devices 120    # after pulse_knobs.py
./run_lc.sh scale     # Transformer family at 16k vs 32k events (needs data/v1b/pcm_switch_v1_40k.npz)
./run_lc.sh ood       # held-out width, pulse-count and initial-state splits
$PY plot_results.py fc_split gru_fc_n16000_s0 pst_fc_n16000_s0_pst1   # errors by drive after 10 us
$PY plot_results.py nn_check gru_emu_n16000_s0                        # closest-training-trace lookup
$PY plot_results.py scale_table
$PY plot_results.py ood_table                                         # ID / OOD errors and the lookup
```

The cooling-only PatchTST run is a single command:
`taskset -c 0-7,12-31 $PY -u train_pcm.py --patience 1000 --task fc --tag pst1 --model pst --lr 5e-4 --steps 24000 --subset undriven --save --save_tag pst1_undriven`.
