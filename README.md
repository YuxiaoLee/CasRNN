# Cas_RNN: cascaded sequence models for long electromagnetic time-domain responses

A full-wave time-domain simulation (CST, FDTD) of a metasurface has to run until the
field rings down. This repo tests whether a model can **read the early part of the
response and predict the rest**, so the simulation can be stopped early.

The long horizon is split into stages. Stage 1 predicts the next segment from the observed
prefix. Each later stage predicts the following segment from the previous stage's output.
The stages are trained jointly or stage by stage. The idea comes from cascaded-GRU
forecasting; this repo carries it over to RNN, SegRNN, PatchTST and foundation-model
backbones, on four datasets.

**Read [REPORT.md](REPORT.md) for the results and what they mean.** The short version:

* On the **freeform** dataset, a closed-form per-channel linear map (ridge, test MSE 0.035)
  beats every trained network: 0.077 for PatchTST and 0.089 for the BA / dual-branch model.
* The 400-sample context ends 23 samples **before the pulse peak**. Accuracy depends mostly
  on whether the context crosses that peak. This is the "sweep the input length" item from
  the slides, now done:
  [docs/figs/prefix_sweep_ols.png](docs/figs/prefix_sweep_ols.png).
* The `InterBatchAttention` used by the `BA_*` models does **not** attend across samples. It
  attends over time inside each sample. Run `utils/check_batch_attention.py` to check. Only
  the 2024 `model/ba_at.py` does real batch attention.

## Repository layout

| Path | What it is |
|---|---|
| `model/` | All architectures: `RNN`, `SegRNN`, `PatchTST` (RevIN + patching), their `BA_*` variants, `PatchTST_CA` (time + channel attention), `BA_Patch_dual` (time + spectrum branches), `Dual_patchtst` (time series + 64×64 geometry image via FiLM), `PINN_damped_osc`, `FD_PINN` (frequency-domain PINN), `GeoCNN` (structure image → S(f), and its fusion with the window), early attention / seq2seq experiments |
| `dataset_process/` | `EMDataset` loader for every `.mat` dataset; on-the-fly OptoLLM (1M) trace generator and its checks |
| `freeform_train/` | **Main line.** Freeform metasurface, 3 channels (xx, xy, yy). One folder per model family: `PatchTST/` (cascade, ridge-residual), `BA_PatchTST/` (BA / dual-branch), `Stru+time/` (time + geometry image), `GRU/`, `PINN/`, `FD_PINN/`, `GeoCNN/`, `Timer/` (Sundial / Timer / TimesFM / MOMENT / TimeMoE fine-tuning) |
| `meta_train/` | Dielectric metamaterial (single channel): RNN, SegRNN, PatchTST and BA variants, plus the 2024 seq2seq / attention experiments and the reference cascaded-GRU models (`fully_trained_model/`) |
| `graphene_train/` | Graphene dataset (single channel, length 600), the same model families |
| `utils/` | Analysis: FFT ↔ S-parameter recovery, ACF/PACF, SVD / FID mode fits, OLS baselines, prefix-length sweep, batch-attention check. Small result figures are in `utils/results/` and `utils/figs/` |
| `tv_fdtd/` | Side study: time-varying photonics screen in Lumerical (C++ time-varying Drude plugin, TMM / TCMT cross-checks) |
| `CST/` | Python automation for CST Studio (parameter sweeps, time-signal export). Windows paths are hard-coded in `user_setting.py` |
| `docs/figs/` | Figures made for the report |

Every training folder keeps its `logs/loss_log.txt` and its `figs/`. Checkpoints are not
in the repo (see below).

## Data

The datasets are **not** in the repo. They are shared as one archive,
`CasRNN_data_v1.zip` (470 MB); ask Yuxiao for the link. To set up:

```bash
unzip CasRNN_data_v1.zip -d /path/to/CasRNN      # unzip at the repo root
cd /path/to/CasRNN
sha256sum -c dataset/SHA256SUMS.txt              # optional integrity check
python dataset_process/make_freeform_dataset.py  # builds dataset/freeform_data.mat (2.4 GB, ~1 min, ~6 GB RAM)
```

`freeform_data.mat` is not in the archive because it is derived. The last command rebuilds
it from the raw spectra, images and pulse. The rebuilt file is bit-identical to the one
behind every freeform result here: all arrays matched exactly when checked on 2026-12-07.

| File | Variables | Shape | Used by |
|---|---|---|---|
| `freeform_data.mat` (generated) | `train`, `test`, `img_train`, `img_test`, `t`, `channel_names` | 50000/10000 × 3 × 2000, images 64×64, dt = 0.1 fs | `freeform_train/*` |
| `dataset.mat` ("New_Dielectric") | `train_data`, `test_data` | 12000 / 2999 × 2500 | `meta_train/{RNN,BA_RNN,PatchTST,BA_PatchTST}` |
| `Ex_data_average_final_set.mat` ("Dielectric") | `Ex_train_a`, `Ex_test_a` | 4000 / 1000 × 2500 | `meta_train/{SegRNN,BA_SegRNN}`, `fully_trained_model` |
| `raw_data/raw_data/raw_data.mat` | `data`: freeform \|S\| and phase, xx/xy/yy, 61 pts 600–1200 nm | 60000 × 366 | `make_freeform_dataset.py`, S-parameter recovery in `test.py` scripts |
| `raw_data/raw_data/raw_img.mat` | `img`: freeform structure images | 64 × 64 × 60000 | `make_freeform_dataset.py` |
| `graphene_train/data_process/dataset_app3_new_5_diff.mat` | `train_m5`, `test_m5` | 800 / 200 × 600 | `graphene_train/*` |

`dataset/input_fs.txt` (the CST excitation pulse) and `dataset/substrate_time.txt` are
small and are included.

**De-embedded version.** `python dataset_process/make_freeform_dataset.py --deembed_fs 27`
writes `dataset/freeform_data_deembed27fs.mat`: the same traces, split and images, advanced by
the ~27 fs reference-plane delay (an exact circular shift, so sample n is the original signal at
n·dt + 27 fs). `freeform_data.mat` stays the reference, and every number in REPORT.md uses it.
A de-embedded 40 fs window is original samples [270:670], so de-embedding and a longer window
are the same lever, and a real simulation with the port where it is still runs the extra 27 fs.
`utils/window_sweep.py` sweeps the window in these coordinates against plain truncation.

The freeform traces are not raw time-domain simulations. They are
`Re IFFT[S(f) · X(f)]`, where S(f) is the simulated 600–1200 nm spectrum and X(f) is the
CST pulse. `EMDataset` multiplies freeform data by 10 and dielectric data by 1000. Every
MSE in the logs is in those scaled units.

## Environment

Tested with Python 3.11, PyTorch 2.10 (CUDA 12.6) and an RTX 4090.

```bash
pip install torch torchvision numpy scipy matplotlib tqdm
# optional, only for freeform_train/Timer:
pip install transformers accelerate peft momentfm
# optional, only for freeform_train/Timer/train.py (TimesFM backbone):
git clone https://github.com/google-research/timesfm freeform_train/Timer/timesfm
```

`tv_fdtd/` needs Lumerical 2025 R2 (`lumapi`). `CST/` needs the CST Studio Python
libraries.

> **On the lab workstation, pin jobs:** `taskset -c 0-7,12-31 python ...`. Logical CPUs 8–11
> are unstable and cause random core dumps inside torch. `freeform_train/PatchTST/run_with_retry.sh`
> does this for you.

## How to run

Freeform scripts resolve the data path relative to their own folder, so run them from that
folder:

```bash
# PatchTST cascade, 0:400 -> 400:1200 in four 200-sample stages
cd freeform_train/PatchTST && python trian.py --dataset Freeform --epochs 50
# ridge prior + PatchTST on the residual (add --use_geom for the geometry image)
cd freeform_train/PatchTST && python train_residual.py
# BA / dual-branch PatchTST, joint training on the concatenated loss
cd freeform_train/BA_PatchTST && python train.py --model_type BA_Patch_dual --mode joint
# time series + geometry image
cd freeform_train/Stru+time && python train.py
# GRU cascade, PINN
cd freeform_train/GRU && python train.py
cd freeform_train/PINN && python train.py
```

Each folder has a `test.py` that reloads the checkpoints, plots a test sample and recovers
S(f) by FFT. The OptoLLM 1M set can be used with `trian.py --dataset OptoLLM` or
`Stru+time/train.py --data_source optollm`.

**Frequency-domain PINN** (`model/FD_PINN.py`, `freeform_train/FD_PINN/`). It predicts each
structure's spectrum S(f) on the 50 in-band FFT bins, as a linear estimate plus 16 resonances
shared by the three channels, and maps it to the trace with the generator's exact operator
(band limit, 0.2 cosine taper, CST pulse, port delay). It is scored as the window sweep scores
ridge and truncation: R² on the fixed target and the S(f) error after completing the recorded
trace. These scripts run from the repo root:

```bash
python freeform_train/FD_PINN/check_operator.py   # operator vs stored traces (float32 level, ~6e-8)
python freeform_train/FD_PINN/train.py            # one run: --mat, --prefix (window), --head free for the ablation
python freeform_train/FD_PINN/sweep.py --mat dataset/freeform_data_deembed20fs.mat   # every window, next to ridge
sbatch freeform_train/FD_PINN/run_fd_pinn.sbatch   # benchmark + sweep on Explorer's gpu-short
```

**Geometry model** (`model/GeoCNN.py`, `freeform_train/GeoCNN/`). A CNN reads each structure's 64×64
image and predicts its spectrum S(f) on the same 50 in-band bins, so the geometry alone gives a trace
with no simulation. It uses the cell's exact symmetries: the cell is periodic (circular padding, random
shifts), and a 180° rotation leaves the response unchanged. Its targets are recovered from the stored
traces through the operator. Three cross-fitted CNNs, which stop early on a slice of the fitting set and
never see the validation set, give every structure the prediction of a CNN that never trained on it, so
the geometry input is alike in training, validation and test. The sweep combines the geometry with the
observed window in two ways and scores both as the FD-PINN is scored: the FD-PINN whose correction also
sees the CNN's spectrum (32 leading principal components; it starts as the FD-PINN, with the geometry
weights at zero), and a Gaussian update of the CNN's spectrum with the window through the exact operator.
Every output stores the arguments it was made with and is reused only with the same ones; `--train_seed`
varies the training randomness while the split stays the baselines'. `--operator excitation` or `dft`
replaces the generator's operator with one built from the data (`model/operators.py`), for data that has
no generator; `run_geo_operator.sbatch` and `compare_operators.py` measure what that costs. `stopping.py`
(`run_geo_stopping.sbatch`, no GPU) tests a per-structure stopping rule built on the Gaussian fusion's
uncertainty: how well it predicts each structure's error, and the simulation time it saves over fixed windows.

```bash
python freeform_train/GeoCNN/train.py    # three cross-fitted CNNs on the 20 fs file (training seed 42)
python freeform_train/GeoCNN/sweep.py --nogeo_prefixes 50,100,200,400   # both fusions at every window
python freeform_train/GeoCNN/seeds.py --train_seeds 42,43,44   # mean and spread over training seeds
sbatch freeform_train/GeoCNN/run_geo_cnn.sbatch   # seeds 42, 43 and 44 on Explorer's gpu-short (a job array)
```

The dielectric and graphene scripts use paths relative to the repo root:

```bash
python meta_train/PatchTST/train.py      # set Dataset = 'New_Dielectric' / 'Dielectric' at the top
python graphene_train/PatchTST/train.py
```

Analysis used in the report (run from the repo root):

```bash
python utils/prefix_sweep_ols.py                              # Fig. 1 of the report, ~1 min
CUDA_VISIBLE_DEVICES="" python utils/check_batch_attention.py # BA check, seconds
python utils/window_sweep.py                                  # de-embedded window sweep vs truncation, a few min
python utils/deembed_compare.py                               # reference vs 20 fs vs 27 fs at equal simulation time
```

## Not in the repo

* Datasets (`*.mat`, `raw_data.zip`), see above.
* Checkpoints (`*.ckpt`, `*.pt`, `*.pkl`, `*.safetensors`, about 3 GB). They stay on the lab
  workstation next to each training script, under `models/`.
* `tv_fdtd` raw screen outputs (`*.npz`, 120 MB) and Lumerical project / engine-log files.
  The engine logs contain license-server session tokens. The analysis log and
  `results_table.csv` are included.
* The third-party `timesfm` clone and the CST virtualenv.
