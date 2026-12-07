# Reference numbers for the OptoLLM 1M traces, in the units the training logs use.
#
#   predict-zero   NMSE 1 by definition; its MSE / MAE are what PatchTST (MSE) and
#                  Stru+time (L1) would log for a model that outputs nothing
#   OLS            closed-form ridge map prefix [0:400] -> target [400:1200], all three
#                  channels jointly, fitted on the train split, lambda picked on val
#   geometry-only  the OpotLLM spectral model (runs/baseline_50m, 4096 test samples saved in
#                  its audit snapshot) pushed through the same spectrum->trace transform;
#                  no prefix at all
#
#   taskset -c 0-7,12-31 python utils/optollm_baselines.py [--train_limit 0] [--pulse_* ...]
# Writes utils/results/optollm_baselines.json.

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dataset_process.optollm_freeform import (  # noqa: E402
    OptoLLMFreeformDataset, TraceConfig, make_converter, spectra_from_targets,
)

IN_S, IN_E, TG_S, TG_E = 0, 400, 400, 1200
AUDIT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "OpotLLM", "runs", "baseline_50m", "freeform_source_test_audit",
    "snapshot_20260814T071856Z_test_4096_4e4adeb157", "audit_arrays.npz"))


def chunks(ds, size):
    for a in range(0, len(ds), size):
        w, _ = ds._load(np.arange(a, min(a + size, len(ds))))
        yield w.astype(np.float64)


def xy(w):
    return w[:, :, IN_S:IN_E].reshape(len(w), -1), w[:, :, TG_S:TG_E]


class Scores:
    """Pooled error sums -> NMSE overall / per 200-block / per channel, plus MSE and MAE."""

    def __init__(self):
        self.se = np.zeros((3, 4))
        self.tt = np.zeros((3, 4))
        self.ae = 0.0
        self.az = 0.0
        self.n = 0

    def add(self, pred, tgt):
        d = (pred - tgt) ** 2
        for k in range(4):
            s = slice(200 * k, 200 * (k + 1))
            self.se[:, k] += d[:, :, s].sum((0, 2))
            self.tt[:, k] += (tgt[:, :, s] ** 2).sum((0, 2))
        self.ae += np.abs(pred - tgt).sum()
        self.az += np.abs(tgt).sum()
        self.n += tgt.size

    def report(self):
        return {
            "nmse": float(self.se.sum() / self.tt.sum()),
            "nmse_blocks": (self.se.sum(0) / self.tt.sum(0)).round(5).tolist(),
            "nmse_channels_xx_xy_yy": (self.se.sum(1) / self.tt.sum(1)).round(5).tolist(),
            "mse": float(self.se.sum() / self.n),
            "mae": float(self.ae / self.n),
            "zero_mse": float(self.tt.sum() / self.n),
            "zero_mae": float(self.az / self.n),
        }


def main():
    p = argparse.ArgumentParser(description="predict-zero / OLS / geometry-only references for the OptoLLM traces")
    p.add_argument("--train_limit", type=int, default=0, help="0 = all 900000 train samples")
    p.add_argument("--val_limit", type=int, default=10000)
    p.add_argument("--chunk", type=int, default=20000)
    p.add_argument("--pulse_f0_thz", type=float, default=TraceConfig.f0_thz)
    p.add_argument("--pulse_sigma_f_thz", type=float, default=TraceConfig.sigma_f_thz)
    p.add_argument("--pulse_t0_fs", type=float, default=TraceConfig.t0_fs)
    p.add_argument("--trace_scale", type=float, default=TraceConfig.scale)
    p.add_argument("--out", type=str, default=os.path.join(os.path.dirname(__file__), "results", "optollm_baselines.json"))
    args = p.parse_args()

    cfg = TraceConfig(f0_thz=args.pulse_f0_thz, sigma_f_thz=args.pulse_sigma_f_thz,
                      t0_fs=args.pulse_t0_fs, scale=args.trace_scale)
    conv = make_converter(cfg)
    tr = OptoLLMFreeformDataset(split="train", limit=args.train_limit, converter=conv)
    va = OptoLLMFreeformDataset(split="val", limit=args.val_limit, converter=conv)
    te = OptoLLMFreeformDataset(split="test", converter=conv)
    print(f"[cfg] {cfg.describe()} | train {len(tr)}  val {len(va)}  test {len(te)}")

    # ---- OLS normal equations over the train split
    tic = time.time()
    d_in, d_out = 3 * (IN_E - IN_S), 3 * (TG_E - TG_S)
    G = np.zeros((d_in, d_in))
    H = np.zeros((d_in, d_out))
    for w in chunks(tr, args.chunk):
        X, Y = xy(w)
        G += X.T @ X
        H += X.T @ Y.reshape(len(Y), -1)
    print(f"[ols] normal equations over {len(tr)} samples in {time.time() - tic:.0f} s")

    s = np.trace(G) / d_in
    wv = next(chunks(va, len(va)))
    Xv, Yv = xy(wv)
    best = None
    for lam in (1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-6, 1e-4):
        W = np.linalg.solve(G + lam * s * np.eye(d_in), H)
        v = np.sum((Xv @ W - Yv.reshape(len(Yv), -1)) ** 2) / np.sum(Yv ** 2)
        print(f"[ols] lambda {lam:.0e}: val NMSE {v:.5f}")
        if best is None or v < best[0]:
            best = (v, lam, W)
    _, lam, W = best

    ols, zero = Scores(), Scores()
    for w in chunks(te, args.chunk):
        X, Y = xy(w)
        ols.add((X @ W).reshape(Y.shape), Y)
        zero.add(np.zeros_like(Y), Y)
    res = {"config": cfg.__dict__, "train_samples": len(tr), "test_samples": len(te),
           "ols_lambda": lam, "ols_test": ols.report(), "zero_test": zero.report()}

    # ---- geometry-only: OpotLLM checkpoint predictions on its 4096-sample audit subset
    if os.path.isfile(AUDIT):
        A = np.load(AUDIT)
        to_s = lambda z: spectra_from_targets(np.stack([z.real, z.imag], -1))  # noqa: E731
        y_pred = conv(to_s(A["prediction"])).astype(np.float64)
        y_true = conv(to_s(A["target"])).astype(np.float64)
        tg = np.load(os.path.join(te.root, "targets_complex.npy"), mmap_mode="r")
        idx = A["global_indices"]
        same = np.allclose(conv(spectra_from_targets(tg[np.sort(idx)])),
                           y_true[np.argsort(idx)].astype(np.float32), atol=1e-5)
        geo, ols_sub = Scores(), Scores()
        geo.add(y_pred[:, :, TG_S:TG_E], y_true[:, :, TG_S:TG_E])
        X, Y = xy(y_true)
        ols_sub.add((X @ W).reshape(Y.shape), Y)
        res["geometry_only_subset4096"] = geo.report()
        res["ols_subset4096"] = ols_sub.report()
        res["geometry_only_targets_match_dataset"] = bool(same)
    else:
        print(f"[geo] audit snapshot not found, skipped: {AUDIT}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)

    def row(name, r):
        b = " ".join(f"{x:.4f}" for x in r["nmse_blocks"])
        print(f"  {name:28s} NMSE {r['nmse']:.4f} | blocks {b} | MSE {r['mse']:.4e} | MAE {r['mae']:.4e}")

    print(f"\n[test] target [{TG_S}:{TG_E}], scale x{cfg.scale}:")
    row("predict zero", res["zero_test"])
    row(f"OLS (lambda {lam:.0e})", res["ols_test"])
    if "geometry_only_subset4096" in res:
        print(f"[test subset 4096, targets match dataset: {res['geometry_only_targets_match_dataset']}]")
        row("OLS", res["ols_subset4096"])
        row("geometry-only (OpotLLM)", res["geometry_only_subset4096"])
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
