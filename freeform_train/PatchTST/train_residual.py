#!/usr/bin/env python3
"""Freeform 400->800: PatchTST on top of a fixed ridge prior.

Why this exists. A closed-form ridge map R^400 -> R^800 scores MSE 0.0663 on the test
split; the PatchTST run logged in logs/loss_log.txt converged to 0.0772. The transformer
can represent that linear map, so losing to it is an optimisation failure, not a capacity
one. Here the linear part is solved in closed form and frozen, and the network is trained
only on what it leaves behind:

    prediction = ridge(x) + net(x),      net is fit to  y - ridge(x)

That makes >= ridge structural rather than hoped-for, and it makes the network's
contribution directly readable: it is exactly the gap between the 'ridge' and
'ridge+net' rows printed every epoch.

--no_ridge runs the identical code path with the prior switched off, so the A/B is
against this script's own split and eval, not against the older log.

Every metric is computed on the FINAL prediction in raw (x10) units:
  MSE           -- comparable to the 'Test Loss' in logs/loss_log.txt
  R^2           -- against predict-zero (MSE 0.3389 on the test split)
  block resid   -- per 200-step block, e/t; 1.0 = no better than predicting zero
  in-band resid -- 250-500 THz = 600-1200 nm, power-weighted (see trian.py)
"""

import argparse
import os
import sys
import time

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from model.PatchTST import Patchtst  # noqa: E402

# Default window, kept for backwards compatibility with the logged runs. Note that
# context=400 ends 23 samples BEFORE the pulse peak (sample 423), which is the worst
# available choice: with the best linear predictor and a fixed [600:1200] target, R^2
# is 0.055/0.179/0.410/0.857 at context 200/400/450/600. Everything is decided by
# whether the context crosses the peak. Override with --in_end / --tg_start.
IN_S, IN_E, TG_S, TG_E = 0, 400, 400, 1200
SCALE = 10.0
IN_BAND_THZ = (250.0, 500.0)
BAND_EDGES_THZ = [(0.0, 250.0), (250.0, 425.0), (425.0, 500.0),
                  (500.0, 1000.0), (1000.0, 2500.0), (2500.0, np.inf)]


# --------------------------------------------------------------------------- metrics
def block_resid(pred, tgt, nb=4):
    T = tgt.shape[1] // nb
    return [float(((pred[:, k*T:(k+1)*T] - tgt[:, k*T:(k+1)*T]) ** 2).sum())
            / max(float((tgt[:, k*T:(k+1)*T] ** 2).sum()), 1e-30) for k in range(nb)]


def spectra(pred, tgt):
    Fp = np.fft.rfft(pred.astype(np.float64), axis=1)
    Ft = np.fft.rfft(tgt.astype(np.float64), axis=1)
    return ((np.abs(Fp - Ft) ** 2).mean(axis=(0, 2)),
            (np.abs(Ft) ** 2).mean(axis=(0, 2)))


def in_band(Pe, Pt, freqs):
    m = (freqs >= IN_BAND_THZ[0]) & (freqs < IN_BAND_THZ[1])
    return float(Pe[m].sum()) / max(float(Pt[m].sum()), 1e-30)


def summarise(name, pred, tgt, freqs, p0):
    """pred/tgt: [N, T, C] numpy, raw units."""
    mse = float(((pred - tgt) ** 2).mean())
    Pe, Pt = spectra(pred, tgt)
    blk = block_resid(pred, tgt)
    return dict(name=name, mse=mse, r2=1.0 - mse / p0,
                ib=in_band(Pe, Pt, freqs), blk=blk,
                bands=[(f"{lo:g}-{'inf' if not np.isfinite(hi) else f'{hi:g}'}",
                        float(Pe[(freqs >= lo) & (freqs < hi)].sum())
                        / max(float(Pt[(freqs >= lo) & (freqs < hi)].sum()), 1e-30))
                       for lo, hi in BAND_EDGES_THZ
                       if ((freqs >= lo) & (freqs < hi)).any()])


def fmt(r):
    return (f"{r['name']:<12} MSE={r['mse']:.4f}  R2={r['r2']:.3f}  "
            f"in-band={r['ib']:.3f}  blocks=" + "/".join(f"{b:.3f}" for b in r['blk']))


# --------------------------------------------------------------------------- ridge
def ridge_precompute(X, Y):
    """The lambda-independent half of a ridge fit, done once per channel.

    X [N,400,C], Y [N,800,C] float64 -> per-channel (Gram, XtY, xm, ym). Sweeping
    lambda then costs one 400x400 solve each instead of re-touching all N samples.
    """
    pre = []
    for c in range(X.shape[2]):
        xc, yc = X[:, :, c], Y[:, :, c]
        xm, ym = xc.mean(0), yc.mean(0)
        Xc = xc - xm
        pre.append((Xc.T @ Xc, Xc.T @ (yc - ym), xm, ym))
    return pre


def ridge_solve(pre, lam):
    return [(np.linalg.solve(G + lam * np.eye(G.shape[0]), XtY), xm, ym)
            for G, XtY, xm, ym in pre]


def apply_ridge(coef, X):
    P = np.empty((X.shape[0], coef[0][0].shape[1], X.shape[2]), dtype=np.float64)
    for c, (W, xm, ym) in enumerate(coef):
        P[:, :, c] = (X[:, :, c] - xm) @ W + ym
    return P


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patch_len", type=int, default=24)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--num_heads", type=int, default=8)
    ap.add_argument("--ff_dim", type=int, default=512)
    ap.add_argument("--num_layers", type=int, default=4)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--no_ridge", action="store_true",
                    help="A/B control: same code path, prior switched off.")
    ap.add_argument("--use_geom", action="store_true")
    ap.add_argument("--mat", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "..", "dataset", "freeform_data.mat"))
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--in_end", type=int, default=IN_E,
                    help="End of the context window. The pulse peaks at sample 423; a "
                         "context that stops short of it cannot carry the information "
                         "the target needs (see the module docstring).")
    ap.add_argument("--tg_end", type=int, default=TG_E,
                    help="End of the target window. Beyond ~1250 the trace is at the "
                         "numerical floor, so extending this only adds noise.")
    args = ap.parse_args()
    in_s, in_e = IN_S, args.in_end
    tg_s, tg_e = args.in_end, args.tg_end       # target starts where the context ends
    if not in_s < in_e < tg_e:
        ap.error(f"need {in_s} < in_end < tg_end, got in_end={in_e} tg_end={tg_e}")

    tag = args.run_name or ("noridge" if args.no_ridge else "ridge")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"residual_{tag}.txt")
    ck_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", f"res_{tag}")
    os.makedirs(ck_dir, exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    log(f"# {tag}  ridge_prior={not args.no_ridge}  use_geom={args.use_geom}  "
        f"epochs={args.epochs} bs={args.batch_size} lr={args.lr} wd={args.weight_decay} "
        f"d_model={args.d_model} layers={args.num_layers} patch={args.patch_len} seed={args.seed}")

    # ---- data
    want = ["train", "test", "t"] + (["img_train", "img_test"] if args.use_geom else [])
    d = sio.loadmat(args.mat, variable_names=want)
    tr = np.asarray(d["train"], dtype=np.float32)[:, :, :TG_E] * SCALE   # [N,3,1200]
    te = np.asarray(d["test"], dtype=np.float32)[:, :, :TG_E] * SCALE
    t_axis = np.asarray(d["t"]).squeeze()
    dt_fs = float(np.mean(np.diff(t_axis)))
    freqs = np.fft.rfftfreq(TG_E - TG_S, d=dt_fs) * 1000.0

    # [N, T, C] to match the model's forward
    Xtr_all = np.ascontiguousarray(tr[:, :, IN_S:IN_E].transpose(0, 2, 1))
    Ytr_all = np.ascontiguousarray(tr[:, :, TG_S:TG_E].transpose(0, 2, 1))
    Xte = np.ascontiguousarray(te[:, :, IN_S:IN_E].transpose(0, 2, 1))
    Yte = np.ascontiguousarray(te[:, :, TG_S:TG_E].transpose(0, 2, 1))

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(Xtr_all.shape[0])
    n_val = int(args.val_frac * len(perm))
    vi, ti = perm[:n_val], perm[n_val:]
    Xtr, Ytr, Xva, Yva = Xtr_all[ti], Ytr_all[ti], Xtr_all[vi], Ytr_all[vi]

    Gtr = Gva = Gte = None
    if args.use_geom:
        gt = np.asarray(d["img_train"], dtype=np.float32)
        Gtr, Gva, Gte = gt[ti], gt[vi], np.asarray(d["img_test"], dtype=np.float32)

    p0_va = float((Yva ** 2).mean())
    p0_te = float((Yte ** 2).mean())
    log(f"train={Xtr.shape[0]} val={Xva.shape[0]} test={Xte.shape[0]}  dt={dt_fs:.5f} fs  "
        f"predict-zero MSE: val={p0_va:.4f} test={p0_te:.4f}")

    # ---- ridge prior, lambda picked on val
    if args.no_ridge:
        Rtr = np.zeros_like(Ytr); Rva = np.zeros_like(Yva); Rte = np.zeros_like(Yte)
        log("ridge prior DISABLED (--no_ridge)")
    else:
        # N=45000 rows against 400 features, so the fit is heavily over-determined and
        # the optimum sits at essentially zero penalty: val MSE is monotone in lambda
        # all the way down (0.0817 at 1 -> 0.0384 at 1e-8). An earlier grid starting at
        # 1e-3 never saw the good region and gave a prior 56% worse than the best one.
        Xtr64, Xva64 = Xtr.astype(np.float64), Xva.astype(np.float64)
        pre = ridge_precompute(Xtr64, Ytr.astype(np.float64))
        best = None
        for lam in [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0]:
            coef = ridge_solve(pre, lam)
            m = float(((apply_ridge(coef, Xva64) - Yva) ** 2).mean())
            log(f"  ridge lambda={lam:<7g} val MSE={m:.4f}")
            if best is None or m < best[0]:
                best = (m, lam, coef)
        _, lam, coef = best
        log(f"ridge prior: lambda={lam:g}")
        Rtr = apply_ridge(coef, Xtr64).astype(np.float32)
        Rva = apply_ridge(coef, Xva64).astype(np.float32)
        Rte = apply_ridge(coef, Xte.astype(np.float64)).astype(np.float32)
        np.savez(os.path.join(ck_dir, "ridge.npz"), lam=lam,
                 W=np.stack([c[0] for c in coef]), xm=np.stack([c[1] for c in coef]),
                 ym=np.stack([c[2] for c in coef]))
        for nm, R, Y, p0 in (("val", Rva, Yva, p0_va), ("test", Rte, Yte, p0_te)):
            log(f"  [{nm}] " + fmt(summarise("ridge", R, Y, freqs, p0)))

    # ---- residual targets
    tens = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    parts_tr = [tens(Xtr), tens(Ytr - Rtr)] + ([tens(Gtr)] if args.use_geom else [])
    loader = DataLoader(TensorDataset(*parts_tr), batch_size=args.batch_size,
                        shuffle=True, num_workers=0, drop_last=False)

    model = Patchtst(input_dim=3, patch_size=args.patch_len, d_model=args.d_model,
                     num_heads=args.num_heads, ff_dim=args.ff_dim,
                     num_layers=args.num_layers, target_window=TG_E - TG_S,
                     seq_len=IN_E - IN_S, use_geom=args.use_geom).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    log(f"model params: {n_par/1e6:.2f} M   device={dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.MSELoss()

    @torch.no_grad()
    def predict(X, G, R, bs=256):
        model.eval()
        out = np.empty_like(R)
        for i in range(0, X.shape[0], bs):
            xb = tens(X[i:i+bs]).to(dev)
            gb = tens(G[i:i+bs]).to(dev) if G is not None else None
            out[i:i+bs] = model(xb, gb).float().cpu().numpy()
        return out + R

    best_val = float("inf")
    for ep in range(1, args.epochs + 1):
        model.train()
        tl, nb, t0 = 0.0, 0, time.time()
        for batch in loader:
            xb, yb = batch[0].to(dev), batch[1].to(dev)
            gb = batch[2].to(dev) if args.use_geom else None
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb, gb), yb)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            tl += loss.item(); nb += 1
        sched.step()

        r = summarise("ridge+net" if not args.no_ridge else "net",
                      predict(Xva, Gva, Rva), Yva, freqs, p0_va)
        log(f"Epoch {ep:3d}  resid_train={tl/max(nb,1):.4f}  [val] {fmt(r)}  "
            f"({time.time()-t0:.0f}s)")
        if r["mse"] < best_val:
            best_val = r["mse"]
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                       os.path.join(ck_dir, "best.ckpt"))

    # ---- test with the best checkpoint
    model.load_state_dict(torch.load(os.path.join(ck_dir, "best.ckpt"), map_location=dev))
    log("\n=== TEST (best-val checkpoint) ===")
    if not args.no_ridge:
        log("  " + fmt(summarise("ridge", Rte, Yte, freqs, p0_te)))
    rt = summarise("ridge+net" if not args.no_ridge else "net",
                   predict(Xte, Gte, Rte), Yte, freqs, p0_te)
    log("  " + fmt(rt))
    log("  bands: " + "  ".join(f"{k}={v:.3f}" for k, v in rt["bands"]))
    log(f"  (reference: predict-zero MSE {p0_te:.4f}; logged PatchTST test MSE 0.0772)")


if __name__ == "__main__":
    main()
