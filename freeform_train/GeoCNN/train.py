"""
Train the geometry -> S(f) CNN (model/GeoCNN.py) on the freeform data, and score it with no simulation.

Inputs are the 64x64 structure images (img_train, img_test in the .mat). Targets are each structure's
spectrum on the operator's in-band bins, recovered from its stored traces by least squares (exact to
float32; the worst reconstruction error is logged), in the frame de-embedded by --frame_fs (20 fs).
The split is the one every freeform baseline uses: a seed-42 permutation of the 50 000 training
structures, 5 000 for validation and 45 000 for fitting, and the usual 10 000 test structures.

What the CNNs see, and what the fusions get:
* The CNNs never see the validation set. They stop early on --cnn_stop (2 500) fitting structures that
  none of them trains on, and the validation set is left to tune the fusions, as the baselines tune on it.
* The other fitting structures are cut into --folds parts (3), and one CNN is trained per part on the
  others, so each of them gets the prediction of a CNN that never trained on it (out of fold).
* Every other structure (the early-stopping slice, validation and test) gets the prediction of one of
  the fold CNNs, drawn at random per structure. The fusions' geometry input is therefore one CNN's
  prediction for a structure it never trained on, alike in training, validation and test. The mean of
  the CNNs is scored too, for reference only.
* --train_seed (default --seed) sets the folds, the early-stopping slice, the draws and the training
  randomness. The split always comes from --seed.

Scores on the test set, with no recorded sample (one CNN per structure, and the mean of the CNNs):
* S(f) NMSE over the untapered band, as utils/window_sweep.py and the FD-PINN measure it (also through
  the whole operator trace and the FD-PINN's SpectralError, as a check);
* R^2 = 1 - MSE / MSE(predict zero) of the operator trace on the fixed target y[tg_start:tg_end], and
  the NMSE of each 200-sample block.

From the repo root:
    python freeform_train/GeoCNN/train.py                       # the 20 fs file, training seed 42
    python freeform_train/GeoCNN/train.py --train_seed 43       # another training seed
    python freeform_train/GeoCNN/sweep.py                       # with every window (needs this first)

Writes freeform_train/GeoCNN/results/<tag>.json, logs/<tag>.txt, checkpoints/<tag>_fold<k>.pt and
predictions/<tag>.npz (spectra for sweep.py), with <tag> = <file>_geo_cnn_s<training seed>. Every output
stores the arguments and structures it was made with. A fold saved with the same ones is reused, so a job
stopped by its time limit carries on when submitted again; one saved with other ones stops the run
(--rerun trains it again).
"""
import argparse
import copy
import importlib.util
import json
import os
import sys
import time

import numpy as np
import scipy.io as sio
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from model.GeoCNN import (SCALE, GeoCNN, array_hash, frame_factor, predict, random_symmetry,  # noqa: E402
                          real_matrix, spectra_from_traces, to_complex, to_real, valid_bins)
from model.operators import KINDS, build_operator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# arguments that change what a fold or the predictions file holds: stored in every output, checked on reuse
META_KEYS = ("operator", "band_rel", "frame_fs", "seed", "val_frac", "max_train", "folds", "cnn_stop", "width", "blocks", "hidden",
             "dropout", "aug", "epochs", "batch_size", "lr", "weight_decay", "no_tta", "max_time", "taper_ratio")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fd = _load(os.path.join(ROOT, "freeform_train", "FD_PINN", "train.py"), "fd_pinn_train")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat", default=os.path.join(ROOT, "dataset", "freeform_data_deembed20fs.mat"))
    ap.add_argument("--frame_fs", type=float, default=20.0,
                    help="predict S(f) exp(+i 2 pi f tau0) with this port delay tau0 removed, fs")
    ap.add_argument("--operator", choices=KINDS, default="generator",
                    help="spectrum-to-trace operator: the generator's (exact), or built from the data "
                         "(model/operators.py: excitation or dft)")
    ap.add_argument("--band_rel", type=float, default=1e-6,
                    help="estimated operators: keep the bins where the traces' mean power is above this x its peak")
    ap.add_argument("--tg_start", type=int, default=400, help="start of the fixed R^2 target")
    ap.add_argument("--tg_end", type=int, default=1200, help="end of the fixed R^2 target")
    ap.add_argument("--train_seed", type=int, default=None,
                    help="seed of the folds, the early-stopping slice, the CNN draws and the training "
                         "(default: --seed); the split always comes from --seed")
    ap.add_argument("--folds", type=int, default=3, help="cross-fitting folds of the fitting structures (at least 2)")
    ap.add_argument("--cnn_stop", type=int, default=2500,
                    help="fitting structures the CNNs stop early on; none of the CNNs trains on them")
    ap.add_argument("--fold", default="all",
                    help="train only these folds (comma list, e.g. 0,1); predictions are assembled once all are saved")
    ap.add_argument("--rerun", action="store_true", help="train again where a fold is saved")
    ap.add_argument("--width", type=int, default=32, help="channels of the first stage (then x2, x4, x8)")
    ap.add_argument("--blocks", type=int, default=2, help="residual blocks per stage")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--aug", choices=["c2", "c2t", "none"], default="c2",
                    help="c2: random circular shifts and 180 degree rotations (exact symmetries); "
                         "c2t: also transposes with xx and yy swapped (assumes xy = yx); none: no augmentation")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42, help="seed of the split (the baselines' is 42)")
    ap.add_argument("--max_train", type=int, default=0, help="use only this many fitting structures (quick tests)")
    ap.add_argument("--no_tta", action="store_true", help="predict without averaging over symmetric views")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out_dir", default=HERE)
    ap.add_argument("--input_file", default=os.path.join(ROOT, "dataset", "input_fs.txt"))
    ap.add_argument("--max_time", type=float, default=200.0, help="as make_freeform_dataset.py")
    ap.add_argument("--taper_ratio", type=float, default=0.2, help="as make_freeform_dataset.py")
    return ap


def load_data(mat):
    """Whole traces (x10 units), images (uint8 0/1), time axis and shift of a freeform .mat."""
    d = sio.loadmat(mat, variable_names=["train", "test", "img_train", "img_test", "t", "deembed_fs"])
    if "img_train" not in d:
        raise KeyError(f"{mat} has no images: rebuild it with make_freeform_dataset.py (images are on by default)")
    tr = np.asarray(d.pop("train"), dtype=np.float32)
    tr *= np.float32(SCALE)
    te = np.asarray(d.pop("test"), dtype=np.float32)
    te *= np.float32(SCALE)
    img_tr = (np.asarray(d.pop("img_train")) > 0.5).astype(np.uint8)
    img_te = (np.asarray(d.pop("img_test")) > 0.5).astype(np.uint8)
    t = np.asarray(d["t"], dtype=np.float64).ravel()
    deembed = float(np.ravel(d["deembed_fs"])[0]) if "deembed_fs" in d else 0.0
    return dict(mat=mat, tr=tr, te=te, img_tr=img_tr, img_te=img_te, t=t, deembed=deembed)


def split(n, val_frac, seed):
    """The split of utils/prefix_sweep_ols.py, window_sweep.py and the FD-PINN: (validation, fitting)."""
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(val_frac * n)
    return perm[:n_val], perm[n_val:]


def folds_of(n, k, seed):
    """Fold of each of n structures, balanced and fixed by the seed."""
    f = np.empty(n, dtype=int)
    f[np.random.default_rng(seed + 1).permutation(n)] = np.arange(n) % k
    return f


def trace_metrics(pred, Y, block=200):
    """pred, Y [N, C, T] numpy on the same window: the scores of FD-PINN train.py's metrics()."""
    err = (pred - Y) ** 2
    mse, zero = float(err.mean()), float((Y ** 2).mean())
    blocks = [float(err[:, :, b:b + block].mean() / (Y[:, :, b:b + block] ** 2).mean())
              for b in range(0, Y.shape[2], block)]
    return dict(mse=mse, zero_mse=zero, r2=1.0 - mse / zero, block_nmse=blocks,
                channel_mse=[float(err[:, c].mean()) for c in range(Y.shape[1])])


def traces(S, M, valid, t0=0, t1=None, chunk=2000):
    """Operator traces [N, C, t1-t0] (x10 units) of spectra S [N, C, F] complex."""
    s = to_real(S[:, :, valid])
    Mw = M[t0:t1]
    N, C = s.shape[:2]
    return np.concatenate([(s[i:i + chunk].reshape(-1, s.shape[-1]) @ Mw.T).reshape(-1, C, Mw.shape[0])
                           for i in range(0, N, chunk)])


def s_nmse(S, S_true, sel):
    """NMSE of spectra over the bins sel, summed over structures and channels."""
    return float((np.abs(S[:, :, sel] - S_true[:, :, sel]) ** 2).sum() / (np.abs(S_true[:, :, sel]) ** 2).sum())


def meta_of(args, data, valid, ts, vi, ti, stop, pool, fo):
    """What a fold or the predictions file depends on: the key arguments and the structures in each role."""
    meta = {k: getattr(args, k) for k in META_KEYS}
    meta.update(mat=os.path.basename(args.mat), deembed_fs=data["deembed"], train_seed=ts,
                n_valid_bins=int(valid.sum()), val_hash=array_hash(vi), fit_hash=array_hash(ti),
                stop_hash=array_hash(stop), fold_hash=array_hash(np.stack([pool, fo])))
    return meta


# keys added after the first outputs were made, with the value those outputs implicitly had
LEGACY = dict(operator="generator", band_rel=1e-6)


def legacy_equal(k, saved, current):
    """An output made before key k existed counts as made with k's original value."""
    return k not in saved and (current.get(k) == LEGACY.get(k, object()) or
                               (k == "band_hash" and current.get("operator") == "generator"))


def check_meta(saved, current, what):
    """Stop if an output was made with other arguments or structures than the current run's."""
    diff = {k: (saved.get(k), current.get(k)) for k in sorted(set(saved) | set(current))
            if saved.get(k) != current.get(k) and not legacy_equal(k, saved, current)}
    if diff:
        raise RuntimeError(f"{what} was made with other arguments (saved, now): {diff}. Delete it, or pass --rerun "
                           "to make it again.")


def train_cnn(args, Xtr, Ytr, Xst, Yst, mask, device, log, label, seed):
    """One CNN on images Xtr [N, H, W] (uint8, on device) and targets Ytr [N, C, F, 2], stopped early on the
    loss over (Xst, Yst). Returns the model at its best epoch, that epoch and the history."""
    torch.manual_seed(seed)
    C, F = Ytr.shape[1], Ytr.shape[2]
    model = GeoCNN(n_channels=C, n_bins=F, width=args.width, blocks=args.blocks, hidden=args.hidden,
                   dropout=args.dropout).to(device)
    flat = Ytr.reshape(len(Ytr), -1)
    std = flat.std(0)
    model.set_target_stats(flat.mean(0), torch.where(std > 0, std, torch.ones_like(std)))

    def loss_fn(pred, y):                      # mean |S - S_true|^2 per bin and channel, valid bins
        return 2.0 * ((pred - y)[:, :, mask] ** 2).mean()

    @torch.no_grad()
    def stop_loss():
        model.eval()
        tot = 0.0
        for i in range(0, len(Xst), 1000):
            xb = Xst[i:i + 1000].float().unsqueeze(1)
            tot += float(loss_fn(model(xb), Yst[i:i + 1000])) * len(xb)
        return tot / len(Xst)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = max(len(Xtr) // args.batch_size, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps,
                                                pct_start=0.1, div_factor=10, final_div_factor=100)
    gen = torch.Generator(device=device).manual_seed(seed)
    s_power = float((Yst[:, :, mask] ** 2).sum(-1).mean())  # mean |S|^2 on the early-stopping slice, for NMSE
    v = stop_loss()
    best = (v, 0, copy.deepcopy(model.state_dict()))
    history = [dict(epoch=0, train=None, stop=v, stop_nmse=v / s_power)]
    log(f"[{label}] epoch   0  (mean spectrum)  early-stopping |dS|^2 {v:.5f}  NMSE {v / s_power:.4f}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        order = torch.randperm(len(Xtr), device=device, generator=gen)
        for s in range(steps):
            idx = order[s * args.batch_size:(s + 1) * args.batch_size]
            xb, yb = Xtr[idx].float().unsqueeze(1), Ytr[idx]
            if args.aug != "none":
                xb, yb = random_symmetry(xb, yb, transpose=args.aug == "c2t", generator=gen)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            running += loss.item()
        v = stop_loss()
        history.append(dict(epoch=epoch, train=running / steps, stop=v, stop_nmse=v / s_power))
        log(f"[{label}] epoch {epoch:3d}  train {running / steps:.5f}  early-stopping {v:.5f}  NMSE {v / s_power:.4f}  "
            f"lr {sched.get_last_lr()[0]:.1e}  {time.time() - t0:.0f}s")
        if v < best[0]:
            best = (v, epoch, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model, best[1], history


def run(args, data):
    if args.threads:
        torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    T0, T, K = args.tg_start, args.tg_end, args.folds
    ts = args.seed if args.train_seed is None else args.train_seed
    if K < 2:
        raise ValueError("--folds must be at least 2: the fusions need spectra from CNNs that never saw the structure")
    if args.cnn_stop < 1:
        raise ValueError("--cnn_stop must be at least 1: the CNNs stop early on those structures")
    op_tag = "" if args.operator == "generator" else f"_{args.operator}"
    tag = args.tag or f"{os.path.splitext(os.path.basename(args.mat))[0]}_geo_cnn{op_tag}_s{ts}"
    for sub in ("results", "logs", "checkpoints", "predictions"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)
    log_f = open(os.path.join(args.out_dir, "logs", f"{tag}.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()

    t_start = time.time()
    tr, te, deembed = data["tr"], data["te"], data["deembed"]
    n_pts = te.shape[-1]
    dt = float(data["t"][1] - data["t"][0])
    A, f_bins, band_k = build_operator(args.operator, data["t"], args.input_file, traces=tr, band_rel=args.band_rel,
                                       max_time=args.max_time, taper_ratio=args.taper_ratio)
    valid = valid_bins(A)
    M = real_matrix(A, valid=valid)
    F, C = len(f_bins), tr.shape[1]

    # targets: least-squares spectra of the stored traces, in the model's frame
    s_tr, err_tr = spectra_from_traces(tr, M)
    s_te, err_te = spectra_from_traces(te, M)
    rot = frame_factor(f_bins[valid], deembed, args.frame_fs)
    S_tr = np.zeros((len(tr), C, F), complex)
    S_te = np.zeros((len(te), C, F), complex)
    S_tr[:, :, valid] = to_complex(s_tr) * rot
    S_te[:, :, valid] = to_complex(s_te) * rot
    del s_tr, s_te
    log(f"[data] {args.mat}: train {tr.shape}  test {te.shape}  images {data['img_tr'].shape[1:]}  "
        f"de-embedded by {deembed:g} fs; spectra on {int(valid.sum())} of {F} bins "
        f"({f_bins[valid].min():.1f}-{f_bins[valid].max():.1f} THz) reproduce the traces to "
        f"{max(err_tr, err_te):.1e} (worst relative error); operator: {args.operator}; model frame: de-embedded by "
        f"{args.frame_fs:g} fs; device {device}")

    # roles: validation (never seen by the CNNs), early-stopping slice, folds of the rest, one CNN drawn per structure
    vi, ti = split(len(tr), args.val_frac, args.seed)
    if args.max_train:
        ti = ti[:args.max_train]
    order = np.random.default_rng(ts + 3).permutation(len(ti))
    stop, pool = ti[order[:args.cnn_stop]], ti[order[args.cnn_stop:]]
    fo = folds_of(len(pool), K, ts)
    draw = np.random.default_rng(ts + 5)
    pick = dict(stop=draw.integers(0, K, len(stop)), val=draw.integers(0, K, len(vi)), test=draw.integers(0, K, len(te)))
    meta = meta_of(args, data, valid, ts, vi, ti, stop, pool, fo)
    meta["band_hash"] = array_hash(band_k)
    todo = list(range(K)) if args.fold == "all" else sorted({int(k) for k in args.fold.split(",")})
    tgt = lambda S: torch.as_tensor(np.stack([S.real, S.imag], -1), dtype=torch.float32)
    mask = torch.as_tensor(valid, device=device)
    fold_path = lambda k: os.path.join(args.out_dir, "predictions", f"{tag}_fold{k}.npz")
    Xst = torch.as_tensor(data["img_tr"][stop], dtype=torch.uint8).to(device)
    Yst = tgt(S_tr[stop]).to(device)
    tta = not args.no_tta
    log(f"[model] GeoCNN width {args.width} (x1, x2, x4, x8), {args.blocks} blocks per stage, hidden {args.hidden}, "
        f"dropout {args.dropout}; augmentation {args.aug}; {K} cross-fitted CNNs on {len(pool)} fitting structures, "
        f"stopping early on {len(stop)} others; validation {len(vi)} (never seen by the CNNs), test {len(te)}; "
        f"training seed {ts}")
    for k in todo:
        path = fold_path(k)
        if os.path.exists(path) and not args.rerun:
            check_meta(json.loads(str(np.load(path)["meta"])), meta, os.path.relpath(path, ROOT))
            log(f"[fold {k}] saved already with the same arguments; reused")
            continue
        tk, hk = pool[fo != k], pool[fo == k]
        log(f"[fold {k}] CNN on {len(tk)} fitting structures; it predicts the other {len(hk)} (out of fold)")
        t0 = time.time()
        Xk = torch.as_tensor(data["img_tr"][tk], dtype=torch.uint8).to(device)
        Yk = tgt(S_tr[tk]).to(device)
        model, best_epoch, history = train_cnn(args, Xk, Yk, Xst, Yst, mask, device, log, f"fold {k}", 1000 * ts + k)
        del Xk, Yk
        preds = {}
        for name, imgs in (("hold", data["img_tr"][hk]), ("stop", data["img_tr"][stop]),
                           ("val", data["img_tr"][vi]), ("test", data["img_te"])):
            Pk = predict(model, imgs, device, tta=tta)
            Pk[:, :, ~valid] = 0.0
            preds[name] = Pk.astype(np.complex64)
        n_hold, n_val = s_nmse(preds["hold"], S_tr[hk], valid), s_nmse(preds["val"], S_tr[vi], valid)
        torch.save(dict(state_dict=model.state_dict(), args=vars(args), fold=k, valid=valid, f_bins=f_bins,
                        frame_fs=args.frame_fs, meta=meta),
                   os.path.join(args.out_dir, "checkpoints", f"{tag}_fold{k}.pt"))
        np.savez(path, hold=hk, P_hold=preds["hold"], P_stop=preds["stop"], P_val=preds["val"], P_test=preds["test"],
                 best_epoch=best_epoch, hold_nmse=n_hold, val_nmse=n_val, history=json.dumps(history),
                 n_params=sum(p.numel() for p in model.parameters()), meta=json.dumps(meta))
        log(f"[fold {k}] best epoch {best_epoch}: S(f) NMSE {n_hold:.4f} on its {len(hk)} held-out structures, "
            f"{n_val:.4f} on validation (valid bins{', symmetric views' if tta else ''}; "
            f"{(time.time() - t0) / 60:.1f} min)")
        del model
    missing = [k for k in range(K) if not os.path.exists(fold_path(k))]
    if missing:
        log(f"[folds] still to train: {missing}; run again to train them and assemble the predictions")
        log_f.close()
        return None

    # assemble: every structure gets the prediction of one CNN that never trained on it
    P_tr = np.zeros_like(S_tr)
    seen = np.zeros(len(S_tr), dtype=int)
    per, folds_info = dict(stop=[], val=[], test=[]), []
    for k in range(K):
        z = np.load(fold_path(k))
        check_meta(json.loads(str(z["meta"])), meta, os.path.relpath(fold_path(k), ROOT))
        P_tr[z["hold"]] = z["P_hold"]
        seen[z["hold"]] += 1
        for name in per:
            per[name].append(z[f"P_{name}"])
        folds_info.append(dict(fold=k, best_epoch=int(z["best_epoch"]), hold_nmse=float(z["hold_nmse"]),
                               val_nmse=float(z["val_nmse"]), n_hold=int(len(z["hold"])), n_params=int(z["n_params"])))
    if not (np.all(seen[pool] == 1) and seen.sum() == len(pool)):
        raise RuntimeError(f"the saved folds do not cover the fitting structures once each: delete "
                           f"predictions/{tag}_fold*.npz and run again")
    single = {n: np.stack(v)[pick[n], np.arange(len(pick[n]))].astype(complex) for n, v in per.items()}
    mean = {n: np.stack(v).astype(complex).mean(0) for n, v in per.items() if n != "stop"}
    P_tr[stop], P_tr[vi] = single["stop"], single["val"]
    P_te = single["test"]

    # scores in the file's own frame
    back = np.ones(F, complex)
    back[valid] = 1.0 / rot
    Sf_te = S_te * back
    spectral = fd.SpectralError(te, data["t"], deembed, args.input_file, args.max_time, args.taper_ratio)
    rfft_f = np.fft.rfftfreq(n_pts, d=dt * 1e-15) / 1e12
    flat_bins = np.isin(np.round(f_bins, 6), np.round(rfft_f[spectral.flat], 6))
    assert flat_bins.sum() == spectral.flat.sum(), "the untapered band is not on the operator's bins"

    def scores(P):
        Pf = P * back
        full = traces(Pf, M, valid)
        return dict(s_nmse_flat=s_nmse(Pf, Sf_te, flat_bins), s_nmse_model=spectral(full),
                    s_nmse_flat_per_channel=[s_nmse(Pf[:, c:c + 1], Sf_te[:, c:c + 1], flat_bins) for c in range(C)],
                    target=trace_metrics(full[:, :, T0:T], te[:, :, T0:T].astype(np.float64)))

    test_single, test_mean = scores(P_te), scores(mean["test"])
    val_single, val_mean = s_nmse(single["val"], S_tr[vi], valid), s_nmse(mean["val"], S_tr[vi], valid)
    fit_nmse = s_nmse(P_tr[ti], S_tr[ti], valid)

    R = to_real((S_tr[ti] - P_tr[ti])[:, :, valid]).reshape(len(ti), -1)
    res_bias = R.mean(0)
    res_cov = (R - res_bias).T @ (R - res_bias) / (len(R) - 1)
    s_fit = to_real(S_tr[ti][:, :, valid]).reshape(len(ti), -1)
    np.savez(os.path.join(args.out_dir, "predictions", f"{tag}.npz"),
             S_pred_train=P_tr.astype(np.complex64), S_true_train=S_tr.astype(np.complex64),
             S_pred_test=P_te.astype(np.complex64), S_true_test=S_te.astype(np.complex64),
             S_pred_val_mean=mean["val"].astype(np.complex64), S_pred_test_mean=mean["test"].astype(np.complex64),
             fit_idx=ti, val_idx=vi, stop_idx=stop, pool_idx=pool, fold=fo, f_bins=f_bins, valid=valid,
             frame_fs=args.frame_fs, folds=K, train_seed=ts, res_bias=res_bias, res_cov=res_cov,
             pop_mean=s_fit.mean(0), pop_cov=np.cov(s_fit, rowvar=False),
             img_test_hash=array_hash(data["img_te"]), img_val_hash=array_hash(data["img_tr"][vi]),
             mat=os.path.basename(args.mat), deembed_fs=deembed, tag=tag, operator=args.operator, band_k=band_k,
             meta=json.dumps(meta))
    res = dict(tag=tag, mat=os.path.basename(args.mat), deembed_fs=deembed, frame_fs=args.frame_fs, train_seed=ts,
               target=[T0, T], target_fs=[T0 * dt, T * dt], n_fit=len(ti), n_cnn_pool=len(pool), n_cnn_stop=len(stop),
               n_val=len(vi), n_test=len(te), folds=folds_info, args=vars(args), meta=meta,
               fitting=dict(s_nmse_valid_bins=fit_nmse), val=dict(single=val_single, mean=val_mean, tta=tta),
               test=dict(single=test_single, mean=test_mean, flat_band_thz=spectral.flat_band_thz),
               recovery_worst_rel_error=max(err_tr, err_te), n_valid_bins=int(valid.sum()),
               minutes_last_run=(time.time() - t_start) / 60)
    with open(os.path.join(args.out_dir, "results", f"{tag}.json"), "w") as f:
        json.dump(res, f, indent=2)
    band = spectral.flat_band_thz
    basis = "" if args.operator == "generator" else f" ({args.operator} operator's basis)"
    log(f"[cnn] S(f) NMSE over the valid bins{basis}, each structure predicted by a CNN that never trained on it: fitting "
        f"{fit_nmse:.4f}; validation {val_single:.4f} with one CNN each (the fusions' input), {val_mean:.4f} with the "
        f"mean of the {K}" + (" (symmetric views)" if tta else ""))
    direct = "" if args.operator == "dft" else (
        f" (directly on the bins: {test_single['s_nmse_flat']:.4f}; per channel xx/xy/yy "
        + " / ".join(f"{v:.4f}" for v in test_single["s_nmse_flat_per_channel"]) + ")")
    log(f"[test] no simulation, one CNN per structure: S(f) NMSE over {band[0]:.0f}-{band[1]:.0f} THz "
        f"{test_single['s_nmse_model']:.4f}, through the operator trace{direct}")
    log(f"[test] no simulation, one CNN per structure: target y[{T0}:{T}] R2 {test_single['target']['r2']:.4f}  "
        "block NMSE " + " ".join(f"{b:.3f}" for b in test_single["target"]["block_nmse"]))
    log(f"[test] for reference, the mean of the {K} CNNs: S(f) NMSE {test_mean['s_nmse_model']:.4f}, "
        f"target R2 {test_mean['target']['r2']:.4f}")
    log(f"[saved] results/{tag}.json  logs/{tag}.txt  checkpoints/{tag}_fold*.pt  predictions/{tag}.npz")
    log_f.close()
    return res


def main():
    args = build_parser().parse_args()
    t0 = time.time()
    data = load_data(args.mat)
    print(f"[load] {args.mat} in {time.time() - t0:.0f}s", flush=True)
    run(args, data)


if __name__ == "__main__":
    main()
