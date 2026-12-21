"""
The FD-PINN given the geometry (model/GeoCNN.py, GeoFDPINN), at one window.

The FD-PINN (freeform_train/FD_PINN/train.py, free head) predicts each structure's spectrum from the
observed window y[0:P] and maps it through the exact operator. Here its correction also sees the
geometry CNN's spectrum for the structure: train.py's out-of-fold spectra for the fitting structures,
so it learns how far the CNN can be trusted on structures the CNN never saw, and the fold CNNs' mean for
validation and test. Everything else is the FD-PINN's: the split, the closed-form linear start from the
window, the loss, the schedule, model selection on the validation MSE of y[P:T] (the untrained model,
which is the linear start, included), and the scores (R^2 on the fixed target, the S(f) error of the
completed trace and of the model's spectrum). sweep.py runs it at every window. From the repo root:

    python freeform_train/GeoCNN/fusion.py --mat dataset/freeform_data_deembed20fs.mat --prefix 200

Writes freeform_train/GeoCNN/results/<file>_p<P>_geo.json and logs/<file>_p<P>_geo.txt.
"""
import copy
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from model.FD_PINN import ForwardOperator, prefix_whitening, ridge_init  # noqa: E402
from model.GeoCNN import GeoFDPINN, to_real  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fd = _load(os.path.join(ROOT, "freeform_train", "FD_PINN", "train.py"), "fd_pinn_train")


def build_parser():
    ap = fd.build_parser()
    ap.description = __doc__
    ap.set_defaults(out_dir=HERE, head="free", mat=os.path.join(ROOT, "dataset", "freeform_data_deembed20fs.mat"))
    ap.add_argument("--pred", default=os.path.join(HERE, "predictions", "freeform_data_deembed20fs_geo_cnn.npz"),
                    help="train.py's spectra (out of fold for the fitting structures)")
    ap.add_argument("--geo_pcs", type=int, default=32,
                    help="feed the CNN spectrum's leading principal components, whitened (0 = all its values)")
    return ap


def geo_features(pred, n_pcs=32):
    """The CNN's spectra as features: (G_tr [N_train, k], G_te [N_test, k], explained) float32, rows as in
    the .mat. The values are standardized on the fitting structures (out of fold) and, with n_pcs > 0,
    projected onto their n_pcs leading principal directions and whitened: a few dense features give the
    network the geometry's information without a near-unique code per structure to memorize."""
    P = np.load(pred) if isinstance(pred, str) else pred
    v = P["valid"]
    g_tr = to_real(P["S_pred_train"][:, :, v].astype(complex)).reshape(len(P["S_pred_train"]), -1)
    g_te = to_real(P["S_pred_test"][:, :, v].astype(complex)).reshape(len(P["S_pred_test"]), -1)
    fit = P["fit_idx"]
    m, s = g_tr[fit].mean(0), g_tr[fit].std(0) + 1e-12
    g_tr, g_te = (g_tr - m) / s, (g_te - m) / s
    explained = 1.0
    if 0 < n_pcs < g_tr.shape[1]:
        ev, V = np.linalg.eigh(g_tr[fit].T @ g_tr[fit] / len(fit))
        ev, V = ev[::-1], V[:, ::-1]
        W = V[:, :n_pcs] / np.sqrt(ev[:n_pcs])
        explained = float(ev[:n_pcs].sum() / ev.sum())
        g_tr, g_te = g_tr @ W, g_te @ W
    return g_tr.astype(np.float32), g_te.astype(np.float32), explained


@torch.no_grad()
def predict(model, X, G, P, t0, t1, device, bs=1000):
    model.eval()
    out = []
    for i in range(0, X.shape[0], bs):
        y, _, _ = model(X[i:i + bs, :, :P].to(device), G[i:i + bs].to(device), t0, t1)
        out.append(y.float().cpu())
    return torch.cat(out)


def evaluate(model, Xte, Gte, spectral, P, T0, T, device):
    """As FD-PINN train.py's evaluate(), with the geometry input."""
    pred = predict(model, Xte, Gte, P, P, T, device)
    out = dict(test=fd.metrics(pred[:, :, T0 - P:], Xte[:, :, T0:T]),
               test_predicted_span=fd.metrics(pred, Xte[:, :, P:T]))
    completed = spectral.recorded(P)
    completed[:, :, P:T] = pred.double().numpy()
    out["s_nmse_completion"] = spectral(completed)
    del completed
    out["s_nmse_model"] = spectral(predict(model, Xte, Gte, P, 0, spectral.n, device).numpy())
    return out


def run(args, data, geo, spectral=None):
    """Train and score at window args.prefix. data from FD-PINN train.py's load_data; geo = (G_tr, G_te)
    from geo_features, rows aligned with data's. Returns the results dict."""
    if args.threads:
        torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    P, T0, T = args.prefix, args.tg_start, args.tg_end
    if not 0 < P <= T0 < T <= data["tr"].shape[-1]:
        raise ValueError(f"need 0 < prefix ({P}) <= tg_start ({T0}) < tg_end ({T}) <= {data['tr'].shape[-1]}")
    tag = args.tag or f"{os.path.splitext(os.path.basename(args.mat))[0]}_p{P}_geo"
    for sub in ("results", "logs"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)
    log_f = open(os.path.join(args.out_dir, "logs", f"{tag}.txt"), "w")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()

    t_start = time.time()
    tr, te = data["tr"], data["te"]
    G_tr, G_te, explained = geo
    if len(G_tr) != len(tr) or len(G_te) != len(te):
        raise ValueError("the geometry features have other rows than the .mat")
    deembed = data["deembed"] if args.deembed_fs is None else args.deembed_fs
    if spectral is None:
        spectral = fd.SpectralError(te, data["t"], deembed, args.input_file, args.max_time, args.taper_ratio)
    perm = np.random.default_rng(args.seed).permutation(tr.shape[0])   # the baselines' split
    n_val = int(args.val_frac * len(perm))
    vi, ti = perm[:n_val], perm[n_val:]
    if args.max_train:
        ti = ti[:args.max_train]
    tr_np = tr[ti][:, :, :T]
    whiten = None if args.no_whiten else prefix_whitening(tr_np[:, :, :P], rel_cut=args.whiten_cut)
    Xtr, Gtr = torch.from_numpy(tr_np).to(device), torch.from_numpy(G_tr[ti]).to(device)
    Xva, Gva = torch.from_numpy(tr[vi][:, :, :T]), torch.from_numpy(G_tr[vi])
    Xte, Gte = torch.from_numpy(te), torch.from_numpy(G_te)
    del tr_np
    log(f"[data] {args.mat}  window y[0:{P}] ({P * (data['t'][1] - data['t'][0]):.1f} fs)  target y[{T0}:{T}]  "
        f"train {tuple(Xtr.shape)}  val {tuple(Xva.shape)}  test {tuple(Xte.shape)}  de-embedded by {deembed:g} fs  "
        f"device {device}")
    log(f"[geometry] the correction also sees {G_tr.shape[1]} features of the CNN's spectrum "
        f"({os.path.basename(str(args.pred))}, out of fold for the fitting structures"
        + (f"; leading principal components, {100 * explained:.1f}% of its variance)" if explained < 1 else ")"))

    op = ForwardOperator(args.input_file, n_points=te.shape[-1], max_time=args.max_time, taper_ratio=args.taper_ratio)
    model = GeoFDPINN(op, G_tr.shape[1], prefix_len=P, hidden=args.hidden, depth=args.depth, dropout=args.dropout,
                      tau_init=args.tau_init, learn_tau=not args.fix_tau, deembed_fs=deembed,
                      in_scale=float(Xtr[:, :, :P].std()), whiten=whiten, linear_skip=not args.no_skip,
                      mlp_cut=args.mlp_cut, head_gain=args.head_gain).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    w_pre = args.prefix_lambda * float((Xtr[:, :, P:T] ** 2).mean()) / float((Xtr[:, :, :P] ** 2).mean())
    log(f"[model] FD-PINN + geometry, free head, hidden={args.hidden} depth={args.depth} params={n_params}  "
        f"loss = MSE[{P}:{T}] + {w_pre:.3g} * MSE[0:{P}]")

    init = linear = None
    if model.skip is not None and model.w_mat is not None and not args.no_ridge_init:
        init = ridge_init(model, Xtr, Xva, 0, T, sel=(P, T))
        log("[ridge start] linear part = closed-form per-channel ridge of y[0:%d] (lambda on y[%d:%d]): " % (T, P, T)
            + ", ".join(f"ch{d['channel']} lambda {d['lam']:g} val {d['val_mse']:.5f}" for d in init))
        linear = evaluate(model, Xte, Gte, spectral, P, T0, T, device)
        log(f"[linear start] test R2 {linear['test']['r2']:.4f} on y[{T0}:{T}]  "
            f"S(f) NMSE completion {linear['s_nmse_completion']:.4f}")

    skip_params = {id(p) for p in model.skip.parameters()} if model.skip is not None else set()
    named = [(n, p) for n, p in model.named_parameters() if id(p) not in skip_params and n != "tau_port"]
    groups = [dict(params=[p for n, p in named if p.ndim >= 2], weight_decay=args.weight_decay),
              dict(params=[p for n, p in named if p.ndim < 2], weight_decay=0.0)]
    lrs = [args.lr, args.lr]
    if model.tau_port is not None:
        groups.append(dict(params=[model.tau_port], weight_decay=0.0)); lrs.append(0.02)
    if model.skip is not None:
        if args.skip_lr > 0 or args.no_ridge_init or model.w_mat is None:
            groups.append(dict(params=list(model.skip.parameters()), weight_decay=0.0))
            lrs.append(args.skip_lr if args.skip_lr > 0 else args.lr)
        else:
            model.skip.requires_grad_(False)
    opt = torch.optim.AdamW(groups, lr=args.lr)
    steps = max(Xtr.shape[0] // args.batch_size, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lrs, epochs=args.epochs, steps_per_epoch=steps,
                                                pct_start=0.1, div_factor=10, final_div_factor=100)
    mse = torch.nn.functional.mse_loss
    val = fd.metrics(predict(model, Xva, Gva, P, P, T, device), Xva[:, :, P:T])
    best, history = (val["mse"], 0, copy.deepcopy(model.state_dict())), []
    history.append(dict(epoch=0, train_mse=None, val_mse=val["mse"], val_r2=val["r2"], tau_port=model.tau_port_fs()))
    log(f"epoch   0  (start)          val {val['mse']:.5f}  R2 {val['r2']:.4f}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        order = torch.randperm(Xtr.shape[0], device=Xtr.device)
        for s in range(steps):
            idx = order[s * args.batch_size:(s + 1) * args.batch_size]
            xb, gb = Xtr[idx], Gtr[idx]
            y_hat, _, _ = model(xb[:, :, :P], gb, 0, T)
            loss_t = mse(y_hat[:, :, P:], xb[:, :, P:T])
            loss = loss_t + w_pre * mse(y_hat[:, :, :P], xb[:, :, :P]) if w_pre else loss_t
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step()
            running += loss_t.item()
        val = fd.metrics(predict(model, Xva, Gva, P, P, T, device), Xva[:, :, P:T])
        tau = model.tau_port_fs()
        history.append(dict(epoch=epoch, train_mse=running / steps, val_mse=val["mse"], val_r2=val["r2"], tau_port=tau))
        log(f"epoch {epoch:3d}  train {running / steps:.5f}  val {val['mse']:.5f}  R2 {val['r2']:.4f}  "
            f"tau {tau:6.2f} fs  lr {sched.get_last_lr()[0]:.1e}  {time.time() - t0:.0f}s")
        if val["mse"] < best[0]:
            best = (val["mse"], epoch, copy.deepcopy(model.state_dict()))

    model.load_state_dict(best[2])
    ev = evaluate(model, Xte, Gte, spectral, P, T0, T, device)
    test = ev["test"]
    s_trunc = spectral(spectral.recorded(P))
    spec = dict(s_nmse_truncation=s_trunc, s_nmse_completion=ev["s_nmse_completion"], s_nmse_model=ev["s_nmse_model"],
                flat_band_thz=spectral.flat_band_thz, n_flat_bins=int(spectral.flat.sum()), wrapped_samples=spectral.k_wrap)
    dt = float(data["t"][1] - data["t"][0])
    res = dict(tag=tag, mat=os.path.basename(args.mat), deembed_fs=deembed, prefix=P, window_fs=P * dt,
               sim_time_fs=P * dt + deembed, target=[T0, T], n_train=int(Xtr.shape[0]), n_val=int(Xva.shape[0]),
               n_test=int(Xte.shape[0]), args=vars(args), n_params=n_params, geo_dim=int(G_tr.shape[1]),
               geo_explained_variance=explained,
               best_epoch=best[1], tau_port_fs=model.tau_port_fs(), test=test,
               test_predicted_span=ev["test_predicted_span"], spectral=spec, ridge_start=init, linear_start=linear,
               history=history, minutes=(time.time() - t_start) / 60)
    with open(os.path.join(args.out_dir, "results", f"{tag}.json"), "w") as f:
        json.dump(res, f, indent=2)
    log(f"[test] target y[{T0}:{T}]: MSE {test['mse']:.5f}  R2 {test['r2']:.4f}  (predict-zero {test['zero_mse']:.4f})  "
        f"block NMSE " + " ".join(f"{b:.3f}" for b in test["block_nmse"]) + f"  best epoch {best[1]}  "
        f"tau {res['tau_port_fs']:.2f} fs")
    log(f"[test] S(f) NMSE over {spec['flat_band_thz'][0]:.0f}-{spec['flat_band_thz'][1]:.0f} THz: truncation {s_trunc:.4f}  "
        f"completion {spec['s_nmse_completion']:.4f}  model spectrum {spec['s_nmse_model']:.4f}")
    log(f"[saved] results/{tag}.json  logs/{tag}.txt  ({res['minutes']:.1f} min)")
    log_f.close()
    return res


def main():
    args = build_parser().parse_args()
    data = fd.load_data(args.mat, args.tg_end)
    run(args, data, geo_features(args.pred, args.geo_pcs))


if __name__ == "__main__":
    main()
