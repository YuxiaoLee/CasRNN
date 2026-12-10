"""
Train and test the frequency-domain PINN (model/FD_PINN.py) on the freeform data.

The input is the observation window y[0:P] of all three channels (P = --prefix). The model
predicts the rest through the exact forward operator and is trained on y[P:tg_end]. Scores
follow the existing baselines:

* R^2 = 1 - MSE / MSE(predict zero) on the fixed target y[tg_start:tg_end] (x10 units, 3
  channels), as in REPORT.md section 6.2 (P = tg_start = 400) and utils/window_sweep.py;
* S(f) error exactly as utils/window_sweep.py measures it: NMSE of the spectrum recovered by
  FFT over the untapered band, after plain truncation and after completing the recorded trace
  with the model's prediction of y[P:tg_end] (the ridge completion fills the same span); also
  the error of the model's own spectrum, which uses no recorded sample.

The 45 000 / 5 000 train/validation split (seed 42) is the one the ridge baselines use, and
the test set is the usual 10 000 traces. A de-embedded .mat carries its shift, read
automatically.

From the repo root:
    python freeform_train/FD_PINN/train.py                                    # reference set, P = 400
    python freeform_train/FD_PINN/train.py --mat dataset/freeform_data_deembed20fs.mat --prefix 200
    python freeform_train/FD_PINN/train.py --head free                        # no-pole ablation
    python freeform_train/FD_PINN/sweep.py                                    # every window of the sweep

Writes freeform_train/FD_PINN/results/<tag>.json, logs/<tag>.txt and checkpoints/<tag>.pt.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import scipy.io as sio
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from model.FD_PINN import FDPINN, ForwardOperator, prefix_whitening, ridge_init  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = 10.0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat", default=os.path.join(ROOT, "dataset", "freeform_data.mat"))
    ap.add_argument("--deembed_fs", type=float, default=None,
                    help="shift the .mat was de-embedded by (default: read from the .mat, else 0)")
    ap.add_argument("--prefix", type=int, default=400, help="observation window y[0:P], samples")
    ap.add_argument("--tg_start", type=int, default=400, help="start of the fixed R^2 target (>= prefix)")
    ap.add_argument("--tg_end", type=int, default=1200, help="end of the target and of the completion")
    ap.add_argument("--head", choices=["poles", "free"], default="poles")
    ap.add_argument("--n_poles", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--tau_init", type=float, default=20.0,
                    help="port delay to start from, fs (pole fits to the true spectra give ~19.5)")
    ap.add_argument("--fix_tau", action="store_true")
    ap.add_argument("--prefix_lambda", type=float, default=0.1,
                    help="weight of the loss on re-creating the input y[0:prefix] from the same S, "
                         "relative to the target (each term is divided by its window's mean power)")
    ap.add_argument("--whiten_cut", type=float, default=0.0,
                    help="keep prefix directions with variance above this x the largest (per channel; 0 = all)")
    ap.add_argument("--mlp_cut", type=float, default=1e-8,
                    help="the MLP sees only whitened directions with variance above this x the largest")
    ap.add_argument("--head_gain", type=float, default=0.02,
                    help="scale of the features entering the output heads (keeps early updates small)")
    ap.add_argument("--pole_gain", type=float, default=None,
                    help="the same for pole positions and widths (default: head_gain)")
    ap.add_argument("--no_whiten", action="store_true", help="feed raw prefixes (ablation)")
    ap.add_argument("--no_skip", action="store_true", help="drop the linear part (ablation)")
    ap.add_argument("--no_ridge_init", action="store_true",
                    help="start the linear part at zero instead of the closed-form ridge solution")
    ap.add_argument("--skip_lr", type=float, default=0.0,
                    help="learning rate of the linear part (0 = keep the ridge solution fixed)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_train", type=int, default=0, help="use only this many training traces (quick tests)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out_dir", default=HERE)
    ap.add_argument("--no_ckpt", action="store_true", help="do not save the checkpoint")
    ap.add_argument("--input_file", default=os.path.join(ROOT, "dataset", "input_fs.txt"))
    ap.add_argument("--max_time", type=float, default=200.0, help="as make_freeform_dataset.py")
    ap.add_argument("--taper_ratio", type=float, default=0.2, help="as make_freeform_dataset.py")
    return ap


def load_data(mat, t_end):
    """Training traces up to t_end and whole test traces, x10 units, plus the time axis and the shift."""
    d = sio.loadmat(mat, variable_names=["train", "test", "t", "deembed_fs"])
    tr = np.ascontiguousarray(np.asarray(d["train"], dtype=np.float32)[:, :, :t_end]) * np.float32(SCALE)
    te = np.ascontiguousarray(np.asarray(d["test"], dtype=np.float32)) * np.float32(SCALE)
    t = np.asarray(d["t"], dtype=np.float64).ravel()
    deembed = float(np.ravel(d["deembed_fs"])[0]) if "deembed_fs" in d else 0.0
    return dict(mat=mat, tr=tr, te=te, t=t, deembed=deembed)


class SpectralError:
    """S(f) error exactly as utils/window_sweep.py measures it. Each trace's FFT is S(f) X(f), so the
    error of the FFT over the untapered band, each bin divided by the pulse spectrum X(f), counts
    every frequency as it counts in S(f); NMSE is summed over traces and channels. The first
    deembed_fs of the original trace wraps to the end of a de-embedded trace; a simulation that
    reached the window has recorded it, so it is kept as recorded history."""

    def __init__(self, te, t, deembed_fs, input_file, max_time=200.0, taper_ratio=0.2):
        from dataset_process.make_freeform_dataset import read_time_data, cosine_taper_band
        n, dt = te.shape[-1], float(t[1] - t[0])
        t_in, x_in = read_time_data(input_file, max_time=max_time)
        t_grid = np.linspace(t_in[0], t_in[-1], n)
        assert np.allclose(t_grid, t), "the pulse grid differs from the dataset's time axis"
        X = np.fft.rfft(np.interp(t_grid, t_in, x_in))
        f_thz = np.fft.rfftfreq(n, d=dt * 1e-15) / 1e12
        f61 = 3e8 / (np.linspace(600.0, 1200.0, 61) * 1e-9) / 1e12
        self.flat = cosine_taper_band(f_thz, f61.min(), f61.max(), taper_ratio=taper_ratio) >= 1.0 - 1e-12
        self.flat_band_thz = [float(f_thz[self.flat].min()), float(f_thz[self.flat].max())]
        self.w = 1.0 / np.abs(X[self.flat]) ** 2
        self.te = te.astype(np.float64)
        self.Ftrue = np.fft.rfft(self.te, axis=-1)[:, :, self.flat]
        self.den = float((np.abs(self.Ftrue) ** 2 * self.w).sum())
        self.n = n
        self.k_wrap = int(round(deembed_fs / dt)) if deembed_fs else 0

    def __call__(self, traces, chunk=2000):
        num = 0.0
        for i in range(0, traces.shape[0], chunk):
            F = np.fft.rfft(np.asarray(traces[i:i + chunk], dtype=np.float64), axis=-1)[:, :, self.flat]
            num += float((np.abs(F - self.Ftrue[i:i + chunk]) ** 2 * self.w).sum())
        return num / self.den

    def recorded(self, p):
        """Test traces as recorded by a simulation stopped at window p: zero elsewhere."""
        seen = np.zeros(self.n, dtype=bool)
        seen[:p] = True
        if self.k_wrap:
            seen[self.n - self.k_wrap:] = True
        return self.te * seen


@torch.no_grad()
def predict(model, X, P, t0, t1, device, bs=1000):
    model.eval()
    out = []
    for i in range(0, X.shape[0], bs):
        xb = X[i:i + bs, :, :P].to(device)
        y, _, _ = model(xb, t0, t1)
        out.append(y.float().cpu())
    return torch.cat(out)


def metrics(pred, Y, block=200):
    """pred, Y [N, C, T] tensors on the same window."""
    err = (pred - Y) ** 2
    mse, zero = float(err.mean()), float((Y ** 2).mean())
    blocks = [float(err[:, :, b:b + block].mean() / (Y[:, :, b:b + block] ** 2).mean())
              for b in range(0, Y.shape[2], block)]
    return dict(mse=mse, zero_mse=zero, r2=1.0 - mse / zero, block_nmse=blocks,
                channel_mse=[float(err[:, c].mean()) for c in range(Y.shape[1])])


def evaluate(model, Xte, spectral, P, T0, T, device):
    """Test scores: R^2 and MSE on the fixed target y[T0:T] and on everything predicted, y[P:T];
    S(f) error of the recorded trace completed with the prediction up to T, and of the model's own
    spectrum (its whole trace, which uses no recorded sample)."""
    pred = predict(model, Xte, P, P, T, device)                       # y[P:T]
    out = dict(test=metrics(pred[:, :, T0 - P:], Xte[:, :, T0:T]),  # fixed target
               test_predicted_span=metrics(pred, Xte[:, :, P:T]))
    completed = spectral.recorded(P)
    completed[:, :, P:T] = pred.double().numpy()
    out["s_nmse_completion"] = spectral(completed)
    del completed
    out["s_nmse_model"] = spectral(predict(model, Xte, P, 0, spectral.n, device).numpy())
    return out


@torch.no_grad()
def pole_stats(model, X, P, device, bs=1000):
    if model.head_type != "poles":
        return None
    fk, gk = [], []
    for i in range(0, X.shape[0], bs):
        h = model.encode(X[i:i + bs, :, :P].to(device))
        f_, g_ = model.poles(h)
        fk.append(f_.cpu()); gk.append(g_.cpu())
    fk, gk = torch.cat(fk), torch.cat(gk)
    q = fk / (2 * gk)
    pct = lambda z: [float(v) for v in torch.quantile(z.flatten(), torch.tensor([0.1, 0.5, 0.9]))]
    return dict(f_thz_p10_p50_p90=pct(fk), hwhm_thz_p10_p50_p90=pct(gk), Q_p10_p50_p90=pct(q))


def run(args, data, spectral=None):
    """Train one model on data (from load_data) and score it; returns the results dict.
    spectral: a SpectralError for data's test set, to share between runs (built if None)."""
    if args.threads:
        torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    P, T0, T = args.prefix, args.tg_start, args.tg_end
    if not 0 < P <= T0 < T <= data["tr"].shape[-1]:
        raise ValueError(f"need 0 < prefix ({P}) <= tg_start ({T0}) < tg_end ({T}) <= {data['tr'].shape[-1]}")
    tag = args.tag or f"{os.path.splitext(os.path.basename(args.mat))[0]}_{args.head}"
    for sub in ("results", "logs") + (() if args.no_ckpt else ("checkpoints",)):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)
    log_f = open(os.path.join(args.out_dir, "logs", f"{tag}.txt"), "w")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()

    t_start = time.time()
    tr, te = data["tr"], data["te"]
    deembed = data["deembed"] if args.deembed_fs is None else args.deembed_fs
    if spectral is None:
        spectral = SpectralError(te, data["t"], deembed, args.input_file, args.max_time, args.taper_ratio)
    rng = np.random.default_rng(args.seed)          # same split as utils/prefix_sweep_ols.py
    perm = rng.permutation(tr.shape[0])
    n_val = int(args.val_frac * len(perm))
    vi, ti = perm[:n_val], perm[n_val:]
    if args.max_train:
        ti = ti[:args.max_train]
    tr_np = tr[ti][:, :, :T]
    whiten = None if args.no_whiten else prefix_whitening(tr_np[:, :, :P], rel_cut=args.whiten_cut)
    Xtr = torch.from_numpy(tr_np).to(device)
    Xva, Xte = torch.from_numpy(tr[vi][:, :, :T]), torch.from_numpy(te)
    del tr_np
    log(f"[data] {args.mat}  window y[0:{P}] ({P * (data['t'][1] - data['t'][0]):.1f} fs)  target y[{T0}:{T}]  "
        f"train {tuple(Xtr.shape)}  val {tuple(Xva.shape)}  test {tuple(Xte.shape)}  de-embedded by {deembed:g} fs  "
        f"device {device}")
    if whiten is not None:
        log(f"[whiten] kept {whiten[1].shape[1]} of {whiten[1].shape[0]} prefix directions "
            f"(variance above {args.whiten_cut:g} x the largest, per channel); the MLP sees the "
            f"{int((whiten[2] > args.mlp_cut).sum())} above {args.mlp_cut:g}")

    op = ForwardOperator(args.input_file, n_points=te.shape[-1], max_time=args.max_time,
                         taper_ratio=args.taper_ratio)
    model = FDPINN(op, prefix_len=P, n_poles=args.n_poles, hidden=args.hidden, depth=args.depth,
                   dropout=args.dropout, head=args.head, tau_init=args.tau_init,
                   learn_tau=not args.fix_tau, deembed_fs=deembed,
                   in_scale=float(Xtr[:, :, :P].std()), whiten=whiten,
                   linear_skip=not args.no_skip, mlp_cut=args.mlp_cut, head_gain=args.head_gain,
                   pole_gain=args.pole_gain).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # input-consistency term weighted by window power, so it means the same on every dataset version
    w_pre = args.prefix_lambda * float((Xtr[:, :, P:T] ** 2).mean()) / float((Xtr[:, :, :P] ** 2).mean())
    log(f"[model] head={args.head} K={args.n_poles if args.head == 'poles' else '-'} hidden={args.hidden} "
        f"depth={args.depth} params={n_params}  tau_init={args.tau_init} fs ({'fixed' if args.fix_tau else 'learned'})  "
        f"linear part={'off' if args.no_skip else 'on'}  loss = MSE[{P}:{T}] + {w_pre:.3g} * MSE[0:{P}]")

    init = linear = None
    if model.skip is not None and model.w_mat is not None and not args.no_ridge_init:
        init = ridge_init(model, Xtr, Xva, 0, T, sel=(P, T))
        log("[ridge start] linear part = closed-form per-channel ridge of y[0:%d] (lambda on y[%d:%d]): " % (T, P, T)
            + ", ".join(f"ch{d['channel']} lambda {d['lam']:g} val {d['val_mse']:.5f}" for d in init))
        linear = evaluate(model, Xte, spectral, P, T0, T, device)     # the untrained model is the linear part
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

    # model selection on the validation MSE of everything predicted, y[P:T]
    val = metrics(predict(model, Xva, P, P, T, device), Xva[:, :, P:T])
    best, history = (val["mse"], 0, copy.deepcopy(model.state_dict())), []
    history.append(dict(epoch=0, train_mse=None, val_mse=val["mse"], val_r2=val["r2"], tau_port=model.tau_port_fs()))
    log(f"epoch   0  (start)          val {val['mse']:.5f}  R2 {val['r2']:.4f}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        order = torch.randperm(Xtr.shape[0], device=Xtr.device)
        for s in range(steps):
            xb = Xtr[order[s * args.batch_size:(s + 1) * args.batch_size]]
            y_hat, _, _ = model(xb[:, :, :P], 0, T)
            loss_t = mse(y_hat[:, :, P:], xb[:, :, P:T])
            loss = loss_t + w_pre * mse(y_hat[:, :, :P], xb[:, :, :P]) if w_pre else loss_t
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step()
            running += loss_t.item()
        val = metrics(predict(model, Xva, P, P, T, device), Xva[:, :, P:T])
        tau = model.tau_port_fs()
        history.append(dict(epoch=epoch, train_mse=running / steps, val_mse=val["mse"], val_r2=val["r2"], tau_port=tau))
        log(f"epoch {epoch:3d}  train {running / steps:.5f}  val {val['mse']:.5f}  R2 {val['r2']:.4f}  "
            f"tau {tau:6.2f} fs  lr {sched.get_last_lr()[0]:.1e}  {time.time() - t0:.0f}s")
        if val["mse"] < best[0]:
            best = (val["mse"], epoch, copy.deepcopy(model.state_dict()))

    model.load_state_dict(best[2])
    if not args.no_ckpt:
        torch.save(dict(state_dict=best[2], args=vars(args), deembed_fs=deembed, whiten=whiten),
                   os.path.join(args.out_dir, "checkpoints", f"{tag}.pt"))
    ev = evaluate(model, Xte, spectral, P, T0, T, device)
    test = ev["test"]
    s_trunc = spectral(spectral.recorded(P))
    spec = dict(s_nmse_truncation=s_trunc, s_nmse_completion=ev["s_nmse_completion"],
                s_nmse_model=ev["s_nmse_model"], flat_band_thz=spectral.flat_band_thz,
                n_flat_bins=int(spectral.flat.sum()), wrapped_samples=spectral.k_wrap)
    dt = float(data["t"][1] - data["t"][0])
    res = dict(tag=tag, mat=os.path.basename(args.mat), deembed_fs=deembed, prefix=P, window_fs=P * dt,
               sim_time_fs=P * dt + deembed, target=[T0, T], n_train=int(Xtr.shape[0]), n_val=int(Xva.shape[0]),
               n_test=int(Xte.shape[0]), args=vars(args), n_params=n_params,
               best_epoch=best[1], tau_port_fs=model.tau_port_fs(), test=test,
               test_predicted_span=ev["test_predicted_span"], spectral=spec, ridge_start=init,
               linear_start=linear, poles=pole_stats(model, Xte, P, device), history=history,
               minutes=(time.time() - t_start) / 60)
    with open(os.path.join(args.out_dir, "results", f"{tag}.json"), "w") as f:
        json.dump(res, f, indent=2)
    log(f"[test] target y[{T0}:{T}]: MSE {test['mse']:.5f}  R2 {test['r2']:.4f}  (predict-zero {test['zero_mse']:.4f})  "
        f"block NMSE " + " ".join(f"{b:.3f}" for b in test["block_nmse"]) + f"  best epoch {best[1]}  "
        f"tau {res['tau_port_fs']:.2f} fs")
    log(f"[test] S(f) NMSE over {spec['flat_band_thz'][0]:.0f}-{spec['flat_band_thz'][1]:.0f} THz: truncation {s_trunc:.4f}  "
        f"completion {spec['s_nmse_completion']:.4f}  model spectrum {spec['s_nmse_model']:.4f}")
    log(f"[saved] results/{tag}.json  logs/{tag}.txt" + ("" if args.no_ckpt else f"  checkpoints/{tag}.pt")
        + f"  ({res['minutes']:.1f} min)")
    log_f.close()
    return res


def main():
    args = build_parser().parse_args()
    t0 = time.time()
    data = load_data(args.mat, args.tg_end)
    print(f"[load] {args.mat} in {time.time() - t0:.0f}s", flush=True)
    run(args, data)


if __name__ == "__main__":
    main()
