"""Plan-only early model with a latent material code: curves that one device could have.

RESULTS_v2.md Section 12: the plan-only early model predicts the mean final X over the material it
cannot see, so its X(end time) is 1.5-1.8x too shallow, and trial and verify on it trails the
Bayesian design surrogate by about half a pulse. Here the static input also gets a latent code z
(dimension --dz). The heater TCR and series resistance are known inputs, as in --known_elec.
  training  z = mu + sigma eps from an encoder of the device's 17 hidden material parameters, with a
            KL penalty to N(0, I) of weight --beta (a conditional VAE with privileged information)
  test      the material parameters are not used: z = 0 gives a typical device, and draws of z give
            devices the data could hold. Readouts reweight the draws (bayes_program.py --latent).
Test metrics are reported with z from the encoder (the material known, an upper bound) and with z = 0.

--rhead adds the readout a bench has: the final room-temperature reflectance at 1550 nm and the camera-band
mean (RESULTS_v2.md Section 14), from the predicted final X map and the static input with z. The hidden
optical constants then enter the code too, so --dz 6 is the natural size.

--static replaces the GRU by StaticNet, a baseline with no time axis: the drive enters as one vector and only
the final outputs are predicted. Does programming need a time-domain model?

Usage: taskset -c 0-7,12-31 python -u train_latent.py --dz 4 --beta 1e-3 [--steps 20000] [--rhead] [--static]
       [--data data/v2_long/pcm_switch_v2long.npz --tag long]     # with gen_long.py's long pulses
Results are appended to results/runs_latent.jsonl;
checkpoints/latent_dz<dz>_b<beta>_s<seed>[_R][_static][_<tag>].pt.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_v2 as V

HERE = V.HERE
PLAN = SimpleNamespace(task="early", obs="", obs_list=[], head="anchored")
EVAL_BS = 128          # the GPU is shared; 512-sequence batches ran out of memory
R_NAMES = ("R_final", "R_final_band")
NB = 100               # StaticNet: drive bins, 0.5 us each over the 50 us window


class StaticNet(V.GRUNet):
    """GRUNet without a time axis (--static). The drive enters as one vector, the mean and the max of each
    channel in NB bins, beside the static encoding. An MLP stands in for the GRU's last state and GRUNet's
    head gives the same final outputs. No traces are predicted or trained on."""

    def __init__(self, n_in, static_dim):
        super().__init__(n_in, static_dim, True, "anchored", 0)
        del self.h0, self.inp, self.gru, self.trace_head
        self.drive = nn.Sequential(nn.Linear(2 * NB * n_in, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                                   nn.Linear(512, self.hidden))

    def forward(self, x, static, X0=None):
        xt = x.transpose(1, 2)
        f = torch.cat([F.adaptive_avg_pool1d(xt, NB), F.adaptive_max_pool1d(xt, NB)], -1).flatten(1)
        return self.finish(torch.cat([self.drive(f), self.s(static), X0], -1), X0, {})


def lat_losses(D, b, o):
    """V.losses. A StaticNet has no traces: their term gets the targets (zero) and is dropped."""
    if "trace" in o:
        return V.losses(D, b, o, PLAN)
    L = V.losses(D, b, dict(o, trace=D.g_trace[b]), PLAN)
    del L["trace"]
    return L


class LatentNet(nn.Module):
    def __init__(self, n_in, static_dim, n_hid, dz, rhead=False, static=False):
        super().__init__()
        self.dz = dz
        self.enc = nn.Sequential(nn.Linear(n_hid, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(),
                                 nn.Linear(128, 2 * dz))
        self.net = StaticNet(n_in, static_dim + dz) if static else V.GRUNet(n_in, static_dim + dz, True, "anchored", 0)
        self.rhead = nn.Sequential(nn.Linear(512 + static_dim + dz, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                   nn.Linear(256, len(R_NAMES))) if rhead else None

    def encode(self, hid):
        mu, lv = self.enc(hid).chunk(2, -1)
        return mu, lv.clamp(-10.0, 4.0)

    def forward(self, x, static, X0, z):
        sz = torch.cat([static, z], -1)
        o = self.net(x, sz, X0)
        if self.rhead is not None:                # reflectance of the predicted final film
            o["R"] = self.rhead(torch.cat([o["Xf"], sz], -1))
        return o


def kl(mu, lv):
    return 0.5 * (mu ** 2 + lv.exp() - 1.0 - lv)          # per dimension


def ck_name(dz, beta, seed, rhead=False, tag="", static=False):
    return (f"latent_dz{dz}_b{beta:g}_s{seed}" + ("_R" if rhead else "") + ("_static" if static else "")
            + (f"_{tag}" if tag else ""))


def r_targets(D, path):
    """(n, 2) final reflectances of the events in D, on D's device."""
    d = np.load(path)
    D.g_R = torch.tensor(np.stack([d[k] for k in R_NAMES], -1).astype(np.float32), device=D.device)


def load(path, Dl):
    """A LatentNet from a checkpoint; dz is read from the encoder's output layer."""
    st = torch.load(path)
    dz = st["enc.4.weight"].shape[0] // 2
    m = LatentNet(V.n_inputs(PLAN), V.static_dim(Dl, PLAN), len(Dl.hidden_cols), dz,
                  rhead="rhead.0.weight" in st, static="net.drive.0.weight" in st).cuda()
    m.load_state_dict(st)
    return m.eval()


@torch.no_grad()
def predict(model, D, idx, mode, bs=EVAL_BS):
    model.eval()
    outs = []
    for i in range(0, len(idx), bs):
        b = torch.tensor(idx[i:i + bs], device=D.device)
        x, s, X0 = V.make_inputs(D, b, PLAN)
        mu, _ = model.encode(D.g_params[b][:, D.hidden_cols])
        o = model(x, s, X0, mu if mode == "post" else torch.zeros_like(mu))
        outs.append({k: v.float().cpu().numpy() for k, v in o.items() if v.numel()})
    model.train()
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    D = V.V2Data(args.data, known=V.known_names(True))
    tr, va, te = D.idx["train"], D.idx["val"], D.idx["test"]
    # inputs are z-scored on dataset v2's training split even when --data adds events (gen_long.py), so
    # the checkpoint reads the inputs closed_loop.Plans and optical_program.py build
    ref = None if os.path.samefile(args.data, V.DATA) else V.V2Data(V.DATA, dev="cpu", known=V.known_names(True))
    D.finalize(tr, ref=ref)
    if args.rhead:
        r_targets(D, args.data)
    hc = D.hidden_cols
    model = LatentNet(V.n_inputs(PLAN), V.static_dim(D, PLAN), len(hc), args.dz, args.rhead, args.static).to(D.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    rng = np.random.default_rng(args.seed)
    best, best_state, t0 = np.inf, None, time.time()
    for step in range(1, args.steps + 1):
        b = torch.tensor(rng.choice(tr, args.batch), device=D.device)
        x, s, X0 = V.make_inputs(D, b, PLAN)
        mu, lv = model.encode(D.g_params[b][:, hc])
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        o = model(x, s, X0, z)
        L = lat_losses(D, b, o)
        if args.rhead:
            L["R"] = args.w_R * F.l1_loss(o["R"], D.g_R[b])
        L["kl"] = args.beta * kl(mu, lv).sum(-1).mean()
        loss = sum(L.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            # selection: accuracy with z sampled from the encoder, plus the KL (the objective without
            # its NLL term, which collapses on unseen devices; train_v2.py does the same)
            with torch.no_grad():
                model.eval()
                terms = {}
                g = torch.Generator(device=D.device).manual_seed(0)
                for i in range(0, len(va), EVAL_BS):
                    bv = torch.tensor(va[i:i + EVAL_BS], device=D.device)
                    xv, sv, X0v = V.make_inputs(D, bv, PLAN)
                    mu, lv = model.encode(D.g_params[bv][:, hc])
                    zv = mu + torch.randn(mu.shape, device=D.device, generator=g) * (0.5 * lv).exp()
                    ov = model(xv, sv, X0v, zv)
                    Lv = lat_losses(D, bv, ov)
                    Lv["fin"] = 0.2 * F.l1_loss(ov["fin_mu"], D.g_fin[bv])
                    if args.rhead:
                        Lv["R"] = args.w_R * F.l1_loss(ov["R"], D.g_R[bv])
                    Lv["kl"] = args.beta * kl(mu, lv).sum(-1).mean()
                    for k_, t_ in Lv.items():
                        terms[k_] = terms.get(k_, 0.0) + float(t_) * len(bv)
                model.train()
                terms = {k_: t_ / len(va) for k_, t_ in terms.items()}
                v = sum(terms.values())
            if v < best:
                best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
            print(f"  step {step:6d}  train {float(loss):.4f}  val {v:.4f}  ("
                  + " ".join(f"{k_} {t_:.4f}" for k_, t_ in terms.items()) + f")  ({time.time() - t0:.0f} s)", flush=True)
    model.load_state_dict(best_state)
    res = dict(dz=args.dz, beta=args.beta, rhead=args.rhead, static=args.static, steps=args.steps, seed=args.seed, tag=args.tag, n_train=len(tr),
               data=os.path.basename(args.data),
               train_s=time.time() - t0, params=sum(p.numel() for p in model.parameters()))
    with torch.no_grad():
        mu, lv = model.encode(D.g_params[torch.tensor(te, device=D.device)][:, hc])
        res["kl_per_dim"] = [round(float(k), 3) for k in kl(mu, lv).mean(0)]
    for mode in ("post", "zero"):
        o = predict(model, D, te, mode)
        res.update(V.metrics(D, te, o, PLAN, f"{mode}_"))
        if args.rhead:
            y = D.g_R[torch.tensor(te, device=D.device)].cpu().numpy()
            for j, k in enumerate(R_NAMES):
                res[f"{mode}_mae_{k}"] = float(np.abs(o["R"][:, j] - y[:, j]).mean())
    os.makedirs(V.RESULTS, exist_ok=True)
    with open(os.path.join(V.RESULTS, "runs_latent.jsonl"), "a") as fh:
        fh.write(json.dumps(res) + "\n")
    if args.save:
        os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
        torch.save(best_state, os.path.join(HERE, "checkpoints", ck_name(args.dz, args.beta, args.seed, args.rhead, args.tag, args.static) + ".pt"))
    return res


# ----------------------------------------------------------------------------- curves for programming
def latent_curves(n, K, ck, NE, draws="train", seed=0, bs=256, out="X"):
    """X_final(end time) for the first n closed-loop test devices: with z from the true material
    (x_true), z = 0 (x_plug) and K draws of z (x_draw). draws='train': the encoder means of the same K
    training devices bayes_program.py uses as its prior; 'prior': z ~ N(0, I).
    out='R': the final 1550 nm reflectance instead (a --rhead checkpoint); 'XR': both, as a last axis of 2."""
    import closed_loop as CL
    plans = CL.Plans(V, os.path.join(CL.OUT, f"long_{n}.npz"), "cuda", known=V.known_names(True))
    Dl = plans.Dl
    m = load(os.path.join(HERE, "checkpoints", ck + ".pt"), Dl)
    D0 = V.V2Data(CL.DATA_V2, dev="cpu", known=V.known_names(True))
    tr = D0.idx["train"]
    mu0, sd0 = D0.tparams[tr].mean(0), D0.tparams[tr].std(0) + 1e-9
    g = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device="cuda")
    with torch.no_grad():
        z_true = m.encode(g(Dl.params[:, Dl.hidden_cols]))[0].cpu().numpy()
        if draws == "train":
            sel = np.random.default_rng(seed).choice(tr, K, replace=False)
            z_k = m.encode(g(((D0.tparams[sel] - mu0) / sd0)[:, Dl.hidden_cols]))[0].cpu().numpy()
        else:
            z_k = np.random.default_rng(seed).standard_normal((K, m.dz)).astype(np.float32)

    def run(Z):
        """Z: (n, R, dz) -> (n, R, NE[, 2])."""
        R = Z.shape[1]
        dev = np.repeat(np.arange(n), R * NE)
        end = np.tile(np.arange(NE), n * R)
        zi = np.repeat(np.arange(n * R), NE)
        Zg = g(Z.reshape(n * R, -1))
        n_obs = np.floor(Dl.t_s[dev] / plans.dt + 1e-6).astype(int)
        xs = []
        with torch.no_grad():
            for i in range(0, len(dev), bs):
                sl = slice(i, i + bs)
                f = plans.build(dev[sl], end[sl], n_obs[sl])
                x, s, X0 = V.make_inputs(plans, torch.arange(len(f), device=f.device), PLAN, f)
                o = m(x, s, X0, Zg[torch.tensor(zi[sl], device="cuda")])
                v = torch.stack([o["fin_mu"][:, 0]] + ([o["R"][:, 0]] if out != "X" else []), -1)
                xs.append(v.float().cpu().numpy())
        a = np.concatenate(xs).reshape(n, R, NE, -1)
        return a if out == "XR" else a[..., -1]

    t0 = time.time()
    x_true = run(z_true[:, None])[:, 0]
    x_plug = run(np.zeros((n, 1, m.dz), np.float32))[:, 0]
    x_draw = run(np.repeat(z_k[None], n, 0))
    print(f"{n * (K + 2) * NE} latent-model sequences ({time.time() - t0:.0f} s)", flush=True)
    return x_true, x_plug, x_draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dz", type=int, default=4)
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--data", default=V.DATA)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--rhead", action="store_true")
    ap.add_argument("--static", action="store_true", help="StaticNet instead of the GRU: no time axis, no traces")
    ap.add_argument("--w_R", type=float, default=1.0)
    args = ap.parse_args()
    V.report(train(args))


if __name__ == "__main__":
    main()
