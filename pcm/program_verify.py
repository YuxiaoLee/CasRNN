"""Trial-and-verify multilevel programming: how many pulses does a learned model save?

One-pulse programming cannot hit a level reliably (RESULTS_v2.md, Section 8): the switching time is
set by material parameters that no sensor reveals. The field's practice is to verify and retry. Here
each trial starts from the crystalline state (a SET restores it), applies one pulse of the fixed
closed_loop.py amplitude with a chosen end time, and reads the final crystalline fraction. The loop
stops when |X - X*| <= TOL, after MAX_TRIALS, or when no end time on the 0.1 us grid is left between
a pulse that was too short and one that went too far. Every strategy starts from the same first
pulse (the plan-only early model's choice) and keeps that bracket:
  bisect   model-free: step out by 0.5 us (doubling) until the target is bracketed, then bisect.
  shift    the plan-only model's curve X(end time) for this device, shifted in time to fit the
           readouts so far (smallest shift among the best fits); next pulse where it crosses X*.
  hist     the multi-event model (train_chain.py) given the trials so far as device history.
Devices, amplitudes and long-pulse inputs are those of closed_loop.py (run it first).

--elec: the plan-only and multi-event models that also know the heater TCR and series resistance
(train_v2.py / train_chain.py --known_elec); writes results/program_verify_elec.json.

Usage: taskset -c 0-7,12-31 python -u program_verify.py [--devices 120] [--workers 22] [--elec]
Writes results/program_verify.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np

import closed_loop as CL
import gen_dataset_v2 as G
from pcm_sim import Device

HERE = CL.HERE
TOL, MAX_TRIALS = 0.1, 8
LEVELS = (0.25, 0.5, 0.75)
STRATS = ("bisect", "shift", "hist")
NW = len(CL.W_GRID)


def _sim_job(args):
    c, dd, P, w = args
    rec = CL.simulate(Device(G.device_params(dd)), CL.W_GRID[w], P)
    rec.update(chain=c, event=0, dev=np.array([dd[n] for n in G.DEV_NAMES]))
    return c, w, rec


def bracket(trials, X):
    lo = max([w for w, x in trials if x > X + TOL], default=-1)          # too short
    hi = min([w for w, x in trials if x < X - TOL], default=NW)          # went too far
    return lo, hi


def pick_on_curve(curve, trials, X):
    lo, hi = bracket(trials, X)
    if hi - lo <= 1:
        return None
    cand = np.arange(lo + 1, hi)
    return int(cand[np.abs(curve[cand] - X).argmin()])


def pick_bisect(trials, X):
    lo, hi = bracket(trials, X)
    if hi - lo <= 1:
        return None
    if lo >= 0 and hi < NW:
        return (lo + hi) // 2
    step = 5 * 2 ** (len(trials) - 1)
    return min(lo + step, hi - 1) if lo >= 0 else max(hi - step, lo + 1)


def pick_shift(x_open, trials, X):
    shifts = np.arange(-40, 41)
    w = np.array([t[0] for t in trials])
    xs = np.array([t[1] for t in trials])
    cost = np.array([np.abs(x_open[np.clip(w - d, 0, NW - 1)] - xs).sum() for d in shifts])
    best = shifts[cost <= cost.min() + 0.02 * len(trials)]
    d = best[np.abs(best).argmin()]
    return pick_on_curve(x_open[np.clip(np.arange(NW) - d, 0, NW - 1)], trials, X)


class HistModel:
    """The multi-event model, with trials as context. The device embedding is computed once per
    (device, level) and reused for every candidate end time."""

    def __init__(self, V, plans, device, elec=False):
        import torch
        import train_chain as TC
        self.torch, self.V, self.TC, self.plans, self.device = torch, V, TC, plans, device
        self.known = V.known_names(elec)
        self.a = SimpleNamespace(task="early", obs="I", obs_list=["I"], head="anchored")
        D0 = V.V2Data(CL.DATA_V2, dev="cpu", known=self.known)
        tr = D0.idx["train"]
        self.stats = (D0.tparams[tr].mean(0), D0.tparams[tr].std(0) + 1e-9,
                      D0.extra[tr].mean(0), D0.extra[tr].std(0) + 1e-9)
        n_ctx = len(D0.known_cols) + D0.extra.shape[1] + 64
        self.m = TC.ChainNet(n_ctx, V.static_dim(plans.Dl, self.a), len(D0.hidden_cols)).to(device)
        self.m.load_state_dict(torch.load(os.path.join(HERE, "checkpoints", f"chain_xf{V.ck_suffix(elec)}_s0.pt"),
                                          map_location=device))
        self.m.eval()

    def context(self, recs):
        """(seq (N, T, 5), static (N, 78)) for simulated records, as train_chain.ChainData builds them."""
        V, torch = self.V, self.torch
        path = os.path.join(CL.OUT, "pv_ctx_elec.npz" if self.known != self.V.KNOWN else "pv_ctx.npz")
        CL.save_records(recs, path)
        D = V.V2Data(path, dev="cpu", known=self.known)
        mp, sp, me, se = self.stats
        params = ((D.tparams - mp) / sp).astype(np.float32)
        extra = ((D.extra - me) / se).astype(np.float32)
        cols = [V.TRACE_NAMES.index(n) for n in self.TC.CTX_CH]
        seq = np.concatenate([D.drive, D.trace[:, :, cols]], -1).astype(np.float32)
        pool = lambda m: torch.nn.functional.avg_pool2d(torch.tensor(m).view(-1, 1, 32, 16), 4).flatten(1).numpy()
        static = np.concatenate([params[:, D.known_cols], extra, pool(D.X0), pool(D.Xf)], -1).astype(np.float32)
        return seq, static

    def curves(self, pairs, recs_per_pair):
        """Predicted final X over the end-time grid for each (device index, level) pair."""
        torch, V, TC, plans = self.torch, self.V, self.TC, self.plans
        flat = [r for rs in recs_per_pair for r in rs]
        seq, static = self.context(flat)
        K = TC.K_MAX
        P = len(pairs)
        cs = np.zeros((P, K) + seq.shape[1:], np.float32)
        cst = np.zeros((P, K, static.shape[1]), np.float32)
        cm = np.zeros((P, K), bool)
        i = 0
        for p, rs in enumerate(recs_per_pair):
            for k, _ in enumerate(rs[::-1][:K]):                # most recent first
                cs[p, k], cst[p, k], cm[p, k] = seq[i + len(rs) - 1 - k], static[i + len(rs) - 1 - k], True
            i += len(rs)
        g = lambda a: torch.tensor(a, device=self.device)
        out = np.zeros((P, NW), np.float32)
        with torch.no_grad():
            emb = torch.cat([self.m.device_embedding(g(cs[a:a + 32]), g(cst[a:a + 32]), g(cm[a:a + 32]))
                             for a in range(0, P, 32)])
            for p, (d, _) in enumerate(pairs):
                dev_i = np.full(NW, d)
                end = np.arange(NW)
                n_obs = np.floor(plans.Dl.t_s[dev_i] / plans.dt + 1e-6).astype(int)          # nothing observed
                f = plans.build(dev_i, end, n_obs)
                x, s, X0 = V.make_inputs(plans, torch.arange(NW, device=f.device), self.a, f)
                o = self.m.tgt(x, torch.cat([s, emb[p].expand(NW, -1)], -1), X0)
                out[p] = o["fin_mu"][:, 0].float().cpu().numpy()
        return out


def main():
    import torch
    import train_v2 as V
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, default=120)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--elec", action="store_true", help="models that know the TCR and series resistance")
    args = ap.parse_args()
    n, t0 = args.devices, time.time()
    devs = CL.test_devices(n)
    info = json.load(open(os.path.join(CL.OUT, f"long_{n}.json")))
    plans = CL.Plans(V, os.path.join(CL.OUT, f"long_{n}.npz"), "cuda", known=V.known_names(args.elec))
    a_plan = SimpleNamespace(task="early", obs="", obs_list=[], head="anchored")
    m = V.GRUNet(V.n_inputs(a_plan), V.static_dim(plans.Dl, a_plan), True, "anchored", 0).cuda()
    m.load_state_dict(torch.load(os.path.join(HERE, "checkpoints",
                                              f"v2_early_none_anchored_none{V.ck_suffix(args.elec)}_s0.pt")))
    dev_all, end_all = np.repeat(np.arange(n), NW), np.tile(np.arange(NW), n)
    n_obs = np.floor(plans.Dl.t_s[dev_all] / plans.dt + 1e-6).astype(int)
    x_open = CL.predict_plans(m, V, plans, dev_all, end_all, n_obs, a_plan)[0].reshape(n, NW)
    hist = HistModel(V, plans, "cuda", args.elec)
    cache = {}
    trials = {(d, X, s): [] for d in range(n) for X in LEVELS for s in STRATS}
    state = {key: "active" for key in trials}
    first = {(d, X): int(np.abs(x_open[d] - X).argmin()) for d in range(n) for X in LEVELS}
    for t in range(MAX_TRIALS):
        picks = {}
        active = [k for k, v in state.items() if v == "active"]
        hist_keys = [k for k in active if k[2] == "hist" and t > 0]
        if hist_keys:
            curves = hist.curves([(d, X) for d, X, _ in hist_keys],
                                 [[cache[(d, w)] for w, _ in trials[(d, X, s)]] for d, X, s in hist_keys])
            hist_curve = dict(zip(hist_keys, curves))
        for key in active:
            d, X, s = key
            tr = trials[key]
            if t == 0:
                w = first[(d, X)]
            elif s == "bisect":
                w = pick_bisect(tr, X)
            elif s == "shift":
                w = pick_shift(x_open[d], tr, X)
            else:
                w = pick_on_curve(hist_curve[key], tr, X)
            if w is None:
                state[key] = "stuck"
            else:
                picks[key] = w
        todo = sorted({(d, w) for (d, _, _), w in picks.items()} - set(cache))
        with ProcessPoolExecutor(args.workers) as ex:
            for c, w, rec in ex.map(_sim_job, [(devs[d][0], devs[d][1], info[d]["P"], w) for d, w in todo]):
                cache[(next(i for i, (cc, _) in enumerate(devs) if cc == c), w)] = rec
        for key, w in picks.items():
            x = cache[(key[0], w)]["Xf_mean"]
            trials[key].append((w, float(x)))
            if abs(x - key[1]) <= TOL:
                state[key] = "hit"
        n_act = sum(v == "active" for v in state.values())
        print(f"trial {t + 1}: {len(todo)} new simulations, {n_act} still active ({time.time() - t0:.0f} s)", flush=True)
        if not n_act:
            break
    rows = []
    for s in STRATS:
        for X in LEVELS:
            keys = [(d, X, s) for d in range(n)]
            n_tr = np.array([len(trials[k]) if state[k] == "hit" else np.inf for k in keys])
            rows.append(dict(strategy=s, level=X, hit=float(np.isfinite(n_tr).mean()),
                             **{f"hit_within_{j}": float((n_tr <= j).mean()) for j in (1, 2, 3, 4, 6, 8)},
                             mean_trials_hit=float(n_tr[np.isfinite(n_tr)].mean()) if np.isfinite(n_tr).any() else None,
                             stuck=float(np.mean([state[k] == "stuck" for k in keys]))))
    print(f"{'strategy':8s} level  hit<=1  <=2   <=3   <=4   <=6   <=8  mean trials  stuck")
    for r in rows:
        print(f"{r['strategy']:8s} {r['level']:.2f}   " + "  ".join(f"{r[f'hit_within_{j}']:.2f}" for j in (1, 2, 3, 4, 6, 8))
              + f"   {r['mean_trials_hit'] or float('nan'):.2f}      {r['stuck']:.2f}")
    json.dump(dict(devices=n, tol=TOL, max_trials=MAX_TRIALS, elec=args.elec, rows=rows,
                   trials={f"{d}_{X}_{s}": dict(state=state[(d, X, s)], trials=trials[(d, X, s)])
                           for d, X, s in trials}),
              open(os.path.join(HERE, "results", "program_verify_elec.json" if args.elec else "program_verify.json"),
                   "w"), indent=1)


if __name__ == "__main__":
    main()
