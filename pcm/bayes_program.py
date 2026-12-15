"""The design surrogate as a forward model: average over the hidden parameters, then update on readouts.

decision_rules.py found that the plan-only early model's predicted switching time is uncorrelated with
the true one, while the design surrogate given the true parameters tracks it. The cause is the heater
TCR: closed_loop.py sets the amplitude with the true TCR (it sets the power droop), and a model that
does not know the TCR reads the compensation as a stronger drive. A TCR is a routine calibration
(heater resistance against stage temperature), so --tcr known (default) gives it to the controller;
--tcr prior draws it like the material parameters. The design surrogate gets the known parameters and
the observed drive, and the hidden ones come from a prior:
  plug-in   hidden parameters at their nominal values (closed_loop.NOMINAL; TCR 1e-3 with --tcr prior)
  marginal  K draws of the hidden parameters from the training devices (the prior the data came from);
            the chance of landing within +-0.1 of X* at an end time is the share of draws that do,
            smoothed by the surrogate's own error (SIG_M)
  bayes     trial-and-verify: after each readout the draws are reweighted by N(readout; X_k(w), SIG_R^2);
            the next pulse goes where the posterior chance of a hit is highest, inside the bracket
The series resistance follows from the observed V_max, P_max and R0, so every draw keeps the true value.
Open-loop rules are scored on the windows pulse_knobs.py found. The trial loop simulates each pulse,
with the stopping rules of program_verify.py; bisect and shift are rerun from the same first pulse.

--latent <checkpoint stem> replaces the design surrogate by a train_latent.py model (TCR known): x_true uses
the latent code of the true material, plug-in z = 0, and the draws are the codes of the same K training
devices (--latent_draws train) or z ~ N(0, I) (prior).

Usage: taskset -c 0-7,12-31 python -u bayes_program.py [--devices 120] [--draws 96] [--tcr known|prior]
                                                       [--latent latent_dz4_b0.001_s0 [--latent_draws train|prior]]
Writes results/bayes_program_<tag>.json and data/closed_loop/bayes_curves_<n>_<tag>.npz, with tag
tcr-<mode> or latent-<stem>-<draws>.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
from scipy.stats import norm

import closed_loop as CL
import decision_rules as DR
import program_verify as PV

HERE = CL.HERE
NE = 131                                  # end times 0.5 .. 13.5 us (the latest true RESET is ~9 us)
SIG_M, SIG_R = 0.03, 0.05
LEVELS, TOL = PV.LEVELS, PV.TOL
STRATS = ("bisect", "shift", "bayes")


def surrogate_curves(n, K, tcr_known, seed=0):
    """Design-surrogate X_final(end time) with true, nominal and K prior-drawn hidden parameters."""
    import torch
    import train_v2 as V
    plans = CL.Plans(V, os.path.join(CL.OUT, f"long_{n}.npz"), "cuda")
    D0 = V.V2Data(CL.DATA_V2, dev="cpu")
    tr = D0.idx["train"]
    mu0, sd0 = D0.tparams[tr].mean(0), D0.tparams[tr].std(0) + 1e-9
    Dl = plans.Dl
    names = Dl.dev_names
    given = {"r_series"} | ({"tcr"} if tcr_known else set())
    hidden = [j for j in range(len(names)) if j not in Dl.known_cols and names[j] not in given]
    a = SimpleNamespace(task="design", obs="", obs_list=[], head="anchored")
    m = V.GRUNet(V.n_inputs(a), V.static_dim(Dl, a), True, "anchored", 0).cuda()
    m.load_state_dict(torch.load(os.path.join(HERE, "checkpoints", "v2_design_none_anchored_none_s0.pt")))
    true_tp = Dl.tparams.copy()

    def run(tp, reps):
        """tp: (n * reps, P) transformed parameters, device-major; returns (n * reps, NE)."""
        for k in ("P_nom", "drive", "t_s", "trace", "extra_n", "X0"):
            setattr(Dl, k, np.repeat(base[k], reps, axis=0))
        Dl.params = ((tp - mu0) / sd0).astype(np.float32)
        nv = len(tp)
        v_i, e_i = np.repeat(np.arange(nv), NE), np.tile(np.arange(NE), nv)
        n_obs = np.floor(Dl.t_s[v_i] / plans.dt + 1e-6).astype(int)
        return CL.predict_plans(m, V, plans, v_i, e_i, n_obs, a, bs=1024)[0].reshape(nv, NE)

    base = {k: getattr(Dl, k).copy() for k in ("P_nom", "drive", "t_s", "trace", "extra_n", "X0")}
    x_true = run(true_tp, 1)
    nom_tp = true_tp.copy()
    for k, v in (CL.NOMINAL if tcr_known else dict(CL.NOMINAL, tcr=1.0e-3)).items():
        nom_tp[:, names.index(k)] = np.log(v) if k in V.LOG_PARAMS else v
    x_plug = run(nom_tp, 1)
    rng = np.random.default_rng(seed)
    prior = D0.tparams[rng.choice(tr, K, replace=False)][:, hidden]
    tp = np.repeat(true_tp, K, axis=0)
    tp[:, hidden] = np.tile(prior, (n, 1))
    t0 = time.time()
    x_draw = run(tp, K).reshape(n, K, NE)
    print(f"{n * K * NE} surrogate sequences ({time.time() - t0:.0f} s)", flush=True)
    return x_true, x_plug, x_draw


def p_window(x, X):
    """Chance of landing within +-TOL of X for predicted values x, given the surrogate's error SIG_M."""
    return norm.cdf((X + TOL - x) / SIG_M) - norm.cdf((X - TOL - x) / SIG_M)


def pick_bayes(xd, logw, trials, X):
    lo, hi = PV.bracket(trials, X)
    cand = np.arange(lo + 1, min(hi, NE))
    if len(cand) == 0:
        return PV.pick_bisect(trials, X)
    w = np.exp(logw - logw.max())
    p = (w[:, None] * p_window(xd[:, cand], X)).sum(0) / w.sum()
    return int(cand[p.argmax()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, default=120)
    ap.add_argument("--draws", type=int, default=96)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--tcr", choices=("known", "prior"), default="known")
    ap.add_argument("--latent", default=None, help="checkpoint stem of a train_latent.py model")
    ap.add_argument("--latent_draws", choices=("train", "prior"), default="train")
    args = ap.parse_args()
    if args.latent and args.tcr != "known":
        ap.error("the latent models know the TCR")
    n, K, t0 = args.devices, args.draws, time.time()
    tag = f"tcr-{args.tcr}" if args.latent is None else f"latent-{args.latent}-{args.latent_draws}"
    cpath = os.path.join(CL.OUT, f"bayes_curves_{n}_{tag}.npz")
    if os.path.exists(cpath) and np.load(cpath)["x_draw"].shape[1] == K:
        c = np.load(cpath)
        x_true, x_plug, x_draw = c["x_true"], c["x_plug"], c["x_draw"]
    else:
        if args.latent:
            import train_latent as TL
            x_true, x_plug, x_draw = TL.latent_curves(n, K, args.latent, NE, args.latent_draws)
        else:
            x_true, x_plug, x_draw = surrogate_curves(n, K, args.tcr == "known")
        np.savez(cpath, x_true=x_true, x_plug=x_plug, x_draw=x_draw)
    mu_e, _ = DR.predict(n, elec=args.latent is not None)
    x_early = mu_e[:, :NE]

    # ---- open loop, scored on the pulse_knobs.py windows
    pk = json.load(open(os.path.join(HERE, "results", "pulse_knobs.json")))
    cr = lambda d, t: pk["per_device"][f"{d}_width"]["cross"][str(t)]
    true50 = np.array([cr(d, 0.5) for d in range(n)])
    w_us = CL.W_GRID * 1e6
    t50 = {"early": DR.crossing(x_early, 0.5), "plug-in": DR.crossing(x_plug, 0.5),
           "marginal (median draw)": np.median(DR.crossing(x_draw.reshape(n * K, NE), 0.5).reshape(n, K), 1).astype(int),
           "true parameters": DR.crossing(x_true, 0.5)}
    t50_rows = {k: dict(corr=float(np.corrcoef(w_us[v], w_us[true50])[0, 1]),
                        mae_us=float(np.abs(w_us[v] - w_us[true50]).mean())) for k, v in t50.items()}
    t50_rows["constant"] = dict(corr=None, mae_us=float(np.abs(np.median(w_us[true50]) - w_us[true50]).mean()))
    print("switching time (X = 0.5):")
    for k, v in t50_rows.items():
        print(f"  {k:24s} corr {v['corr'] if v['corr'] is None else round(v['corr'], 2)}  MAE {v['mae_us']:.2f} us")
    first, open_rows = {}, []
    for X in LEVELS:
        a = np.array([cr(d, round(X + TOL, 2)) for d in range(n)])
        b = np.array([cr(d, round(X - TOL, 2)) for d in range(n)])
        hit = lambda i: float(((a <= i) & (i < b)).mean())
        p_marg = p_window(x_draw, X).mean(1)
        picks = {"early, mean": np.abs(x_early - X).argmin(1), "plug-in, mean": np.abs(x_plug - X).argmin(1),
                 "marginal, mean": np.abs(x_draw.mean(1) - X).argmin(1), "marginal, max P(hit)": p_marg.argmax(1),
                 "true parameters, mean": np.abs(x_true - X).argmin(1)}
        first[X] = picks["marginal, max P(hit)"]
        open_rows.append(dict(level=X, hit={k: hit(v) for k, v in picks.items()},
                              predicted_hit_marginal=float(p_marg.max(1).mean())))
    print("open loop, hit within +-0.1:   " + "   ".join(f"X*={X:.2f}" for X in LEVELS))
    for k in open_rows[0]["hit"]:
        print(f"  {k:26s}  " + "   ".join(f"{r['hit'][k]:7.2f}" for r in open_rows))
    print("  marginal's own predicted hit rate: " + " / ".join(f"{r['predicted_hit_marginal']:.2f}" for r in open_rows))

    # ---- trial and verify from the marginal first pulse
    devs = CL.test_devices(n)
    info = json.load(open(os.path.join(CL.OUT, f"long_{n}.json")))
    idx = {c: d for d, (c, _) in enumerate(devs)}
    x_shift = np.concatenate([x_plug, np.repeat(x_plug[:, -1:], len(CL.W_GRID) - NE, 1)], 1)
    cache, trials = {}, {(d, X, s): [] for d in range(n) for X in LEVELS for s in STRATS}
    state = {k: "active" for k in trials}
    logw = {(d, X): np.zeros(K) for d in range(n) for X in LEVELS}
    for t in range(PV.MAX_TRIALS):
        picks = {}
        for key in [k for k, v in state.items() if v == "active"]:
            d, X, s = key
            tr = trials[key]
            if t == 0:
                w = int(first[X][d])
            elif s == "bisect":
                w = PV.pick_bisect(tr, X)
            elif s == "shift":
                w = PV.pick_shift(x_shift[d], tr, X)
            else:
                w = pick_bayes(x_draw[d], logw[(d, X)], tr, X)
            if w is None:
                state[key] = "stuck"
            else:
                picks[key] = w
        todo = sorted({(d, w) for (d, _, _), w in picks.items()} - set(cache))
        with ProcessPoolExecutor(args.workers) as ex:
            for c, w, rec in ex.map(PV._sim_job, [(devs[d][0], devs[d][1], info[d]["P"], w) for d, w in todo]):
                cache[(idx[c], w)] = float(rec["Xf_mean"])
        for key, w in picks.items():
            d, X, s = key
            x = cache[(d, w)]
            trials[key].append((w, x))
            if s == "bayes" and w < NE:
                logw[(d, X)] += -0.5 * ((x - x_draw[d, :, w]) / SIG_R) ** 2
            if abs(x - X) <= TOL:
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
            allc = np.where(np.isfinite(n_tr), n_tr, PV.MAX_TRIALS + 1)
            rows.append(dict(strategy=s, level=X, **{f"hit_within_{j}": float((n_tr <= j).mean()) for j in (1, 2, 3, 4, 6, 8)},
                             median_trials=float(np.median(allc)), mean_trials=float(allc.mean()),
                             stuck=float(np.mean([state[k] == "stuck" for k in keys]))))
    print(f"{'strategy':8s} level  hit<=1  <=2   <=3   <=4   <=6   <=8  median (mean) trials, miss = 9   stuck")
    for r in rows:
        print(f"{r['strategy']:8s} {r['level']:.2f}   " + "  ".join(f"{r[f'hit_within_{j}']:.2f}" for j in (1, 2, 3, 4, 6, 8))
              + f"   {r['median_trials']:.0f} ({r['mean_trials']:.2f})   {r['stuck']:.2f}")
    json.dump(dict(devices=n, draws=K, tcr=args.tcr, latent=args.latent, latent_draws=args.latent_draws, sig_m=SIG_M, sig_r=SIG_R, t50=t50_rows, open_loop=open_rows, trial_rows=rows,
                   trials={f"{d}_{X}_{s}": dict(state=state[(d, X, s)], trials=trials[(d, X, s)]) for d, X, s in trials}),
              open(os.path.join(HERE, "results", f"bayes_program_{tag}.json"), "w"), indent=1)
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
