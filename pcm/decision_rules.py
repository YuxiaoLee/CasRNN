"""How should a predicted curve X(end time) be turned into one pulse? Scored without new simulations.

The open-loop controller of closed_loop.py ends the pulse where the plan-only model's predicted mean
crosses X* (Section 8: 5 / 6 / 12 % within +-0.1). pulse_knobs.py found, for each of the same 120
devices and the same drive, the end-time window on closed_loop.W_GRID that lands within +-0.1 of each
level, so any rule can be scored offline. Rules on the plan-only early model's output (mean mu, sd):
  mean       argmin |mu - X*|                                     (closed_loop.py "open")
  gauss      argmax P(|X - X*| <= 0.1) under N(mu, sd^2)
  level      the end time where mu crosses a level q, q fitted on the other half of the devices
  anchor     the end time where mu crosses 0.5, plus an offset fitted on the other half
  constant   one end time for every device, fitted on the other half (no model)
Fitted rules use 20 random 2-fold splits of the devices.

--elec: the plan-only model that also knows the heater TCR and series resistance
(train_v2.py --known_elec); writes results/decision_rules_elec.json.

Usage: python -u decision_rules.py [--devices 120] [--elec]   (after closed_loop.py and pulse_knobs.py)
Writes results/decision_rules.json.
"""
from __future__ import annotations

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
from scipy.stats import norm

import closed_loop as CL

HERE = CL.HERE
LEVELS, TOL, NW = (0.25, 0.5, 0.75), 0.1, len(CL.W_GRID)


def predict(n, elec=False):
    import torch
    import train_v2 as V
    plans = CL.Plans(V, os.path.join(CL.OUT, f"long_{n}.npz"), "cuda", known=V.known_names(elec))
    a = SimpleNamespace(task="early", obs="", obs_list=[], head="anchored")
    m = V.GRUNet(V.n_inputs(a), V.static_dim(plans.Dl, a), True, "anchored", 0).cuda()
    m.load_state_dict(torch.load(os.path.join(HERE, "checkpoints",
                                              f"v2_early_none_anchored_none{V.ck_suffix(elec)}_s0.pt")))
    m.eval()
    dev_i, end_i = np.repeat(np.arange(n), NW), np.tile(np.arange(NW), n)
    n_obs = np.floor(plans.Dl.t_s[dev_i] / plans.dt + 1e-6).astype(int)
    mu, sd = [], []
    with torch.no_grad():
        for s in range(0, len(dev_i), 128):        # small batches: the GPU is shared
            sl = slice(s, s + 128)
            f = plans.build(dev_i[sl], end_i[sl], n_obs[sl])
            x, st, X0 = V.make_inputs(plans, torch.arange(len(f), device=f.device), a, f)
            o = m(x, st, X0)
            mu.append(o["fin_mu"][:, 0].float().cpu().numpy())
            sd.append(np.exp(0.5 * o["fin_lv"][:, 0].float().cpu().numpy()))
    return np.concatenate(mu).reshape(n, NW), np.concatenate(sd).reshape(n, NW)


def crossing(curve, q):
    """First end-time index where the curve falls to q or below (last index if never)."""
    below = curve <= q
    return np.where(below.any(1), below.argmax(1), NW - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, default=120)
    ap.add_argument("--elec", action="store_true", help="plan-only model with TCR and series resistance known")
    args = ap.parse_args()
    n = args.devices
    pk = json.load(open(os.path.join(HERE, "results", "pulse_knobs.json")))
    assert pk["devices"] == n
    win = {X: (np.array([pk["per_device"][f"{d}_width"]["cross"][str(round(X + TOL, 2))] for d in range(n)]),
               np.array([pk["per_device"][f"{d}_width"]["cross"][str(round(X - TOL, 2))] for d in range(n)]))
           for X in LEVELS}
    mu, sd = predict(n, args.elec)
    rng = np.random.default_rng(0)
    splits = []
    for _ in range(20):
        p = rng.permutation(n)
        splits += [(p[: n // 2], p[n // 2:]), (p[n // 2:], p[: n // 2])]
    t50 = crossing(mu, 0.5)
    rows = []
    for X in LEVELS:
        a, b = win[X]
        hit = lambda idx, dv: (a[dv] <= idx) & (idx < b[dv])
        allv = np.arange(n)
        res = {"mean": hit(np.abs(mu - X).argmin(1), allv).mean()}
        p_in = norm.cdf((X + TOL - mu) / sd) - norm.cdf((X - TOL - mu) / sd)
        res["gauss"] = hit(p_in.argmax(1), allv).mean()
        qs, offs = np.round(np.arange(0.02, 0.99, 0.01), 2), np.arange(-40, 41)
        cross_q = {q: crossing(mu, q) for q in qs}
        fit = {"level": [], "anchor": [], "constant": []}
        chosen = {"level": [], "anchor": [], "constant": []}
        for tr, te in splits:
            q = max(qs, key=lambda q: hit(cross_q[q][tr], tr).sum())
            fit["level"].append(hit(cross_q[q][te], te).mean())
            chosen["level"].append(float(q))
            k = max(offs, key=lambda k: hit(np.clip(t50[tr] + k, 0, NW - 1), tr).sum())
            fit["anchor"].append(hit(np.clip(t50[te] + k, 0, NW - 1), te).mean())
            chosen["anchor"].append(int(k))
            c = max(range(NW), key=lambda c: hit(np.full(len(tr), c), tr).sum())
            fit["constant"].append(hit(np.full(len(te), c), te).mean())
            chosen["constant"].append(float(CL.W_GRID[c] * 1e6))
        res.update({k: float(np.mean(v)) for k, v in fit.items()})
        bias = {r: float(np.median(CL.W_GRID[i] - CL.W_GRID[(a + b) // 2]) * 1e6) for r, i in
                (("mean", np.abs(mu - X).argmin(1)), ("gauss", p_in.argmax(1)))}
        rows.append(dict(level=X, hit=res, median_choice=dict(level_q=float(np.median(chosen["level"])),
                                                              anchor_offset_steps=float(np.median(chosen["anchor"])),
                                                              constant_us=float(np.median(chosen["constant"]))),
                         end_time_bias_us=bias))
    print("rule       " + "   ".join(f"X*={X:.2f}" for X in LEVELS))
    for r in ("mean", "gauss", "level", "anchor", "constant"):
        print(f"{r:9s}  " + "   ".join(f"{row['hit'][r]:7.2f}" for row in rows))
    for row in rows:
        print(f"X* {row['level']:.2f}: fitted {row['median_choice']}, median end-time bias vs window centre (us) "
              f"{row['end_time_bias_us']}")
    out = "decision_rules_elec.json" if args.elec else "decision_rules.json"
    json.dump(dict(devices=n, elec=args.elec, rows=rows), open(os.path.join(HERE, "results", out), "w"), indent=1)


if __name__ == "__main__":
    main()
