"""Programming a row of strip pixels with concurrent firing: model-free and linear-compensation baselines.

Rows: dataset v2 devices of a split (test: chain % 10 == 9), with the heater width and gap drawn as
gen_array.run_chain draws them, N_PIX = 8 pixels. Every pixel gets a target level q from LEVELS at random
(X* = q, read as X + N(0, READ_NOISE), tolerance TOL).

Each round, the strategy picks amplitudes for the pixels not yet within tolerance, and a schedule: groups
fired as separate events. Amplitudes use the amp_20us knob (20 us pulses, nominal-onset units) on A_GRID_ARR.
Each event starts at room temperature, since groups are >= 0.5 ms apart (200 us suffices,
results/pcm_array_reach.json and the delay scan). Fired pixels are erased first (clean SET). Every pixel is
read after the round. A pixel within tolerance is never fired again; a neighbour's firing does not disturb
it (pcm_array checks).
Scores per row, with a budget of ROUNDS rounds:
  rounds   rounds until every pixel is within tolerance (ROUNDS + 1 if never)
  done     fraction of pixels within tolerance at the end (by the reading; the truth is also stored)
  slots    events fired in all (time cost: each event is ~20 us + >= 200 us of cooling + a read)

Strategies:
  seq       one pixel per event (no crosstalk; slots per round = pixels left). Simulated in a window of
            up to SEQ_WIN idle pixels each side: alone, a pixel feels only its neighbours' heaters sinking heat
  group<k>  pixels left with the same index mod k in one event (k events per round)
  all       every pixel left in one event; per-pixel bisection on its own amplitude (coupling ignored)
  linear    every pixel left in one event; per-pixel bisection on the effective drive
            u_i = A_i + sum_j kappa_ij A_j, with kappa_ij = S_ij / S_ii from the simulated linear coupling of
            the known geometry with the nominal material (pcm_array.response_matrix, mean PCM temperature);
            the amplitudes solve K_FF A_F = u_F. u is in isolated-pixel units: a pixel alone in the row needs
            u = A_iso x S_iso / S_ii (idle neighbours' heaters sink heat)
  linear_known  as linear, starting from the pixel's true isolated threshold for its level (what material
            knowledge adds to linear compensation)
  model     (the model command) every pixel left in one event; amplitudes from a learned row model
            (array_model.py) by coordinate ascent on the expected number of pixels within tolerance, over a
            posterior on material codes: the encoder means of N_CAND training devices, reweighted after
            every round by the readings of all fired pixels (one material per row). sigma_m smooths the
            tolerance edges, sigma_lik is the reading likelihood width (model error + read noise)
Model-free bisection starts at the population median of the isolated threshold for the level (from the
array data of PRIOR_SPLIT: r_iso x onset_true / onset_nom, interpolated in X between 0.95, 0.5 and 0.05),
inside its 2-98 % range widened by 0.03.

Usage:
  taskset -c 0-7,12-31 python -u array_program.py run --devices 100 --strategies seq,group3,all,linear [--workers 24]
  taskset -c 0-7,12-31 python -u array_program.py model --devices 100 --ckpt checkpoints/array_dz4_b0.001_s0.pt
Writes results/array_program_<split>_<n>.json and .log (strategies are merged into the json).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import closed_loop as CL
import gen_array as GA
import gen_dataset_v2 as G
from pcm_array import ArrayDevice, response_matrix, run_event
from pcm_sim import Device, Pulse

HERE = os.path.dirname(os.path.abspath(__file__))
N_PIX, LEVELS, TOL, READ_NOISE, ROUNDS = 8, (0.25, 0.5, 0.75), 0.1, 0.005, 8
A_GRID_ARR = np.round(np.arange(0.50, 1.60 + 1e-9, 0.0025), 6)
A_STEP = 0.0025
PRIOR_SPLIT = "val"
SEQ_WIN = 2
SEED = 20261217


def array_geometry(chain, dd):
    """Heater width and gap exactly as gen_array.run_chain draws them for this chain."""
    rng = np.random.default_rng(GA.SEED + chain)
    W = GA._logu(rng, *GA.W_RANGE)
    gap = GA._logu(rng, *GA.GAP_RANGE)
    return dict(dd, W=W), gap


def level_thresholds(r_iso, onset_true, onset_nom):
    """Isolated-pixel threshold (nominal-onset units) for each level, from the X = 0.95 / 0.5 / 0.05 ones."""
    A = np.asarray(r_iso) * onset_true / onset_nom
    xs, out = np.array([0.95, 0.5, 0.05]), []
    for q in LEVELS:
        out.append(np.interp(-q, -xs, A))
    return np.array(out)


def population_prior(split=PRIOR_SPLIT):
    """From the merged array data of split, or from its device shards while it is being generated."""
    path = os.path.join(GA.OUT, f"array_{split}.npz")
    if os.path.exists(path):
        z = np.load(path)
        trip = zip(z["r_iso"], z["onset_true"], z["onset_nom"])
    else:
        import glob
        zs = [np.load(f) for f in sorted(glob.glob(os.path.join(GA.OUT, split, "dev_*[0-9].npz")))]
        trip = [(z["r_iso"], float(z["onset_true"]), float(z["onset_nom"])) for z in zs]
    th = np.array([level_thresholds(r, ot, on) for r, ot, on in trip])
    med = np.median(th, 0)
    lo, hi = np.percentile(th, 2, 0) - 0.03, np.percentile(th, 98, 0) + 0.03
    return dict(median=med.tolist(), lo=lo.tolist(), hi=hi.tolist(), n=len(th))


def snap(a):
    return float(np.clip(np.round(a / A_STEP) * A_STEP, A_GRID_ARR[0], A_GRID_ARR[-1]))


class Bisect:
    """Per-pixel bisection on a scalar drive d (amplitude or effective drive)."""

    def __init__(self, start, lo, hi):
        self.d, self.lo, self.hi = start, lo, hi

    def update(self, d, x, target):
        if x > target + TOL:          # still too crystalline: more drive
            self.lo = max(self.lo, d)
        elif x < target - TOL:
            self.hi = min(self.hi, d)
        if self.hi - self.lo < 2 * A_STEP:    # inconsistent readings (coupling, noise): reopen around d
            self.lo, self.hi = d - 0.03, d + 0.03
            self.d = d + (0.015 if x > target + TOL else -0.015)
        else:
            self.d = 0.5 * (self.lo + self.hi)


def run_row(args):
    chain, dd, strategy, prior = args
    rng = np.random.default_rng(SEED + chain)
    targets = rng.choice(LEVELS, N_PIX)
    lev = np.array([LEVELS.index(q) for q in targets])
    dd, gap = array_geometry(chain, dd)
    p_true = G.device_params(dd)
    dev = ArrayDevice(p_true, N_PIX, gap)
    onset_nom = G.Onset(Device(G.device_params(dict(dd, **CL.NOMINAL))))(GA.WIDTH)
    P1 = onset_nom
    pr_med, pr_lo, pr_hi = (np.array(prior[k]) for k in ("median", "lo", "hi"))
    K = None
    if strategy.startswith("linear"):
        nomdev = ArrayDevice(G.device_params(dict(dd, **CL.NOMINAL)), N_PIX, gap)
        P_probe = 0.3 * onset_nom
        S = response_matrix(nomdev, GA.WIDTH, P_probe, CL.T_ON, CL.RISE)
        S_iso = response_matrix(ArrayDevice(G.device_params(dict(dd, **CL.NOMINAL)), 1, gap), GA.WIDTH, P_probe,
                                CL.T_ON, CL.RISE)[0, 0]
        K = S / np.diag(S)[:, None]
        sink = S_iso / np.diag(S)               # per pixel: drive factor a pixel alone in the row needs
    if strategy == "linear_known":
        onset_true = G.Onset(Device(p_true))(GA.WIDTH)
        r_iso = GA.iso_thresholds(Device(p_true), onset_true)
        start = level_thresholds(r_iso, onset_true, onset_nom)[lev] * sink
        bis = [Bisect(s, s - 0.10, s + 0.10) for s in start]
    elif strategy.startswith("linear"):
        bis = [Bisect(pr_med[l] * sink[i], pr_lo[l] * sink[i], pr_hi[l] * sink[i]) for i, l in enumerate(lev)]
    else:
        bis = [Bisect(pr_med[l], pr_lo[l], pr_hi[l]) for l in lev]
    X = [np.ones((dev.nxp, dev.nzp)) for _ in range(N_PIX)]
    w = dev.dx_p[:, None] * dev.dz_p[None, :]
    w = w / w.sum()
    done = np.zeros(N_PIX, dtype=bool)
    hist, slots, rounds_needed, sub = [], 0, ROUNDS + 1, {}
    x_true = np.ones(N_PIX)
    for rnd in range(1, ROUNDS + 1):
        left = np.where(~done)[0]
        d = np.array([bis[i].d for i in range(N_PIX)])
        A = np.zeros(N_PIX)
        if strategy.startswith("linear"):
            KF = K[np.ix_(left, left)]
            A[left] = np.linalg.solve(KF, d[left])
        else:
            A[left] = d[left]
        A[left] = [snap(a) for a in A[left]]
        if strategy == "seq":
            groups = [[i] for i in left]
        elif strategy.startswith("group"):
            k = int(strategy[5:])
            groups = [[i for i in left if i % k == g] for g in range(k)]
            groups = [g for g in groups if g]
        else:
            groups = [list(left)]
        for g in groups:
            seed = int(SEED + 1000 * chain + 10 * rnd + slots % 10)
            if strategy == "seq":                 # one pixel in its window of idle neighbours
                i = g[0]
                lo, hi = max(0, i - SEQ_WIN), min(N_PIX, i + SEQ_WIN + 1)
                if hi - lo not in sub:
                    sub[hi - lo] = ArrayDevice(p_true, hi - lo, gap)
                X0 = [np.ones_like(X[j]) if j == i else X[j] for j in range(lo, hi)]
                pulses = [Pulse.trapezoid(CL.T_ON, CL.RISE, GA.WIDTH, CL.FALL, A[i] * P1) if j == i else None
                          for j in range(lo, hi)]
                ev = run_event(sub[hi - lo], pulses, GA.T_WIN, X0=X0, seed=seed)
                X = X[:lo] + list(ev["X_final"]) + X[hi:]
            else:
                X0 = [np.ones_like(x) if i in g else x for i, x in enumerate(X)]
                pulses = [Pulse.trapezoid(CL.T_ON, CL.RISE, GA.WIDTH, CL.FALL, A[i] * P1) if i in g else None
                          for i in range(N_PIX)]
                ev = run_event(dev, pulses, GA.T_WIN, X0=X0, seed=seed)
                X = list(ev["X_final"])
            slots += 1
        x_true = np.array([(x * w).sum() for x in X])
        x_read = x_true + rng.normal(0, READ_NOISE, N_PIX)
        # effective drive actually applied (what the bisection sees)
        if strategy.startswith("linear"):
            KF = K[np.ix_(left, left)]
            d_applied = np.zeros(N_PIX)
            d_applied[left] = KF @ A[left]
        else:
            d_applied = A
        for i in left:
            if abs(x_read[i] - targets[i]) <= TOL:
                done[i] = True
            else:
                bis[i].update(d_applied[i], x_read[i], targets[i])
        hist.append(dict(A=A.tolist(), fired=[int(i) for i in left], x_read=x_read.tolist(), groups=len(groups)))
        if done.all():
            rounds_needed = rnd
            break
    return dict(chain=chain, strategy=strategy, W=dd["W"], gap=gap, targets=targets.tolist(), rounds=rounds_needed,
                done=float(done.mean()), done_true=float((np.abs(x_true - targets) <= TOL).mean()), slots=slots,
                hist=hist)


def run(split, n, strategies, workers):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    names, devs = GA.split_devices(split, n)
    prior = population_prior()
    tag = f"{split}_{n}"
    path = os.path.join(HERE, "results", f"array_program_{tag}.json")
    res = json.load(open(path)) if os.path.exists(path) else dict(prior=prior, rows={})
    jobs = [(c, dd, s, prior) for s in strategies for c, dd in devs]
    t0 = time.time()
    out = {s: [] for s in strategies}
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(run_row, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            out[r["strategy"]].append(r)
            if k % 10 == 0 or k == len(jobs):
                print(f"[{k}/{len(jobs)}] {(time.time()-t0)/60:.1f} min", flush=True)
    lines = [f"Row programming, {split} devices, {n} rows x {N_PIX} pixels, tolerance {TOL}, budget {ROUNDS} rounds",
             f"prior (isolated thresholds, levels {LEVELS}): median {np.round(prior['median'], 3).tolist()}",
             f"{'strategy':14s} {'rounds':>7s} {'<=8':>6s} {'done':>6s} {'done_true':>9s} {'slots':>7s}"]
    for s in strategies:
        rows = sorted(out[s], key=lambda r: r["chain"])
        res["rows"][s] = rows
        rd = np.array([r["rounds"] for r in rows])
        lines.append(f"{s:14s} {rd.mean():7.2f} {np.mean(rd <= ROUNDS):6.2f} {np.mean([r['done'] for r in rows]):6.3f}"
                     f" {np.mean([r['done_true'] for r in rows]):9.3f} {np.mean([r['slots'] for r in rows]):7.1f}")
    print("\n".join(lines))
    json.dump(res, open(path, "w"))
    with open(path.replace(".json", ".log"), "a") as f:
        f.write("\n".join(lines) + "\n\n")


# ----------------------------------------------------------------------------- model-based
N_CAND = 96


def _truth_event(args):
    """One event of a full row on the true device: returns the final maps and mean X of every pixel."""
    dd, gap, X, fired, A, P1, seed = args
    dev = ArrayDevice(G.device_params(dd), N_PIX, gap)
    X0 = [np.ones_like(x) if i in fired else x for i, x in enumerate(X)]
    pulses = [Pulse.trapezoid(CL.T_ON, CL.RISE, GA.WIDTH, CL.FALL, A[i] * P1) if i in fired else None
              for i in range(N_PIX)]
    ev = run_event(dev, pulses, GA.T_WIN, X0=X0, seed=seed)
    return list(ev["X_final"]), ev["Xf_mean"]


def _setup_row(args):
    """Targets, geometry, nominal onset and the nominal-material coupling a controller can compute."""
    chain, dd = args
    rng = np.random.default_rng(SEED + chain)
    targets = rng.choice(LEVELS, N_PIX)
    dd, gap = array_geometry(chain, dd)
    nom = dict(dd, **CL.NOMINAL)
    onset_nom = G.Onset(Device(G.device_params(nom)))(GA.WIDTH)
    P = 0.3 * onset_nom
    S = response_matrix(ArrayDevice(G.device_params(nom), N_PIX, gap), GA.WIDTH, P, CL.T_ON, CL.RISE)
    S_iso = response_matrix(ArrayDevice(G.device_params(nom), 1, gap), GA.WIDTH, P, CL.T_ON, CL.RISE)[0, 0]
    dev = ArrayDevice(G.device_params(dd), N_PIX, gap)
    X = [np.ones((dev.nxp, dev.nzp)) for _ in range(N_PIX)]
    return dict(chain=chain, dd=dd, gap=gap, targets=targets, P1=onset_nom, K=S / np.diag(S)[:, None],
                sink=S_iso / np.diag(S), X=X, rng=rng)


class Planner:
    def __init__(self, ckpt, cand_split, n_cand, sig_m, sig_lik, use_z=True):
        import torch
        import array_model as AM
        self.torch, self.AM = torch, AM
        self.model, self.stats, self.no_u = AM.load(ckpt)
        z = np.load(os.path.join(GA.OUT, f"array_{cand_split}.npz"))
        names = [str(s) for s in z["dev_names"]]
        tp = lambda n, p: np.log(p[:, names.index(n)]) if n in AM.V.LOG_PARAMS else p[:, names.index(n)]
        hid = np.stack([tp(n, z["dev"]) for n in names if n not in AM.KNOWN], -1)
        mu, sd = self.stats["hid"]
        idx = np.random.default_rng(0).permutation(len(hid))[:n_cand]
        with torch.no_grad():
            h = torch.tensor(((hid[idx] - mu) / sd).astype(np.float32), device="cuda")
            zc = self.model.encode(h)[0]
        self.zc = zc if use_z else torch.zeros_like(zc[:1])
        self.sig_m, self.sig_lik = sig_m, sig_lik

    def _pix(self, A, fired, x0, K):
        """(B, N) amplitudes -> (B, N, 4) pixel inputs."""
        f = fired.astype(np.float32)[None, :].repeat(len(A), 0)
        Af = A * f
        u = Af @ K.T if not self.no_u else np.zeros_like(Af)
        x0b = np.where(f > 0, 1.0, x0[None, :])
        return np.stack([f, A, u, x0b], -1).astype(np.float32)

    def predict(self, row, A, fired, x0, K):
        """Mean final X of every pixel for B amplitude vectors under every candidate: (B, C, N)."""
        torch = self.torch
        mu, sd = self.stats["row"]
        r = torch.tensor(((row - mu) / sd).astype(np.float32), device="cuda")
        pix = torch.tensor(self._pix(A, fired, x0, K), device="cuda")
        B, C = pix.shape[0], self.zc.shape[0]
        out = []
        with torch.no_grad():
            for i in range(0, B, max(1, 16384 // C)):
                pb = pix[i:i + max(1, 16384 // C)]
                b = pb.shape[0]
                o = self.model(pb.repeat_interleave(C, 0), r.expand(b * C, -1), self.zc.repeat(b, 1))
                out.append(o.mean(-1).view(b, C, N_PIX).cpu().numpy())
        return np.concatenate(out)

    def p_in(self, X, targets):
        from scipy.stats import norm
        return norm.cdf((targets + TOL - X) / self.sig_m) - norm.cdf((targets - TOL - X) / self.sig_m)

    def plan(self, st, w, sweeps=2):
        """Coordinate ascent over the amplitudes of the pixels left (others idle)."""
        left = np.where(~st["done"])[0]
        fired = ~st["done"]
        row, K, x0, tg = st["row"], st["K"], st["x_read"], st["targets"]
        # start: linear compensation from the population median
        u0 = np.array([st["prior"][LEVELS.index(q)] for q in tg]) * st["sink"]
        A = np.zeros(N_PIX)
        A[left] = np.linalg.solve(K[np.ix_(left, left)], u0[left])
        A = np.array([snap(a) if f else 0.0 for a, f in zip(A, fired)])
        coarse = A_GRID_ARR[::4]
        for _ in range(sweeps):
            for i in left:
                for grid in (coarse, None):
                    if grid is None:
                        grid = A_GRID_ARR[np.abs(A_GRID_ARR - A[i]) <= 0.01 + 1e-9]
                    cand = np.repeat(A[None, :], len(grid), 0)
                    cand[:, i] = grid
                    Xp = self.predict(row, cand, fired, x0, K)                   # (G, C, N)
                    obj = (self.p_in(Xp[:, :, left], tg[left]) * w[None, :, None]).sum((1, 2))
                    A[i] = grid[int(np.argmax(obj))]
        return A

    def update(self, st, w, A, x_read):
        fired = ~st["done"]
        Xp = self.predict(st["row"], A[None, :], fired, st["x_read"], st["K"])[0]   # (C, N)
        ll = -0.5 * (((x_read[None, :] - Xp) / self.sig_lik) ** 2)[:, fired].sum(1)
        w = w * np.exp(ll - ll.max())
        return w / w.sum()


def run_model(split, n, ckpt, workers, cand_split, n_cand, sig_m, sig_lik, use_z, label):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import array_model as AM
    names, devs = GA.split_devices(split, n)
    prior = population_prior()
    planner = Planner(ckpt, cand_split, n_cand, sig_m, sig_lik, use_z)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_setup_row, devs))
        for st in rows:
            st["row"] = AM.row_features(st["dd"], st["gap"])
            st["prior"] = prior["median"]
            st["done"] = np.zeros(N_PIX, dtype=bool)
            st["x_read"] = np.ones(N_PIX)
            st["w"] = np.ones(len(planner.zc)) / len(planner.zc)
            st["hist"], st["rounds"] = [], ROUNDS + 1
            st["x_true"] = np.ones(N_PIX)
        print(f"setup {len(rows)} rows: {(time.time()-t0)/60:.1f} min", flush=True)
        for rnd in range(1, ROUNDS + 1):
            active = [st for st in rows if not st["done"].all()]
            if not active:
                break
            plans = [planner.plan(st, st["w"]) for st in active]
            jobs = [(st["dd"], st["gap"], st["X"], set(np.where(~st["done"])[0].tolist()), A, st["P1"],
                     int(SEED + 1000 * st["chain"] + 10 * rnd)) for st, A in zip(active, plans)]
            for st, A, (X, xt) in zip(active, plans, ex.map(_truth_event, jobs)):
                st["X"], st["x_true"] = X, xt
                x_read = xt + st["rng"].normal(0, READ_NOISE, N_PIX)
                fired = ~st["done"]
                st["w"] = planner.update(st, st["w"], A, x_read)
                st["x_read"] = np.where(fired, x_read, st["x_read"])
                st["done"] |= fired & (np.abs(x_read - st["targets"]) <= TOL)
                st["hist"].append(dict(A=A.tolist(), fired=np.where(fired)[0].tolist(), x_read=x_read.tolist(),
                                       w_ess=float(1 / (st["w"] ** 2).sum())))
                if st["done"].all():
                    st["rounds"] = rnd
            print(f"round {rnd}: {sum(st['done'].all() for st in rows)}/{len(rows)} rows done, "
                  f"{np.mean([st['done'].mean() for st in rows]):.3f} pixels  {(time.time()-t0)/60:.1f} min", flush=True)
    out = [dict(chain=st["chain"], strategy=label, W=st["dd"]["W"], gap=st["gap"], targets=st["targets"].tolist(),
                rounds=st["rounds"], done=float(st["done"].mean()),
                done_true=float((np.abs(st["x_true"] - st["targets"]) <= TOL).mean()),
                slots=len(st["hist"]), hist=st["hist"]) for st in rows]
    path = os.path.join(HERE, "results", f"array_program_{split}_{n}.json")
    res = json.load(open(path)) if os.path.exists(path) else dict(prior=prior, rows={})
    res["rows"][label] = out
    rd = np.array([r["rounds"] for r in out])
    line = (f"{label:14s} {rd.mean():7.2f} {np.mean(rd <= ROUNDS):6.2f} {np.mean([r['done'] for r in out]):6.3f}"
            f" {np.mean([r['done_true'] for r in out]):9.3f} {np.mean([r['slots'] for r in out]):7.1f}"
            f"   ({os.path.basename(ckpt)}, {len(planner.zc)} codes, sig_m {sig_m}, sig_lik {sig_lik})")
    print(line)
    json.dump(res, open(path, "w"))
    with open(path.replace(".json", ".log"), "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "model"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--cand_split", default="train")
    ap.add_argument("--n_cand", type=int, default=N_CAND)
    ap.add_argument("--sig_m", type=float, default=0.005)
    ap.add_argument("--sig_lik", type=float, default=0.02)
    ap.add_argument("--no_z", action="store_true")
    ap.add_argument("--label", default="model")
    ap.add_argument("--split", default="test", choices=list(GA.SPLIT_RES))
    ap.add_argument("--devices", type=int, default=100)
    ap.add_argument("--strategies", default="seq,group3,all,linear,linear_known")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.split, a.devices, a.strategies.split(","), a.workers)
    else:
        run_model(a.split, a.devices, a.ckpt, a.workers, a.cand_split, a.n_cand, a.sig_m, a.sig_lik, not a.no_z,
                  a.label)
