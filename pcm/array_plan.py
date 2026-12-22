"""Model-based row programming: the learned array model (array_model.py) as a planner, on the task of
array_program.py (same rows, targets, read noise, tolerance, budget and truth simulation).

Every round, all pixels not yet within tolerance fire in one event. Amplitudes come from coordinate ascent
on the expected number of pixels within tolerance (tolerance edges smoothed by POOL_SIG), averaged over a
posterior on the row's material. The candidates are CAND_SPLIT devices: each brings its encoder code z
and, for a --phys model, its isolated switching curve. After every round the candidates are reweighted by
the readings of all fired pixels (likelihood width POOL_SIG_LIK); one material per row.
As in linear_pool, each pixel keeps its own bisection bracket on the effective drive u_i = (K A)_i
(nominal coupling): a pixel's amplitude is only searched where its u stays inside the bracket, so a pixel
the model gets systematically wrong still converges. --no_bracket drops this.
linear_pool (array_program.py) is the same planner with the predictor replaced by linear coupling plus
the candidates' isolated curves: the two differ only in the predictor.

Usage:
  taskset -c 0-7,12-31 python -u array_plan.py --ckpt checkpoints/array_dz4_b0.001_s0.pt [--split test
      --devices 100 --n_cand 0 (all) --no_z --no_bracket --label model]
Writes results/array_program_<split>_<n>_<label>.json and appends a line to results/array_program_<split>_<n>.log.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import array_model as AM
import array_program as AP
import gen_array as GA
from array_program import A_GRID_ARR, LEVELS, N_PIX, READ_NOISE, ROUNDS, SEED, TOL

HERE = os.path.dirname(os.path.abspath(__file__))


class Planner:
    def __init__(self, ckpt, cand_split, n_cand, sig_m, sig_lik, use_z=True, bracket=True, chunk=16384):
        import torch
        self.torch = torch
        self.model, self.stats, self.no_u = AM.load(ckpt)
        self.phys = getattr(self.model, "phys", False)
        z = np.load(os.path.join(GA.OUT, f"array_{cand_split}.npz"))
        names = [str(s) for s in z["dev_names"]]
        tp = lambda n, p: np.log(p[:, names.index(n)]) if n in AM.V.LOG_PARAMS else p[:, names.index(n)]
        hid = np.stack([tp(n, z["dev"]) for n in names if n not in AM.KNOWN], -1)
        th = z["r_iso"] * (z["onset_true"] / z["onset_nom"])[:, None]
        idx = np.arange(len(hid)) if n_cand <= 0 else np.random.default_rng(0).permutation(len(hid))[:n_cand]
        mu, sd = self.stats["hid"]
        with torch.no_grad():
            h = torch.tensor(((hid[idx] - mu) / sd).astype(np.float32), device="cuda")
            zc = self.model.encode(h)[0]
        self.zc = zc if use_z else torch.zeros_like(zc)
        self.th = th[idx]                                    # (C, 3) isolated thresholds, nominal-onset units
        self.C = len(idx)
        self.sig_m, self.sig_lik, self.bracket, self.chunk = sig_m, sig_lik, bracket, chunk

    def predict(self, row, A, fired, x0, K, sink):
        """Mean final X of every pixel for B amplitude vectors under every candidate: (B, C, N)."""
        torch, C = self.torch, self.C
        B = len(A)
        f = np.repeat(fired.astype(np.float32)[None, :], B, 0)
        Af = A * f
        u = Af @ K.T
        x0b = np.where(f > 0, 1.0, x0[None, :])
        base = np.stack([f, A, np.zeros_like(u) if self.no_u else u, x0b], -1).astype(np.float32)   # (B, N, 4)
        mu_r, sd_r = self.stats["row"]
        if self.phys:
            ph = np.stack([AM.phys_x(self.th, u[b] / sink) for b in range(B)])          # (B, C, N)
            ph = np.where(f[:, None, :] > 0, ph, x0b[:, None, :])
            rows = np.concatenate([np.repeat(row[None, :], C, 0), self.th], -1)          # (C, n_row)
        else:
            rows = np.repeat(row[None, :], C, 0)
        r = torch.tensor(((rows - mu_r) / sd_r).astype(np.float32), device="cuda")
        base_t = torch.tensor(base, device="cuda")
        ph_t = torch.tensor(ph.astype(np.float32), device="cuda") if self.phys else None
        step = max(1, self.chunk // C)
        out = []
        with torch.no_grad():
            for i in range(0, B, step):
                b = min(step, B - i)
                pix = base_t[i:i + b].repeat_interleave(C, 0)                            # (b C, N, 4)
                if self.phys:
                    pix = torch.cat([pix, ph_t[i:i + b].reshape(b * C, N_PIX, 1)], -1)
                o = self.model(pix, r.repeat(b, 1), self.zc.repeat(b, 1))
                out.append(o.mean(-1).view(b, C, N_PIX).cpu().numpy())
        return np.concatenate(out)

    def plan(self, st):
        """Coordinate ascent over the amplitudes of the pixels left (others idle)."""
        left = np.where(~st["done"])[0]
        fired = ~st["done"]
        row, K, sink, x0, tg, w = st["row"], st["K"], st["sink"], st["x_read"], st["targets"], st["w"]
        A = np.zeros(N_PIX)
        d = np.array([b.d for b in st["bis"]])
        A[left] = np.linalg.solve(K[np.ix_(left, left)], d[left])
        A = np.array([AP.snap(a) if fl else 0.0 for a, fl in zip(A, fired)])
        coarse = A_GRID_ARR[::4]
        for _ in range(2):
            for i in left:
                for grid in (coarse, None):
                    if grid is None:
                        grid = A_GRID_ARR[np.abs(A_GRID_ARR - A[i]) <= 0.01 + 1e-9]
                    if self.bracket:              # keep pixel i's own effective drive inside its bracket
                        u_rest = K[i] @ (A * fired) - K[i, i] * A[i]
                        ui = u_rest + K[i, i] * grid
                        ok = (ui >= st["bis"][i].lo - 1e-9) & (ui <= st["bis"][i].hi + 1e-9)
                        if not ok.any():
                            ok = np.abs(ui - st["bis"][i].d) <= np.abs(ui - st["bis"][i].d).min() + 1e-9
                        grid = grid[ok]
                    cand = np.repeat(A[None, :], len(grid), 0)
                    cand[:, i] = grid
                    Xp = self.predict(row, cand, fired, x0, K, sink)                    # (G, C, N)
                    obj = (AP.p_within(Xp[:, :, left], tg[left], self.sig_m) * w[None, :, None]).sum((1, 2))
                    best = np.where(obj >= obj.max() - 1e-9)[0]
                    A[i] = grid[best[len(best) // 2]]
        return A

    def update(self, st, A, x_read):
        fired = ~st["done"]
        Xp = self.predict(st["row"], A[None, :], fired, st["x_read"], st["K"], st["sink"])[0]   # (C, N)
        ll = -0.5 * (((x_read[None, :] - Xp) / self.sig_lik) ** 2)[:, fired].sum(1)
        w = st["w"] * np.exp(ll - ll.max())
        return w / w.sum()


def run_model(split, n, ckpt, workers, cand_split, n_cand, sig_m, sig_lik, use_z, bracket, label, chunk=16384):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    names, devs = GA.split_devices(split, n)
    prior = AP.population_prior()
    pr_med, pr_lo, pr_hi = (np.array(prior[k]) for k in ("median", "lo", "hi"))
    planner = Planner(ckpt, cand_split, n_cand, sig_m, sig_lik, use_z, bracket, chunk)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(AP._setup_row, devs))
        for st in rows:
            lev = [LEVELS.index(q) for q in st["targets"]]
            st["row"] = AM.row_features(st["dd"], st["gap"])
            st["bis"] = [AP.Bisect(pr_med[l] * st["sink"][i], pr_lo[l] * st["sink"][i], pr_hi[l] * st["sink"][i])
                         for i, l in enumerate(lev)]
            st["done"] = np.zeros(N_PIX, dtype=bool)
            st["x_read"] = np.ones(N_PIX)
            st["w"] = np.ones(planner.C) / planner.C
            st["hist"], st["rounds"] = [], ROUNDS + 1
            st["x_true"] = np.ones(N_PIX)
        print(f"setup {len(rows)} rows: {(time.time()-t0)/60:.1f} min, {planner.C} candidates", flush=True)
        for rnd in range(1, ROUNDS + 1):
            active = [st for st in rows if not st["done"].all()]
            if not active:
                break
            plans = [planner.plan(st) for st in active]
            jobs = [(st["dd"], st["gap"], st["X"], set(np.where(~st["done"])[0].tolist()), A, st["P1"],
                     int(SEED + 1000 * st["chain"] + 10 * rnd)) for st, A in zip(active, plans)]
            for st, A, (X, xt) in zip(active, plans, ex.map(AP._truth_event, jobs)):
                st["X"], st["x_true"] = X, xt
                x_read = xt + st["rng"].normal(0, READ_NOISE, N_PIX)
                fired = ~st["done"]
                st["w"] = planner.update(st, A, x_read)
                u_app = st["K"] @ (A * fired)
                for i in np.where(fired)[0]:
                    if abs(x_read[i] - st["targets"][i]) > TOL:
                        st["bis"][i].update(u_app[i], x_read[i], st["targets"][i])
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
    path = os.path.join(HERE, "results", f"array_program_{split}_{n}_{label}.json")
    json.dump(dict(prior=prior, ckpt=ckpt, n_cand=planner.C, sig_m=sig_m, sig_lik=sig_lik, use_z=use_z,
                   bracket=bracket, rows={label: out}), open(path, "w"))
    rd = np.array([r["rounds"] for r in out])
    line = (f"{label:14s} {rd.mean():7.2f} {np.mean(rd <= ROUNDS):6.2f} {np.mean([r['done'] for r in out]):6.3f}"
            f" {np.mean([r['done_true'] for r in out]):9.3f} {np.mean([r['slots'] for r in out]):7.1f}"
            f"   ({os.path.basename(ckpt)}, {planner.C} candidates, z {'on' if use_z else 'off'},"
            f" bracket {'on' if bracket else 'off'}, sig_m {sig_m}, sig_lik {sig_lik})")
    print(line)
    with open(os.path.join(HERE, "results", f"array_program_{split}_{n}.log"), "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cand_split", default=AP.CAND_SPLIT)
    ap.add_argument("--n_cand", type=int, default=0, help="0 = every device of cand_split")
    ap.add_argument("--sig_m", type=float, default=AP.POOL_SIG)
    ap.add_argument("--sig_lik", type=float, default=AP.POOL_SIG_LIK)
    ap.add_argument("--no_z", action="store_true")
    ap.add_argument("--no_bracket", action="store_true")
    ap.add_argument("--label", default="model")
    ap.add_argument("--split", default="test", choices=list(GA.SPLIT_RES))
    ap.add_argument("--devices", type=int, default=100)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=16384, help="network inputs per forward pass (GPU memory)")
    a = ap.parse_args()
    run_model(a.split, a.devices, a.ckpt, a.workers, a.cand_split, a.n_cand, a.sig_m, a.sig_lik, not a.no_z,
              not a.no_bracket, a.label, a.chunk)
