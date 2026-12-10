"""Generate PCM-switching time series with pcm_sim, the dataset for sequence models (v1).

One sample is one switching event on a GSST pixel over a doped-Si microheater. The stack is
the one validated against Aryana et al. 2023 (see VALIDATION.md). The heater is driven by
voltage, and its resistance rises with temperature (TCR).

  static inputs  heater width W [m]; initial crystalline map X0 on a normalized grid (32 x 16:
                 lateral s = x / half PCM width, vertical u = depth / PCM thickness)
  drive input    nominal power P_nom(t) [W/m], proportional to V(t)^2. Interval averages on the
                 output grid: u_k = mean of P_nom over [t_k, t_k + dt).
  outputs        on t_k = k * 0.1 us, k = 0..499:
                 dissipated power, heater T, GSST mean/max T, crystalline fraction, molten
                 fraction, 1550 nm reflectance. Final crystalline map after the device has
                 cooled below 500 K.

Events come in chains on one device. Event k starts from the settled state of event k-1,
except that with probability P_RESET it starts fully crystalline, as after a long anneal.
Split train/val/test by chain.

Usage (pin the cores):
  taskset -c 0-7,12-31 python -u gen_dataset.py table              # melting-threshold table
  taskset -c 0-7,12-31 python -u gen_dataset.py gen --chains 3000 --workers 26
  python gen_dataset.py merge
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from pcm_sim import Device, Params, Pulse

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "v1")
DT, NT = 0.1e-6, 500                      # output grid: 0 .. 49.9 us
T_WIN = DT * NT
NS, NU = 32, 16                           # normalized map grid
W_RANGE = (3e-6, 30e-6)
EVENTS_PER_CHAIN, P_RESET = 4, 0.4
CHANNELS = ["P_nom", "P_diss", "T_heater", "T_pcm_mean", "T_pcm_max", "X_mean", "liq_frac", "R"]
T_SETTLE, T_SETTLE_MAX = 500.0, 1e-3


def device_params(W, **kw):
    base = dict(w_heater=W, tcr=1e-3, t_sub=200e-6, x_max_factor=max(5.0, 100e-6 / W),
                h_x_fine=min(100e-9, max(10e-9, W / 200)), h_x_pcm=min(1e-6, max(25e-9, W / 60)),
                h_x_far=20e-6, h_z_pcm=7e-9)
    base.update(kw)
    return Params(**base)


# ----------------------------------------------------------------------------- thresholds
TABLE_W = [3e-6, 6e-6, 12e-6, 30e-6]
TABLE_WIDTH = [0.3e-6, 1e-6, 3e-6, 10e-6]


def _melt_at(dev, P, width):
    pulse = Pulse.trapezoid(0.1e-6, 50e-9, width, 50e-9, P)
    r = dev.simulate(pulse, 0.2e-6 + width + 1.5e-6)
    return dev.melt_fraction(r["T_peak"])


def _threshold_job(args):
    W, width, target = args
    dev = Device(device_params(W))
    p_guess = 1.5e5 * (W / 200e-6) * (10e-6 / width) ** 0.5
    lo, hi = 0.2 * p_guess, 0.4 * p_guess
    while _melt_at(dev, hi, width) < target:      # bracket
        lo, hi = hi, hi * 1.6
    while _melt_at(dev, lo, width) >= target:
        lo, hi = lo / 1.6, lo
    for _ in range(9):
        mid = np.sqrt(lo * hi)
        if _melt_at(dev, mid, width) < target:
            lo = mid
        else:
            hi = mid
    return W, width, target, float(np.sqrt(lo * hi))


def build_table(workers):
    jobs = [(W, w, f) for W in TABLE_W for w in TABLE_WIDTH for f in (0.05, 0.95)]
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for W, w, f, P in ex.map(_threshold_job, jobs):
            out[f"{W:.1e}|{w:.1e}|{f}"] = P
            print(f"W {W * 1e6:5.1f} um  width {w * 1e6:5.1f} us  melt {f:.2f}: P_nom {P / 1e3:8.2f} mW/um", flush=True)
    os.makedirs(DATA, exist_ok=True)
    json.dump(dict(W=TABLE_W, width=TABLE_WIDTH, P=out), open(os.path.join(DATA, "threshold_table.json"), "w"), indent=1)


class Thresholds:
    """log-log bilinear interpolation of the melting-threshold table (onset: 5 %, full: 95 % melted)."""

    def __init__(self, path=None):
        d = json.load(open(path or os.path.join(DATA, "threshold_table.json")))
        self.lW, self.lw = np.log(d["W"]), np.log(d["width"])
        grid = lambda f: np.array([[np.log(d["P"][f"{W:.1e}|{w:.1e}|{f}"]) for w in d["width"]] for W in d["W"]])
        self.g_on, self.g_full = grid(0.05), grid(0.95)

    def _interp(self, g, W, width):
        x = np.clip(np.log(W), self.lW[0], self.lW[-1])
        y = np.log(width)                         # linear extrapolation in log-log outside the table
        i = int(np.clip(np.searchsorted(self.lW, x) - 1, 0, len(self.lW) - 2))
        j = int(np.clip(np.searchsorted(self.lw, y) - 1, 0, len(self.lw) - 2))
        tx = (x - self.lW[i]) / (self.lW[i + 1] - self.lW[i])
        ty = (y - self.lw[j]) / (self.lw[j + 1] - self.lw[j])
        return float(np.exp((1 - tx) * ((1 - ty) * g[i, j] + ty * g[i, j + 1])
                            + tx * ((1 - ty) * g[i + 1, j] + ty * g[i + 1, j + 1])))

    def onset(self, W, width):
        return self._interp(self.g_on, W, width)

    def full(self, W, width):
        return self._interp(self.g_full, W, width)


# ----------------------------------------------------------------------------- sampling
def sample_drive(rng, W, thr: Thresholds):
    """1-3 trapezoidal pulses; amplitudes relative to the melting threshold of this device."""
    n = rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15])
    for _ in range(100):
        t = rng.uniform(0.5e-6, 2e-6)
        rows = []
        for k in range(n):
            width = np.exp(rng.uniform(np.log(0.3e-6), np.log(10e-6)))
            rise = np.exp(rng.uniform(np.log(10e-9), np.log(300e-9)))
            fall = np.exp(rng.uniform(np.log(10e-9), np.log(5e-6)))
            p_on = thr.onset(W, width)
            m_max = min(1.8, 1.1 * thr.full(W, width) / p_on)
            m = np.exp(rng.uniform(np.log(0.7), np.log(m_max)))
            rows.append((t, rise, width, fall, m * p_on, m))
            t += rise + width + fall + np.exp(rng.uniform(np.log(0.2e-6), np.log(8e-6)))
        if rows[-1][0] + rows[-1][1] + rows[-1][2] + rows[-1][3] < 32e-6:
            return rows
        n = max(1, n - 1)
    raise RuntimeError("could not place pulses")


def make_pulse(rows):
    return Pulse.concat([Pulse.trapezoid(t, r, w, f, a) for t, r, w, f, a, _ in rows])


# ----------------------------------------------------------------------------- resampling
def to_norm_grid(dev, X):
    """Crystalline map on the native PCM cells -> normalized (NS, NU) grid."""
    a_p = 0.5 * dev.p.w_heater * dev.p.pcm_frac
    xs = dev.xc[: dev.nxp] / a_p
    zs = (dev.zc[dev.jp0:dev.jp1] - dev.ze[dev.jp0]) / (dev.ze[dev.jp1] - dev.ze[dev.jp0])
    s = (np.arange(NS) + 0.5) / NS
    u = (np.arange(NU) + 0.5) / NU
    tmp = np.array([np.interp(u, zs, X[i]) for i in range(dev.nxp)])          # (nxp, NU)
    return np.array([np.interp(s, xs, tmp[:, j]) for j in range(NU)]).T       # (NS, NU)


def interval_means(t_steps, P_steps, grid_edges):
    """Average of a piecewise-constant signal (P_steps[i] on (t_steps[i-1], t_steps[i]]) over each interval."""
    E = np.concatenate([[0.0], np.cumsum(P_steps[1:] * np.diff(t_steps))])
    Eg = np.interp(grid_edges, t_steps, E)
    return np.diff(Eg) / np.diff(grid_edges)


def pulse_interval_means(pulse, grid_edges):
    tf = np.union1d(np.linspace(grid_edges[0], grid_edges[-1], 200001), pulse.breakpoints)
    tf = tf[(tf >= grid_edges[0]) & (tf <= grid_edges[-1])]
    pf = pulse(tf)
    E = np.concatenate([[0.0], np.cumsum(0.5 * (pf[1:] + pf[:-1]) * np.diff(tf))])
    return np.diff(np.interp(grid_edges, tf, E)) / np.diff(grid_edges)


def run_event(dev, rows, X0):
    pulse = make_pulse(rows)
    r = dev.simulate(pulse, T_WIN + DT, X0=X0)
    tg = np.arange(NT) * DT
    edges = np.arange(NT + 1) * DT
    out = np.empty((NT, len(CHANNELS)), dtype=np.float64)
    out[:, 0] = pulse_interval_means(pulse, edges)
    out[:, 1] = interval_means(r["t"], r["P"], edges)
    for c, key in enumerate(["T_heater", "T_pcm_mean", "T_pcm_max", "X_mean", "liq_frac", "R"], start=2):
        out[:, c] = np.interp(tg, r["t"], r[key])
    X, T = r["X_final"], r["T_final"]
    n_steps, wall = r["n_steps"], r["wall_s"]
    melted = r["melted"].copy()
    t_extra = 0.0
    while T[dev.pcm].max() > T_SETTLE and t_extra < T_SETTLE_MAX:     # let the device cool
        span = 50e-6 if t_extra < 100e-6 else 200e-6
        rs = dev.simulate(Pulse(np.array([0.0]), np.array([0.0])), span, X0=X, T_init=T)
        X, T = rs["X_final"], rs["T_final"]
        melted |= rs["melted"]
        n_steps += rs["n_steps"]
        wall += rs["wall_s"]
        t_extra += span
    w_p = dev.dx_p[:, None] * dev.dz_p[None, :]
    w_p = w_p / w_p.sum()
    R_f, _ = dev.reflectance(X, np.full_like(T, dev.p.T0))
    return dict(trace=out, X_final=X, Xf_norm=to_norm_grid(dev, X), Xf_mean=float((X * w_p).sum()),
                R_final=R_f, melt_frac=float((melted * w_p).sum()), amorph_frac=float(((X < 0.5) * w_p).sum()),
                n_steps=n_steps, wall=wall, settled=bool(T[dev.pcm].max() <= T_SETTLE), t_extra=t_extra)


def run_chain(chain_id, seed_base=12345):
    rng = np.random.default_rng([seed_base, chain_id])
    thr = Thresholds()
    W = float(np.exp(rng.uniform(np.log(W_RANGE[0]), np.log(W_RANGE[1]))))
    dev = Device(device_params(W))
    X = np.ones((dev.nxp, dev.nzp))
    w_p = dev.dx_p[:, None] * dev.dz_p[None, :]
    w_p = w_p / w_p.sum()
    recs = []
    for k in range(EVENTS_PER_CHAIN):
        if k > 0 and rng.random() < P_RESET:
            X = np.ones((dev.nxp, dev.nzp))
        rows = sample_drive(rng, W, thr)
        R0, _ = dev.reflectance(X, np.full((dev.nx, dev.nz), dev.p.T0))
        X0_norm, X0_mean = to_norm_grid(dev, X), float((X * w_p).sum())
        ev = run_event(dev, rows, X)
        pulses = np.zeros((3, 6))
        pulses[: len(rows)] = np.array(rows)
        recs.append(dict(chain=chain_id, event=k, W=W, X0_norm=X0_norm, X0_mean=X0_mean, R0=R0,
                         pulses=pulses, n_pulses=len(rows), **{k_: v for k_, v in ev.items() if k_ != "X_final"}))
        X = ev["X_final"]
    return recs


def _chain_job(args):
    chain_ids, shard_path = args
    recs = []
    t0 = time.time()
    for c in chain_ids:
        recs.extend(run_chain(c))
    keys_arr = dict(
        trace=np.stack([r["trace"] for r in recs]).astype(np.float32),
        X0=np.stack([r["X0_norm"] for r in recs]).astype(np.float32),
        Xf=np.stack([r["Xf_norm"] for r in recs]).astype(np.float32),
        pulses=np.stack([r["pulses"] for r in recs]).astype(np.float64))
    scal = {k: np.array([r[k] for r in recs]) for k in
            ("chain", "event", "W", "X0_mean", "Xf_mean", "R0", "R_final", "melt_frac", "amorph_frac",
             "n_pulses", "n_steps", "wall", "settled", "t_extra")}
    np.savez_compressed(shard_path, **keys_arr, **scal)
    return shard_path, len(recs), time.time() - t0


def generate(n_chains, workers, chains_per_shard=10, start=0, out=DATA):
    os.makedirs(os.path.join(out, "shards"), exist_ok=True)
    jobs = []
    for s in range(start, start + n_chains, chains_per_shard):
        path = os.path.join(out, "shards", f"shard_{s:06d}.npz")
        if not os.path.exists(path):
            jobs.append((list(range(s, min(s + chains_per_shard, start + n_chains))), path))
    print(f"{len(jobs)} shards to run on {workers} workers", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_chain_job, j) for j in jobs]
        for f in as_completed(futs):
            path, n, dt = f.result()
            done += 1
            if done % 10 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} shards, {el / 60:.1f} min elapsed, "
                      f"ETA {el / done * (len(jobs) - done) / 60:.1f} min", flush=True)


def merge(dirs=(DATA,), out_path=os.path.join(DATA, "pcm_switch_v1.npz")):
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "shards", "shard_*.npz")))
    parts = [dict(np.load(f)) for f in files]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.lexsort((out["event"], out["chain"]))
    out = {k: v[order] for k, v in out.items()}
    meta = dict(channels=CHANNELS, dt=DT, nt=NT, map_grid=[NS, NU], W_range=W_RANGE,
                events_per_chain=EVENTS_PER_CHAIN, p_reset=P_RESET, units=dict(
                    P_nom="W/m", P_diss="W/m", T="K", R="1550 nm normal incidence", W="m"),
                params={k: (v if not isinstance(v, complex) else [v.real, v.imag])
                        for k, v in vars(device_params(10e-6)).items() if k != "w_heater"},
                note="validated stack (VALIDATION.md); kinetics and optics are assumptions")
    np.savez_compressed(out_path, meta=json.dumps(meta, default=str), **out)
    n = len(out["chain"])
    print(f"merged {len(files)} shards: {n} events from {len(np.unique(out['chain']))} chains -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "gen", "merge", "test"])
    ap.add_argument("--chains", type=int, default=3000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--out", default=DATA, help="output folder for gen")
    ap.add_argument("--dirs", nargs="*", default=[DATA], help="shard folders to merge")
    ap.add_argument("--merged", default=os.path.join(DATA, "pcm_switch_v1.npz"))
    args = ap.parse_args()
    if args.cmd == "table":
        build_table(args.workers)
    elif args.cmd == "gen":
        generate(args.chains, args.workers, start=args.start, out=args.out)
    elif args.cmd == "merge":
        merge(args.dirs, args.merged)
    elif args.cmd == "test":
        t0 = time.time()
        recs = run_chain(0)
        for r in recs:
            tr = r["trace"]
            print(f"chain 0 ev {r['event']}: W {r['W'] * 1e6:.1f} um, pulses {r['n_pulses']}, "
                  f"X0 {r['X0_mean']:.3f} -> Xf {r['Xf_mean']:.3f}, melt {r['melt_frac']:.3f}, "
                  f"Tmax {tr[:, 4].max():.0f} K, R {r['R0']:.3f} -> {r['R_final']:.3f}, "
                  f"steps {r['n_steps']}, {r['wall']:.1f} s, settle +{r['t_extra'] * 1e6:.0f} us")
        print(f"total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
