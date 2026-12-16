"""Closed-loop multilevel programming with the early-decision model (train_v2.py --task early).

Task: program a target crystalline fraction X* in {0.25, 0.5, 0.75} on a fully crystalline GSST pixel
with one pulse of fixed amplitude, by choosing when to end it (partial amorphization).
Devices: the test chains of dataset v2 (never seen in training), rebuilt from their stored parameters;
--split val takes the validation chains instead (used in training only to pick checkpoints), for choices
that must not be made on the test devices.
Amplitude: AMP x the melting onset of a REF_W pulse computed with *nominal* GSST and cap parameters
(range midpoints) and the device's true geometry, TCR and series resistance (all measurable), so the
drive carries no information about the hidden material parameters.

Strategies (each picks an end time on a 0.1 us grid; the outcome is then simulated):
  open_true    the design surrogate given the device's true parameters (a perfectly calibrated model),
               open loop as below.
  open         plan-only early model (no sensors): the end time whose predicted final X is closest to
               X* (earliest on ties). Full RESET: the first end time predicted below RESET_STOP;
               open+20% adds the usual safety margin to that width.
  closed       early model with the heater current: the long pulse runs; at every step the model sees
               the current so far and compares "end now" with "end one step later" (one-step
               look-ahead); it ends the pulse when continuing no longer brings the prediction closer to
               X*. Full RESET: end at the first step predicted below RESET_STOP. Observations up to t
               do not depend on the drive after t, so they come from one long-pulse simulation.
  closed_IR    the same, observing the current and the 1550 nm reflectance.
  *_hist       the same with the multi-event model (train_chain.py), given the device's last three
               events of dataset v2 as history.
  oracle       the simulator itself, by bisection on the end time (the best single pulse on the grid).

Usage (pin the cores):
  taskset -c 0-7,12-31 python -u closed_loop.py sweep            # final X vs width, few devices
  taskset -c 0-7,12-31 python -u closed_loop.py run --devices 120
  taskset -c 0-7,12-31 python -u closed_loop.py plans --devices 120 --split val   # only the long pulses
Writes data/closed_loop/ (simulations) and results/closed_loop.json; files of the validation split carry
the suffix _val (tag()).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import gen_dataset_v2 as G
from pcm_sim import Device

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_V2 = os.path.join(HERE, "data", "v2", "pcm_switch_v2.npz")
OUT = os.path.join(HERE, "data", "closed_loop")
SPLIT = "test"                             # device split of test_devices() and tag(); scripts set it from --split
SPLIT_CHAIN = dict(val=8, test=9)          # chain % 10, as train_v2.V2Data's splits
T_ON, RISE, FALL = 1e-6, 20e-9, 20e-9
W_GRID = np.round(np.arange(0.5e-6, 25e-6 + 1e-12, 0.1e-6), 12)      # decisions every 0.1 us (one step)
TARGETS = (0.0, 0.25, 0.5, 0.75)          # 0.0 = full RESET (success: X <= RESET_OK) with the shortest pulse
RESET_OK, RESET_STOP = 0.05, 0.03
AMP, REF_W = 1.15, 5e-6

# nominal values of the hidden material parameters (range midpoints; log-midpoints for log-sampled)
NOMINAL = dict(sin_cp=1165.5, Tm=892.5, k_am=0.20, k_cr=0.48, k_cr_hot=0.65, k_liq=np.sqrt(0.2 * 2.0),
               rhocp_scale=1.0, cp_high_scale=1.0, dHf=135e3, G_tbc_pcm=np.sqrt(10e6 * 100e6), T_nose=820.0,
               tau_nose=np.sqrt(3e-3 * 30e-3), tau_low=np.sqrt(0.5 * 100.0), u_max=np.sqrt(1e-4 * 0.1),
               nuc_sigma=0.5, nk_mix=0.0, n_am_shift=0.1)


def tag(n):
    """File-name part for the first n devices of SPLIT: "120" for the test split, "120_val" for validation."""
    return f"{n}" if SPLIT == "test" else f"{n}_{SPLIT}"


def test_devices(n):
    """Device parameter dicts of the first n chains of SPLIT (test: chain % 10 == 9; val: 8)."""
    d = np.load(DATA_V2)
    meta = json.loads(str(d["meta"]))
    first = (d["event"] == 0) & (d["chain"] % 10 == SPLIT_CHAIN[SPLIT])
    chains, devs = d["chain"][first][:n], d["dev"][first][:n]
    return [(int(c), dict(zip(meta["dev_names"], map(float, v)))) for c, v in zip(chains, devs)]


def amplitude(dd):
    """AMP x the onset of a REF_W pulse for the nominal material (true geometry and electrics)."""
    nom = dict(dd, **NOMINAL)
    onset_nom = G.Onset(Device(G.device_params(nom)))(REF_W)
    return AMP * onset_nom, onset_nom


def rows_for(width, P):
    return [(T_ON, RISE, width, FALL, P, 0.0)]


def simulate(dev, width, P):
    """One event from a fully crystalline film; the record in the dataset-shard format."""
    X0 = np.ones((dev.nxp, dev.nzp))
    T0 = np.full((dev.nx, dev.nz), dev.p.T0)
    R0, _ = dev.reflectance(X0, T0)
    R0b = dev.reflectance_probes(X0, T0)["band"]
    rows = rows_for(width, P)
    ev = G.run_event(dev, rows, X0)
    pulses = np.zeros((6, 6))
    pulses[0] = rows[0]
    return dict(X0_norm=G.to_norm_grid(dev, X0), X0_mean=1.0, R0=R0, R0_band=R0b, pulses=pulses, n_pulses=1,
                family=0, init=0, set_T=0.0, set_t=0.0, onset_10us=0.0, resp=np.zeros((400, 2)),
                **{k: v for k, v in ev.items() if k != "X_final"})


# ----------------------------------------------------------------------------- sweep
def _sweep_job(args):
    c, dd, amp_factors, widths = args
    dev = Device(G.device_params(dd))
    _, onset_nom = amplitude(dd)
    onset_true = G.Onset(dev)(REF_W)
    out = []
    for a in amp_factors:
        for w in widths:
            r = simulate(dev, w, a * onset_nom)
            out.append((c, a, w, r["Xf_mean"], r["T_pcm_peak"], r["T_heater_peak"]))
    return dd["W"], onset_true / onset_nom, out


def sweep(n, workers):
    widths = [1e-6, 2e-6, 4e-6, 7e-6, 10e-6, 15e-6, 20e-6, 25e-6]
    jobs = [(c, dd, (1.05, 1.15, 1.3), widths) for c, dd in test_devices(n)]
    with ProcessPoolExecutor(workers) as ex:
        for W, ratio, out in ex.map(_sweep_job, jobs):
            print(f"W {W * 1e6:6.1f} um  true/nominal onset {ratio:.2f}")
            for a in (1.05, 1.15, 1.3):
                xs = [f"{x:4.2f}{'!' if max(tp, th) > 1300 else ' '}" for c, aa, w, x, tp, th in out if aa == a]
                print(f"   amp {a:.2f}: " + " ".join(xs))
    print("widths (us):", [w * 1e6 for w in widths], "  ! = overdrive (> 1300 K)")


# ----------------------------------------------------------------------------- run
def _long_job(args):
    c, dd = args
    dev = Device(G.device_params(dd))
    P, onset_nom = amplitude(dd)
    onset_true = G.Onset(dev)(REF_W)
    rec = simulate(dev, W_GRID[-1], P)
    rec.update(chain=c, event=0, dev=np.array([dd[n] for n in G.DEV_NAMES]))
    return c, P, onset_nom, onset_true, rec


def save_records(recs, path):
    arrays = dict(trace=np.stack([r["trace"] for r in recs]).astype(np.float32),
                  X0=np.stack([r["X0_norm"] for r in recs]).astype(np.float32),
                  Xf=np.stack([r["Xf_norm"] for r in recs]).astype(np.float32),
                  Tpeak=np.stack([r["Tpeak_norm"] for r in recs]).astype(np.float32),
                  tabove=np.stack([r["tabove_norm"] for r in recs]).astype(np.float32),
                  dev=np.stack([r["dev"] for r in recs]), pulses=np.stack([r["pulses"] for r in recs]),
                  resp=np.stack([r["resp"] for r in recs]).astype(np.float32))
    scal = {k: np.array([r[k] for r in recs]) for k in G.SCALARS}
    meta = json.loads(str(np.load(DATA_V2)["meta"]))
    np.savez_compressed(path, meta=json.dumps(meta), **arrays, **scal)


class Plans:
    """Model inputs for "end the pulse at W_GRID[i]" on each device, observed up to step n_obs, in the
    form train_v2.make_inputs expects. Built from the long-pulse simulation (train_v2.V2Data) with the
    normalization of the training split of dataset v2."""

    def __init__(self, V, path, device, known=None):
        import torch
        self.torch = torch
        Dl = V.V2Data(path, dev=device, known=known)
        D0 = V.V2Data(DATA_V2, dev="cpu")
        tr = D0.idx["train"]
        mu, sd = D0.tparams[tr].mean(0), D0.tparams[tr].std(0) + 1e-9
        Dl.params = ((Dl.tparams - mu) / sd).astype(np.float32)
        mu, sd = D0.extra[tr].mean(0), D0.extra[tr].std(0) + 1e-9
        Dl.extra_n = ((Dl.extra - mu) / sd).astype(np.float32)
        self.Dl, self.T, self.dt, self.device, self.known_cols = Dl, Dl.T, Dl.dt, device, Dl.known_cols
        self.edges = np.arange(self.T + 1) * self.dt
        # P_nom / P_max of "end at W_GRID[i]", one row per end time (shared by all devices)
        self.P_shape = np.stack([G.pulse_interval_means(G.make_pulse(rows_for(w, 1.0)), self.edges) for w in W_GRID])

    def build(self, dev_i, end_idx, n_obs):
        """Entries (device dev_i[e], end W_GRID[end_idx[e]], observed through step n_obs[e])."""
        torch, Dl = self.torch, self.Dl
        g = lambda a: torch.tensor(np.asarray(a), device=self.device)
        P_long = Dl.P_nom[dev_i]                                                          # (E, T)
        P_tr = self.P_shape[end_idx] * Dl.P_nom[dev_i].max(1, keepdims=True)
        ratio = np.where(P_long > 0, np.clip(P_tr / np.maximum(P_long, 1e-30), 0, 1), 0.0)
        drive = Dl.drive[dev_i].copy()
        drive[:, :, 0] *= np.sqrt(ratio)
        drive[:, :, 1] *= ratio
        t_s = Dl.t_s[dev_i]
        t_e = T_ON + RISE + W_GRID[end_idx] + FALL
        f = (n_obs * self.dt - t_s) / (t_e - t_s) - 1e-6
        self.g_drive = g(drive.astype(np.float32))
        self.g_trace = g(Dl.trace[dev_i])
        self.g_params = g(Dl.params[dev_i])
        self.g_extra_n = g(Dl.extra_n[dev_i])
        self.g_X0 = g(Dl.X0[dev_i])
        self.g_ts, self.g_te = g(t_s.astype(np.float32)), g(t_e.astype(np.float32))
        return g(f.astype(np.float32))


def predict_plans(model, V, plans, dev_i, end_idx, n_obs, args, ctx=None, bs=None):
    """Predicted final X mean and overdrive probability for each entry."""
    torch = plans.torch
    bs = bs or (96 if ctx is not None else 512)
    xs, rs = [], []
    model.eval()
    with torch.no_grad():
        for a in range(0, len(dev_i), bs):
            sl = slice(a, a + bs)
            f = plans.build(dev_i[sl], end_idx[sl], n_obs[sl])
            idx = torch.arange(len(f), device=f.device)
            x, s, X0 = V.make_inputs(plans, idx, args, f)
            if ctx is None:
                o = model(x, s, X0)
            else:
                cs, cst, cm = ctx
                b = torch.tensor(dev_i[sl], device=f.device)
                o = model(x, s, X0, cs[b], cst[b], cm[b])   # bs: context adds 5 sequences per entry
            xs.append(o["fin_mu"][:, 0].float().cpu().numpy())
            rs.append(torch.sigmoid(o["risk"]).float().cpu().numpy())
    return np.concatenate(xs), np.concatenate(rs)


def decide(V, plans, n_dev, device, hist=None):
    """End-time indices per strategy, device and target."""
    import torch
    from types import SimpleNamespace
    ck = lambda obs: os.path.join(HERE, "checkpoints", f"v2_early_{obs}_anchored_none_s0.pt")
    dl = plans.Dl
    nW = len(W_GRID)
    a_plan = SimpleNamespace(task="early", obs="", obs_list=[], head="anchored")
    a_I = SimpleNamespace(task="early", obs="I", obs_list=["I"], head="anchored")
    models = {}
    a_IR = SimpleNamespace(task="early", obs="I,R1550", obs_list=["I", "R1550"], head="anchored")
    a_des = SimpleNamespace(task="design", obs="", obs_list=[], head="anchored")
    if hist is None:
        for name, a, path in (("open", a_plan, ck("none")), ("closed", a_I, ck("I")), ("closed_IR", a_IR, ck("I+R1550")),
                              ("open_true", a_des, os.path.join(HERE, "checkpoints",
                                                                "v2_design_none_anchored_none_s0.pt"))):
            m = V.GRUNet(V.n_inputs(a), V.static_dim(dl, a), True, "anchored", 0).to(device)
            m.load_state_dict(torch.load(path, map_location=device))
            models[name] = (m, a, None)
    else:
        m, ctx = hist
        models["open_hist"] = (m, a_I, ctx)      # f = 0: nothing beyond the pre-pulse value
        models["closed_hist"] = (m, a_I, ctx)
    out = {}
    dev_all = np.repeat(np.arange(n_dev), nW)
    end_all = np.tile(np.arange(nW), n_dev)
    t_s = dl.t_s[dev_all]
    for name, (m, a, ctx) in models.items():
        if name.startswith("open"):
            n_obs = np.floor(t_s / plans.dt + 1e-6).astype(int)                       # nothing observed
            x, r = predict_plans(m, V, plans, dev_all, end_all, n_obs, a, ctx)
            x = x.reshape(n_dev, nW)
            ch = {}
            for X in TARGETS:
                if X == 0.0:
                    below = x <= RESET_STOP
                    ch[X] = np.where(below.any(1), below.argmax(1), nW - 1)
                else:
                    ch[X] = np.abs(x - X).argmin(1)
            out[name] = ch
            if name == "open":
                out["open+20%"] = {0.0: np.minimum(np.searchsorted(W_GRID, W_GRID[ch[0.0]] * 1.2 - 1e-12), nW - 1)}
        else:   # decision at t_k = T_ON + RISE + W_GRID[k]: observed through floor(t_k / dt) steps
            n_obs = np.floor((T_ON + RISE + W_GRID[end_all]) / plans.dt + 1e-6).astype(int)
            x_now, r_now = predict_plans(m, V, plans, dev_all, end_all, n_obs, a, ctx)
            nxt = np.minimum(end_all + 1, nW - 1)
            x_next, _ = predict_plans(m, V, plans, dev_all, nxt, n_obs, a, ctx)
            x_now, x_next = x_now.reshape(n_dev, nW), x_next.reshape(n_dev, nW)
            ch = {}
            for X in TARGETS:
                stop = (x_now <= RESET_STOP) if X == 0.0 else (np.abs(x_now - X) <= np.abs(x_next - X)) & (x_now <= X + 0.5 * np.abs(1 - X))
                stop[:, -1] = True
                ch[X] = stop.argmax(1)
            out[name] = ch
    return out


def _outcome_job(args):
    """Simulate the chosen end times and bisect the simulator for the oracle."""
    c, dd, P, picks = args
    dev = Device(G.device_params(dd))
    cache = {}

    def run(i):
        if i not in cache:
            r = simulate(dev, W_GRID[i], P)
            cache[i] = (r["Xf_mean"], max(r["T_pcm_peak"], r["T_heater_peak"]))
        return cache[i]

    res = {name: {X: (int(i), *run(int(i))) for X, i in ch.items()} for name, ch in picks.items()}
    oracle = {}
    for X in TARGETS:
        thr = RESET_OK if X == 0.0 else X
        nW = len(W_GRID)
        if run(nW - 1)[0] > thr:
            oracle[X] = (nW - 1, *run(nW - 1))
            continue
        lo, hi = 0, nW - 1                   # X(W_GRID[hi]) <= thr; find the first such index
        if run(lo)[0] <= thr:
            hi = lo
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if run(mid)[0] <= thr:
                hi = mid
            else:
                lo = mid
        best = hi if X == 0.0 or abs(run(hi)[0] - X) <= abs(run(lo)[0] - X) else lo
        oracle[X] = (best, *run(best))
    res["oracle"] = oracle
    return c, res, len(cache)


def chain_context(V, n_chains_ids, device):
    """Multi-event model and the context (last three events of each device's chain in dataset v2)."""
    import torch
    import train_chain as TC
    ckp = os.path.join(HERE, "checkpoints", "chain_xf_s0.pt")
    if not os.path.exists(ckp):
        return None
    C = TC.ChainData(DATA_V2)
    C.finalize(C.D.idx["train"])
    from types import SimpleNamespace
    a = SimpleNamespace(task="early", obs="I", obs_list=["I"], head="anchored")
    m = TC.ChainNet(C.g_ctx_static.shape[1], V.static_dim(C.D, a), len(C.D.hidden_cols)).to(device)
    m.load_state_dict(torch.load(ckp, map_location=device))
    K = 3
    idx = torch.tensor(np.stack([C.ev[c, 6 - K:6][::-1] for c in n_chains_ids]), device=device)  # most recent first
    seq = torch.zeros((len(n_chains_ids), TC.K_MAX) + C.g_ctx_seq.shape[1:], device=device)
    st = torch.zeros((len(n_chains_ids), TC.K_MAX, C.g_ctx_static.shape[1]), device=device)
    seq[:, :K], st[:, :K] = C.g_ctx_seq[idx], C.g_ctx_static[idx]
    mask = torch.zeros((len(n_chains_ids), TC.K_MAX), dtype=torch.bool, device=device)
    mask[:, :K] = True
    return m, (seq, st, mask)


def report(dev_info, outcomes):
    rows = {}
    for name in outcomes[0][1]:
        for X in TARGETS:
            r = np.array([o[name][X] for _, o in outcomes if name in o and X in o[name]])
            if not len(r):
                continue
            xf, Tp, w = r[:, 1], r[:, 2], W_GRID[r[:, 0].astype(int)]
            if X == 0.0:
                rows[(name, X)] = dict(n=len(r), success=float((xf <= RESET_OK).mean()), mean_Xf=float(xf.mean()),
                                       width_us=float(w.mean() * 1e6), peak_T=float(Tp.mean()),
                                       overdrive=float((Tp > 1300).mean()))
            else:
                err = np.abs(xf - X)
                rows[(name, X)] = dict(n=len(r), mae=float(err.mean()), within_0p1=float((err <= 0.1).mean()),
                                       median_err=float(np.median(err)), overdrive=float((Tp > 1300).mean()))
    return rows


def build_long(n, workers):
    """The longest pulse of the grid on the first n devices of SPLIT (the input Plans is built from), cached.
    Returns its path and the per-device drive info."""
    os.makedirs(OUT, exist_ok=True)
    long_path = os.path.join(OUT, f"long_{tag(n)}.npz")
    info_path = os.path.join(OUT, f"long_{tag(n)}.json")
    if not os.path.exists(long_path):
        t0 = time.time()
        with ProcessPoolExecutor(workers) as ex:
            got = list(ex.map(_long_job, test_devices(n)))
        save_records([g[4] for g in got], long_path)
        json.dump([dict(chain=c, P=P, onset_nom=on, onset_true=ot) for c, P, on, ot, _ in got], open(info_path, "w"))
        print(f"long pulses: {len(got)} devices, {time.time() - t0:.0f} s", flush=True)
    return long_path, json.load(open(info_path))


def run(n, workers):
    import torch
    import train_v2 as V
    devs = test_devices(n)
    t0 = time.time()
    long_path, info = build_long(n, workers)
    device = "cuda"
    plans = Plans(V, long_path, device)
    picks = decide(V, plans, len(devs), device)
    hist = chain_context(V, [c for c, _ in devs], device)
    if hist is not None:
        picks.update(decide(V, plans, len(devs), device, hist))
    print(f"decisions: {sorted(picks)}  ({time.time() - t0:.0f} s)", flush=True)
    jobs = [(c, dd, inf["P"], {name: {X: int(ch[X][i]) for X in ch} for name, ch in picks.items()})
            for i, ((c, dd), inf) in enumerate(zip(devs, info))]
    with ProcessPoolExecutor(workers) as ex:
        outcomes = [(c, res) for c, res, _ in ex.map(_outcome_job, jobs)]
    rows = report(info, outcomes)
    print(f"outcomes ({time.time() - t0:.0f} s)")
    for (name, X), r in rows.items():
        print(f"  {name:12s} X* {X:4.2f}  " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                      for k, v in r.items()))
    ratio = np.array([i["onset_true"] / i["onset_nom"] for i in info])
    out = dict(devices=n, amp=AMP, ref_w=REF_W, onset_ratio=dict(mean=float(ratio.mean()), sd=float(ratio.std()),
               min=float(ratio.min()), max=float(ratio.max())),
               rows=[dict(strategy=k[0], target=k[1], **v) for k, v in rows.items()],
               outcomes={str(c): {name: {str(X): v for X, v in o.items()} for name, o in res.items()}
                         for c, res in outcomes})
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    name = "closed_loop.json" if SPLIT == "test" else f"closed_loop_{SPLIT}.json"
    json.dump(out, open(os.path.join(HERE, "results", name), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sweep", "run", "plans"])
    ap.add_argument("--devices", type=int, default=8)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--split", choices=tuple(SPLIT_CHAIN), default="test")
    args = ap.parse_args()
    global SPLIT
    SPLIT = args.split
    if args.cmd == "sweep":
        sweep(args.devices, args.workers)
    elif args.cmd == "plans":
        build_long(args.devices, args.workers)
    else:
        run(args.devices, args.workers)


if __name__ == "__main__":
    main()
