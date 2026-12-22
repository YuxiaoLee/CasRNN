"""Feasibility check for a learned world model of a PCM strip-pixel row: does the row's next state depend on
history that a compact physics model does not carry?

Unlike gen_array.py, fired pixels are NOT erased first: every pulse lands on whatever partial state the
earlier pulses left. Each event fires a random subset of the 8 pixels together with one pulse type:
  L  20 us pulse (lateral-stripe partial states in thin films)
  S  2 us pulse (buried amorphous layer)
drives aimed across the isolated pixel's transition through the row's linear thermal coupling (as
gen_array's targeted events). The full simulation (pcm_array.run_event) is compared with two compact
models that are given everything a physicist could calibrate on this device (true material, true coupling):
  scalar  per-pixel crystalline fraction only: effective drive r_eff = (S P)_i / (S_iso onset), isolated
          pixel's final X at r_eff from the crystalline state, X_new = min(X_old, X_iso); R_new = R_iso
          when X changes, else R_old
  union   per-pixel crystalline MAP: X_new = min(X_old_map, X_iso_map(r_eff)) cell by cell (amorphous
          regions add up), R from TMM on that map
  over    melt-pool overwrite: X_new = X_iso_map where the isolated pixel melted at r_eff, X_old_map
          elsewhere (a remelted amorphous region regrows from the crystalline rim like a fresh one)
each one step ahead from the true state ('tf') and rolled out on its own state ('ro'). The 'replay' stage adds
  state   the isolated pixel's full simulation started from the pixel's TRUE previous map at r_eff (kinetics,
          regrowth and latent heat exact; neighbours only through the linear effective drive), one step ahead
If the scalar model fails where the union model works, history matters but is still a known map
operation; only where both fail does a learned model have room.

--protocol pub replaces L / S by the Sb2Se3 operating windows of published devices (MATERIALS.md):
  R  1 us RESET and Q 0.4 us RESET (longer RESET pulses fail on Sb2Se3), aimed as above
  W  50 us low-power SET (Fang 2024's SET width), amplitude 0.55-0.95 of the melting onset
For SET events every compact model uses the cellwise bulk rule X_new = X_old + (1 - X_old) M_am, with
M_am the isolated pixel's final map after the same pulse from fully amorphous (exact for nucleation-only
kinetics at an unchanged temperature history); cells the isolated pixel melted take M_am. The scalar
model applies it to the mean X and reads R from a uniform film. --tpcm LO HI (nm) redraws the film
thickness per device, log-uniform (published Sb2Se3 devices use 20-30 nm). --wrange / --gaprange LO HI (um)
replace gen_array's pixel width (5-25 um) and gap (1.5-10 um) ranges; the draws keep the same random stream.
Narrow pixels as in Sun 2025's bridges (1-3 um wide, 1-2 um apart): --wrange 1 3 --gaprange 1 3.

Usage:
  OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py test
  OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u world_check.py run --devices 24 --workers 12
  python world_check.py analyze
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import closed_loop as CL
import gen_array as GA
import gen_dataset_v2 as G
from pcm_array import ArrayDevice, response_matrix, run_event, to_norm_grid_full
from pcm_sim import Device, Pulse

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "world_check")
N_PIX, STEPS = 8, 8
PROTOCOLS = {
    "v1": dict(types={"L": 20e-6, "S": 2e-6}, p=(0.5, 0.5), set=()),
    "pub": dict(types={"R": 1e-6, "Q": 0.4e-6, "W": 50e-6}, p=(0.3, 0.3, 0.4), set=("W",)),
}
SET_RHO = (0.55, 0.95)
TYPES = {k: w for pr in PROTOCOLS.values() for k, w in pr["types"].items()}
COOL = {"L": 40e-6, "S": 20e-6, "R": 20e-6, "Q": 20e-6, "W": 60e-6}
SEED = 20261220
TOL_X, TOL_R = 0.1, 0.01
# relative R tolerance: 0.01 is 3.1 % of the median full swing |R_c - R_a| of the GSST test devices (0.323)
REL_TOL_R = 0.01 / 0.323


def t_win(k):
    return CL.T_ON + TYPES[k] + COOL[k]


def pulse(k, P):
    return Pulse.trapezoid(CL.T_ON, CL.RISE, TYPES[k], CL.FALL, P)


class Iso:
    """Single-pixel row (same local grid as the array pixels): final map / X / R after one pulse from crystalline."""

    def __init__(self, dev1, onset, seed):
        self.dev1, self.onset, self.seed, self.cache = dev1, onset, seed, {}
        self.T0 = np.full((dev1.nx, dev1.nz), dev1.p.T0)

    def __call__(self, k, r, start=1.0):
        key = (k, round(float(r), 4), float(start))
        if key not in self.cache:
            X0 = None if start == 1.0 else [np.full((self.dev1.nxp, self.dev1.nzp), float(start))]
            ev = run_event(self.dev1, [pulse(k, key[1] * self.onset[k])], t_win(k), X0=X0, seed=self.seed)
            self.cache[key] = (ev["X_final"][0], float(ev["Xf_mean"][0]), float(ev["R_final"][0]),
                               float(ev["R_final_band"][0]), ev["melted"][0].copy())
        return self.cache[key]

    def readout(self, Xmap):
        R, pr = self.dev1.pixel_reflectance([Xmap], self.T0)
        return float(R[0]), float(pr["band"][0])

    def thresholds(self, k, thr=(0.95, 0.05), lo=0.7, hi=1.7, tol=0.002):
        out = []
        for t in thr:
            a = max([r for (kk, r, s0), v in self.cache.items() if kk == k and s0 == 1.0 and v[1] > t], default=lo)
            b = min([r for (kk, r, s0), v in self.cache.items() if kk == k and s0 == 1.0 and v[1] <= t], default=hi)
            while b - a > tol:
                m = round(0.5 * (a + b), 4)
                if self(k, m)[1] <= t:
                    b = m
                else:
                    a = m
            out.append(b)
        return out


def run_device(chain, dd, steps=STEPS, out_dir=OUT, protocol="v1", w_range=None, gap_range=None):
    t0 = time.time()
    rng = np.random.default_rng(SEED + chain)
    dd = dict(dd, W=GA._logu(rng, *(w_range or GA.W_RANGE)))
    gap = GA._logu(rng, *(gap_range or GA.GAP_RANGE))
    prm = G.any_device_params(dd)
    dev = ArrayDevice(prm, N_PIX, gap)
    dev1 = ArrayDevice(G.any_device_params(dd), 1, gap)
    assert (dev1.nxp, dev1.nzp) == (dev.nxp, dev.nzp)
    pr = PROTOCOLS[protocol]
    kinds, cum = list(pr["types"]), np.cumsum(pr["p"])
    on = G.Onset(Device(G.any_device_params(dd)), t_max=max(40e-6, max(pr["types"].values())))
    onset = {k: on(w) for k, w in pr["types"].items()}
    S = {k: response_matrix(dev, w, 0.3 * onset[k], CL.T_ON, CL.RISE) for k, w in pr["types"].items()}
    S1 = {k: float(response_matrix(dev1, w, 0.3 * onset[k], CL.T_ON, CL.RISE)[0, 0]) for k, w in pr["types"].items()}
    iso = Iso(dev1, onset, seed=SEED + 7 * chain)
    thr = {k: iso.thresholds(k) for k in kinds if k not in pr["set"]}
    w = dev.dx_p[:, None] * dev.dz_p[None, :]
    w = w / w.sum()

    X = [np.ones((dev.nxp, dev.nzp)) for _ in range(N_PIX)]
    R1, Rb1 = iso.readout(X[0])
    R_swing = abs(R1 - iso.readout(np.zeros_like(X[0]))[0])        # full crystalline-amorphous swing
    R = np.full(N_PIX, R1)
    # rollout states of the compact models
    sc_X, sc_R = np.ones(N_PIX), R.copy()
    un_X = [x.copy() for x in X]
    un_R = R.copy()
    ov_X = [x.copy() for x in X]
    ov_R = R.copy()
    keys = ["fired", "P", "r_eff", "X0", "R0", "Xf", "Rf", "Rbf", "melt", "iso_X", "iso_R"] + [
        f"{m}_{mode}_{q}" for m in ("sc", "un", "ov") for mode in ("tf", "ro") for q in ("X", "R")]
    rec = {k: np.full((steps, N_PIX), np.nan) for k in keys}
    rec["type"] = np.array([""] * steps, dtype="<U1")
    from gen_dataset import NS, NU
    rec["map"] = np.zeros((steps, N_PIX, 2 * NS, NU), dtype=np.float16)
    nat = (steps, N_PIX, dev.nxp, dev.nzp)          # native-grid maps, for offline compact models
    rec["X_nat"] = np.zeros(nat, dtype=np.float32)
    rec["melt_nat"] = np.zeros(nat, dtype=bool)
    rec["iso_nat"] = np.full(nat, np.nan, dtype=np.float32)
    rec["iso_melt_nat"] = np.zeros(nat, dtype=bool)
    wall = np.zeros(steps)
    for e in range(steps):
        k = kinds[int(np.searchsorted(cum, rng.random(), side="right"))]     # v1: "L" if u < 0.5 else "S"
        fired = rng.random(N_PIX) < rng.uniform(0.2, 0.8)
        if not fired.any():
            fired[rng.integers(N_PIX)] = True
        if k in pr["set"]:
            rho = rng.uniform(*SET_RHO, N_PIX)
        else:
            r95, r05 = thr[k]
            rho = np.where(rng.random(N_PIX) < 0.7, rng.uniform(r95 - 0.02, r05 + 0.02, N_PIX),
                           rng.uniform(0.85, 1.35, N_PIX))
        F = np.where(fired)[0]
        P = np.zeros(N_PIX)
        P[F] = np.clip(np.linalg.solve(S[k][np.ix_(F, F)], rho[F] * onset[k] * S1[k]), 0.3 * onset[k],
                       1.6 * onset[k])
        r_eff = (S[k] @ P) / (S1[k] * onset[k])
        X0m = np.array([(x * w).sum() for x in X])
        ev = run_event(dev, [pulse(k, p) if f else None for p, f in zip(P, fired)], t_win(k), X0=X,
                       seed=int(SEED + 1000 * chain + e))
        wall[e] = ev["wall"]
        rec["type"][e] = k
        rec["fired"][e], rec["P"][e], rec["r_eff"][e] = fired, P, np.where(fired, r_eff, np.nan)
        rec["X0"][e], rec["R0"][e] = X0m, R
        rec["Xf"][e], rec["Rf"][e], rec["Rbf"][e] = ev["Xf_mean"], ev["R_final"], ev["R_final_band"]
        rec["melt"][e] = ev["melt_frac"]
        rec["map"][e] = np.stack([to_norm_grid_full(dev, x) for x in ev["X_final"]]).astype(np.float16)
        rec["X_nat"][e] = np.stack(ev["X_final"])
        rec["melt_nat"][e] = np.stack(ev["melted"])
        for i in range(N_PIX):
            if not fired[i]:          # compact models: unfired pixels keep their state
                for m in ("sc", "un", "ov"):
                    rec[f"{m}_tf_X"][e, i], rec[f"{m}_tf_R"][e, i] = X0m[i], R[i]
                continue
            if k in pr["set"]:        # bulk rule from the isolated pixel's response from amorphous
                M, xa, Ra, _, Mm = iso(k, r_eff[i], start=0.0)
                rec["iso_X"][e, i], rec["iso_R"][e, i] = xa, Ra
                rec["iso_nat"][e, i], rec["iso_melt_nat"][e, i] = M, Mm
                Mn = np.where(Mm, M, X[i] + (1 - X[i]) * M)
                xn, Rn = (Mn * w).sum(), iso.readout(Mn)[0]
                for m in ("un", "ov"):
                    rec[f"{m}_tf_X"][e, i], rec[f"{m}_tf_R"][e, i] = xn, Rn
                xs = X0m[i] + (1 - X0m[i]) * xa
                rec["sc_tf_X"][e, i], rec["sc_tf_R"][e, i] = xs, iso.readout(np.full_like(M, xs))[0]
                sc_X[i] = sc_X[i] + (1 - sc_X[i]) * xa
                sc_R[i] = iso.readout(np.full_like(M, sc_X[i]))[0]
                un_X[i] = np.where(Mm, M, un_X[i] + (1 - un_X[i]) * M)
                un_R[i] = iso.readout(un_X[i])[0]
                ov_X[i] = np.where(Mm, M, ov_X[i] + (1 - ov_X[i]) * M)
                ov_R[i] = iso.readout(ov_X[i])[0]
                continue
            M, xi, Ri, _, Mm = iso(k, r_eff[i])
            rec["iso_X"][e, i], rec["iso_R"][e, i] = xi, Ri
            rec["iso_nat"][e, i], rec["iso_melt_nat"][e, i] = M, Mm
            Mo = np.where(Mm, M, X[i])
            rec["ov_tf_X"][e, i] = (Mo * w).sum()
            rec["ov_tf_R"][e, i] = iso.readout(Mo)[0]
            ov_X[i] = np.where(Mm, M, ov_X[i])
            ov_R[i] = iso.readout(ov_X[i])[0]
            # one step from the true state
            ch = xi < X0m[i]
            rec["sc_tf_X"][e, i] = min(X0m[i], xi)
            rec["sc_tf_R"][e, i] = Ri if ch else R[i]
            Mu = np.minimum(X[i], M)
            rec["un_tf_X"][e, i] = (Mu * w).sum()
            rec["un_tf_R"][e, i] = iso.readout(Mu)[0]
            # rollout on the models' own states
            if xi < sc_X[i]:
                sc_X[i], sc_R[i] = xi, Ri
            un_X[i] = np.minimum(un_X[i], M)
            un_R[i] = iso.readout(un_X[i])[0]
        rec["sc_ro_X"][e], rec["sc_ro_R"][e] = sc_X, sc_R
        rec["un_ro_X"][e] = [(x * w).sum() for x in un_X]
        rec["un_ro_R"][e] = un_R
        rec["ov_ro_X"][e] = [(x * w).sum() for x in ov_X]
        rec["ov_ro_R"][e] = ov_R
        X, R = ev["X_final"], ev["R_final"]
    res = dict(chain=chain, gap=gap, W=dd["W"], onset=onset, thr=thr, wall=wall,
               iso_runs=len(iso.cache), total=time.time() - t0)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        np.savez(os.path.join(out_dir, f"dev_{chain}.npz"), **{f"S_{k}": S[k] for k in kinds},
                 S1=[S1[k] for k in kinds], onset=[onset[k] for k in kinds],
                 thr=[thr.get(k, [np.nan, np.nan]) for k in kinds], types=np.array(kinds),
                 type_w=[pr["types"][k] for k in kinds], set_types=np.array(pr["set"], dtype="<U1"),
                 protocol=protocol, t_pcm=dd["t_pcm"], gap=gap, W=dd["W"], wall=wall, R_swing=R_swing,
                 material="sb2se3" if dd.get("sb2se3") else "gsst", **rec)
    return res


def _devices(split, n, umax=None, material="gsst", mech="both", tpcm=None):
    """Test devices; umax=(lo, hi) replaces each device's rim-growth speed u_max by a log-uniform draw
    from its own generator, so the event sequence keeps the same random stream. mech switches one
    crystallization path off: 'growth' keeps only interface growth (nucleation rate x 0), 'bulk' keeps
    only bulk crystallization of amorphous cells (u_max = 0). tpcm=(lo, hi) in nm redraws the film thickness,
    log-uniform, from its own generator."""
    names, devs = GA.split_devices(split, n)
    if umax:
        devs = [(c, dict(dd, u_max=float(np.exp(np.random.default_rng([SEED, c, 31]).uniform(
            np.log(umax[0]), np.log(umax[1])))))) for c, dd in devs]
    if material == "sb2se3":       # same geometry, Sb2Se3 material drawn per device
        devs = [(c, dict(dd, **G.sample_sb2se3_material(np.random.default_rng([SEED, c, 47])), sb2se3=1.0))
                for c, dd in devs]
    if tpcm:
        devs = [(c, dict(dd, t_pcm=1e-9 * float(np.exp(np.random.default_rng([SEED, c, 53]).uniform(
            np.log(tpcm[0]), np.log(tpcm[1])))))) for c, dd in devs]
    if mech == "growth":
        devs = [(c, dict(dd, nuc_scale=0.0)) for c, dd in devs]
    elif mech == "bulk":
        devs = [(c, dict(dd, u_max=0.0)) for c, dd in devs]
    return names, devs


def run(n, workers, split="test", out_dir=OUT, umax=None, material="gsst", mech="both", tpcm=None, protocol="v1",
        w_range=None, gap_range=None):
    names, devs = _devices(split, n, umax, material, mech, tpcm)
    os.makedirs(out_dir, exist_ok=True)
    todo = [(c, dd) for c, dd in devs if not os.path.exists(os.path.join(out_dir, f"dev_{c}.npz"))]
    print(f"{len(devs)} devices, {len(todo)} to run, {STEPS} events x {N_PIX} pixels, no erase", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(run_device, c, dd, STEPS, out_dir, protocol, w_range, gap_range) for c, dd in todo]
        for j, f in enumerate(as_completed(futs), 1):
            r = f.result()
            el = time.time() - t0
            print(f"[{j}/{len(todo)}] chain {r['chain']} W {r['W']*1e6:.1f} um gap {r['gap']*1e6:.1f} um"
                  f"  array {r['wall'].sum():.0f} s, {r['iso_runs']} iso runs, total {r['total']:.0f} s"
                  f"  elapsed {el/3600:.2f} h  eta {el/j*(len(todo)-j)/3600:.2f} h", flush=True)


def _replay_job(args):
    chain, dd, path = args
    z = np.load(path)
    dd = dict(dd, W=float(z["W"]))
    if "t_pcm" in z.files:
        dd["t_pcm"] = float(z["t_pcm"])
    dev1 = ArrayDevice(G.any_device_params(dd), 1, float(z["gap"]))
    kinds = [str(t) for t in z["types"]] if "types" in z.files else ["L", "S"]
    onset = {k: float(v) for k, v in zip(kinds, z["onset"])}
    steps = len(z["type"])
    X_rp, R_rp = np.full((steps, N_PIX), np.nan), np.full((steps, N_PIX), np.nan)
    ones = np.ones(z["X_nat"].shape[2:])
    for e in range(steps):
        k = str(z["type"][e])
        for i in np.where(z["fired"][e].astype(bool))[0]:
            Xold = ones if e == 0 else z["X_nat"][e - 1, i].astype(float)
            ev = run_event(dev1, [pulse(k, float(z["r_eff"][e, i]) * onset[k])], t_win(k), X0=[Xold],
                           seed=SEED + 7 * chain)
            X_rp[e, i], R_rp[e, i] = ev["Xf_mean"][0], ev["R_final"][0]
    np.savez(path.replace(".npz", "_replay.npz"), state_tf_X=X_rp, state_tf_R=R_rp)
    return chain


def replay(n, workers, split="test", out_dir=OUT, umax=None, material="gsst", mech="both", tpcm=None):
    names, devs = _devices(split, n, umax, material, mech, tpcm)
    jobs = [(c, dd, os.path.join(out_dir, f"dev_{c}.npz")) for c, dd in devs
            if os.path.exists(os.path.join(out_dir, f"dev_{c}.npz"))
            and not os.path.exists(os.path.join(out_dir, f"dev_{c}_replay.npz"))]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for j, c in enumerate(ex.map(_replay_job, jobs), 1):
            print(f"[{j}/{len(jobs)}] chain {c}  elapsed {(time.time()-t0)/60:.1f} min", flush=True)


def test():
    names, devs = GA.split_devices("test", 1)
    r = run_device(*devs[0], steps=2, out_dir=None)
    print(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}, indent=1))


def analyze(out_dir=OUT):
    fs = sorted(f for f in glob.glob(os.path.join(out_dir, "dev_*.npz")) if not f.endswith("_replay.npz"))
    Z = [np.load(f) for f in fs]
    models = [m for m in ("sc", "un", "ov") if f"{m}_tf_X" in Z[0].files]
    keys = ["fired", "X0", "R0", "Xf", "Rf"] + [f"{m}_{mode}_{q}" for m in models for mode in ("tf", "ro")
                                                for q in ("X", "R")]
    cat = {k: np.concatenate([z[k] for z in Z]) for k in keys}
    rp = [f.replace(".npz", "_replay.npz") for f in fs]
    has_rp = all(os.path.exists(f) for f in rp)
    if has_rp:
        for q in ("X", "R"):
            v = np.concatenate([np.load(f)[f"state_tf_{q}"] for f in rp])
            cat[f"st_tf_{q}"] = np.where(np.isnan(v), cat["X0" if q == "X" else "R0"], v)
    cat["ps_tf_X"], cat["ps_tf_R"] = cat["X0"], cat["R0"]          # persistence: nothing changes
    swing = []
    for f, z in zip(fs, Z):
        if "R_swing" in z.files:
            sw = float(z["R_swing"])
        else:                                                    # older runs (GSST): rebuild the pixel
            c = int(os.path.basename(f)[4:-4])
            dd = dict(dict(_devices("test", 240)[1])[c], W=float(z["W"]))
            d1 = ArrayDevice(G.any_device_params(dd), 1, float(z["gap"]))
            T0 = np.full((d1.nx, d1.nz), d1.p.T0)
            one = np.ones((d1.nxp, d1.nzp))
            sw = abs(d1.pixel_reflectance([one], T0)[0][0] - d1.pixel_reflectance([0 * one], T0)[0][0])
        swing.append(np.full(z["fired"].shape, sw))
    tolR_rel = REL_TOL_R * np.concatenate(swing)
    # which pulse type last changed each pixel (partial pixels: same or other type now)
    prev = []
    for z in Z:
        last = np.array([""] * N_PIX, dtype="<U1")
        ps = np.zeros(z["fired"].shape, dtype=int)            # 0 fresh, 1 same type, 2 other type
        for e in range(len(z["type"])):
            ps[e] = np.where(last == "", 0, np.where(last == z["type"][e], 1, 2))
            changed = z["fired"][e].astype(bool) & (z["Xf"][e] < z["X0"][e] - 0.02)
            last = np.where(changed, z["type"][e], last)
        prev.append(ps)
    ps = np.concatenate(prev)
    typ = np.concatenate([np.repeat(z["type"][:, None], N_PIX, 1) for z in Z])
    fired = cat["fired"].astype(bool)
    partial = cat["X0"] < 0.95
    up = cat["Xf"] > cat["X0"] + 0.02
    z0 = Z[0]
    kinds = [str(t) for t in z0["types"]] if "types" in z0.files else ["L", "S"]
    widths = [float(v) for v in z0["type_w"]] if "type_w" in z0.files else [20e-6, 2e-6]
    set_k = [str(t) for t in z0["set_types"]] if "set_types" in z0.files else []
    groups = {"fired, fresh (X0 >= 0.95)": fired & ~partial,
              "fired, partial (X0 < 0.95)": fired & partial}
    for k, wd in zip(kinds, widths):
        groups[f"  partial, {wd * 1e6:g} us {'SET' if k in set_k else 'pulse'}"] = fired & partial & (typ == k)
    if set_k:
        groups["  partial, RESET pulses"] = fired & partial & ~np.isin(typ, set_k)
    groups.update({"  partial, last change by other type": fired & partial & (ps == 2),
                   "  partial, X went up (regrowth)": fired & partial & up,
                   "not fired": ~fired})
    cols = [("ps", "tf")] + [(m, mode) for m in models for mode in ("tf", "ro")] + ([("st", "tf")] if has_rp else [])
    names = dict(ps="persist", sc="scalar", un="union", ov="overwrite", st="state")
    out = {"devices": len(Z), "pixel_steps": int(fired.size)}
    head = ["| group | n | " + " | ".join(f"{names[m]} {mode}" for m, mode in cols) + " |",
            "|---" * (2 + len(cols)) + "|"]
    lines, lines_rel = list(head), list(head)
    for g, sel in groups.items():
        row = dict(n=int(sel.sum()))
        cells, cells_rel = [], []
        for m, mode in cols:
            eX = np.abs(cat[f"{m}_{mode}_X"][sel] - cat["Xf"][sel])
            eR = np.abs(cat[f"{m}_{mode}_R"][sel] - cat["Rf"][sel])
            okR_rel = float((eR <= tolR_rel[sel]).mean())
            row[f"{m}_{mode}"] = dict(medX=float(np.median(eX)), okX=float((eX <= TOL_X).mean()),
                                      medR=float(np.median(eR)), okR=float((eR <= TOL_R).mean()), okR_rel=okR_rel)
            cells.append(f"{(eX <= TOL_X).mean():.2f} / {(eR <= TOL_R).mean():.2f}")
            cells_rel.append(f"{(eX <= TOL_X).mean():.2f} / {okR_rel:.2f}")
        out[g] = row
        lines.append(f"| {g} | {row['n']} | " + " | ".join(cells) + " |")
        lines_rel.append(f"| {g} | {row['n']} | " + " | ".join(cells_rel) + " |")
    out["median_R_swing"] = float(np.median([s_[0, 0] for s_ in swing]))
    out["wall_per_event_s"] = float(np.median(np.concatenate([z["wall"] for z in Z])))
    out["table"] = lines
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{len(Z)} devices, {fired.sum()} fired pixel-steps, median array event {out['wall_per_event_s']:.0f} s")
    print(f"cells: fraction within |dX| <= {TOL_X} / |dR| <= {TOL_R} (R at 1550 nm); tf = one step from the true"
          f" state, ro = rolled out from the start")
    print("\n".join(lines))
    print(f"\nsame, R tolerance {REL_TOL_R * 100:.1f} % of each device's full swing (median swing "
          f"{out['median_R_swing']:.3f})")
    print("\n".join(lines_rel))
    out["table_rel"] = lines_rel
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "run", "replay", "analyze"])
    ap.add_argument("--devices", type=int, default=24)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--umax", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="replace u_max [m/s] by a log-uniform draw per device (kinetics sensitivity)")
    ap.add_argument("--material", choices=["gsst", "sb2se3"], default="gsst",
                    help="sb2se3: same geometries, Sb2Se3 material drawn per device")
    ap.add_argument("--mech", choices=["both", "growth", "bulk"], default="both",
                    help="keep one crystallization path: growth (no nucleation) or bulk (no interface growth)")
    ap.add_argument("--protocol", choices=list(PROTOCOLS), default="v1",
                    help="pub: Sb2Se3 published windows (1 / 0.4 us RESET, 50 us low-power SET)")
    ap.add_argument("--tpcm", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="redraw the PCM film thickness [nm] per device, log-uniform")
    ap.add_argument("--wrange", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="pixel (heater) width range [um], log-uniform; default gen_array's 5-25 um")
    ap.add_argument("--gaprange", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="gap range [um], log-uniform; default gen_array's 1.5-10 um")
    a = ap.parse_args()
    um = lambda v: tuple(1e-6 * x for x in v) if v else None
    if a.cmd == "test":
        test()
    elif a.cmd == "run":
        run(a.devices, a.workers, out_dir=a.out, umax=a.umax, material=a.material, mech=a.mech, tpcm=a.tpcm,
            protocol=a.protocol, w_range=um(a.wrange), gap_range=um(a.gaprange))
    elif a.cmd == "replay":
        replay(a.devices, a.workers, out_dir=a.out, umax=a.umax, material=a.material, mech=a.mech, tpcm=a.tpcm)
    else:
        analyze(a.out)
