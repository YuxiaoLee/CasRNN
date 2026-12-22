"""Neighbour heat transfer against Sun 2025's Type III five-bridge heater (Nat. Commun. 16, 4291; data: Sun H.,
Lian C., DRUM 2025, doi 10.13016/ukb1-uyib, CC BY-NC-SA 3.0 US, thermoreflectance.xlsx).

Type III: five doped-Si bridges, 1 / 1.5 / 3 / 1.5 / 1 um wide with 1 um gaps, 5 um long between two Si pads,
in parallel, so one voltage heats all five at the same areal power density (same sheet resistance and length).
Measured at 11 V with 400 ns pulses:
  * centre-bridge transient (sheet Transient_sweep; also used by validate_sun_sb2se3.py), peak 365 K;
  * temperature profile across the five bridges at the peak (sheet 'Cross Section profile-400ns-11V').
In the earlier check (validate_sun_sb2se3.py) the centre bridge was modelled alone. Here all five are heated, so
the measured centre decay includes heat from its neighbours, the coupling world_check.py found in narrow rows.

Linear heat conduction (peak ~660 K, below melting; temperature-independent k as in pcm_sim), finite volumes,
backward Euler, materials and interface resistance as pcm_sim (_PASSIVE, G_tbc = 100 MW/m^2/K between material
classes), fixed T0 at the far boundaries, adiabatic top. A quarter domain (mirror planes through the centre
bridge and the bridges' mid-length). Three sources solved together (centre, the 1.5 um pair, the 1 um pair), so
'all on' is their sum and the neighbours' share of the centre temperature is read directly.
  --dim 2: the same cross-section as infinite strips (no pads), i.e. what pcm_sim / world_check compute.
  --dim 3: 5 um bridges between 220 nm Si pads 24 um wide and 12 um long (pad size read off the authors'
           thermal image; the metal on the pads is not modelled).
Not known from the paper: BOX thickness (1-3 um bracketed) and whether the etched gaps are air or oxide.

Usage:
  OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u validate_sun_crosstalk.py run --workers 6
  python validate_sun_crosstalk.py analyze
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from pcm_sim import _CLASS, _PASSIVE, _graded, _uniform, ALOX, BOX, FILL, HEATER, SUB

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "validate_sun_crosstalk")
G_TBC = 100e6
AIR = (0.026, 1.2, 1005.0)
AIRC = 99                       # material code for air in the etched gaps (class 4, as pcm_sim's air-like cap)
RISE, FALL, FWHM = 95e-9, 80e-9, 400e-9          # as validate_sun_sb2se3.py
FLAT = FWHM - 0.5 * (RISE + FALL)
T_ON, DT, DT2, T_SWITCH, T_END = 50e-9, 2.5e-9, 10e-9, 700e-9, 4.0e-6     # 2.5 ns steps through the pulse, then 10 ns
UM = 1e-6
# quarter-domain bridge layout along x (centre bridge from x = 0): (x0, x1) of each heated span
SPANS = {"centre": (0.0, 1.5 * UM), "mid": (2.5 * UM, 4.0 * UM), "outer": (5.0 * UM, 6.0 * UM)}
L_BR, PAD_W, PAD_L = 5 * UM, 24 * UM, 12 * UM
T_SI, T_AL = 220e-9, 30e-9
X_FAR, Y_FAR, T_SUB = 60 * UM, 60 * UM, 100 * UM
# measured centre transient (Transient_sweep, ns -> s) and the 11 V profile is read from the workbook copy below
MEAS_T = 1e-9 * np.array([-25, 25, 75, 125, 175, 225, 275, 325, 375, 425, 475, 525, 575, 625, 675, 725, 775, 825,
                          875, 925, 975, 1030, 1080, 1130, 1180, 1230, 1280, 1330, 1380, 1430, 1480, 1530, 1580,
                          1630, 1680, 1730, 1780, 1830, 1880, 1930])
MEAS_DT = np.array([-1.83, -2.92, -1.39, -1.23, -2.52, -2.38, -1.94, -1.89, -0.184, -1.67, -1.0, -0.404, 7.69, 90.3,
                    225, 279, 309, 331, 347, 359, 365, 347, 290, 245, 212, 187, 164, 146, 130, 114, 103, 90.5,
                    80.2, 72.1, 63.4, 55.9, 49.6, 43.0, 38.6, 34.1])
P_MEAS_11V = 0.153          # W, Attempt-1 (400 ns pulses) at 11 V: whole device, leads included (upper bound)


def pulse(t, fwhm=FWHM):
    flat = fwhm - 0.5 * (RISE + FALL)
    a, b, c, d = T_ON, T_ON + RISE, T_ON + RISE + flat, T_ON + RISE + flat + FALL
    return np.interp(t, [a, b, c, d], [0.0, 1.0, 1.0, 0.0], left=0.0, right=0.0)


def grid(dim, box, fine=False):
    hf, hc = (50e-9, 150e-9) if fine else (100e-9, 200e-9)
    xb = [0.0, 1.5, 2.5, 4.0, 5.0, 6.0]
    xs = [_graded(a * UM, b * UM, hf, hc, fine="both") for a, b in zip(xb[:-1], xb[1:])]
    xs.append(_graded(6.0 * UM, 0.5 * PAD_W, hf, 1.5 * UM, fine="both"))
    xs.append(_graded(0.5 * PAD_W, X_FAR, 0.5 * UM, 8 * UM, fine="a"))
    xe = np.unique(np.round(np.concatenate(xs), 12))
    if dim == 2:
        ye = np.array([0.0, 1.0])                              # per unit length
    else:
        ys = [_graded(0.0, 0.5 * L_BR, hf, 300e-9, fine="b"),
              _graded(0.5 * L_BR, 0.5 * L_BR + PAD_L, hf, 1.5 * UM, fine="a"),
              _graded(0.5 * L_BR + PAD_L, Y_FAR, 1.5 * UM, 8 * UM, fine="a")]
        ye = np.unique(np.round(np.concatenate(ys), 12))
    zf = 1.0 if fine else 2.0
    ze = np.concatenate([_graded(-box - T_SUB, -box, 100e-9 * zf, 10 * UM, fine="b"),
                         _graded(-box, 0.0, 40e-9 * zf, 300e-9, fine="both")[1:],
                         _uniform(0.0, T_SI, 55e-9)[1:], _uniform(T_SI, T_SI + T_AL, 30e-9)[1:]])
    return xe, ye, ze


def build(dim, box, fill, fine=False, single=False):
    """single: only the centre bridge exists (no unheated neighbours), to compare with pcm_sim's one-heater model."""
    spans = {"centre": SPANS["centre"]} if single else SPANS
    xe, ye, ze = grid(dim, box, fine)
    dx, dy, dz = np.diff(xe), np.diff(ye), np.diff(ze)
    xc, yc, zc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), 0.5 * (ze[:-1] + ze[1:])
    nx, ny, nz = len(dx), len(dy), len(dz)
    mat = np.full((nx, ny, nz), ALOX, dtype=int)
    Z = zc[None, None, :]
    mat = np.where(Z < -box, SUB, mat)
    mat = np.where((Z >= -box) & (Z < 0), BOX, mat)
    bridge_x = np.zeros(nx, bool)
    for x0, x1 in spans.values():
        bridge_x |= (xc > x0) & (xc < x1)
    if dim == 2:
        si_xy = np.repeat(bridge_x[:, None], ny, 1)
    else:
        on_bridge = bridge_x[:, None] & (yc[None, :] < 0.5 * L_BR)
        on_pad = (xc[:, None] < 0.5 * PAD_W) & (yc[None, :] >= 0.5 * L_BR) & (yc[None, :] < 0.5 * L_BR + PAD_L)
        si_xy = on_bridge | on_pad
    dev = (Z >= 0) & (Z < T_SI)
    mat = np.where(dev, np.where(si_xy[:, :, None], HEATER, AIRC if fill == "air" else FILL), mat)
    props = dict(_PASSIVE)
    props[AIRC] = AIR
    cls_of = {c: int(_CLASS[c]) for c in range(len(_CLASS))}
    cls_of[AIRC] = 4
    k = np.vectorize(lambda m: props[m][0])(mat).astype(float)
    rc = np.vectorize(lambda m: props[m][1] * props[m][2])(mat).astype(float)
    cls = np.vectorize(cls_of.get)(mat)
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    # face conductances, series half-cells plus an interface resistance between classes
    gx = (dy[None, :, None] * dz[None, None, :]) / (0.5 * dx[:-1, None, None] / k[:-1] + 0.5 * dx[1:, None, None] / k[1:]
                                                     + (cls[:-1] != cls[1:]) / G_TBC)
    gy = (dx[:, None, None] * dz[None, None, :]) / (0.5 * dy[None, :-1, None] / k[:, :-1] + 0.5 * dy[None, 1:, None] / k[:, 1:]
                                                     + (cls[:, :-1] != cls[:, 1:]) / G_TBC)
    gz = (dx[:, None, None] * dy[None, :, None]) / (0.5 * dz[None, None, :-1] / k[:, :, :-1] + 0.5 * dz[None, None, 1:] / k[:, :, 1:]
                                                     + (cls[:, :, :-1] != cls[:, :, 1:]) / G_TBC)
    diag = np.zeros((nx, ny, nz))
    diag[:-1] += gx
    diag[1:] += gx
    diag[:, :-1] += gy
    diag[:, 1:] += gy
    diag[:, :, :-1] += gz
    diag[:, :, 1:] += gz
    diag[-1] += dy[:, None] * dz[None, :] / (0.5 * dx[-1] / k[-1])                  # x far: fixed T0
    if dim == 3:
        diag[:, -1] += dx[:, None] * dz[None, :] / (0.5 * dy[-1] / k[:, -1])        # y far: fixed T0
    diag[:, :, 0] += dx[:, None] * dy[None, :] / (0.5 * dz[0] / k[:, :, 0])         # bottom: fixed T0
    n = nx * ny * nz
    vz = np.zeros((nx, ny, nz)); vz[:, :, :-1] = gz
    vy = np.zeros((nx, ny, nz)); vy[:, :-1, :] = gy
    dg = [diag.ravel(), -vz.ravel()[:-1], -vz.ravel()[:-1], -gx.ravel(), -gx.ravel()]
    off = [0, 1, -1, ny * nz, -ny * nz]
    if ny > 1:
        dg += [-vy.ravel()[:-nz], -vy.ravel()[:-nz]]
        off += [nz, -nz]
    K = sp.diags(dg, off, shape=(n, n), format="csc")
    C = (rc * vol).ravel()
    # sources: unit areal power density q = 1 W/m^2 in the heated bridge cells of each span (uniform current)
    Q = np.zeros((n, len(SPANS)))
    for s, (x0, x1) in enumerate(spans.values()):
        sel = ((xc > x0) & (xc < x1))[:, None, None] & dev & (np.ones((1, ny, 1), bool) if dim == 2
                                                                 else (yc < 0.5 * L_BR)[None, :, None])
        Q[:, s] = np.where(sel, vol / T_SI, 0.0).ravel()
    geo = dict(xc=xc, yc=yc, zc=zc, dx=dx, dy=dy, dz=dz, nx=nx, ny=ny, nz=nz, k_top=int(np.where(zc < T_SI)[0][-1]))
    return K, C, Q, geo


def job(args):
    dim, box, fill, fine, single, fwhm = args
    t0 = time.time()
    K, C, Q, g = build(dim, box, fill, fine, single)
    n = K.shape[0]
    fac = lambda dt: spla.splu((K + sp.diags(C / dt)).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                               options=dict(SymmetricMode=True))
    lus = {DT: fac(DT), DT2: fac(DT2)}
    t_fac = time.time() - t0
    nx, ny, nz, kt = g["nx"], g["ny"], g["nz"], g["k_top"]
    # probe: centre bridge, top Si cell, |x| < 0.5 um and |y| < 0.5 um (area weighted)
    px = g["xc"] < 0.5 * UM
    py = g["yc"] < 0.5 * UM if dim == 3 else np.ones(ny, bool)
    wpr = np.zeros((nx, ny, nz))
    wpr[np.ix_(px, py, [kt])] = (g["dx"][px][:, None] * g["dy"][py][None, :])[:, :, None]
    wpr = (wpr / wpr.sum()).ravel()
    idx_prof = np.array([(i * ny + 0) * nz + kt for i in range(nx)])          # top Si / gap cell at y = 0
    idx_top = np.array([(i * ny + 0) * nz + nz - 1 for i in range(nx)])       # AlOx top at y = 0
    ts = np.concatenate([np.arange(0.0, T_SWITCH, DT), np.arange(T_SWITCH, T_END + 0.5 * DT2, DT2)])
    th = np.zeros((n, Q.shape[1]))
    probe = np.zeros((len(ts), Q.shape[1]))
    prof = np.zeros((len(ts), nx, Q.shape[1]), dtype=np.float32)
    proft = np.zeros((len(ts), nx, Q.shape[1]), dtype=np.float32)
    for m, t in enumerate(ts[1:], 1):
        dt = float(np.round(t - ts[m - 1], 13))
        dt = DT if abs(dt - DT) < 1e-12 else DT2
        th = lus[dt].solve((C / dt)[:, None] * th + Q * pulse(t, fwhm))
        probe[m] = wpr @ th
        prof[m] = th[idx_prof]
        proft[m] = th[idx_top]
    os.makedirs(OUT, exist_ok=True)
    tag = (f"d{dim}_box{box * 1e6:g}_{fill}" + ("_fine" if fine else "") + ("_single" if single else "")
           + (f"_w{fwhm * 1e9:.0f}ns" if abs(fwhm - FWHM) > 1e-12 else ""))
    np.savez(os.path.join(OUT, f"{tag}.npz"), t=ts, probe=probe, prof=prof, prof_top=proft, xc=g["xc"],
             sources=list(SPANS), dim=dim, box=box, fill=fill, n_cells=n, fwhm=fwhm)
    print(f"{tag}: {n} cells ({nx} x {ny} x {nz}), factor {t_fac:.0f} s, total {time.time() - t0:.0f} s", flush=True)
    return tag


def shape(t, y):
    i = int(np.argmax(y)); pk = y[i]
    up = lambda lev: float(np.interp(lev * pk, y[: i + 1], t[: i + 1]))
    dn = lambda lev: float(np.interp(-lev * pk, -y[i:], t[i:])) - t[i]
    return dict(peak_t=float(t[i]), rise_10_90=up(0.9) - up(0.1), t_half=dn(0.5), t_quarter=dn(0.25), t_tenth=dn(0.1))


def meas_profile():
    """The 11 V column of the workbook's cross-section sheet, saved as results/validate_sun_crosstalk/profile_11V.json."""
    with open(os.path.join(OUT, "profile_11V.json")) as f:
        d = json.load(f)
    return np.array(d["x_um"]) * UM, np.array(d["dT"])


def analyze():
    fs = sorted(f for f in os.listdir(OUT) if f.endswith(".npz"))
    ms = shape(MEAS_T, MEAS_DT)
    print(f"measured centre (all five on): rise {ms['rise_10_90']*1e9:.0f} ns, decay to 1/2 {ms['t_half']*1e9:.0f}, "
          f"1/4 {ms['t_quarter']*1e9:.0f}, 1/10 {ms['t_tenth']*1e9:.0f} ns")
    xm, pm = meas_profile() if os.path.exists(os.path.join(OUT, "profile_11V.json")) else (None, None)
    out = {"measured": ms}
    for f in fs:
        z = np.load(os.path.join(OUT, f))
        t, pr = z["t"], z["probe"]
        allon, alone = pr.sum(1), pr[:, 0]
        q = 365.0 / allon.max()                                    # areal power density for a 365 K peak
        sa, s1 = shape(t, allon), shape(t, alone)
        i = int(np.argmax(allon))
        share = {f"+{d * 1e9:.0f}ns": float(1 - np.interp(t[i] + d, t, alone) / np.interp(t[i] + d, t, allon))
                 for d in (0.0, 250e-9, 500e-9, 1e-6)}
        rec = dict(q_W_per_m2=q, all_on=sa, centre_alone=s1, neighbour_share=share)
        if int(z["dim"]) == 3:
            rec["P_total_W"] = q * (8 * UM) * L_BR
        # RESET-like quench: each trace scaled to peak at Tm + 20 K (no latent heat), time in 650-850 K after the
        # peak and bulk residue for the three Sb2Se3 noses (as validate_sun_sb2se3.py on the measured decay)
        import validate_sun_sb2se3 as VS
        from pcm_sim import Device
        rec["quench"], rec["quench_hot"] = {}, {}
        for kin in VS.NOSES:
            dk = Device(VS.bridge_params(float(z["box"]), kin))
            T0 = dk.p.T0
            for Th in (1000.0, 1100.0):           # harder drives: the nose window lies further down the decay
                hot = {}
                for lab, yy in (("all_on", allon), ("alone", alone)):
                    T = T0 + (Th - T0) * yy / yy.max()
                    hot[lab] = dict(nose_time=VS.nose_time(t, T), residue=VS.residue_on(dk, t, T))
                rec["quench_hot"][f"{kin}_{Th:.0f}K"] = hot
            Tpk = dk.p.Tm + 20.0
            qq = {}
            for lab, yy in (("all_on", allon), ("alone", alone)):
                T = T0 + (Tpk - T0) * yy / yy.max()
                qq[lab] = dict(nose_time=VS.nose_time(t, T), residue=VS.residue_on(dk, t, T))
            tm, Tmeas = VS.measured_decay(T0, Tpk)
            qq["measured"] = dict(nose_time=VS.nose_time(tm, Tmeas))
            qq["measured_residue"] = VS.residue_on(dk, tm, Tmeas)
            rec["quench"][kin] = qq
        # profile at the centre peak: mirror the quarter-domain row, blur with a Gaussian PSF
        xc = z["xc"]
        x = np.concatenate([-xc[::-1], xc])
        row = z["prof"][i].sum(1)
        y = np.concatenate([row[::-1], row]) * q
        rec["profile"] = {}
        for sig in (0.0, 0.25 * UM, 0.4 * UM):
            xg = np.arange(-12 * UM, 12 * UM, 0.02 * UM)
            yg = np.interp(xg, x, y)
            if sig > 0:
                ker = np.exp(-0.5 * (np.arange(-4 * sig, 4 * sig + 1e-12, 0.02 * UM) / sig) ** 2)
                yg = np.convolve(yg, ker / ker.sum(), mode="same")
            at = lambda u: float(np.interp(u * UM, xg, yg))
            c = at(0.0)
            rec["profile"][f"sigma_{sig * 1e6:g}um"] = dict(
                mid=max(at(-3.25), at(3.25)) / c, outer=at(5.5) / c, dip_c_m=at(2.0) / c, dip_m_o=at(4.5) / c)
        out[f[:-4]] = rec
        print(f"\n{f[:-4]}: q for 365 K = {q:.3g} W/m^2" + (f", P = {rec['P_total_W'] * 1e3:.0f} mW (measured {P_MEAS_11V * 1e3:.0f} mW incl. leads)"
                                                         if "P_total_W" in rec else ""))
        for lab, s in (("all on", sa), ("centre alone", s1)):
            print(f"  {lab:13s} rise {s['rise_10_90']*1e9:4.0f}  1/2 {s['t_half']*1e9:4.0f}  1/4 {s['t_quarter']*1e9:5.0f}"
                  f"  1/10 {s['t_tenth']*1e9:5.0f} ns")
        print("  neighbours' share of the centre temperature: " + "  ".join(f"{k} {v:.2f}" for k, v in share.items()))
        qn = rec["quench"]
        print(f"  RESET-like quench (peak Tm + 20 K): 650-850 K for {qn['1us']['all_on']['nose_time']*1e9:.0f} ns all on,"
              f" {qn['1us']['alone']['nose_time']*1e9:.0f} ns alone (measured decay {qn['1us']['measured']['nose_time']*1e9:.0f} ns);"
              " residue all on / alone / measured: " + "  ".join(
                  f"{k} {v['all_on']['residue']:.3f}/{v['alone']['residue']:.3f}/{v['measured_residue']:.3f}" for k, v in qn.items()))
        for k_, v in rec["profile"].items():
            print(f"  profile {k_:12s} mid/centre {v['mid']:.2f} outer/centre {v['outer']:.2f}"
                  f"  gap c-m {v['dip_c_m']:.2f} gap m-o {v['dip_m_o']:.2f}")
    if xm is not None:
        # measured: 0.25 um bins, centre at the hottest bin, values relative to it
        bins = np.arange(xm.min(), xm.max(), 0.25 * UM)
        bm = np.array([pm[(xm >= b) & (xm < b + 0.25 * UM)].mean() for b in bins])
        c0 = bins[np.argmax(bm)] + 0.125 * UM
        at = lambda u: float(np.interp(c0 + u * UM, bins + 0.125 * UM, bm))
        c = at(0.0)
        mp = dict(centre_x_um=c0 * 1e6, centre_dT=c, mid=0.5 * (at(-3.25) + at(3.25)) / c, outer=0.5 * (at(-5.5) + at(5.5)) / c,
                  dip_c_m=0.5 * (at(-2.0) + at(2.0)) / c, dip_m_o=0.5 * (at(-4.5) + at(4.5)) / c)
        out["measured_profile"] = mp
        print(f"\nmeasured profile (11 V, 0.25 um bins, centre {c:.0f} K at {c0*1e6:.2f} um): mid/centre {mp['mid']:.2f}"
              f" outer/centre {mp['outer']:.2f} gap c-m {mp['dip_c_m']:.2f} gap m-o {mp['dip_m_o']:.2f}")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--dim", type=int, nargs="*", default=[2, 3])
    ap.add_argument("--box", type=float, nargs="*", default=[1.0, 2.0, 3.0], help="BOX thickness [um]")
    ap.add_argument("--fill", nargs="*", default=["air", "oxide"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fine", action="store_true", help="finer grid (convergence check; slow in 3D)")
    ap.add_argument("--single", action="store_true", help="centre bridge only (2D check against pcm_sim)")
    ap.add_argument("--fwhm", type=float, default=400.0, help="pulse FWHM [ns] (measured: 400)")
    a = ap.parse_args()
    if a.cmd == "run":
        jobs = [(d, b * UM, f, a.fine, a.single, 1e-9 * a.fwhm) for d, b, f in itertools.product(a.dim, a.box, a.fill)]
        jobs.sort(key=lambda j: -j[0])                         # 3D first (slowest)
        with ProcessPoolExecutor(a.workers) as ex:
            for tag in ex.map(job, jobs):
                pass
    else:
        analyze()
