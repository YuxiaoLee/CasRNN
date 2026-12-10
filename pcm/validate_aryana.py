"""Check pcm_sim against the COMSOL results of Aryana et al., Small 19, e2304145 (2023), arXiv:2305.14145.

The paper's 2D model quotes heater power per unit length: 140 mW/um = 1.4e5 W/m. Its experiment
(36-44 V across 40-50 Ohm, i.e. ~28-43 W) matches this for a 200 um long heater.

Targets taken from the paper text (figure-only values are not used):
  B   200 um heater, 140 mW/um, 10 us: ~86 % of the GSST amorphized, max temperature ~1000 K
  P1  GSST maximum temperature at the end of the 10 us pulse: 947 K. The power is not stated;
      130 mW/um is assumed because it is the power of the other Sec. 3-4 comparisons.
  P2  temperature difference across the GSST layer at the peak: ~104 K
  P3  neglecting the latent heat of fusion at 130 mW/um: "nearly 18 %" overestimate of the
      amorphized area
  P4  constant cp = 240 J/kg/K over-predicts amorphization and temperature
  P5  size scaling at equal amorphization: linear in heater width above ~30 um; a 1.5 um heater
      needs 3 mW/um where linear scaling gives 1 mW/um
"Amorphized" follows the paper: any GSST that exceeded Tm (600 C). The fraction is a volume
fraction of the 2D GSST cross-section.

Not in the paper, so set here:
  - BOX thickness: calibrated to B.
  - Fixed here: GSST k 0.20 amorphous/liquid and 0.45 crystalline, close to Aryana et al.,
    Nat. Commun. 12, 7187 (2021); rise/fall 10 ns; heater etched at its edges; constant power.
  - cp(T) blind to phase (cp_step_crystal=True), as COMSOL's phase-change node would use.

Usage: taskset -c 0-7,12-31 python -u validate_aryana.py [--stage all|box|checks|scaling]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pcm_sim import Device, Params, Pulse

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation")
T0_PULSE, RISE, WIDTH = 0.1e-6, 10e-9, 10e-6


def aryana_params(w_heater=200e-6, **kw):
    w = w_heater
    base = dict(w_heater=w, pcm_frac=0.7, si_margin=0.0, t_sub=500e-6,
                x_max_factor=max(5.0, 100e-6 / w), tcr=0.0, cp_step_crystal=True,
                h_x_fine=min(100e-9, max(10e-9, w / 200)), h_x_pcm=min(1e-6, max(25e-9, w / 60)),
                h_x_far=20e-6, h_z_pcm=7e-9)
    base.update(kw)
    return Params(**base)


def melt_fraction(dev, T_peak, Tm):
    return dev.melt_fraction(T_peak, Tm)


def run(w_heater=200e-6, P=1.4e5, width=WIDTH, t_after=3e-6, **kw):
    p = aryana_params(w_heater, **kw)
    dev = Device(p)
    t_off = T0_PULSE + RISE + width
    r = dev.simulate(Pulse.trapezoid(T0_PULSE, RISE, width, RISE, P), t_off + t_after,
                     keep_maps=(t_off * (1 - 1e-9),))
    _, X_off, T_off = r["maps"][0]
    Tp = T_off[dev.pcm]
    return dict(
        w_heater=w_heater, P=P, width=width, kw={k: v for k, v in kw.items()},
        T_max=float(r["T_pcm_max"].max()),             # GSST maximum over the event
        T_max_off=float(Tp.max()),                     # GSST maximum at the end of the pulse
        T_heater_off=float(np.interp(t_off, r["t"], r["T_heater"])),
        dT_vert_centre=float(Tp[0, 0] - Tp[0, -1]),    # bottom - top cell centres at x = 0
        dT_layer=float(Tp.max() - Tp.min()),
        melt=melt_fraction(dev, r["T_peak"], p.Tm),
        melt_m5=melt_fraction(dev, r["T_peak"], p.Tm - 5.0),     # threshold sensitivity
        melt_m10=melt_fraction(dev, r["T_peak"], p.Tm - 10.0),
        melt_cells=r["melt_frac"], amorph_cells=r["amorph_frac"],
        n_steps=r["n_steps"], n_rej=r["n_rejected"], wall_s=r["wall_s"],
        grid=(dev.nx, dev.nz), trace=dict(t=r["t"].tolist(), T_pcm_max=r["T_pcm_max"].tolist(),
                                          T_pcm_min=r["T_pcm_min"].tolist(),
                                          T_heater=r["T_heater"].tolist(),
                                          liq_frac=r["liq_frac"].tolist()))


def _run_kw(kw):
    return run(**kw)


def pmap(jobs, n=None):
    n = n or min(len(jobs), 24)
    with ProcessPoolExecutor(n) as ex:
        return list(ex.map(_run_kw, jobs))


def fmt(r):
    return (f"W {r['w_heater'] * 1e6:6.1f} um  P {r['P'] / 1e3:7.2f} mW/um  melt {r['melt'] * 100:5.1f} %"
            f"  Tmax {r['T_max']:6.0f} K  T(end) {r['T_max_off']:6.0f} K  dT_vert {r['dT_vert_centre']:5.0f} K"
            f"  dT_layer {r['dT_layer']:5.0f} K  (melt at Tm-5/-10 K: {r['melt_m5'] * 100:4.1f}/{r['melt_m10'] * 100:4.1f} %)"
            f"  [{r['n_steps']} st, {r['wall_s']:.1f} s]  {r['kw']}")


# ----------------------------------------------------------------------------- stages
def stage_box():
    """Sweep the unknown BOX thickness at the two powers the paper quotes."""
    jobs = [dict(P=P, t_box=tb) for tb in (1e-6, 1.5e-6, 2e-6, 3e-6, 5e-6) for P in (1.3e5, 1.4e5)]
    res = pmap(jobs)
    for r in res:
        print(fmt(r))
    return res


def calibrate_box(target=0.86, lo=0.5e-6, hi=5e-6, iters=9):
    """Bisection on t_box so that 140 mW/um for 10 us melts `target` of the GSST."""
    f_lo, f_hi = run(P=1.4e5, t_box=lo)["melt"], run(P=1.4e5, t_box=hi)["melt"]
    if not (f_lo < target < f_hi):
        print(f"  target {target} not bracketed: melt({lo * 1e6} um) = {f_lo:.3f}, melt({hi * 1e6} um) = {f_hi:.3f}")
        return None
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        if run(P=1.4e5, t_box=mid)["melt"] < target:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def stage_checks(t_box):
    base = dict(t_box=t_box)
    jobs = [dict(P=1.4e5, **base), dict(P=1.3e5, **base),
            dict(P=1.3e5, dHf=0.0, **base), dict(P=1.4e5, dHf=0.0, **base),
            dict(P=1.3e5, cp_high=240.0, **base), dict(P=1.4e5, cp_high=240.0, **base),
            dict(P=1.3e5, cp_step_crystal=False, **base), dict(P=1.4e5, cp_step_crystal=False, **base),
            dict(P=1.3e5, k_liq=1.0, **base),
            dict(P=1.4e5, h_z_pcm=3.5e-9, h_x_pcm=0.5e-6, h_x_fine=50e-9, **base)]   # grid check
    res = pmap(jobs)
    for r in res:
        print(fmt(r))
    return res


def _equal_melt_power(args):
    w, target, t_box = args
    p_lin = 1.4e5 * w / 200e-6
    lo, hi = 0.5 * p_lin, 8 * p_lin
    f = lambda P: run(w_heater=w, P=P, t_box=t_box, t_after=1e-6)["melt"]
    if not (f(lo) < target < f(hi)):
        return dict(w=w, P=float("nan"), p_lin=p_lin)
    for _ in range(11):
        mid = np.sqrt(lo * hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return dict(w=w, P=float(np.sqrt(lo * hi)), p_lin=p_lin)


def stage_scaling(t_box, target):
    widths = [1.5e-6, 3e-6, 5e-6, 10e-6, 20e-6, 30e-6, 50e-6, 100e-6, 200e-6, 300e-6]
    with ProcessPoolExecutor(len(widths)) as ex:
        res = list(ex.map(_equal_melt_power, [(w, target, t_box) for w in widths]))
    ref = next(r for r in res if abs(r["w"] - 200e-6) < 1e-9)
    for r in res:
        lin = ref["P"] * r["w"] / ref["w"]
        r["ratio_to_linear"] = r["P"] / lin
        print(f"W {r['w'] * 1e6:6.1f} um  P(equal melt) {r['P'] / 1e3:8.3f} mW/um  linear from 200 um "
              f"{lin / 1e3:8.3f} mW/um  ratio {r['ratio_to_linear']:.2f}")
    return res


def _find_power_tcr(args):
    target, t_box, tcr = args
    lo, hi = 1.0e5, 4.0e5
    for _ in range(10):
        mid = np.sqrt(lo * hi)
        if run(P=mid, t_box=t_box, tcr=tcr, t_after=1e-6)["melt"] < target:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def stage_experiment(t_box, tcr=1e-3, L=200e-6):
    """Voltage drive with a heater TCR (ASSUMED 1e-3 /K, typical of n++ Si), converted to volts for
    a 200 um long heater of 40-50 Ohm. Paper (Sec. 2): no change up to 42 V, plateau at 45.5 V;
    elsewhere "36 V to 44 V for amorphization"."""
    with ProcessPoolExecutor(3) as ex:
        p05, p86, p99 = ex.map(_find_power_tcr, [(f, t_box, tcr) for f in (0.05, 0.86, 0.99)])
    out = dict(tcr=tcr, P_nom_onset=p05, P_nom_86=p86, P_nom_full=p99)
    for name, P in (("onset (5 %)", p05), ("86 %", p86), ("full (99 %)", p99)):
        volts = [np.sqrt(P * L * R0) for R0 in (40.0, 45.0, 50.0)]
        print(f"  {name:12s} P_nom {P / 1e3:6.1f} mW/um -> {P * L:5.1f} W -> "
              + " / ".join(f"{V:4.1f} V" for V in volts) + "  (R0 = 40/45/50 Ohm)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "box", "checks", "scaling", "experiment"])
    ap.add_argument("--t_box", type=float, default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, "aryana_results.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    t_start = time.time()
    if args.stage in ("all", "box"):
        print("== BOX sweep (paper: 140 mW/um -> 86 %, ~1000 K; 947 K at end of pulse, 130 mW/um assumed)")
        results["box_sweep"] = stage_box()
        print("== calibrating t_box to 86 % at 140 mW/um")
        results["t_box_cal"] = calibrate_box()
        print(f"   t_box = {results['t_box_cal']}")
    t_box = args.t_box or results.get("t_box_cal") or 3e-6
    if args.stage in ("all", "checks"):
        print(f"== checks at t_box = {t_box * 1e6:.2f} um")
        results["checks"] = stage_checks(t_box)
    if args.stage in ("all", "scaling"):
        print(f"== size scaling at equal melt fraction 0.86, t_box = {t_box * 1e6:.2f} um")
        results["scaling"] = stage_scaling(t_box, 0.86)
    if args.stage in ("all", "experiment"):
        print(f"== experiment cross-check: voltage drive, TCR 1e-3 /K, t_box = {t_box * 1e6:.2f} um")
        results["experiment"] = stage_experiment(t_box)
    json.dump(results, open(out_path, "w"))
    print(f"done in {time.time() - t_start:.0f} s -> {out_path}")


if __name__ == "__main__":
    main()
