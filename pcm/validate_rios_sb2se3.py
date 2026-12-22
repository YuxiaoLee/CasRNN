"""Reproduce the Sb2Se3 switching windows of Rios et al., PhotoniX 3, 26 (2022) with pcm_sim (SB2SE3.md).

Device (main text, SI S2, Fig. 1): 220 nm SOI, half-etched 500 nm rib (110 nm slab); n-doped heater
region 10 um across the waveguide (9.5 um slab + 0.5 um rib) and 10 um along it (bow-tie waist);
R = 51 Ohm + 9886 Ohm um / W fits a uniform channel, so Joule heat is uniform across. 30 nm Sb2Se3,
~4 um wide, directly on Si; 15 nm ALD Al2O3; air above. BOX not stated (1-3 um bracketed).
The 2D cross-section runs across the waveguide; power per unit length = eta * P / 10 um, where eta
absorbs heat lost along the waveguide (3D) and is fixed by one fact below.

Measured (on-device V, I):
  RESET 21 V, 7.8 mA (164 mW), 400 ns, 5 ns trailing edge -> amorphizes; shorter needs much more V.
  1 us at 16.1 V -> only partial amorphization; longer pulses: "crystallization cannot be completely
  suppressed during cooling". 16.1 V on the saturating I-V: R ~2.4-2.6 kOhm -> ~100-108 mW.
  SET 6.2 V, 3 mA (18.6 mW): 5 us crystallizes only small areas; full crystallization needs up to 1 ms.
Checks ("over-rib X" = PCM crystalline fraction within |x| < 0.25 um, which the mode sees):
  (a) melting-onset power ratio P_on(1 us) / P_on(400 ns) against ~0.61-0.66 (no fitted parameter);
  (b) eta from "the 400 ns amorphization threshold (over-rib X <= 0.5) is 164 mW"; then the 1 us
      threshold in experimental mW against ~100-108 mW (prediction);
  (c) RESET window: over-rib X after 0.4-10 us pulses at 1.1x and 1.3x melting onset; the paper
      needs amorphization to fail beyond ~1 us (prediction);
  (d) SET at 18.6 mW for 5 us / 100 us / 1 ms from a state amorphized at 1.05 x 164 mW, 400 ns:
      5 us partial, full by <= 1 ms (prediction).

    python validate_rios_sb2se3.py [--workers 6]
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from materials import sb2se3_lit
from pcm_sim import Device, Pulse

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "validate_rios_sb2se3.json")
L_WAIST = 10e-6
P_RESET, P_SET, P_16V = 0.164, 0.0186, (0.100, 0.108)
EDGE = 5e-9
AIR = (0.026, 1.2, 1005.0)


def params(box=2e-6, t_si=110e-9, **kin):
    return sb2se3_lit(
        dispersion=False, w_heater=10e-6, pcm_frac=0.4, si_margin=20e-6, x_max_factor=6.0,
        t_sub=300e-6, t_box=box, t_si=t_si, t_ox=2e-9, t_pcm=30e-9, t_alox=15e-9, t_sin=3e-6,
        h_x_fine=25e-9, h_x_pcm=100e-9, h_x_far=10e-6, h_z_pcm=2.5e-9,
        passive=(("sin", AIR),), tcr=0.0, r_series=0.0, **kin)


def run(dev, width, Pl, X0=None, t_end=None, rise=EDGE, fall=EDGE):
    t_end = t_end or max(10e-6, 6 * width)
    return dev.simulate(Pulse.trapezoid(0.0, rise, width, fall, Pl), t_end, X0=X0, seed=0, dt_max=2e-6)


def center_weights(dev, half=0.25e-6):
    """Area weights of the PCM over the rib (|x| < 0.25 um), which the optical mode sees."""
    cw = (dev.xc[: dev.nxp] < half)[:, None] * dev.dx_p[:, None] * dev.dz_p[None, :]
    return cw / cw.sum()


def bisect(f, lo=1e3, hi=2e5, rtol=0.01):
    """Smallest power per length [W/m] with f(P) True, assuming f is monotone."""
    while not f(hi):
        hi *= 1.5
        if hi > 2e6:
            return np.nan
    while hi / lo > 1 + rtol:
        m = np.sqrt(lo * hi)
        lo, hi = (lo, m) if f(m) else (m, hi)
    return hi


def job(cfg):
    name, kw = cfg
    dev = Device(params(**kw))
    cw = center_weights(dev)
    cX = lambda r: float((r["X_final"] * cw).sum())
    res = dict(name=name, cfg=kw)
    # (a) thermal: melting onset (peak PCM temperature reaches Tm) at 400 ns and 1 us
    P_on = {w: bisect(lambda P, w=w: run(dev, w, P)["T_pcm_max"].max() >= dev.p.Tm) for w in (400e-9, 1e-6)}
    res["ratio_onset_1us_400ns"] = P_on[1e-6] / P_on[400e-9]
    # amorphization threshold: the PCM over the rib ends amorphous (X <= 0.5)
    P_am = {w: bisect(lambda P, w=w: cX(run(dev, w, P)) <= 0.5) for w in (400e-9, 1e-6)}
    eta = P_am[400e-9] * L_WAIST / P_RESET          # (b) 21 V x 400 ns is the amorphization threshold
    scale = eta / L_WAIST                            # experimental W -> 2D W/m
    res["eta"] = eta
    res["P_onset_mW"] = {f"{w * 1e9:g}ns": P_on[w] / scale * 1e3 for w in P_on}
    res["P_amorph_mW"] = {f"{w * 1e9:g}ns": P_am[w] / scale * 1e3 for w in P_am}
    # (c) RESET window: over-rib X after cooling, at 1.1x and 1.3x the melting onset of each width
    res["window"] = {}
    for w in (400e-9, 1e-6, 2e-6, 5e-6, 10e-6):
        Pw = P_on[w] if w in P_on else bisect(lambda P, w=w: run(dev, w, P)["T_pcm_max"].max() >= dev.p.Tm)
        row = {}
        for f in (1.1, 1.3):
            s = run(dev, w, f * Pw)
            row[f"x{f}"] = dict(P_mW=f * Pw / scale * 1e3, center_X=cX(s), melt=s["melt_frac"],
                                amorph=s["amorph_frac"])
        res["window"][f"{w * 1e9:g}ns"] = row
    # (d) SET at the measured 18.6 mW, from a state amorphized by 1.05 x the measured RESET
    r = run(dev, 400e-9, 1.05 * P_RESET * scale)
    Xa = r["X_final"]
    res["reset_center_X"], res["reset_melt"] = cX(r), r["melt_frac"]
    res["set"] = {}
    for w in (5e-6, 100e-6, 1e-3):
        s = run(dev, w, P_SET * scale, X0=Xa, t_end=w + 20e-6, rise=100e-9, fall=100e-9)
        i = np.searchsorted(s["t"], w)
        res["set"][f"{w * 1e6:g}us"] = dict(center_X=cX(s), X_mean=float(s["X_mean"][-1]),
                                           T_pcm_mean=float(s["T_pcm_mean"][min(i, len(s["t"]) - 1)]))
    print(json.dumps(res), flush=True)
    return res


CONFIGS = [
    ("nominal (box 2 um)", dict(box=2e-6)),
    ("box 1 um", dict(box=1e-6)),
    ("box 3 um", dict(box=3e-6)),
    ("Si 220 nm", dict(box=2e-6, t_si=220e-9)),
    ("growth E1.0 u0.1", dict(E_growth=1.0, u_max=0.1)),
    ("growth E1.4 u0.3", dict(E_growth=1.4, u_max=0.3)),
    ("growth E1.2 u1", dict(E_growth=1.2, u_max=1.0)),
    ("growth E1.2 u3", dict(E_growth=1.2, u_max=3.0)),
    ("nose 10 us", dict(kin_nose=(700.0, 10e-6))),
    ("nose 1 us", dict(kin_nose=(700.0, 1e-6))),
    ("nose 1 us, 650 K", dict(kin_nose=(650.0, 1e-6))),
    ("GSST-like growth E2.2 u0.3", dict(E_growth=2.2, u_max=0.3)),
    # nucleation curves that put the melt-quenched flash-DSC peak at 624 K for 1.2e5 K/s (Lee Table 1);
    # tau_nuc_low (453 K) from scratch fit (kinetics_sb2se3.T_peak), Kissinger 8e3-1e6 K/s in the name
    ("DSC 750K/1us (2.2 eV), box 2", dict(box=2e-6, kin_nose=(750.0, 1e-6), tau_nuc_low=986.0)),
    ("DSC 750K/3us (1.8 eV), box 2", dict(box=2e-6, kin_nose=(750.0, 3e-6), tau_nuc_low=66.5)),
    ("DSC 750K/10us (1.4 eV), box 2", dict(box=2e-6, kin_nose=(750.0, 10e-6), tau_nuc_low=4.19)),
    ("DSC 750K/1us (2.2 eV), box 3", dict(box=3e-6, kin_nose=(750.0, 1e-6), tau_nuc_low=986.0)),
    ("DSC 750K/3us (1.8 eV), box 3", dict(box=3e-6, kin_nose=(750.0, 3e-6), tau_nuc_low=66.5)),
    ("DSC 750K/10us (1.4 eV), box 3", dict(box=3e-6, kin_nose=(750.0, 10e-6), tau_nuc_low=4.19)),
]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", type=int, nargs="*", default=None, help="config indices; merged into the json")
    a = ap.parse_args()
    cfgs = CONFIGS if a.only is None else [CONFIGS[i] for i in a.only]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, cfgs))
    old = {r["name"]: r for r in json.load(open(OUT))} if os.path.exists(OUT) else {}
    old.update({r["name"]: r for r in res})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump([old[n] for n, _ in CONFIGS if n in old], open(OUT, "w"), indent=1)
