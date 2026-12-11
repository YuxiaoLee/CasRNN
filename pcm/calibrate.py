"""Stage-0 calibration of pcm_sim against measurements and the Hu group's own models (see MATERIALS.md).

Stages (python -u calibrate.py <stage> ...):
  kinetics  nucleation time vs temperature for the v1 and literature GSST sets
  decay     thermal decay after a 12 us pulse, 100 um heater on 1 and 3 um BOX. Target: the
            platform paper's COMSOL fits, 1.9 us and 7.2 us (arXiv:2307.06216)
  nobile    rise and fall time constants of a 19 um heater on 1 um BOX, 4.8 us at 265 mW over 40 um.
            Targets: Nobile et al., ACS Photonics 2023 (815/843 ns measured; 0.98/0.85 us also quoted)
  voltage   RESET voltages for the Aryana 2023 stack (BOX 1-3 um, TCR 0 / 1e-3) and the Popescu 2024
            stack (370 nm GSST, 1.01 um BOX). Targets: 42 V onset and 45.5 V plateau (Aryana,
            40-50 Ohm), 45 V RESET (Popescu, ~42 Ohm)
  optics    reflectance vs crystalline fraction at 1550 nm and over the 0.6-1.7 um camera band.
            Target: ~23 % reflectance change on full amorphization in the camera band (Aryana 2023)

Results are appended to validation/calibration_results.json.
Run pinned: taskset -c 0-7,12-31 python -u calibrate.py all
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from materials import gsst_lit, have_nk
from pcm_sim import Device, Params, Pulse

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "validation", "calibration_results.json")
T_ON, RISE = 0.1e-6, 10e-9


def grid_kw(w, t_pcm=210e-9):
    """Grid settings for wide heaters, as in validate_aryana.py."""
    return dict(w_heater=w, x_max_factor=max(5.0, 100e-6 / w), t_sub=500e-6,
                h_x_fine=min(100e-9, max(10e-9, w / 200)), h_x_pcm=min(1e-6, max(25e-9, w / 60)),
                h_x_far=20e-6, h_z_pcm=min(21e-9, t_pcm / 30))


def lit(**kw):
    return gsst_lit(**kw)


# ----------------------------------------------------------------------------- kinetics
def stage_kinetics():
    T = np.array([500, 550, 595, 650, 700, 740, 760, 800, 820, 850, 880], dtype=float)
    out = {}
    for name, p in (("v1", Params()), ("lit", lit(dispersion=False))):
        d = Device(replace(p, w_heater=5e-6))
        with np.errstate(divide="ignore"):
            tau = 1 / d.nucleation_rate(T)
        out[name] = dict(E_nuc=d.E_nuc, nose_K=d.T_n_peak, tau_min_s=1 / d.k_n_peak, growth_peak_K=d.T_u_peak,
                         T=T.tolist(), tau_s=[float(x) for x in tau])
        print(f"{name:4s} E_nuc {d.E_nuc:.2f} eV, nose {d.T_n_peak:.0f} K, tau_min {1 / d.k_n_peak:.3g} s, "
              f"growth peak {d.T_u_peak:.0f} K (u_max {p.u_max} m/s)")
        print("     T (K)   " + " ".join(f"{t:>8.0f}" for t in T))
        print("     tau (s) " + " ".join(f"{x:8.2g}" for x in tau))
    print("targets: nose ~820 K (2307.06216), >= 10 ms there; ~60 s at 595 K; sub-second only above ~760 K "
          "(Vitale 2022); device SETs 11 ms - 1 s")
    return out


# ----------------------------------------------------------------------------- thermal transients
def _fit_decay(t, y, t_off, frac_lo=0.1):
    """y is the rise above T0. Log-linear least-squares time constant from t_off until y falls to
    frac_lo of its value at t_off, and the time to fall to 1/e."""
    m = t >= t_off
    tt, yy = t[m] - t_off, y[m]
    y0 = yy[0]
    w = yy > frac_lo * y0
    slope = np.polyfit(tt[w], np.log(yy[w]), 1)[0]
    below = np.nonzero(yy < y0 / np.e)[0]
    if len(below) == 0:
        return -1 / slope, np.nan
    i = below[0]
    t_e = float(np.interp(y0 / np.e, [yy[i], yy[i - 1]], [tt[i], tt[i - 1]]))
    return -1 / slope, t_e


def _fit_rise(t, y, t_on, t_off):
    m = (t >= t_on) & (t <= t_off)
    tt, yy = t[m] - t_on, y[m]
    y_end = yy[-1]
    t_63 = float(np.interp(1 - 1 / np.e, yy / y_end, tt))
    return t_63


def _run_transient(kw):
    P, width, t_after = kw.pop("P"), kw.pop("width"), kw.pop("t_after")
    dev = Device(lit(dispersion=False, **kw))
    t_off = T_ON + RISE + width
    r = dev.simulate(Pulse.trapezoid(T_ON, RISE, width, RISE, P), t_off + t_after, dt_max=50e-9)
    y = r["T_pcm_max"] - dev.p.T0
    tau_fit, t_e = _fit_decay(r["t"], y, t_off)
    return dict(kw={k: v for k, v in kw.items() if k in ("t_box", "w_heater", "t_pcm")}, P=P, width=width,
                T_peak=float(r["T_pcm_max"].max()), tau_decay_fit=tau_fit, t_decay_1e=t_e,
                t_rise_63=_fit_rise(r["t"], y, T_ON, t_off), wall_s=r["wall_s"])


def stage_decay():
    # platform: 220 nm SOI, 10 nm SiO2, GSST (thickness not given; 100 nm here), 20 nm Al2O3, SiNx
    jobs = []
    for t_box in (1e-6, 3e-6):
        for t_pcm in (50e-9, 200e-9):
            kw = grid_kw(100e-6, t_pcm)
            kw.update(t_box=t_box, t_si=220e-9, t_ox=10e-9, t_pcm=t_pcm, t_alox=20e-9, tcr=0.0,
                      P=0.6e5, width=12e-6, t_after=40e-6)
            jobs.append(kw)
    with ProcessPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(_run_transient, jobs))
    for r in res:
        print(f"  BOX {r['kw']['t_box'] * 1e6:.0f} um, GSST {r['kw']['t_pcm'] * 1e9:.0f} nm: decay fit "
              f"{r['tau_decay_fit'] * 1e6:.2f} us, 1/e time {r['t_decay_1e'] * 1e6:.2f} us "
              f"(peak {r['T_peak']:.0f} K)")
    print("  target (COMSOL, 3D square heater): 1.9 us on 1 um BOX, 7.2 us on 3 um BOX")
    return res


def stage_nobile():
    # 19 x 40 um2 heater in 140 nm Si on 1 um BOX; 31/17/10 nm SiO2/GST/SiO2; no thick cap.
    # GST constants: k 0.2 (amorphous), rho 5870, cp 212 (MATERIALS.md); the 17 nm film is a
    # negligible heat load either way. 265 mW over a 40 um length.
    jobs = []
    for t_box in (1e-6,):
        kw = grid_kw(19e-6, 17e-9)
        kw.update(t_box=t_box, t_si=140e-9, t_ox=31e-9, t_pcm=17e-9, t_alox=10e-9, t_sin=20e-9,
                  pcm_frac=0.9, h_z_pcm=17e-9 / 4, tcr=0.0, rho_pcm=5870.0, cp_low=212.0, cp_cr=212.0,
                  cp_high=212.0, k_am=0.2, k_cr=0.5, k_cr_hot=0.9, Tm=890.0, G_tbc_pcm=36e6,
                  P=0.265 / 40e-6, width=4.8e-6, t_after=8e-6)
        jobs.append(kw)
    res = [_run_transient(dict(j)) for j in jobs]
    for r in res:
        print(f"  BOX {r['kw']['t_box'] * 1e6:.0f} um: rise (63 %) {r['t_rise_63'] * 1e9:.0f} ns, decay fit "
              f"{r['tau_decay_fit'] * 1e9:.0f} ns, 1/e {r['t_decay_1e'] * 1e9:.0f} ns, peak {r['T_peak']:.0f} K")
    print("  target (thermoreflectance at the centre): rise 815 +- 139 ns, fall 843 +- 159 ns "
          "(also quoted: 0.98 / 0.85 us)")
    return res


# ----------------------------------------------------------------------------- RESET voltages
def _melt(args):
    P, kw = args
    tm = kw.get("Tm", lit(dispersion=False).Tm)
    dev = Device(lit(dispersion=False, **kw))
    t_off = T_ON + RISE + 10e-6
    r = dev.simulate(Pulse.trapezoid(T_ON, RISE, 10e-6, RISE, P), t_off + 1e-6)
    return dev.melt_fraction(r["T_peak"], tm)


def _find_power(args):
    target, kw = args
    lo, hi = 0.5e5, 6.0e5
    for _ in range(11):
        mid = np.sqrt(lo * hi)
        if _melt((mid, kw)) < target:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def stage_voltage():
    cases = []
    for t_box in (1e-6, 2e-6, 3e-6):
        for tcr in (0.0, 1e-3):
            kw = grid_kw(200e-6, 210e-9)
            kw.update(t_box=t_box, tcr=tcr)
            cases.append(("Aryana 2023", kw, (40.0, 45.0, 50.0)))
    for tcr in (0.0, 1e-3):  # Aryana stack with a typical Si3N4 heat capacity instead of Table 1's 1631
        kw = grid_kw(200e-6, 210e-9)
        kw.update(t_box=3e-6, tcr=tcr, passive=(("sin", (2.0, 3100.0, 700.0)),))
        cases.append(("Aryana, SiN cp 700", kw, (40.0, 45.0, 50.0)))
    for tcr in (0.0, 1e-3):
        kw = grid_kw(200e-6, 370e-9)
        kw.update(t_box=1.01e-6, tcr=tcr, t_si=157e-9, t_ox=10e-9, t_pcm=370e-9, t_alox=20e-9, t_sin=310e-9)
        cases.append(("Popescu 2024", kw, (42.0,)))
    jobs = [(f, kw) for _, kw, _ in cases for f in (0.05, 0.99)]
    with ProcessPoolExecutor(min(len(jobs), 24)) as ex:
        P = list(ex.map(_find_power, jobs))
    res = []
    for i, (name, kw, R0s) in enumerate(cases):
        p05, p99 = P[2 * i], P[2 * i + 1]
        L = 200e-6
        v = lambda Pn: " / ".join(f"{np.sqrt(Pn * L * R0):4.1f}" for R0 in R0s)
        print(f"  {name:18s} BOX {kw['t_box'] * 1e6:4.2f} um TCR {kw['tcr']:.0e}: onset {p05 / 1e3:6.1f} mW/um "
              f"({v(p05)} V), full {p99 / 1e3:6.1f} mW/um ({v(p99)} V)  [R0 = {'/'.join(f'{r:.0f}' for r in R0s)} Ohm]")
        res.append(dict(case=name, t_box=kw["t_box"], tcr=kw["tcr"], P_onset=p05, P_full=p99,
                        V_onset=[float(np.sqrt(p05 * L * r)) for r in R0s],
                        V_full=[float(np.sqrt(p99 * L * r)) for r in R0s]))
    print("  targets: Aryana 2023 no change up to 42 V, plateau at 45.5 V (40-50 Ohm); "
          "Popescu 2024 RESET at 45 V (~42 Ohm/sq heater)")
    return res


# ----------------------------------------------------------------------------- optics
def stage_optics():
    xs = np.linspace(0, 1, 11)
    band = tuple(np.linspace(0.6e-6, 1.7e-6, 45))
    sets = [("v1", Params()), ("lit, 1550 nm constants", lit(dispersion=False))]
    if have_nk("gsst_amorphous", "gsst_crystalline"):
        sets.append(("lit, tabulated dispersion", lit()))
        sets.append(("lit, dispersion, 250 C anneal (mix -1)", lit(nk_mix=-1.0)))
        sets.append(("lit, dispersion, 350 C anneal (mix +1)", lit(nk_mix=1.0)))
    else:
        print("  (no optics/gsst_*.csv yet: dispersion skipped)")
    out = {}
    for name, p in sets:
        d = Device(replace(p, w_heater=5e-6, probes=(("1550", (1550e-9,)), ("band", band))))
        T = np.full((d.nx, d.nz), d.p.T0)
        R = [d.reflectance_probes(np.full((d.nxp, d.nzp), x), T) for x in xs]
        r1550 = [r["1550"] for r in R]
        rb = [r["band"] for r in R]
        out[name] = dict(R_1550=r1550, R_band=rb)
        print(f"  {name}: R(X) at 1550 nm " + " ".join(f"{r:.3f}" for r in r1550))
        print(f"  {'':{len(name)}s}  camera band, crystalline -> amorphous: {rb[-1]:.3f} -> {rb[0]:.3f} "
              f"({(rb[0] - rb[-1]) / rb[-1] * 100:+.0f} %)")
    print("  target: ~23 % reflectance change on full amorphization, 0.6-1.7 um SWIR camera (Aryana 2023)")
    return out


STAGES = dict(kinetics=stage_kinetics, decay=stage_decay, nobile=stage_nobile, voltage=stage_voltage,
              optics=stage_optics)


def main():
    names = sys.argv[1:] or ["all"]
    if names == ["all"]:
        names = list(STAGES)
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for n in names:
        t0 = time.time()
        print(f"== {n}")
        results[n] = STAGES[n]()
        print(f"   ({time.time() - t0:.0f} s)")
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(results, open(OUT, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
