"""Check the Sb2Se3 model against Sun et al., Nat. Commun. 16, 4291 (2025) (SB2SE3.md section 6).

Sources (read 2026-12-21): main text (PMC12064670), Supplementary Information, and the authors' data
record (DRUM hdl 1903/33817, thermoreflectance.xlsx, sheet "Transient_sweep").

Sun's Type I heater is the Rios 2022 bow-tie (same 21 V / 400 ns RESET, same Lincoln Lab wafers), already
reproduced by validate_rios_sb2se3.py. What Sun adds is a MEASURED thermal transient: transient
thermoreflectance of the centre of a 3 um wide, 5 um long doped-Si bridge (Type III, 220 nm Si, n ~1e19),
11 V, 400 ns pulse (rise 95 ns, fall 80 ns), peak rise 365 K, 50 ns steps. The decay after the pulse
sets how long a melted film spends near the crystallization nose, i.e. the RESET residue that
WORLD_CHECK.md ("Published Sb2Se3 operating windows") left open.

Checks:
  (A) thermal shape: the 2D cross-section model of one 3 um strip heater (etched sides, BOX 1-3 um; the
      BOX is not stated) at the power that gives the measured 365 K peak, against the measured rise and
      decay (10-90 % rise; decay to 1/2, 1/4, 1/10 of the peak), and Sun SI S2 for a 10 us pulse
      (an 800 ns pulse reaches >= 80 % of the 10 us value; steady after ~2 us). One fitted number (power).
  (B) residue on the measured quench: bulk crystallization (the "nucleation" term, the only path once the
      whole cell melts) integrated along the measured decay, scaled so the film peaks just above Tm, for
      the Lee-consistent noses (750 K with 1 / 3 / 10 us). Sun Type I and Rios fully amorphize with one
      400 ns pulse, so the residue must be small. Repeated on the model's own decay for the same heater.
  (C) the world-check devices: the same quench integral on the isolated-pixel decay of six
      results/world_check_sb2se3_pub devices after a 0.4 us and a 1 us RESET at 1.1 / 1.3 / 1.7 x melting
      onset (the world-check range), to see whether their residue comes from the kinetics or from slower
      cooling. The pixel width is read from the stored run (run_device redraws it per chain).

The measured trace below is from the authors' data record (CC BY-NC-SA 3.0 US; Sun H., Lian C., DRUM 2025,
doi 10.13016/ukb1-uyib).

    taskset -c 0-7,12-31 python validate_sun_sb2se3.py [--workers 6]
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import gen_dataset_v2 as G
from materials import sb2se3_lit
from pcm_sim import Device, Pulse

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "validate_sun_sb2se3.json")
AIR = (0.026, 1.2, 1005.0)

# Sun 2025 data record, thermoreflectance.xlsx / Transient_sweep: time [ns], temperature rise [K]
# (11 V, 400 ns pulse on the centre of the 3 um bridge of a Type III heater)
MEAS_T = np.array([-25, 25, 75, 125, 175, 225, 275, 325, 375, 425, 475, 525, 575, 625, 675, 725, 775, 825, 875,
                   925, 975, 1030, 1080, 1130, 1180, 1230, 1280, 1330, 1380, 1430, 1480, 1530, 1580, 1630,
                   1680, 1730, 1780, 1830, 1880, 1930], float) * 1e-9
MEAS_DT = np.array([-1.83, -2.92, -1.39, -1.23, -2.52, -2.38, -1.94, -1.89, -0.184, -1.67, -1.0, -0.404, 7.69,
                    90.3, 225, 279, 309, 331, 347, 359, 365, 347, 290, 245, 212, 187, 164, 146, 130, 114, 103,
                    90.5, 80.2, 72.1, 63.4, 55.9, 49.6, 43.0, 38.6, 34.1])
RISE, FALL, FWHM = 95e-9, 80e-9, 400e-9
FLAT = FWHM - 0.5 * (RISE + FALL)

# Lee-consistent bulk curves (SB2SE3.md section 3): nose (T, tau) and tau(453 K) through the 624 K DSC peak
NOSES = {"1us": ((750.0, 1e-6), 986.0), "3us": ((750.0, 3e-6), 66.5), "10us": ((750.0, 10e-6), 4.19)}


def shape_metrics(t, dT):
    """Alignment-free numbers of a rise/decay trace: 10-90 % rise time and decay times to 1/2, 1/4, 1/10."""
    t, dT = np.asarray(t), np.asarray(dT)
    i = int(np.argmax(dT))
    pk = dT[i]
    up_t, up_y = t[: i + 1], dT[: i + 1]
    cross = lambda tt, yy, lev: float(np.interp(lev, yy, tt))
    r10, r90 = cross(up_t, up_y, 0.1 * pk), cross(up_t, up_y, 0.9 * pk)
    dn_t, dn_y = t[i:], dT[i:]
    dec = {f: cross(dn_t[::-1], dn_y[::-1], f * pk) - t[i] for f in (0.5, 0.25, 0.1)}
    return dict(peak=float(pk), rise_10_90=r90 - r10, t_half=dec[0.5], t_quarter=dec[0.25], t_tenth=dec[0.1])


def bridge_params(box, kin="3us"):
    (nose, tau_low) = NOSES[kin]
    return sb2se3_lit(
        dispersion=False, w_heater=3e-6, pcm_frac=1 / 3, si_margin=0.0, x_max_factor=35.0, t_sub=300e-6,
        t_box=box, t_si=220e-9, t_ox=2e-9, t_pcm=30e-9, t_alox=30e-9, t_sin=3e-6, passive=(("sin", AIR),),
        h_x_fine=25e-9, h_x_pcm=100e-9, h_x_far=10e-6, h_z_pcm=2.5e-9, tcr=0.0, r_series=0.0,
        kin_nose=nose, tau_nuc_low=tau_low)


def residue_on(dev, t, T, T_from=None):
    """1 - exp(-integral of the bulk rate) along T(t), counted from the last time T exceeds Tm."""
    t, T = np.asarray(t), np.asarray(T)
    Tm = dev.p.Tm
    i0 = np.where(T >= Tm)[0]
    i0 = i0[-1] if len(i0) else (0 if T_from is None else int(np.argmax(T)))
    tt = np.linspace(t[i0], t[-1], 20000)
    k = dev.nucleation_rate(np.interp(tt, t, T))
    return float(1 - np.exp(-np.trapz(k, tt)))


def nose_time(t, T, lo=650.0, hi=850.0):
    """Time spent between lo and hi on the way down (after the peak)."""
    t, T = np.asarray(t), np.asarray(T)
    i = int(np.argmax(T))
    tt = np.linspace(t[i], t[-1], 20000)
    TT = np.interp(tt, t[i:], T[i:])
    return float(((TT > lo) & (TT < hi)).sum() * (tt[1] - tt[0]))


def measured_decay(T0, T_peak, t_tail=6e-6):
    """Measured trace scaled to peak at T_peak, tail extended with the measured last-decade slope."""
    t = MEAS_T.copy()
    f = np.clip(MEAS_DT / MEAS_DT.max(), 0, None)
    i = np.argmax(f)
    lt, lf = t[-6:], np.log(f[-6:])
    rate = -np.polyfit(lt, lf, 1)[0]
    tx = np.linspace(t[-1], t[-1] + t_tail, 60)[1:]
    t = np.concatenate([t, tx])
    f = np.concatenate([f, f[-1] * np.exp(-rate * (tx - MEAS_T[-1]))])
    return t[i:] - t[i], T0 + (T_peak - T0) * f[i:]


def job_thermal(box):
    dev = Device(bridge_params(box))
    T0 = dev.p.T0
    run = lambda P, w=FLAT, t_end=3e-6: dev.simulate(Pulse.trapezoid(0.0, RISE, w, FALL, P), t_end, seed=0,
                                                      dt_max=10e-9, dT_step=5.0)
    P = 2e4
    for _ in range(2):                      # the model is close to linear; two rescalings suffice
        r = run(P)
        pk = max(r["T_heater_max"]) - T0
        P *= 365.0 / pk
    r = run(P)
    t, dT = np.array(r["t"]), np.array(r["T_heater_max"]) - T0
    tg = np.arange(0, 3e-6, 5e-9)
    dTg = np.interp(tg, t, dT)
    long = run(P, w=10e-6, t_end=10.5e-6)
    tl, dl = np.array(long["t"]), np.array(long["T_heater_max"]) - T0
    d10 = float(np.interp(10e-6, tl, dl))
    t95 = float(tl[np.argmax(dl >= 0.95 * d10)])
    res = dict(box=box, P=P, model=shape_metrics(tg, dTg), meas=shape_metrics(MEAS_T, MEAS_DT),
               ratio_800ns_10us=float(np.interp(800e-9, tl, dl)) / d10, t95_10us=t95,
               trace=dict(t=tg[::4].tolist(), dT=dTg[::4].tolist()))
    # (B) quench residue: the model's own normalized decay vs the measured decay, film peak = Tm + 20 K
    res["residue"] = {}
    for kin in NOSES:
        dk = Device(bridge_params(box, kin))
        Tpk = dk.p.Tm + 20.0
        tm, Tmeas = measured_decay(T0, Tpk)
        i = int(np.argmax(dTg))
        Tmod = T0 + (Tpk - T0) * dTg[i:] / dTg[i]
        tmod = tg[i:] - tg[i]
        res["residue"][kin] = dict(measured=residue_on(dk, tm, Tmeas), model=residue_on(dk, tmod, Tmod))
    i = int(np.argmax(dTg))
    Tpk = dev.p.Tm + 20.0
    tm, Tmeas = measured_decay(T0, Tpk)
    res["nose_time_measured"] = nose_time(tm, Tmeas)
    res["nose_time_model"] = nose_time(tg[i:] - tg[i], T0 + (Tpk - T0) * dTg[i:] / dTg[i])
    print(json.dumps({k: v for k, v in res.items() if k != "trace"}), flush=True)
    return res


def job_reset_bridge(box):
    """Full 2D RESET on the 3 um strip (bulk + growth): residue in the melted film, per nose."""
    out = dict(box=box)
    for kin in NOSES:
        dev = Device(bridge_params(box, kin))
        on = G.Onset(dev, t_max=40e-6)
        for w in (400e-9, 1e-6):
            out[f"{kin}_{w * 1e9:g}ns"] = _reset_at(dev, w, on(w))
    print(json.dumps(out), flush=True)
    return out


def _reset_at(dev, w, P_on, f=1.1):
    s = dev.simulate(Pulse.trapezoid(0.0, 20e-9, w, 20e-9, f * P_on), max(10e-6, 6 * w), seed=0, dt_max=2e-6)
    T = np.array(s["T_pcm_mean"])
    melt = float(s["melt_frac"])
    return dict(P_on=P_on, melt=melt, amorph=float(s["amorph_frac"]), X_final=float(s["X_mean"][-1]),
                resid_of_melt=(melt - (1 - float(s["X_mean"][-1]))) / max(melt, 1e-9),
                bulk_integral_on_own_decay=residue_on(dev, s["t"], T), nose_time=nose_time(s["t"], T),
                T_pcm_max=float(max(s["T_pcm_max"])))


def job_pub(args):
    """Isolated pixel of a world-check device: RESET at 1.1 / 1.3 / 1.7 x onset, 0.4 and 1 us; residue and nose time."""
    chain, dd = args
    dev = Device(G.any_device_params(dd, dispersion=False))
    on = G.Onset(dev, t_max=40e-6)
    out = dict(chain=chain, W=dd["W"], t_box=dd["t_box"], t_pcm=dd["t_pcm"], t_sin=dd["t_sin"])
    for f in (1.1, 1.3, 1.7):
        for w in (400e-9, 1e-6):
            out[f"{f}x_{w * 1e9:g}ns"] = _reset_at(dev, w, on(w), f=f)
    print(json.dumps(out), flush=True)
    return out


def pub_devices(chains, pubdir="results/world_check_sb2se3_pub"):
    import world_check as WC
    _, devs = WC._devices("test", 24, material="sb2se3", tpcm=(20, 60))
    pub = os.path.join(HERE, pubdir)
    # run_device redraws the pixel width per chain; take it from the stored run
    return [(c, dict(dd, W=float(np.load(os.path.join(pub, f"dev_{c}.npz"))["W"]))) for c, dd in devs if c in chains]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--part", choices=["thermal", "reset", "pub", "all"], default="all")
    ap.add_argument("--chains", type=int, nargs="*", default=[39, 219, 9, 129, 89, 79])
    ap.add_argument("--pubdir", default="results/world_check_sb2se3_pub",
                    help="world-check run whose per-chain pixel widths --part pub uses")
    ap.add_argument("--key", default="pub", help="JSON key for --part pub (e.g. pub_narrow)")
    a = ap.parse_args()
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    with ProcessPoolExecutor(a.workers) as ex:
        if a.part in ("thermal", "all"):
            old["thermal"] = list(ex.map(job_thermal, [1e-6, 2e-6, 3e-6]))
        if a.part in ("reset", "all"):
            old["reset_bridge"] = list(ex.map(job_reset_bridge, [2e-6, 3e-6]))
        if a.part in ("pub", "all"):
            old[a.key] = list(ex.map(job_pub, pub_devices(set(a.chains), a.pubdir)))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(old, open(OUT, "w"), indent=1)
