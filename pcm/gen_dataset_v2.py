"""Dataset v2: GSST switching across randomized device stacks, drive families and initial states.

Differences from v1 (gen_dataset.py), following reports/ and MATERIALS.md:
  * Material: literature GSST (materials.gsst_lit), not the v1 constants. Uncertain material
    parameters, including the crystallization kinetics, are sampled per device.
  * Device: heater width 3-200 um, BOX 1-3 um, layer thicknesses, cap, TCR and series resistance
    are sampled per device. Every sampled value is stored (`dev`, names in meta) so models can be
    conditioned on it, and held-out ranges give out-of-distribution splits.
  * Drive families: single pulses (incl. overdrive), 2-3 pulses, bursts of short pulses, long
    homogenizing pulses, sub-threshold anneals. Chains are either independent events or
    incremental programming (same pulse, amplitude stepped up event by event).
  * Initial states: crystalline, amorphous, uniform partial, a melt-shaped amorphous dome, and
    smooth random fields; chains then carry the history.
  * Signals: V(t), I(t) and heater resistance (for in-pulse electrical inference), reflectance at
    1550 nm and averaged over the 0.6-1.7 um camera band, peak heater temperature (overdrive
    risk), and maps of peak temperature and time above Tm (design targets).
Amplitudes are set relative to a per-device estimate of the melting onset, from one weak-pulse
linear response of that device (TCR and series resistance included in the conversion).

Usage (pin the cores):
  taskset -c 0-7,12-31 python -u gen_dataset_v2.py test
  taskset -c 0-7,12-31 python -u gen_dataset_v2.py gen --chains 50 --out data/v2_pilot
  python gen_dataset_v2.py stats --out data/v2_pilot
  python gen_dataset_v2.py merge --out data/v2_pilot
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from materials import GSST_LIT, SB2SE3_LIT, gsst_lit, have_nk, sb2se3_lit, sb2se3_tau_low
from pcm_sim import Device, Pulse
from gen_dataset import interval_means, pulse_interval_means, to_norm_grid, NS, NU

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "v2")
DT, NT = 0.1e-6, 500                      # output grid: 0 .. 49.9 us
T_WIN = DT * NT
EVENTS_PER_CHAIN, P_NEW_STATE, P_SET = 6, 0.2, 0.5
T_SETTLE, T_SETTLE_MAX = 500.0, 2e-3
BAND = tuple(np.linspace(0.6e-6, 1.7e-6, 12))
CHANNELS = ["P_nom", "P_diss", "V", "I", "R_heater", "T_heater", "T_heater_max", "T_pcm_mean",
            "T_pcm_max", "X_mean", "liq_frac", "R_1550", "R_band"]
DEV_NAMES = ["W", "t_box", "t_si", "t_ox", "t_pcm", "t_alox", "t_sin", "sin_cp", "pcm_frac", "tcr",
             "r_series", "R_sheet", "L_heater", "Tm", "k_am", "k_cr", "k_cr_hot", "k_liq", "rhocp_scale",
             "cp_high_scale", "dHf", "G_tbc_pcm", "T_nose", "tau_nose", "tau_low", "u_max", "nuc_sigma",
             "nk_mix", "n_am_shift"]
FAMILIES = ["single", "multi", "burst", "long", "anneal"]
FAMILY_P = [0.45, 0.20, 0.15, 0.10, 0.10]
INIT_KINDS = ["cryst", "amorph", "uniform", "dome", "field"]
START_KINDS = INIT_KINDS + ["history", "set"]   # how an event's initial state arose
INIT_P = [0.37, 0.08, 0.15, 0.22, 0.18]


def _logu(rng, a, b):
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


# ----------------------------------------------------------------------------- devices
def sample_device(rng):
    d = dict(
        W=_logu(rng, 3e-6, 200e-6), t_box=rng.uniform(1e-6, 3e-6), t_si=rng.uniform(140e-9, 220e-9),
        t_ox=rng.uniform(10e-9, 30e-9), t_pcm=_logu(rng, 50e-9, 400e-9), t_alox=rng.uniform(10e-9, 30e-9),
        t_sin=20e-9 if rng.random() < 0.2 else rng.uniform(200e-9, 900e-9), sin_cp=rng.uniform(700.0, 1631.0),
        pcm_frac=rng.uniform(0.5, 0.9), tcr=rng.uniform(0.5e-3, 1.5e-3), r_series=rng.uniform(0.0, 0.3),
        R_sheet=rng.uniform(30.0, 60.0),
        Tm=rng.uniform(880.0, 905.0), k_am=rng.uniform(0.17, 0.23), k_cr=rng.uniform(0.40, 0.56),
        k_cr_hot=rng.uniform(0.55, 0.75), k_liq=_logu(rng, 0.2, 2.0), rhocp_scale=rng.uniform(0.9, 1.1),
        cp_high_scale=rng.uniform(0.8, 1.2), dHf=rng.uniform(100e3, 170e3), G_tbc_pcm=_logu(rng, 10e6, 100e6),
        T_nose=rng.uniform(790.0, 850.0), tau_nose=_logu(rng, 3e-3, 30e-3), tau_low=_logu(rng, 0.5, 100.0),
        u_max=_logu(rng, 1e-4, 0.1), nuc_sigma=rng.uniform(0.0, 1.0),
        nk_mix=rng.uniform(-1.0, 1.0), n_am_shift=rng.uniform(-0.1, 0.3))   # optical batch variation
    # length along the current: square pixels from 20 um, long strips below
    d["L_heater"] = d["W"] if d["W"] >= 20e-6 else rng.uniform(20e-6, 60e-6)
    return d


def device_params(d, dispersion=True):
    W = d["W"]
    base = GSST_LIT
    s = d["rhocp_scale"]
    kw = dict(
        w_heater=W, pcm_frac=d["pcm_frac"], t_sub=300e-6, x_max_factor=max(5.0, 100e-6 / W),
        h_x_fine=min(100e-9, max(10e-9, W / 200)), h_x_pcm=min(1e-6, max(25e-9, W / 60)), h_x_far=20e-6,
        h_z_pcm=d["t_pcm"] / 24,
        t_box=d["t_box"], t_si=d["t_si"], t_ox=d["t_ox"], t_pcm=d["t_pcm"], t_alox=d["t_alox"], t_sin=d["t_sin"],
        passive=(("sin", (2.0, 3100.0, d["sin_cp"])),),
        tcr=d["tcr"], r_series=d["r_series"], heater_R0=d["R_sheet"] * d["L_heater"] / W, heater_L=d["L_heater"],
        Tm=d["Tm"], k_am=d["k_am"], k_cr=d["k_cr"], k_cr_hot=d["k_cr_hot"], k_liq=d["k_liq"],
        cp_low=base["cp_low"] * s, cp_cr=base["cp_cr"] * s, cp_high=base["cp_high"] * s * d["cp_high_scale"],
        dHf=d["dHf"], G_tbc_pcm=d["G_tbc_pcm"],
        kin_nose=(d["T_nose"], d["tau_nose"]), T_nuc_low=595.0, tau_nuc_low=d["tau_low"],
        u_max=d["u_max"], nuc_sigma=d["nuc_sigma"], nuc_scale=d.get("nuc_scale", 1.0), nk_mix=d["nk_mix"], n_am_shift=d["n_am_shift"],
        probes=(("band", BAND),))
    return gsst_lit(dispersion=dispersion, **kw)


SB2SE3_NAMES = ["Tm", "k_am", "k_cr", "k_cr_hot", "k_liq", "rhocp_scale", "cp_high_scale", "dHf", "G_tbc_pcm",
                "T_nose", "tau_nose", "T_dsc", "tau_low", "u_max", "E_growth", "nuc_sigma", "k_scale", "n_am_shift",
                "n_cr_shift"]


def sample_sb2se3_material(rng):
    """Sb2Se3 material draw (ranges and sources in SB2SE3.md). The bulk-crystallization curve has its
    nose at T_nose with tau_nose, and tau_low (453 K) is solved so a 1.2e5 K/s scan peaks at T_dsc
    (624 +- 10 K, Lee 2025 NanoDSC). Rim growth must give >= 10 um in 5 min at 433 K (Wu,
    arXiv:2312.03629). Draws that fail either are redrawn."""
    while True:
        m = dict(
            Tm=rng.uniform(875.0, 893.0), k_am=rng.uniform(0.18, 0.25), k_cr=rng.uniform(0.60, 0.80),
            k_cr_hot=rng.uniform(0.30, 0.45), k_liq=_logu(rng, 0.2, 2.0), rhocp_scale=rng.uniform(0.9, 1.1),
            cp_high_scale=rng.uniform(0.85, 1.25), dHf=rng.uniform(90e3, 140e3), G_tbc_pcm=_logu(rng, 10e6, 100e6),
            T_nose=rng.uniform(*SB2SE3_T_NOSE), tau_nose=_logu(rng, *SB2SE3_TAU_NOSE), T_dsc=rng.uniform(614.0, 634.0),
            u_max=_logu(rng, 0.05, 1.0), E_growth=rng.uniform(1.0, 1.4), nuc_sigma=rng.uniform(0.0, 1.0),
            k_scale=rng.uniform(0.0, 1.0), n_am_shift=rng.uniform(-0.14, 0.0), n_cr_shift=rng.uniform(-0.10, 0.0))
        tl = sb2se3_tau_low(m["Tm"], m["T_nose"], m["tau_nose"], T_peak=m["T_dsc"])
        if tl is None:
            continue
        m["tau_low"] = tl
        d = Device(sb2se3_lit(dispersion=False, Tm=m["Tm"], dHf=m["dHf"], u_max=m["u_max"], E_growth=m["E_growth"],
                              kin_nose=(m["T_nose"], m["tau_nose"]), tau_nuc_low=m["tau_low"],
                              w_heater=10e-6, t_pcm=60e-9, h_z_pcm=5e-9))
        if float(d.growth_speed(np.array([433.0]))[0]) * 300.0 >= 10e-6:
            return m


# bulk-crystallization nose (SB2SE3.md Section 4): Lee's 624 K peak at 1.2e5 K/s excludes noses at
# <= 700 K faster than ~3 us; Rios 2022 needs ~1-3 us (quench residue growing with RESET width) and Lee's
# Kissinger 1.2 eV points to ~10 us
SB2SE3_T_NOSE = (730.0, 770.0)
SB2SE3_TAU_NOSE = (1e-6, 1e-5)


def device_params_sb2se3(d, dispersion=True):
    """device_params for an Sb2Se3 device: geometry entries as in DEV_NAMES, material as SB2SE3_NAMES."""
    W = d["W"]
    base = SB2SE3_LIT
    s = d["rhocp_scale"]
    kw = dict(
        w_heater=W, pcm_frac=d["pcm_frac"], t_sub=300e-6, x_max_factor=max(5.0, 100e-6 / W),
        h_x_fine=min(100e-9, max(10e-9, W / 200)), h_x_pcm=min(1e-6, max(25e-9, W / 60)), h_x_far=20e-6,
        h_z_pcm=d["t_pcm"] / 24,
        t_box=d["t_box"], t_si=d["t_si"], t_ox=d["t_ox"], t_pcm=d["t_pcm"], t_alox=d["t_alox"], t_sin=d["t_sin"],
        passive=(("sin", (2.0, 3100.0, d["sin_cp"])),),
        tcr=d["tcr"], r_series=d["r_series"], heater_R0=d["R_sheet"] * d["L_heater"] / W, heater_L=d["L_heater"],
        Tm=d["Tm"], k_am=d["k_am"], k_cr=d["k_cr"], k_cr_hot=d["k_cr_hot"], k_liq=d["k_liq"],
        cp_low=base["cp_low"] * s, cp_cr=base["cp_cr"] * s, cp_high=base["cp_high"] * s * d["cp_high_scale"],
        dHf=d["dHf"], G_tbc_pcm=d["G_tbc_pcm"],
        kin_nose=(d["T_nose"], d["tau_nose"]), T_nuc_low=base["T_nuc_low"], tau_nuc_low=d["tau_low"],
        u_max=d["u_max"], E_growth=d["E_growth"], nuc_sigma=d["nuc_sigma"], nuc_scale=d.get("nuc_scale", 1.0),
        k_scale=d["k_scale"], n_am_shift=d["n_am_shift"], n_cr_shift=d["n_cr_shift"],
        probes=(("band", BAND),))
    return sb2se3_lit(dispersion=dispersion, **kw)


def any_device_params(d, dispersion=True):
    """GSST or Sb2Se3 device_params, by the 'sb2se3' flag in the device dict."""
    return device_params_sb2se3(d, dispersion) if d.get("sb2se3") else device_params(d, dispersion)


def make_device(rng):
    for _ in range(50):
        d = sample_device(rng)
        try:
            return d, Device(device_params(d))
        except ValueError:          # kinetics calibration without a valid barrier: resample
            continue
    raise RuntimeError("no valid device")


class Onset:
    """Melting-onset estimate for rectangular pulses, from the linear step response of the device."""

    def __init__(self, dev, t_max=40e-6):
        p = dev.p
        self.p = p
        P_probe = 0.02 * 1.5e5 * (p.w_heater / 200e-6) + 1e2
        r = dev.simulate(Pulse.trapezoid(0.0, 1e-9, t_max, 1e-9, P_probe), t_max, dt_max=100e-9)
        rho = 1 + p.tcr * (r["T_heater"] - p.T0)
        P_eff = P_probe * rho * (1 + p.r_series) ** 2 / (rho + p.r_series) ** 2
        self.t = r["t"]
        self.S_pcm = (r["T_pcm_max"] - p.T0) / np.maximum(P_eff, 1e-30)
        self.S_h = (r["T_heater"] - p.T0) / np.maximum(P_eff, 1e-30)

    def __call__(self, width):
        p = self.p
        S = float(np.interp(width, self.t, self.S_pcm))
        Sh = float(np.interp(width, self.t, self.S_h))
        P_diss = (p.Tm - p.T0) / S
        rho = 1 + p.tcr * 0.7 * P_diss * Sh          # droop: heater resistance averaged over the pulse
        s = p.r_series
        return P_diss * (rho + s) ** 2 / (rho * (1 + s) ** 2)


# ----------------------------------------------------------------------------- drives
def _pulse_row(rng, t, width, onset, m):
    rise = _logu(rng, 10e-9, 300e-9)
    fall = _logu(rng, 10e-9, min(5e-6, max(20e-9, width)))
    return (t, rise, width, fall, m * onset(width), m)


def sample_drive(rng, family, onset, m_scale=None, template=None):
    """Rows (t0, rise, width, fall, amplitude, amplitude / onset). m_scale and template are used
    by incremental chains: the same pulse shape with its amplitude scaled."""
    if template is not None:
        return [(t, r, w, f, a * m_scale, m * m_scale) for t, r, w, f, a, m in template]
    t = rng.uniform(0.5e-6, 2e-6)
    rows = []
    if family == "single":
        rows.append(_pulse_row(rng, t, _logu(rng, 0.3e-6, 20e-6), onset, _logu(rng, 0.6, 2.2)))
    elif family == "multi":
        for _ in range(rng.choice([2, 3])):
            row = _pulse_row(rng, t, _logu(rng, 0.3e-6, 8e-6), onset, _logu(rng, 0.6, 1.8))
            rows.append(row)
            t = row[0] + row[1] + row[2] + row[3] + _logu(rng, 0.3e-6, 8e-6)
    elif family == "burst":
        n, width, gap = rng.integers(3, 7), _logu(rng, 0.2e-6, 1.5e-6), _logu(rng, 0.2e-6, 3e-6)
        m = _logu(rng, 0.5, 1.5)
        for _ in range(n):
            row = (t, 20e-9, width, 20e-9, m * onset(width), m)
            rows.append(row)
            t += width + 40e-9 + gap
    elif family == "long":
        rows.append(_pulse_row(rng, t, rng.uniform(15e-6, 30e-6), onset, rng.uniform(0.9, 1.5)))
    elif family == "anneal":
        rows.append(_pulse_row(rng, t, rng.uniform(5e-6, 30e-6), onset, rng.uniform(0.3, 0.85)))
    end = max(r[0] + r[1] + r[2] + r[3] for r in rows)
    if end > 36e-6:                              # keep >= 14 us of cooling in the window
        return sample_drive(rng, family, onset)
    return rows


def make_pulse(rows):
    return Pulse.concat([Pulse.trapezoid(t, r, w, f, a) for t, r, w, f, a, _ in rows])


# ----------------------------------------------------------------------------- initial states
def sample_state(rng, dev, kind):
    a_p = 0.5 * dev.p.w_heater * dev.p.pcm_frac
    s = (dev.xc[: dev.nxp] / a_p)[:, None]                                            # 0 centre .. 1 edge
    u = ((dev.zc[dev.jp0:dev.jp1] - dev.ze[dev.jp0]) / (dev.ze[dev.jp1] - dev.ze[dev.jp0]))[None, :]  # 0 bottom
    shape = (dev.nxp, dev.nzp)
    if kind == "cryst":
        return np.ones(shape)
    if kind == "amorph":
        return np.zeros(shape)
    if kind == "uniform":
        return np.full(shape, rng.uniform(0.05, 0.95))
    if kind == "dome":                            # amorphous region grown from the hot bottom centre
        a, b = rng.uniform(0.15, 1.3), rng.uniform(0.2, 1.6)
        bg = 1.0 if rng.random() < 0.7 else rng.uniform(0.3, 1.0)
        return np.where((s / a) ** 2 + (u / b) ** 2 < 1, 0.0, bg) * np.ones(shape)
    if kind == "field":                           # smooth random field, thresholded or continuous
        f = np.zeros(shape)
        for _ in range(4):
            kx, kz = rng.uniform(0.5, 4.0), rng.uniform(0.3, 2.0)
            f += rng.normal() * np.cos(np.pi * kx * s + rng.uniform(0, 2 * np.pi)) * np.cos(
                np.pi * kz * u + rng.uniform(0, 2 * np.pi))
        f = (f - f.mean()) / (f.std() + 1e-12)
        if rng.random() < 0.5:
            return (f > rng.normal(0, 0.7)).astype(float)
        return 1 / (1 + np.exp(-2.0 * f + rng.normal(0, 1)))
    raise ValueError(kind)


def quasi_static_set(rng, dev, X):
    """A SET between events (ms-s, not simulated in time): isothermal nucleation at T_set for t_set
    with this device's kinetics, uniform temperature, growth neglected."""
    T_set, t_set = rng.uniform(650.0, 850.0), _logu(rng, 1e-3, 1.0)
    k = float(dev.nucleation_rate(np.array([min(T_set, dev.p.Tm - 1.0)]))[0])
    return 1 - (1 - X) * np.exp(-k * t_set), T_set, t_set


# ----------------------------------------------------------------------------- events
def _cell_weights(dev):
    w = dev.dx_p[:, None] * dev.dz_p[None, :]
    return w / w.sum()


def run_event(dev, rows, X0):
    pulse = make_pulse(rows)
    r = dev.simulate(pulse, T_WIN + DT, X0=X0)
    tg = np.arange(NT) * DT
    edges = np.arange(NT + 1) * DT
    out = np.empty((NT, len(CHANNELS)), dtype=np.float64)
    out[:, 0] = pulse_interval_means(pulse, edges)
    for c, key in ((1, "P"), (2, "V"), (3, "I")):                     # piecewise constant per step
        out[:, c] = interval_means(r["t"], r[key], edges)
    for c, key in enumerate(["R_heater", "T_heater", "T_heater_max", "T_pcm_mean", "T_pcm_max", "X_mean",
                             "liq_frac", "R", "R_band"], start=4):
        out[:, c] = np.interp(tg, r["t"], r[key])
    X, T = r["X_final"], r["T_final"]
    n_steps, wall = r["n_steps"], r["wall_s"]
    melted, t_above, T_peak = r["melted"].copy(), r["t_above_Tm"].copy(), r["T_peak"].copy()
    T_heater_peak = float(r["T_heater_max"].max())
    t_extra = 0.0
    while T[dev.pcm].max() > T_SETTLE and t_extra < T_SETTLE_MAX:     # let the device cool
        span = 50e-6 if t_extra < 100e-6 else 200e-6
        rs = dev.simulate(Pulse(np.array([0.0]), np.array([0.0])), span, X0=X, T_init=T)
        X, T = rs["X_final"], rs["T_final"]
        melted |= rs["melted"]
        t_above += rs["t_above_Tm"]
        np.maximum(T_peak, rs["T_peak"], out=T_peak)
        n_steps += rs["n_steps"]
        wall += rs["wall_s"]
        t_extra += span
    w_p = _cell_weights(dev)
    T0 = np.full_like(T, dev.p.T0)
    R_f, _ = dev.reflectance(X, T0)
    R_fb = dev.reflectance_probes(X, T0)["band"]
    return dict(trace=out, X_final=X, Xf_norm=to_norm_grid(dev, X), Xf_mean=float((X * w_p).sum()),
                Tpeak_norm=to_norm_grid(dev, T_peak), tabove_norm=to_norm_grid(dev, t_above),
                R_final=R_f, R_final_band=R_fb, melt_frac=float((melted * w_p).sum()),
                amorph_frac=float(((X < 0.5) * w_p).sum()), T_pcm_peak=float(T_peak.max()),
                T_heater_peak=T_heater_peak, n_steps=n_steps, wall=wall,
                settled=bool(T[dev.pcm].max() <= T_SETTLE), t_extra=t_extra)


def run_chain(chain_id, seed_base=20261210):
    rng = np.random.default_rng([seed_base, chain_id])
    d, dev = make_device(rng)
    onset = Onset(dev)
    t_resp = np.arange(400) * DT          # linear step responses (K per W/m), for the Green's-function baseline
    resp = np.stack([np.interp(t_resp, onset.t, onset.S_pcm), np.interp(t_resp, onset.t, onset.S_h)], -1)
    w_p = _cell_weights(dev)
    incremental = rng.random() < 0.3
    if incremental:     # multilevel programming: start crystalline or mostly crystalline, step up
        init_kind = "cryst" if rng.random() < 0.7 else "uniform"
        X = np.ones((dev.nxp, dev.nzp)) if init_kind == "cryst" else np.full((dev.nxp, dev.nzp), rng.uniform(0.7, 1.0))
    else:
        init_kind = INIT_KINDS[rng.choice(len(INIT_KINDS), p=INIT_P)]
        X = sample_state(rng, dev, init_kind)
    template, m_step = None, rng.uniform(1.02, 1.08)
    recs = []
    for k in range(EVENTS_PER_CHAIN):
        set_T = set_t = 0.0
        if k > 0 and not incremental and rng.random() < P_NEW_STATE:
            init_kind = INIT_KINDS[rng.choice(len(INIT_KINDS), p=INIT_P)]
            X = sample_state(rng, dev, init_kind)
        elif k > 0 and not incremental and rng.random() < P_SET:
            init_kind = "set"
            X, set_T, set_t = quasi_static_set(rng, dev, X)
        elif k > 0:
            init_kind = "history"
        if incremental:
            family = "incremental"
            if template is None:
                base = sample_drive(rng, "single", onset)
                start = rng.uniform(0.75, 1.0)
                template = [(t, r, w, f, a / m * start, start) for t, r, w, f, a, m in base]
            rows = sample_drive(rng, None, onset, m_scale=m_step ** k, template=template)
        else:
            family = FAMILIES[rng.choice(len(FAMILIES), p=FAMILY_P)]
            rows = sample_drive(rng, family, onset)
        T0_map = np.full((dev.nx, dev.nz), dev.p.T0)
        R0, _ = dev.reflectance(X, T0_map)
        R0b = dev.reflectance_probes(X, T0_map)["band"]
        X0_norm, X0_mean = to_norm_grid(dev, X), float((X * w_p).sum())
        ev = run_event(dev, rows, X)
        pulses = np.zeros((6, 6))
        pulses[: len(rows)] = np.array(rows)
        recs.append(dict(chain=chain_id, event=k, dev=np.array([d[n] for n in DEV_NAMES]), X0_norm=X0_norm,
                         X0_mean=X0_mean, R0=R0, R0_band=R0b, pulses=pulses, n_pulses=len(rows),
                         family=(FAMILIES + ["incremental"]).index(family), init=START_KINDS.index(init_kind),
                         set_T=set_T, set_t=set_t, onset_10us=onset(10e-6), resp=resp, **{k_: v for k_, v in ev.items() if k_ != "X_final"}))
        X = ev["X_final"]
    return recs


SCALARS = ("chain", "event", "X0_mean", "Xf_mean", "R0", "R_final", "R0_band", "R_final_band", "melt_frac",
           "amorph_frac", "T_pcm_peak", "T_heater_peak", "n_pulses", "family", "init", "set_T", "set_t", "onset_10us", "n_steps",
           "wall", "settled", "t_extra")


def _chain_job(args):
    chain_ids, shard_path = args
    recs, t0 = [], time.time()
    for c in chain_ids:
        recs.extend(run_chain(c))
    arrays = dict(trace=np.stack([r["trace"] for r in recs]).astype(np.float32),
                  X0=np.stack([r["X0_norm"] for r in recs]).astype(np.float32),
                  Xf=np.stack([r["Xf_norm"] for r in recs]).astype(np.float32),
                  Tpeak=np.stack([r["Tpeak_norm"] for r in recs]).astype(np.float32),
                  tabove=np.stack([r["tabove_norm"] for r in recs]).astype(np.float32),
                  dev=np.stack([r["dev"] for r in recs]), pulses=np.stack([r["pulses"] for r in recs]),
                  resp=np.stack([r["resp"] for r in recs]).astype(np.float32))
    scal = {k: np.array([r[k] for r in recs]) for k in SCALARS}
    np.savez_compressed(shard_path, **arrays, **scal)
    return shard_path, len(recs), time.time() - t0


def generate(n_chains, workers, out, chains_per_shard=5, start=0):
    os.makedirs(os.path.join(out, "shards"), exist_ok=True)
    jobs = []
    for s in range(start, start + n_chains, chains_per_shard):
        path = os.path.join(out, "shards", f"shard_{s:06d}.npz")
        if not os.path.exists(path):
            jobs.append((list(range(s, min(s + chains_per_shard, start + n_chains))), path))
    print(f"{len(jobs)} shards on {workers} workers (dispersion tables: "
          f"{have_nk('gsst_amorphous', 'gsst_crystalline')})", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_chain_job, j) for j in jobs]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 10 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} shards, {el / 60:.1f} min, ETA {el / done * (len(jobs) - done) / 60:.1f} min",
                      flush=True)


def load_shards(out):
    files = sorted(glob.glob(os.path.join(out, "shards", "shard_*.npz")))
    parts = [dict(np.load(f)) for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.lexsort((d["event"], d["chain"]))
    return {k: v[order] for k, v in d.items()}


def stats(out):
    d = load_shards(out)
    n = len(d["chain"])
    dX = d["Xf_mean"] - d["X0_mean"]
    print(f"{n} events from {len(np.unique(d['chain']))} chains; sim CPU {d['wall'].mean():.1f} s/event "
          f"(p90 {np.percentile(d['wall'], 90):.1f}), unsettled {(~d['settled'].astype(bool)).sum()}")
    print(f"  no change |dX|<0.02: {np.mean(np.abs(dX) < 0.02) * 100:.0f} %, amorphize dX<-0.02: "
          f"{np.mean(dX < -0.02) * 100:.0f} %, crystallize dX>0.02: {np.mean(dX > 0.02) * 100:.0f} %")
    print(f"  X0 mean: pure (<0.05 or >0.95) {np.mean((d['X0_mean'] < 0.05) | (d['X0_mean'] > 0.95)) * 100:.0f} %; "
          f"Xf deciles " + " ".join(f"{q:.2f}" for q in np.percentile(d["Xf_mean"], np.arange(10, 100, 10))))
    print(f"  peak GSST T: median {np.median(d['T_pcm_peak']):.0f} K, >1300 K {np.mean(d['T_pcm_peak'] > 1300) * 100:.0f} %; "
          f"peak heater T >1300 K {np.mean(d['T_heater_peak'] > 1300) * 100:.0f} %")
    for name, key, labels in (("family", "family", FAMILIES + ["incremental"]), ("initial state", "init", START_KINDS)):
        parts = []
        for i, lab in enumerate(labels):
            m = d[key] == i
            if m.any():
                parts.append(f"{lab} {m.mean() * 100:.0f}% (switch {np.mean(np.abs(dX[m]) > 0.02) * 100:.0f}%)")
        print(f"  {name}: " + ", ".join(parts))
    W = d["dev"][:, DEV_NAMES.index("W")]
    for lo, hi in ((3e-6, 10e-6), (10e-6, 50e-6), (50e-6, 201e-6)):
        m = (W >= lo) & (W < hi)
        print(f"  W {lo * 1e6:.0f}-{hi * 1e6:.0f} um: {m.sum()} events, {d['wall'][m].mean():.1f} s/event, "
              f"switch {np.mean(np.abs(dX[m]) > 0.02) * 100:.0f} %, melt>0 {np.mean(d['melt_frac'][m] > 0) * 100:.0f} %")
    regrow = (d["melt_frac"] - (1 - d["Xf_mean"]))  # melted but crystalline afterwards (approx.)
    print(f"  regrowth after melting (melt_frac - amorphous fraction > 0.02): {np.mean(regrow > 0.02) * 100:.0f} %")


def merge(out):
    d = load_shards(out)
    meta = dict(channels=CHANNELS, dev_names=DEV_NAMES, families=FAMILIES + ["incremental"],
                init_kinds=START_KINDS, dt=DT, nt=NT, map_grid=[NS, NU], band_um=[x * 1e6 for x in BAND],
                events_per_chain=EVENTS_PER_CHAIN, dispersion=have_nk("gsst_amorphous", "gsst_crystalline"),
                units=dict(P_nom="W/m (heater power at T0)", P_diss="W/m", V="V", I="A", R_heater="Ohm", T="K",
                           R_1550="1550 nm normal incidence", R_band="mean over the 0.6-1.7 um band"),
                note="literature GSST (materials.py); kinetics and many material values sampled per device")
    path = os.path.join(out, "pcm_switch_v2.npz")
    np.savez_compressed(path, meta=json.dumps(meta), **d)
    print(f"merged {len(d['chain'])} events -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "gen", "stats", "merge"])
    ap.add_argument("--chains", type=int, default=50)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--out", default=DATA)
    args = ap.parse_args()
    if args.cmd == "test":
        t0 = time.time()
        for c in (0, 1):
            for r in run_chain(c):
                dv = dict(zip(DEV_NAMES, r["dev"]))
                print(f"chain {c} ev {r['event']}: W {dv['W'] * 1e6:5.1f} um BOX {dv['t_box'] * 1e6:.1f} "
                      f"GSST {dv['t_pcm'] * 1e9:3.0f} nm u_max {dv['u_max']:.1e} | "
                      f"{(FAMILIES + ['incremental'])[r['family']]:11s} {START_KINDS[r['init']]:7s} "
                      f"X0 {r['X0_mean']:.2f} -> {r['Xf_mean']:.2f}, melt {r['melt_frac']:.2f}, "
                      f"Tpeak {r['T_pcm_peak']:5.0f} K, heater {r['T_heater_peak']:5.0f} K, "
                      f"Vmax {r['trace'][:, 2].max():5.1f} V, {r['wall']:.1f} s")
        print(f"total {time.time() - t0:.0f} s")
    elif args.cmd == "gen":
        generate(args.chains, args.workers, args.out, start=args.start)
    elif args.cmd == "stats":
        stats(args.out)
    elif args.cmd == "merge":
        merge(args.out)


if __name__ == "__main__":
    main()
