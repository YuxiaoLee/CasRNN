"""Literature-based parameter sets for pcm_sim (sources and ranges in MATERIALS.md).

    from materials import gsst_lit
    dev = Device(gsst_lit(w_heater=20e-6, t_box=1e-6))

`Params()` itself is the v1 set (Aryana et al., Small 2023, plus v1 assumptions). `gsst_lit`
replaces the inputs that MATERIALS.md found off. Everything still unknown keeps the v1 value
and is marked here; those are the candidates for randomization in dataset v2.
"""
from __future__ import annotations

import csv
import os

import numpy as np

from pcm_sim import Params

OPTICS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "optics")


def load_nk(name):
    """(wavelength [m], n, k) from optics/<name>.csv (columns wavelength_um,n,k; '#' comments)."""
    rows = [r for r in csv.reader(open(os.path.join(OPTICS, f"{name}.csv")))
            if r and not r[0].lstrip().startswith("#") and not r[0].strip().startswith("wavelength")]
    a = np.array(rows, dtype=float)
    return (a[:, 0] * 1e-6, a[:, 1], a[:, 2])


def have_nk(*names):
    return all(os.path.exists(os.path.join(OPTICS, f"{n}.csv")) for n in names)


# GSST (Ge2Sb2Se4Te1). Measured densities 5270 (a) / 5530 (c) and volumetric heat capacities
# 1.5 (a) / 1.8 (c) MJ/m^3/K (Aryana 2021). One density is used for both phases.
_RHO = 5400.0
GSST_LIT = dict(
    Tm=893.0,                  # re-amorphizes above ~890-900 K (Vitale 2022, Sun 2025); v1 873 K
    rho_pcm=_RHO,
    cp_low=1.5e6 / _RHO,       # amorphous solid: 278 J/kg/K
    cp_cr=1.8e6 / _RHO,        # crystal: 333 J/kg/K (v1: 240, ~20 % low in rho*cp)
    cp_high=528.0 * 6200.0 / _RHO,  # supercooled liquid: v1's rho*cp kept (an assumption, from GST)
    G_tbc_pcm=20e6,            # c-GSST/Al2O3 (Aryana 2021); used for both PCM interfaces (v1: 100e6)
    # kinetics: TTT nose ~820 K (arXiv:2307.06216, data of Vitale 2022), shortest crystallization
    # ~10 ms there; ~60 s at 595 K (Vitale 2022). Growth from crystalline rims has no GSST data:
    # u_max keeps the v1 value and must be randomized.
    kin_nose=(820.0, 10e-3),
    T_nuc_low=595.0,
    tau_nuc_low=60.0,
    # optics at 1550 nm: Zhang 2019, Supplementary Note 7 table (v1 crystal: 5.10 + 0.002i).
    # Tabulated dispersion over 0.55-3 um is in optics/ (digitized from Zhang 2019 Fig. 5).
    n_pcm_am=3.32 + 1.7e-4j,
    n_pcm_cr=5.08 + 0.35j,
)


def gsst_nk(mix=0.0, n_am_shift=0.0):
    """Tabulated GSST indices with batch variation. mix in [-1, 1] moves the crystal from Zhang 2019
    (0) toward the 250 C (-1) or 350 C (+1) anneal of US 10,634,938 (k at 1550 nm 0.15 / 0.35 / 0.48);
    the difference is held constant below the patent's 1.035-1.1 um range. n_am_shift adds to the
    amorphous n (batches: 3.21-3.62 at 1550 nm)."""
    wl, n, k = load_nk("gsst_crystalline")
    ref = load_nk("gsst_crystalline_anneal250C_US10634938" if mix < 0 else "gsst_crystalline_anneal350C_US10634938")
    a = abs(mix)
    # anneal minus Zhang on the anneal table's range, the edge difference held constant outside it
    w = np.clip(wl, ref[0][0], ref[0][-1])
    dn = np.interp(w, ref[0], ref[1]) - np.interp(w, wl, n)
    dk = np.interp(w, ref[0], ref[2]) - np.interp(w, wl, k)
    n_c = n + a * dn
    k_c = np.clip(k + a * dk, 0.0, None)
    wa, na, ka = load_nk("gsst_amorphous")
    return (wa, na + n_am_shift, ka), (wl, n_c, k_c)


def gsst_lit(dispersion=True, **kw):
    """GSST with the literature values above; tabulated dispersion if optics/*.csv exist."""
    base = dict(GSST_LIT)
    mix, shift = kw.pop("nk_mix", 0.0), kw.pop("n_am_shift", 0.0)
    if dispersion and have_nk("gsst_amorphous", "gsst_crystalline"):
        am, cr = gsst_nk(mix, shift) if (mix or shift) else (load_nk("gsst_amorphous"), load_nk("gsst_crystalline"))
        base.update(nk_pcm_am=am, nk_pcm_cr=cr)
        passive = tuple((key, load_nk(f)) for key, f in (("si", "si"), ("ox", "sio2"), ("alox", "al2o3"),
                                                          ("sin", "sinx")) if have_nk(f))
        if passive:
            base.update(nk_passive=passive)
    base.update(kw)
    return Params(**base)


# Sb2Se3. Sources and status in MATERIALS.md (Section 2b) and SB2SE3.md. One density is used for both
# phases; volumetric heat capacities are kept: crystal 5840 kg/m^3 x 263 J/kg/K (handbook values via
# Aryana, OME 13, 3277 (2023)) = 1.54 MJ/m^3/K; amorphous at Dulong-Petit (0.260 J/g/K) and ~11 % lower
# density (thickness change on crystallization, Fang 2022 SI) = 1.35 MJ/m^3/K.
_RHO_SB2SE3 = 5500.0
_M_ATOM_SB2SE3 = 0.48040 / 5            # kg per mol of atoms
SB2SE3_LIT = dict(
    Tm=883.0,                   # 606-610 C (Lee, arXiv:2510.14990, NanoDSC); ~610 C (Rios 2022 SI)
    rho_pcm=_RHO_SB2SE3,
    cp_low=1.35e6 / _RHO_SB2SE3,     # amorphous solid: 245 J/kg/K
    cp_cr=1.54e6 / _RHO_SB2SE3,      # crystal: 280 J/kg/K
    cp_high=1.4 * 1.35e6 / _RHO_SB2SE3,  # supercooled liquid: ASSUMED 1.4 x the glass (not measured)
    T_F=460.0,                  # no Tg detected (Cernoskova 2014): cp step put just below Tx (ASSUMED)
    k_am=0.22, k_cr=0.72, k_cr_hot=0.36,  # TDTR (Aryana OME 2023): c 0.72 at RT, 0.36 hot (220-320 C)
    T_kcr=(297.15, 573.15),     # crystalline k falls linearly between RT and 300 C, then stays
    k_liq=0.5,                  # not measured (ASSUMED; sampled 0.2-2)
    dHf=110e3,                  # NOT MEASURED here: entropy of fusion 1.2-1.8 R per atom as Sb2S3 -> 90-140 kJ/kg
    dHc=45e3,                   # glass -> crystal, typical 31-65 kJ/kg for PCMs (ASSUMED)
    dH_atom=110e3 * _M_ATOM_SB2SE3 / 96485.0,   # 0.110 eV/atom, growth driving-force scale
    G_tbc_pcm=30e6,             # no measured Sb2Se3 TBC (ASSUMED; sampled 10-100 MW/m^2/K)
    # growth (rim regrowth): E from the NanoDSC Kissinger energy of a growth-dominated film (1.2 eV,
    # Lee 2025). u_max from u(433 K) >= 3e-8 m/s (Wu, arXiv:2312.03629: 10-20 um from the boundary in
    # 5 min at 160 C) and Lawson 2024 (sub-um marks regrow in 10 us); see SB2SE3.md.
    E_growth=1.2,
    u_max=0.3,
    # bulk crystallization of melt-quenched amorphous far from any crystal (the "nucleation" term): TTT
    # nose at 750 K with 3 us, and tau(453 K) fitted so a 1.2e5 K/s scan peaks at 624 K (Lee 2025 NanoDSC,
    # cycled film). Rios 2022 (validate_rios_sb2se3.py) needs a nose of ~1-3 us for the quench residue that
    # grows with RESET width; Lee's Kissinger 1.2 eV favours ~10 us. See SB2SE3.md and sb2se3_tau_low.
    kin_nose=(750.0, 3e-6),
    T_nuc_low=453.0,
    tau_nuc_low=66.5,
    n_pcm_am=3.42 + 0j,
    n_pcm_cr=4.14 + 0.135j,
)


def sb2se3_tau_low(Tm, T_nose, tau_nose, T_peak=624.0, beta=1.2e5, T_low=453.0):
    """tau(T_low) of the pcm_sim kin_nose curve that puts the constant-rate peak of dX/dt = k(T)(1 - X)
    at T_peak for heating rate beta (NanoDSC: 624 K at 1.2e5 K/s, Lee 2025). None if no value does.
    Same k(T) = A exp(-E/kT) exp(-C/(T (Tm - T)^2)) as pcm_sim.Device._calibrate_kinetics."""
    kb = 8.617333262e-5
    T = np.linspace(350.0, Tm - 1.0, 40000)
    a = lambda x: 1 / (kb * x)
    b = lambda x: 1 / (x * (Tm - x) ** 2)
    gamma = 1 / (kb * T_nose ** 2 * b(T_nose) * (2 / (Tm - T_nose) - 1 / T_nose))
    yn = -np.log(tau_nose)

    def peak(lt):
        E = (-lt - yn) / ((a(T_nose) - a(T_low)) + gamma * (b(T_nose) - b(T_low)))
        if E <= 0:
            return None
        lnk = yn + E * (a(T_nose) - a(T)) + gamma * E * (b(T_nose) - b(T))
        k = np.exp(lnk)
        integ = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(T))]) / beta
        return T[np.argmax(k * np.exp(-integ))]
    lo, hi = np.log(1e-3), np.log(1e9)
    plo, phi = peak(lo), peak(hi)
    if plo is None or phi is None or not (plo < T_peak < phi):
        return None
    for _ in range(40):
        m = 0.5 * (lo + hi)
        pm = peak(m)
        if pm is None:
            return None
        lo, hi = (m, hi) if pm < T_peak else (lo, m)
    return float(np.exp(0.5 * (lo + hi)))


def sb2se3_nk(k_scale=1.0, n_am_shift=0.0, n_cr_shift=0.0):
    """Tabulated Sb2Se3 indices (Aryana OME 2023, digitized) with batch variation: the crystalline loss
    scaled by k_scale (0: the near-lossless crystal of Delaney 2020/2021), and n shifts (Delaney gives
    3.285 / 4.050 at 1550 nm against 3.42 / 4.14 here)."""
    wa, na, ka = load_nk("sb2se3_amorphous")
    wc, nc, kc = load_nk("sb2se3_crystalline")
    return (wa, na + n_am_shift, ka), (wc, nc + n_cr_shift, kc * k_scale)


def sb2se3_lit(dispersion=True, **kw):
    """Sb2Se3 with the values above; tabulated dispersion if optics/sb2se3_*.csv exist."""
    base = dict(SB2SE3_LIT)
    ks, sa, sc = kw.pop("k_scale", 1.0), kw.pop("n_am_shift", 0.0), kw.pop("n_cr_shift", 0.0)
    if dispersion and have_nk("sb2se3_amorphous", "sb2se3_crystalline"):
        am, cr = sb2se3_nk(ks, sa, sc)
        base.update(nk_pcm_am=am, nk_pcm_cr=cr)
        passive = tuple((key, load_nk(f)) for key, f in (("si", "si"), ("ox", "sio2"), ("alox", "al2o3"),
                                                          ("sin", "sinx")) if have_nk(f))
        if passive:
            base.update(nk_passive=passive)
    if "dHf" in kw and "dH_atom" not in kw:
        kw["dH_atom"] = kw["dHf"] * _M_ATOM_SB2SE3 / 96485.0
    base.update(kw)
    return Params(**base)
