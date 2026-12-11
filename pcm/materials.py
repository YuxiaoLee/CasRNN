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
