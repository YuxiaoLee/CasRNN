"""Material-level checks of the Sb2Se3 kinetics in pcm_sim (SB2SE3.md, Section 3).

"Nucleation" here is the per-cell transformation of amorphous material far from any crystal
(dX/dt = k(T)(1 - X)): the bulk crystallization rate of an amorphous region, grid independent.
  (1) Melt-quenched material (what a device switches after its first cycle): for each nose (T, tau),
      tau(453 K) is fitted so the constant-rate peak sits at 624 K for 1.2e5 K/s (Lee,
      arXiv:2510.14990, Table 1: pure Sb2Se3 cycled on the NanoDSC chip, the column the 10 % Si
      sample "pre-scanned (melted by a scan to 650 C)" is compared with). Checks: apparent Kissinger
      energy over 8e3-1e6 K/s against Lee's 1.2 eV; bulk times at the SET temperatures of the Rios
      2022 device (validate_rios_sb2se3.py).
  (2) Diagnostic only: one curve through the as-deposited 493 K at 10 K/min (Ohnishi 1994, Sb40Se60;
      the value Delaney 2020 quotes) and Lee's 624 K. It needs 2.3-2.6 eV between 1e3 and 1.2e5 K/s,
      so the two points describe different amorphous states (as-deposited vs melt-quenched).
Growth (rim regrowth) is checked against:
  * Wu: from the boundary of a melt-quenched square, grains of 10-20 um in 5 min at 433 K,
  * Lawson 2024: marks of several hundred nm in crystal fully regrow with 10 us laser pulses, only
    partly with < 1 us pulses (temperature not measured: reported as the range that fits).

    python kinetics_sb2se3.py
"""
import numpy as np
from scipy.optimize import brentq

from materials import sb2se3_lit
from pcm_sim import Device

T0 = 297.15


def T_cryst(dev, beta, X_half=0.5):
    """Temperature at which per-cell nucleation alone (dX/dt = k(T)(1 - X)) reaches X_half at rate beta."""
    T = np.linspace(T0, dev.p.Tm - 1, 200000)
    k = dev.nucleation_rate(T)
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(T))]) / beta
    X = 1 - np.exp(-integ)
    i = np.searchsorted(X, X_half)
    return float(T[min(i, len(T) - 1)]) if i < len(T) else np.nan


def T_peak(dev, beta):
    """DSC-like peak: temperature of the largest dX/dt at heating rate beta."""
    T = np.linspace(T0, dev.p.Tm - 1, 200000)
    k = dev.nucleation_rate(T)
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(T))]) / beta
    rate = k * np.exp(-integ)
    return float(T[rate.argmax()])


def make(T_nose, tau_nose, tau_low, T_low=453.0, **kw):
    return Device(sb2se3_lit(dispersion=False, kin_nose=(T_nose, tau_nose), T_nuc_low=T_low,
                             tau_nuc_low=tau_low, w_heater=10e-6, t_pcm=60e-9, h_z_pcm=60e-9 / 12, **kw))


def fit_nucleation(T_nose, targets=((10 / 60, 493.0), (1.2e5, 624.0))):
    """tau_nose and tau_low(453 K) that put the DSC peaks at the two targets, for a given nose T."""
    (b1, T1), (b2, T2) = targets

    def peaks(lt_nose, lt_low):
        try:
            d = make(T_nose, np.exp(lt_nose), np.exp(lt_low))
        except ValueError:
            return np.nan, np.nan
        return T_peak(d, b1), T_peak(d, b2)

    # nested 1D solves: for each tau_nose, tau_low puts the slow peak at T1; then match the fast peak
    def low_for(lt_nose):
        f = lambda lt_low: peaks(lt_nose, lt_low)[0] - T1
        return brentq(f, np.log(1e-2), np.log(1e7), xtol=1e-3)

    def g(lt_nose):
        return peaks(lt_nose, low_for(lt_nose))[1] - T2
    grid = np.log(np.logspace(-8, -1, 29))
    vals = []
    for x in grid:
        try:
            vals.append(g(x))
        except (ValueError, RuntimeError):
            vals.append(np.nan)
    vals = np.array(vals)
    ok = np.where(np.isfinite(vals[:-1]) & np.isfinite(vals[1:]) & (np.sign(vals[:-1]) != np.sign(vals[1:])))[0]
    if not len(ok):
        return None
    lt = brentq(g, grid[ok[0]], grid[ok[0] + 1], xtol=1e-3)
    return float(np.exp(lt)), float(np.exp(low_for(lt)))


def kissinger(dev, betas=(1e3, 3e3, 1e4, 3e4, 1.2e5)):
    Tp = np.array([T_peak(dev, b) for b in betas])
    slope = np.polyfit(1 / Tp, np.log(np.array(betas) / Tp ** 2), 1)[0]
    return -slope * 8.617333e-5, Tp


def regrow_time(dev, T, a):
    """Isothermal closing time of an amorphous gap of half-width a at temperature T (ideal front)."""
    return a / float(dev.growth_speed(np.array([T]))[0])


def fit_low(T_nose, tau_nose, beta=1.2e5, T_target=624.0):
    """tau(453 K) that puts the constant-rate peak at T_target for heating rate beta, or None."""
    def f(lt):
        try:
            return T_peak(make(T_nose, tau_nose, np.exp(lt)), beta) - T_target
        except ValueError:
            return np.nan
    g = np.log(np.logspace(-3, 9, 49))
    v = np.array([f(x) for x in g])
    ok = np.where(np.isfinite(v[:-1]) & np.isfinite(v[1:]) & (np.sign(v[:-1]) != np.sign(v[1:])))[0]
    return float(np.exp(brentq(f, g[ok[0]], g[ok[0] + 1], xtol=1e-3))) if len(ok) else None


def main():
    tau = lambda d, T: 1 / float(d.nucleation_rate(np.array([T]))[0])
    print("== (1) melt-quenched: peak 624 K at 1.2e5 K/s (Lee); bulk times at the Rios SET temperatures")
    for Tn in (650.0, 700.0, 750.0):
        for tn in (0.3e-6, 1e-6, 3e-6, 10e-6):
            tl = fit_low(Tn, tn)
            if tl is None:
                print(f"  nose {Tn:.0f} K / {tn:.1e} s: no fit (peak stays below 624 K)")
                continue
            d = make(Tn, tn, tl)
            Ea, Tp = kissinger(d, betas=(8e3, 3e4, 1.2e5, 3e5, 1e6))
            print(f"  nose {Tn:.0f} K / {tn:.1e} s: tau(453 K) {tl:.3g} s | Kissinger 8e3-1e6 K/s {Ea:.2f} eV "
                  f"(Lee 1.2), peaks {Tp[0]:.0f}-{Tp[-1]:.0f} K | tau at 520/544/616 K: "
                  + " / ".join(f"{tau(d, T):.2g}" for T in (520.0, 544.0, 616.0)) + " s")
    print("== (2) diagnostic: one curve through 493 K at 10 K/min (as-deposited) and 624 K at 1.2e5 K/s")
    fits = {}
    for Tn in (650.0, 700.0, 750.0):
        r = fit_nucleation(Tn)
        if r is None:
            print(f"  nose {Tn:.0f} K: no fit")
            continue
        tn, tl = r
        d = make(Tn, tn, tl)
        Ea, Tp = kissinger(d)
        t_anneal = 1 / float(d.nucleation_rate(np.array([453.0]))[0])
        fits[Tn] = (tn, tl)
        print(f"  nose {Tn:.0f} K: tau_nose {tn:.2e} s, tau(453 K) {tl:.1f} s | check: Kissinger 1e3-1.2e5 K/s "
              f"{Ea:.2f} eV (Lee 1.2), peaks {np.round(Tp).astype(int).tolist()} K; 453 K anneal tau {t_anneal:.0f} s "
              f"(<= 600 s needed)")
    print("== growth checks (E_growth, u_max)")
    for E in (1.0, 1.2, 1.4):
        for um in (0.05, 0.1, 0.3, 1.0):
            d = make(700.0, 5e-5, 100.0, E_growth=E, u_max=um)
            u433 = float(d.growth_speed(np.array([433.0]))[0])
            wu = u433 * 300.0
            # Lawson: mark radius 0.15-0.4 um closes in <= 10 us but not in < 1 us at some T below Tm
            Ts = np.arange(600.0, d.p.Tm - 5, 5.0)
            t_close = np.array([regrow_time(d, T, 0.25e-6) for T in Ts])
            fit = Ts[(t_close <= 10e-6) & (t_close >= 1e-6)]
            band = f"{fit.min():.0f}-{fit.max():.0f} K" if len(fit) else "none"
            print(f"  E {E:.1f} eV u_max {um:5.2f} m/s: Wu 5 min at 433 K -> {wu * 1e6:8.2f} um (need >= 10) | "
                  f"Lawson r=0.25 um closes in 1-10 us at T in {band}")


if __name__ == "__main__":
    main()
