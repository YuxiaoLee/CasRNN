"""2D electrothermal + phase-change simulator: a PCM patch on a doped-Si microheater (SOI).

Prototype data generator for sequence models of PCM switching.

Cross-section: x runs across the heater, z is vertical. Only the half domain x >= 0 is
simulated, with a symmetry plane at x = 0. The stack and the thermal constants follow
Aryana et al., Small 19, e2304145 (2023): Table 1 and Sec. 3, GSST on a doped-Si heater.
Values marked ASSUMED are not from that paper.

Physics
  * Heat equation: implicit Euler, finite volumes on a graded rectilinear grid, and a
    thermal boundary conductance at every interface between different materials.
  * Joule heating: uniform in the doped heater. The drive is constant-voltage, so the
    power falls as the heater resistance rises with temperature (TCR). An optional series
    resistance (contacts, leads) divides the voltage. Voltage, current and heater resistance
    are recorded.
  * PCM thermal model:
      - the amorphous heat capacity steps from 240 to 528 J/kg/K above T_F;
      - the crystalline fraction absorbs the latent heat of fusion, handled as an
        apparent heat capacity;
      - crystallization enthalpy is released as crystals form.
  * Kinetics: a CNT-shaped nucleation rate that vanishes near T_m, plus interface growth
    from crystalline neighbours. Melting resets the crystalline fraction to 0. The rates
    are phenomenological and NOT calibrated against GSST measurements.
  * Optics: normal-incidence reflectance from a transfer matrix for each PCM column. The
    crystalline fraction is mixed by Lorentz-Lorenz, and Si and SiO2 have thermo-optic
    terms. Optional tabulated dispersion (nk_*) and extra probe channels (probes).

The defaults reproduce dataset v1. `materials.py` holds literature-based parameter sets.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

KB_EV = 8.617333262e-5  # Boltzmann constant [eV/K]

# material codes
SUB, BOX, HEATER, SI, OX, PCM, ALOX, SIN, FILL = range(9)
MAT_NAMES = ["Si substrate", "BOX", "doped Si heater", "Si", "SiO2", "PCM", "Al2O3", "SiNx", "oxide fill"]
# A thermal boundary resistance is added between cells of different classes.
_CLASS = np.array([0, 1, 0, 0, 1, 2, 3, 4, 1])
# passive materials: k [W/m/K], rho [kg/m^3], cp [J/kg/K]
_PASSIVE = {
    SUB: (148.0, 2329.0, 710.0),     # bulk Si (ASSUMED)
    BOX: (1.35, 2650.0, 1000.0),     # SiO2 values of Table 1
    HEATER: (135.0, 2329.0, 710.0),  # Table 1
    SI: (135.0, 2329.0, 710.0),      # undoped device-layer Si next to the heater
    OX: (1.35, 2650.0, 1000.0),      # 30 nm SiO2 between heater and PCM, Table 1
    ALOX: (2.0, 3950.0, 880.0),      # Table 1
    SIN: (2.0, 3100.0, 1631.0),      # Table 1
    FILL: (1.35, 2650.0, 1000.0),    # oxide where the device layer is etched (ASSUMED)
}

PASSIVE_NAMES = dict(sub=SUB, box=BOX, heater=HEATER, si=SI, ox=OX, alox=ALOX, sin=SIN, fill=FILL)

DT_UNIT = 1e-10  # time steps are DT_UNIT * 2**k so LU factorizations can be reused


@dataclass
class Params:
    # geometry [m]
    w_heater: float = 10e-6
    pcm_frac: float = 0.7          # PCM width / heater width (Small 2023: 140 um on 200 um)
    si_margin: float = 0.0         # undoped Si beyond each heater edge (0: etched, as validated)
    t_sub: float = 100e-6          # simulated substrate depth, fixed T below (ASSUMED)
    t_box: float = 3e-6            # not in Small 2023; 3 um reproduces its results (validate_aryana.py)
    t_si: float = 180e-9
    t_ox: float = 30e-9
    t_pcm: float = 210e-9
    t_alox: float = 25e-9
    t_sin: float = 875e-9
    x_max_factor: float = 10.0     # half-domain width / heater width (Small 2023: 10x)
    h_x_fine: float = 25e-9        # lateral cell size at material edges
    h_x_pcm: float = 100e-9        # largest lateral cell inside the PCM / heater
    h_x_far: float = 10e-6         # largest lateral cell in the far field
    h_z_pcm: float = 21e-9         # vertical cell size in the PCM layer
    T0: float = 297.15             # 24 C at the far boundaries (Small 2023)
    G_tbc: float = 100e6           # W/m^2/K at every interface (Small 2023)
    G_tbc_pcm: float | None = None  # W/m^2/K at the PCM's own interfaces (None: G_tbc)
    passive: tuple = ()            # ((name, (k, rho, cp)), ...) overriding _PASSIVE; names as PASSIVE_NAMES
    # GSST thermal properties
    rho_pcm: float = 6200.0
    cp_low: float = 240.0          # crystal, and glass below T_F
    cp_cr: float | None = None     # crystal, if different from the glass (None: cp_low)
    cp_high: float = 528.0         # amorphous / supercooled liquid above T_F
    cp_step_crystal: bool = False  # True: crystal also steps to cp_high above T_F (a T-only cp(T),
                                   # as a phase-blind COMSOL model would use)
    T_F: float = 473.15
    # GSST thermal conductivity: Aryana et al., Nat. Commun. 12, 7187 (2021) (ref. 50 of Small 2023)
    k_am: float = 0.20             # amorphous, 0.18-0.20 W/m/K
    k_cr: float = 0.48             # crystalline at room temperature
    k_cr_hot: float = 0.65         # crystalline plateau from ~280 C (measured up to 400 C)
    T_kcr: tuple = (453.15, 553.15)  # linear rise of the crystalline k between 180 C and 280 C
    k_liq: float = 0.20            # Small 2023 expects liquid GSST ~ amorphous
    Tm: float = 873.15
    dHf: float = 147e3             # J/kg (the GST value Small 2023 uses)
    dHc: float = 31e3              # J/kg, glass -> crystal near T_F
    melt_halfwidth: float = 3.0    # K, apparent-heat-capacity window
    # kinetics (ASSUMED, phenomenological)
    tau_nuc_low: float = 0.3       # s, isothermal nucleation time at T_nuc_low
    T_nuc_low: float = 573.15
    tau_nuc_high: float = 10e-3    # s, at T_nuc_high; the barrier suppresses nucleation near Tm
    T_nuc_high: float = 800.0
    E_nuc: float = 2.5             # eV
    u_max: float = 0.02            # m/s, peak interface growth speed
    E_growth: float = 2.2          # eV
    dH_atom: float = 0.141         # eV/atom, driving-force scale (147 kJ/kg x 92.5 g/mol)
    nuc_sigma: float = 0.0         # log-normal spread of the local nucleation propensity
    nuc_scale: float = 1.0         # multiplies the nucleation rate; 0 switches bulk crystallization off
    kin_nose: tuple = ()           # (T [K], tau [s]): put the nucleation maximum at T with time tau,
                                   # through (T_nuc_low, tau_nuc_low); E_nuc and T_nuc_high are unused
    # electrical
    tcr: float = 1.0e-3            # 1/K, heater temperature coefficient of resistance (ASSUMED)
    r_series: float = 0.0          # series (contact, lead) resistance / heater resistance at T0
    heater_taper: tuple = ()       # (L0, L_edge): current crosses the cross-section through a channel whose
                                   # extent along the device grows linearly from L0 at x = 0 to L_edge at the
                                   # heater edge (bow-tie heaters). Joule density ~ 1/L(x)^2; the pulse power
                                   # is then per unit length of the narrowest section. (): uniform heater
    heater_R0: float = 45.0        # Ohm, heater resistance at T0; only scales the V and I outputs
    heater_L: float = 200e-6       # m, heater length along the current; only scales V and I
    # optics (ASSUMED constants, no dispersion)
    wavelength: float = 1550e-9
    probe_band: tuple = ()         # if set, average R over these wavelengths [m] (camera-like)
    n_pcm_am: complex = 3.30 + 1e-4j
    n_pcm_cr: complex = 5.10 + 2e-3j
    dndT_pcm: float = 0.0
    n_sin: float = 2.00
    n_alox: float = 1.62
    n_ox: float = 1.444
    n_si: complex = 3.476 + 0.0j
    n_heater: complex = 3.476 + 5e-3j  # free-carrier loss in the doped heater (ASSUMED)
    dndT_si: float = 1.8e-4
    dndT_ox: float = 1.0e-5
    nk_pcm_am: tuple = ()          # (wavelength [m], n, k) arrays; overrides n_pcm_am if set
    nk_pcm_cr: tuple = ()          # same for the crystal
    nk_passive: tuple = ()         # ((name, (wavelength, n, k)), ...), name in si, ox, alox, sin
    probes: tuple = ()             # extra reflectance channels: ((name, wavelengths [m]), ...) -> R_<name>


# ----------------------------------------------------------------------------- grid
def _uniform(a, b, h):
    n = max(1, int(round((b - a) / h)))
    return np.linspace(a, b, n + 1)


def _graded(a, b, h_fine, h_max, fine="a", g=1.2):
    """Cell edges on [a, b]: cells start at h_fine on the fine side and grow by g up to h_max."""
    if fine == "both":
        left = _graded(a, 0.5 * (a + b), h_fine, h_max, "a", g)
        right = (a + b) - left[::-1]
        return np.concatenate([left, right[1:]])
    L = b - a
    sizes, h, s = [], h_fine, 0.0
    while s + h < L:
        sizes.append(h)
        s += h
        h = min(h * g, h_max)
    sizes = np.array(sizes if sizes else [L])
    sizes *= L / sizes.sum()
    if fine == "b":
        sizes = sizes[::-1]
    return a + np.concatenate([[0.0], np.cumsum(sizes)])


def _lattice_floor(dt):
    return DT_UNIT * 2.0 ** np.floor(np.log2(max(dt, DT_UNIT) / DT_UNIT))


# ----------------------------------------------------------------------------- pulses
@dataclass
class Pulse:
    """Piecewise-linear nominal heater power per unit length [W/m] (power drawn at T0)."""
    times: np.ndarray
    power: np.ndarray

    def __call__(self, t):
        return np.interp(t, self.times, self.power, left=0.0, right=0.0)

    @property
    def breakpoints(self):
        return np.unique(self.times)

    @staticmethod
    def trapezoid(t0, rise, width, fall, amp):
        t = np.array([t0, t0 + rise, t0 + rise + width, t0 + rise + width + fall])
        return Pulse(t, np.array([0.0, amp, amp, 0.0]))

    @staticmethod
    def concat(pulses):
        t = np.concatenate([p.times for p in pulses])
        w = np.concatenate([p.power for p in pulses])
        order = np.argsort(t, kind="stable")
        return Pulse(t[order], w[order])


# ----------------------------------------------------------------------------- device
class Device:
    def __init__(self, params: Params | None = None):
        self.p = params or Params()
        self._build_grid()
        self._calibrate_kinetics()
        self._lu = {}

    # .......................................................................... setup
    def _build_grid(self):
        p = self.p
        a_h = 0.5 * p.w_heater
        a_p = a_h * p.pcm_frac
        a_s = a_h + p.si_margin
        x_max = p.x_max_factor * p.w_heater
        hf, hp = p.h_x_fine, p.h_x_pcm
        segs = [_graded(0.0, a_p, hf, hp, fine="b"), _graded(a_p, a_h, hf, hp, fine="both")[1:]]
        if a_s > a_h:
            segs.append(_graded(a_h, a_s, hf, max(hp, 250e-9), fine="both")[1:])
        segs.append(_graded(a_s, x_max, 2 * hf, p.h_x_far, fine="a")[1:])
        xe = np.concatenate(segs)
        z_ox0 = p.t_si
        z_p0 = z_ox0 + p.t_ox
        z_p1 = z_p0 + p.t_pcm
        z_a1 = z_p1 + p.t_alox
        z_top = z_a1 + p.t_sin
        ze = np.concatenate([
            _graded(-p.t_box - p.t_sub, -p.t_box, 100e-9, max(10e-6, p.t_sub / 15), fine="b"),
            _graded(-p.t_box, 0.0, 20e-9, 200e-9, fine="both")[1:],
            _uniform(0.0, z_ox0, 30e-9)[1:],
            _uniform(z_ox0, z_p0, 10e-9)[1:],
            _uniform(z_p0, z_p1, p.h_z_pcm)[1:],
            _uniform(z_p1, z_a1, 12.5e-9)[1:],
            _graded(z_a1, z_top, 20e-9, 150e-9, fine="a")[1:],
        ])
        self.xe, self.ze = xe, ze
        self.dx, self.dz = np.diff(xe), np.diff(ze)
        self.xc, self.zc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ze[:-1] + ze[1:])
        self.nx, self.nz = len(self.dx), len(self.dz)
        X, Z = self.xc[:, None], self.zc[None, :]
        mat = np.full((self.nx, self.nz), SIN, dtype=int)
        mat = np.where(Z < -p.t_box, SUB, mat)
        mat = np.where((Z >= -p.t_box) & (Z < 0), BOX, mat)
        si_layer = (Z >= 0) & (Z < z_ox0)
        mat = np.where(si_layer, np.where(X < a_h, HEATER, np.where(X < a_s, SI, FILL)), mat)
        mat = np.where((Z >= z_ox0) & (Z < z_p0), OX, mat)
        mat = np.where((Z >= z_p0) & (Z < z_p1), np.where(X < a_p, PCM, SIN), mat)
        mat = np.where((Z >= z_p1) & (Z < z_a1), ALOX, mat)
        self.mat = mat
        self.area = self.dx[:, None] * self.dz[None, :]
        # PCM block (a rectangle in the cross-section)
        ip = np.where(self.xc < a_p)[0]
        jp = np.where((self.zc >= z_p0) & (self.zc < z_p1))[0]
        self.nxp, self.jp0, self.jp1 = len(ip), jp[0], jp[-1] + 1
        self.nzp = self.jp1 - self.jp0
        assert np.all(mat[: self.nxp, self.jp0:self.jp1] == PCM)
        self.pcm = (slice(0, self.nxp), slice(self.jp0, self.jp1))
        self.dxc_p = np.diff(self.xc[: self.nxp])
        self.dzc_p = np.diff(self.zc[self.jp0:self.jp1])
        self.dx_p = self.dx[: self.nxp]
        self.dz_p = self.dz[self.jp0:self.jp1]
        self.heater = mat == HEATER
        self.heater_w = self.area * self.heater
        # Joule density per unit power (per unit length): uniform, or ~1/L(x)^2 for a tapered channel
        if p.heater_taper:
            L0, Le = p.heater_taper
            w = 1.0 / (L0 + (Le - L0) * np.minimum(self.xc, a_h) / a_h) ** 2
            w_line = 2 * (w * self.dx)[self.xc < a_h].sum() * p.t_si      # full width, both halves
            self.q_unit = np.where(self.heater, w[:, None] / w_line, 0.0)
        else:
            self.q_unit = np.where(self.heater, 1.0 / (p.w_heater * p.t_si), 0.0)
        self.ox_cols = mat[: self.nxp] == OX
        self.box_cols = mat[: self.nxp] == BOX
        # passive property fields
        self.k_passive = np.zeros((self.nx, self.nz))
        self.rhocp_passive = np.zeros((self.nx, self.nz))
        props = dict(_PASSIVE)
        props.update({PASSIVE_NAMES[name]: v for name, v in p.passive})
        for code, (k, rho, cp) in props.items():
            self.k_passive[mat == code] = k
            self.rhocp_passive[mat == code] = rho * cp
        # face geometry and interface resistances
        cls = _CLASS[mat]
        G_pcm = p.G_tbc if p.G_tbc_pcm is None else p.G_tbc_pcm

        def r_iface(c1, c2):
            r = (c1 != c2) / p.G_tbc
            return np.where((c1 != c2) & ((c1 == _CLASS[PCM]) | (c2 == _CLASS[PCM])), 1.0 / G_pcm, r)
        self.hx1 = (self.dx[:-1] / 2)[:, None]
        self.hx2 = (self.dx[1:] / 2)[:, None]
        self.Rx = r_iface(cls[:-1, :], cls[1:, :])
        self.hz1 = (self.dz[:-1] / 2)[None, :]
        self.hz2 = (self.dz[1:] / 2)[None, :]
        self.Rz = r_iface(cls[:, :-1], cls[:, 1:])

    def _calibrate_kinetics(self):
        p = self.p
        # nucleation k(T) = A exp(-E/kT) exp(-C / (T (Tm - T)^2))
        if p.kin_nose:
            # maximum (the TTT nose) at Tn with time tau_n, and through (T_nuc_low, tau_nuc_low)
            Tn, tau_n = p.kin_nose
            Tl = p.T_nuc_low
            a = lambda T: 1 / (KB_EV * T)
            b = lambda T: 1 / (T * (p.Tm - T) ** 2)
            gamma = 1 / (KB_EV * Tn ** 2 * b(Tn) * (2 / (p.Tm - Tn) - 1 / Tn))  # d ln k/dT = 0 at Tn
            yl, yn = -np.log(p.tau_nuc_low), -np.log(tau_n)
            self.E_nuc = (yl - yn) / ((a(Tn) - a(Tl)) + gamma * (b(Tn) - b(Tl)))
            self.C_nuc = gamma * self.E_nuc
            self.lnA_nuc = yn + self.E_nuc * a(Tn) + self.C_nuc * b(Tn)
            if self.E_nuc <= 0:
                raise ValueError("nose calibration gives a negative activation energy; check kin_nose")
        else:
            # through two (T, tau) points at a given E_nuc
            self.E_nuc = p.E_nuc
            T1, T2 = p.T_nuc_low, p.T_nuc_high
            y1, y2 = -np.log(p.tau_nuc_low), -np.log(p.tau_nuc_high)
            e1, e2 = p.E_nuc / (KB_EV * T1), p.E_nuc / (KB_EV * T2)
            b1, b2 = 1 / (T1 * (p.Tm - T1) ** 2), 1 / (T2 * (p.Tm - T2) ** 2)
            self.C_nuc = ((y1 + e1) - (y2 + e2)) / (b2 - b1)
            self.lnA_nuc = y1 + e1 + self.C_nuc * b1
        if self.C_nuc <= 0:
            raise ValueError("nucleation calibration gives a negative barrier; check tau/T points")
        # growth u(T) = u0 exp(-E/kT) (1 - exp(-dH (Tm - T) / (Tm k T)))
        T = np.linspace(350.0, p.Tm - 0.01, 20000)
        shape = np.exp(-p.E_growth / (KB_EV * T)) * (1 - np.exp(-p.dH_atom * (p.Tm - T) / (p.Tm * KB_EV * T)))
        self.u0 = p.u_max / shape.max()
        self.T_u_peak = T[shape.argmax()]
        kn = self.nucleation_rate(T)
        self.T_n_peak, self.k_n_peak = T[kn.argmax()], kn.max()

    # ...................................................................... material
    def nucleation_rate(self, T):
        p = self.p
        T = np.asarray(T, dtype=float)
        out = np.zeros_like(T)
        m = (T > 350.0) & (T < p.Tm - 1e-3)
        Tm_ = T[m]
        out[m] = p.nuc_scale * np.exp(self.lnA_nuc - self.E_nuc / (KB_EV * Tm_) - self.C_nuc / (Tm_ * (p.Tm - Tm_) ** 2))
        return out

    def growth_speed(self, T):
        p = self.p
        T = np.asarray(T, dtype=float)
        out = np.zeros_like(T)
        m = (T > 350.0) & (T < p.Tm)
        Tm_ = T[m]
        out[m] = self.u0 * np.exp(-p.E_growth / (KB_EV * Tm_)) * (
            1 - np.exp(-p.dH_atom * (p.Tm - Tm_) / (p.Tm * KB_EV * Tm_)))
        return out

    def _pcm_props(self, X, T):
        p = self.p
        cp_am = np.where(T < p.T_F, p.cp_low, p.cp_high)
        cp_c = p.cp_low if p.cp_cr is None else p.cp_cr
        cp = X * (cp_am if p.cp_step_crystal else cp_c) + (1 - X) * cp_am
        cp = cp + np.where(np.abs(T - p.Tm) < p.melt_halfwidth, X * p.dHf / (2 * p.melt_halfwidth), 0.0)
        k_cr = np.interp(T, p.T_kcr, (p.k_cr, p.k_cr_hot))
        k = X * k_cr + (1 - X) * np.where(T > p.Tm, p.k_liq, p.k_am)
        return k, p.rho_pcm * cp

    @staticmethod
    def _nk(table, lam, default):
        """Complex index from a (wavelength, n, k) table at lam, or the constant default."""
        if table is None or len(table) == 0 or lam is None:
            return default
        wl, n, k = (np.asarray(a, dtype=float) for a in table)
        return np.interp(lam, wl, n) + 1j * np.interp(lam, wl, k)

    def _passive_nk(self, name, lam, default):
        return self._nk(dict(self.p.nk_passive).get(name), lam, default)

    def _pcm_index(self, X, T, lam=None):
        """PCM index per cell; with lam of shape (n_lambda, 1) the result is (n_lambda, ncol, nz)."""
        p = self.p
        n_am = self._nk(p.nk_pcm_am, lam, p.n_pcm_am)
        n_cr = self._nk(p.nk_pcm_cr, lam, p.n_pcm_cr)
        ea, ec = np.asarray(n_am) ** 2, np.asarray(n_cr) ** 2
        if ea.ndim:
            ea, ec = ea[..., None], ec[..., None]
        fa, fc = (ea - 1) / (ea + 2), (ec - 1) / (ec + 2)
        f = X * fc + (1 - X) * fa
        return np.sqrt((1 + 2 * f) / (1 - f)) + p.dndT_pcm * (T - p.T0)

    # ....................................................................... thermal
    def _assemble(self, k, rhocp, dt):
        nx, nz = self.nx, self.nz
        gx = self.dz[None, :] / (self.hx1 / k[:-1, :] + self.hx2 / k[1:, :] + self.Rx)
        gz = self.dx[:, None] / (self.hz1 / k[:, :-1] + self.hz2 / k[:, 1:] + self.Rz)
        gR = self.dz / (0.5 * self.dx[-1] / k[-1, :])
        gB = self.dx / (0.5 * self.dz[0] / k[:, 0])
        C = rhocp * self.area
        diag = C / dt
        diag[:-1, :] += gx
        diag[1:, :] += gx
        diag[:, :-1] += gz
        diag[:, 1:] += gz
        diag[-1, :] += gR
        diag[:, 0] += gB
        vz = np.zeros((nx, nz))
        vz[:, :-1] = gz
        vz = vz.ravel()[:-1]
        hx = gx.ravel()
        A = sp.diags([diag.ravel(), -vz, -vz, -hx, -hx], [0, 1, -1, nz, -nz], format="csc")
        bbc = np.zeros((nx, nz))
        bbc[-1, :] += gR * self.p.T0
        bbc[:, 0] += gB * self.p.T0
        return A, C, bbc

    @staticmethod
    def _factor(A):
        # A is symmetric positive definite: a symmetric minimum-degree ordering without pivoting
        # gives ~40 % less fill and ~4x faster solves than SuperLU's default COLAMD
        return spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))

    def _solve(self, A, b, x0, dt, cacheable):
        """PCG preconditioned by the LU cached for this dt; refresh the LU once it goes stale
        (e.g. when cells enter the melt window and their apparent heat capacity jumps)."""
        if cacheable and dt in self._lu:
            lu = self._lu[dt]
            M = spla.LinearOperator(A.shape, matvec=lu.solve, dtype=A.dtype)
            n_it = [0]

            def count(_):
                n_it[0] += 1
            x, info = spla.cg(A, b, x0=x0, rtol=1e-9, maxiter=12, M=M, callback=count)
            if info == 0:
                if n_it[0] > 8:
                    self._lu[dt] = self._factor(A)
                return x
        lu = self._factor(A)
        if cacheable:
            if len(self._lu) > 48:
                self._lu.pop(next(iter(self._lu)))
            self._lu[dt] = lu
        return lu.solve(b)

    # ...................................................................... kinetics
    def _growth_drive(self, X):
        drive = np.zeros_like(X)
        d = X[1:, :] - X[:-1, :]
        drive[:-1, :] += np.maximum(d, 0) / self.dxc_p[:, None]
        drive[1:, :] += np.maximum(-d, 0) / self.dxc_p[:, None]
        d = X[:, 1:] - X[:, :-1]
        drive[:, :-1] += np.maximum(d, 0) / self.dzc_p[None, :]
        drive[:, 1:] += np.maximum(-d, 0) / self.dzc_p[None, :]
        return drive

    def _kinetics(self, X, T, dt, nuc_mult):
        """Advance X over one thermal step at fixed T, sub-cycling the explicit growth term.

        Returns the new X and the crystallized amount (for the latent-heat source)."""
        p = self.p
        X = np.where(T >= p.Tm + p.melt_halfwidth, 0.0, X)
        solid = T < p.Tm - p.melt_halfwidth
        if not solid.any():
            return X, np.zeros_like(X)
        kn = self.nucleation_rate(T) * nuc_mult
        u = self.growth_speed(T)
        if kn.max() * dt < 1e-12 and u.max() * dt < 1e-15:
            return X, np.zeros_like(X)
        g_rate = u.max() * (2 / self.dxc_p.min() + 2 / self.dzc_p.min())
        n_sub = int(min(max(1, np.ceil(dt * g_rate / 0.25)), 200000))
        h = dt / n_sub
        decay = 1 - np.exp(-kn * h)
        X_start = X.copy()
        for _ in range(n_sub):
            gain = (1 - X) * decay + u * self._growth_drive(X) * h
            X = X + np.where(solid, np.minimum(gain, 1 - X), 0.0)
        return X, X - X_start

    # ........................................................................ optics
    def reflectance(self, X, T, c0=0):
        """Area-averaged reflectance over the PCM columns, and the per-column values.

        Averaged over p.probe_band if it is set (a camera-like broadband probe). c0: first grid column
        of the PCM block (non-zero only for the other pixels of pcm_array.ArrayDevice)."""
        lams = np.atleast_1d(np.asarray(self.p.probe_band or (self.p.wavelength,), dtype=float))
        R_col = self._reflectance_col(X, T, lams[:, None], c0).mean(0)
        return float((R_col * self.dx_p).sum() / self.dx_p.sum()), R_col

    def reflectance_probes(self, X, T, c0=0):
        """Area-averaged reflectance for each extra probe in p.probes, as {name: R}."""
        out = {}
        for name, lams in self.p.probes:
            lams = np.atleast_1d(np.asarray(lams, dtype=float))
            R_col = self._reflectance_col(X, T, lams[:, None], c0).mean(0)
            out[name] = float((R_col * self.dx_p).sum() / self.dx_p.sum())
        return out

    def _reflectance_col(self, X, T, lam, c0=0):
        """Per-column reflectance; lam has shape (n_lambda, 1) and the result (n_lambda, ncol).
        The PCM block occupies grid columns c0 .. c0 + nxp."""
        p = self.p
        ncol = self.nxp
        cs = slice(c0, c0 + ncol)
        Tp = T[cs, self.jp0:self.jp1]
        npcm = self._pcm_index(X, Tp, lam)
        Tcol = T[cs]
        T_ox = (Tcol * self.ox_cols).sum(1) / self.ox_cols.sum(1)
        heat_cols = self.heater[cs]
        T_h = (Tcol * heat_cols).sum(1) / heat_cols.sum(1)
        T_box = (Tcol * self.box_cols).sum(1) / self.box_cols.sum(1)
        n_sin = self._passive_nk("sin", lam, p.n_sin)
        n_alox = self._passive_nk("alox", lam, p.n_alox)
        n_ox = self._passive_nk("ox", lam, p.n_ox)
        n_si = self._passive_nk("si", lam, p.n_si)
        n_heater = n_si + (p.n_heater - p.n_si)  # doped Si: the undoped index plus free-carrier loss
        layers = [(n_sin + np.zeros(ncol, dtype=complex), p.t_sin),
                  (n_alox + np.zeros(ncol, dtype=complex), p.t_alox)]
        for j in reversed(range(self.nzp)):
            layers.append((npcm[..., j].astype(complex), self.dz_p[j]))
        layers += [(n_ox + p.dndT_ox * (T_ox - p.T0) + 0j, p.t_ox),
                   (n_heater + p.dndT_si * (T_h - p.T0) + 0j, p.t_si),
                   (n_ox + p.dndT_ox * (T_box - p.T0) + 0j, p.t_box)]
        shape = (lam.shape[0], ncol)
        M = np.broadcast_to(np.eye(2, dtype=complex), shape + (2, 2)).copy()
        for n, d in layers:
            n = np.broadcast_to(n, shape)
            delta = 2 * np.pi * n * d / lam
            c, s = np.cos(delta), np.sin(delta)
            m = np.empty(shape + (2, 2), dtype=complex)
            m[..., 0, 0], m[..., 0, 1] = c, -1j * s / n
            m[..., 1, 0], m[..., 1, 1] = -1j * n * s, c
            M = M @ m
        ns = n_si
        B = M[..., 0, 0] + M[..., 0, 1] * ns
        Cc = M[..., 1, 0] + M[..., 1, 1] * ns
        r = (B - Cc) / (B + Cc)
        return np.abs(r) ** 2

    def melt_fraction(self, T_peak, T_thr=None):
        """PCM volume fraction whose peak temperature exceeded T_thr (default Tm).

        The melt depth in each column is read from a piecewise-linear peak-temperature profile
        through the cell centres, so the result is continuous in the drive."""
        T_thr = self.p.Tm if T_thr is None else T_thr
        zc = self.zc[self.jp0:self.jp1]
        zf0, zf1 = self.ze[self.jp0], self.ze[self.jp1]
        zz = np.concatenate([[zf0], zc, [zf1]])
        zs = np.linspace(zf0, zf1, 1201)
        frac = np.array([(np.interp(zs, zz, np.concatenate([[Tz[0]], Tz, [Tz[-1]]])) > T_thr).mean()
                         for Tz in T_peak])
        return float((frac * self.dx_p).sum() / self.dx_p.sum())

    def x_mean(self, X):
        w = self.dx_p[:, None] * self.dz_p[None, :]
        return float((X * w).sum() / w.sum())

    # .................................................................... simulation
    def simulate(self, pulse: Pulse, t_end, X0=None, T_init=None, seed=None,
                 dt_max=2e-3, dT_step=25.0, dX_step=0.1, keep_maps=()):
        """Run one event. Returns a dict of traces on the adaptive time grid.

        X0: initial crystalline fraction on the PCM block (default fully crystalline).
        keep_maps: times at which to store the X and T maps (nearest accepted step after).
        Outputs include melt_frac, the PCM volume fraction that ever exceeded Tm. That is
        the amorphization criterion of Aryana et al. 2023. Also amorph_frac, the volume
        fraction with X_final < 0.5, which includes recrystallization on cooling.
        """
        p = self.p
        nx, nz, sl = self.nx, self.nz, self.pcm
        T = np.full((nx, nz), p.T0) if T_init is None else T_init.copy()
        X = np.ones((self.nxp, self.nzp)) if X0 is None else np.array(X0, dtype=float)
        rng = np.random.default_rng(seed)
        nuc_mult = (np.exp(p.nuc_sigma * rng.standard_normal(X.shape) - 0.5 * p.nuc_sigma ** 2)
                    if p.nuc_sigma > 0 else 1.0)
        k = self.k_passive.copy()
        rhocp = self.rhocp_passive.copy()
        bps = np.concatenate([pulse.breakpoints[(pulse.breakpoints > 0) & (pulse.breakpoints < t_end)], [t_end]])
        bps = np.unique(bps)
        keep_maps = sorted(keep_maps)
        maps = []
        Q_lat = np.zeros_like(X)
        heater_area = self.heater_w.sum()
        dt_max = _lattice_floor(dt_max)
        dt = _lattice_floor(1e-9)
        t, n_rej, n_steps = 0.0, 0, 0
        w_p = self.dx_p[:, None] * self.dz_p[None, :]
        w_p = w_p / w_p.sum()
        melted = np.zeros(X.shape, dtype=bool)
        t_above = np.zeros(X.shape)  # time each PCM cell spends above Tm
        T_peak = T[sl].copy()
        rec = {k_: [] for k_ in ("t", "P", "P_nom", "V", "I", "R_heater", "T_heater", "T_heater_max",
                                 "T_pcm_mean", "T_pcm_max", "T_pcm_min", "X_mean", "liq_frac", "R")}
        for name, _ in p.probes:
            rec[f"R_{name}"] = []
        rec_Rcol = []
        s_ser, R0, L_h = p.r_series, p.heater_R0, p.heater_L

        def _record(P, P_nom, rho_h):
            rec["t"].append(t)
            rec["P"].append(P)
            rec["P_nom"].append(P_nom)
            V = R0 * (1 + s_ser) * np.sqrt(max(P_nom, 0.0) * L_h / R0)  # P_nom: heater power at T0
            rec["V"].append(V)
            rec["I"].append(V / (R0 * (rho_h + s_ser)))
            rec["R_heater"].append(R0 * rho_h)
            rec["T_heater"].append(float((T * self.heater_w).sum() / heater_area))
            rec["T_heater_max"].append(float(T[self.heater].max()))
            Tp = T[sl]
            rec["T_pcm_mean"].append(float((Tp * w_p).sum()))
            rec["T_pcm_max"].append(float(Tp.max()))
            rec["T_pcm_min"].append(float(Tp.min()))
            rec["X_mean"].append(float((X * w_p).sum()))
            rec["liq_frac"].append(float(((Tp > p.Tm) * w_p).sum()))
            R, Rc = self.reflectance(X, T)
            rec["R"].append(R)
            rec_Rcol.append(Rc)
            for name, Rp in self.reflectance_probes(X, T).items():
                rec[f"R_{name}"].append(Rp)

        T_h0 = (T * self.heater_w).sum() / heater_area
        _record(0.0, 0.0, 1 + p.tcr * (T_h0 - p.T0))
        t_wall = time.perf_counter()
        while t < t_end * (1 - 1e-12):
            Tp = T[sl]
            kp, rcp = self._pcm_props(X, Tp)
            k[sl], rhocp[sl] = kp, rcp
            nb = bps[np.searchsorted(bps, t * (1 + 1e-12) + 1e-18)]
            step = min(dt, nb - t)
            cacheable = step == dt
            T_h = (T * self.heater_w).sum() / heater_area
            rho_h = 1 + p.tcr * (T_h - p.T0)  # heater resistance / R0
            P_nom = float(pulse(t + step))
            if s_ser == 0:
                P = P_nom / rho_h
            else:  # V^2 R_h / (R_h + R_s)^2, with P_nom the heater power at T0
                P = P_nom * rho_h * (1 + s_ser) ** 2 / (rho_h + s_ser) ** 2
            A, C, bbc = self._assemble(k, rhocp, step)
            Q = P * self.q_unit * self.area
            Q[sl] += Q_lat * self.area[sl]
            b = (C / step * T + Q + bbc).ravel()
            Tn = self._solve(A, b, T.ravel(), step, cacheable).reshape(nx, nz)
            dT = Tn - T
            Tpn = Tn[sl]
            dTp = dT[sl]
            bad = np.abs(dT).max() > dT_step
            bad |= np.any((X > 1e-3) & (dTp > p.melt_halfwidth) & (Tpn > p.Tm - p.melt_halfwidth)
                          & (Tp < p.Tm + p.melt_halfwidth))
            if bad and step > DT_UNIT * 1.0001:
                dt = _lattice_floor(0.5 * step)
                n_rej += 1
                continue
            Xn, gain = self._kinetics(X, Tpn, step, nuc_mult)
            cp_c = p.cp_low if p.cp_cr is None else p.cp_cr
            dH = np.clip(p.dHf - (p.cp_high - cp_c) * (p.Tm - Tpn), p.dHc, p.dHf)
            Q_lat = p.rho_pcm * dH * gain / step
            T, X, t = Tn, Xn, t + step
            melted |= Tpn > p.Tm
            t_above += step * (Tpn > p.Tm)
            np.maximum(T_peak, Tpn, out=T_peak)
            n_steps += 1
            _record(P, P_nom, rho_h)
            while keep_maps and t >= keep_maps[0]:
                maps.append((t, X.copy(), T.copy()))
                keep_maps.pop(0)
            # next step size: temperature change and crystallized amount per step
            gmax = float(gain.max())
            fac = 2.0 if (np.abs(dT).max() < 0.25 * dT_step and gmax < 0.25 * dX_step) else 1.0
            if gmax > dX_step:
                fac = dX_step / gmax
            if not cacheable:  # landed on a breakpoint: resolve the next segment
                after = bps[bps > t * (1 + 1e-12)]
                seg = (after[0] - t) if len(after) else t_end
                dt = min(dt, max(seg / 50, DT_UNIT))
                fac = min(fac, 1.0)
            dt = _lattice_floor(min(dt * fac, dt_max))
        out = {k_: np.asarray(v) for k_, v in rec.items()}
        out["R_col"] = np.asarray(rec_Rcol)
        out["X_final"] = X
        out["T_final"] = T
        out["T_peak"] = T_peak
        out["melted"] = melted
        out["t_above_Tm"] = t_above
        out["melt_frac"] = float((melted * w_p).sum())
        out["amorph_frac"] = float(((X < 0.5) * w_p).sum())
        out["maps"] = maps
        out["n_steps"], out["n_rejected"] = n_steps, n_rej
        out["wall_s"] = time.perf_counter() - t_wall
        return out
