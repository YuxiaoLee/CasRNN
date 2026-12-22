"""A row of PCM pixels on separate doped-Si microheaters, each with its own drive: thermal crosstalk.

Same physics as pcm_sim.Device (heat equation, Joule heating with TCR and series resistance, apparent heat
capacity, CNT nucleation plus interface growth, TMM optics per column), on the full lateral domain:
there is no symmetry plane, and both far lateral boundaries are held at T0. The cross-section is that of
a row of strip pixels (heaters long along y), so the 2D model is exact for strip arrays (1D SLMs, beam
steerers, waveguide arrays) and an upper bound on the coupling between square pixels.

Pixel i has its heater centred at x = i * pitch, with pitch = w_heater + gap (edge-to-edge gap between
heaters), and its own PCM block, crystalline fraction X_i, nucleation field, heater resistance (TCR from
its own mean heater temperature) and reflectance. Every pixel is built from the same local grid
template, so the PCM blocks share one column layout and Device's kinetics and optics work on each block
unchanged. With one pixel the grid is the mirror image of Device's half domain.

Usage:
  taskset -c 0-7,12-31 python -u pcm_array.py check [--workers 24]   # -> results/pcm_array_check.json
  taskset -c 0-7,12-31 python -u pcm_array.py reach [--workers 24]   # -> results/pcm_array_reach.json
  taskset -c 0-7,12-31 python -u pcm_array.py kappa [--workers 24]   # -> results/pcm_array_kappa.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp

import pcm_sim as S
from pcm_sim import Device, Pulse, _graded, _uniform, _lattice_floor, DT_UNIT

HERE = os.path.dirname(os.path.abspath(__file__))
OFF = Pulse(np.array([0.0]), np.array([0.0]))
T_SETTLE, T_SETTLE_MAX = 500.0, 2e-3      # as gen_dataset_v2: cool until every PCM block is below 500 K


class ArrayDevice(Device):
    def __init__(self, params, n_pix, gap):
        if params.si_margin != 0.0:
            raise ValueError("ArrayDevice assumes etched heaters (si_margin = 0)")
        self.n_pix, self.gap = int(n_pix), float(gap)
        super().__init__(params)

    # .......................................................................... setup
    def _build_grid(self):
        p = self.p
        N = self.n_pix
        a_h = 0.5 * p.w_heater
        a_p = a_h * p.pcm_frac
        hf, hp = p.h_x_fine, p.h_x_pcm
        self.pitch = p.w_heater + self.gap
        self.centres = np.arange(N) * self.pitch
        # local templates: one pixel about its centre, one gap from 0, one far field from 0
        pix = np.concatenate([_graded(-a_h, -a_p, hf, hp, fine="both"), _graded(-a_p, a_p, hf, hp, fine="both")[1:],
                              _graded(a_p, a_h, hf, hp, fine="both")[1:]])
        gapt = _graded(0.0, self.gap, hf, max(hp, 250e-9), fine="both")
        far = _graded(0.0, p.x_max_factor * p.w_heater - a_h, 2 * hf, p.h_x_far, fine="a")
        segs = [self.centres[0] - a_h - far[::-1]]
        for i, c in enumerate(self.centres):
            segs.append(c + pix[1:])
            if i < N - 1:
                segs.append(c + a_h + gapt[1:])
        segs.append(self.centres[-1] + a_h + far[1:])
        xe = np.concatenate(segs)
        assert np.all(np.diff(xe) > 0)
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
        # which pixel each column belongs to (heater span, PCM span); -1 outside
        dist = np.abs(self.xc[:, None] - self.centres[None, :])
        near = dist.argmin(1)
        dmin = dist[np.arange(self.nx), near]
        col_h = np.where(dmin < a_h, near, -1)
        col_p = np.where(dmin < a_p, near, -1)
        X, Z = col_h[:, None], self.zc[None, :]
        mat = np.full((self.nx, self.nz), S.SIN, dtype=int)
        mat = np.where(Z < -p.t_box, S.SUB, mat)
        mat = np.where((Z >= -p.t_box) & (Z < 0), S.BOX, mat)
        mat = np.where((Z >= 0) & (Z < z_ox0), np.where(X >= 0, S.HEATER, S.FILL), mat)
        mat = np.where((Z >= z_ox0) & (Z < z_p0), S.OX, mat)
        mat = np.where((Z >= z_p0) & (Z < z_p1), np.where(col_p[:, None] >= 0, S.PCM, S.SIN), mat)
        mat = np.where((Z >= z_p1) & (Z < z_a1), S.ALOX, mat)
        self.mat = mat
        self.area = self.dx[:, None] * self.dz[None, :]
        # PCM blocks: identical column layouts
        jp = np.where((self.zc >= z_p0) & (self.zc < z_p1))[0]
        self.jp0, self.jp1 = jp[0], jp[-1] + 1
        self.nzp = self.jp1 - self.jp0
        self.c0 = []
        for i in range(N):
            cols = np.where(col_p == i)[0]
            assert np.all(np.diff(cols) == 1)
            self.c0.append(int(cols[0]))
        self.nxp = int((col_p == 0).sum())
        assert all((col_p == i).sum() == self.nxp for i in range(N))
        self.blocks = [(slice(c, c + self.nxp), slice(self.jp0, self.jp1)) for c in self.c0]
        self.pcm = self.blocks[0]
        b0 = self.blocks[0][0]
        self.dx_p = self.dx[b0]
        assert all(np.allclose(self.dx[b[0]], self.dx_p, rtol=1e-9, atol=0) for b in self.blocks)
        self.dxc_p = np.diff(self.xc[b0])
        self.dzc_p = np.diff(self.zc[self.jp0:self.jp1])
        self.dz_p = self.dz[self.jp0:self.jp1]
        self.heater = mat == S.HEATER
        self.ox_cols = mat[b0] == S.OX
        self.box_cols = mat[b0] == S.BOX
        # heater cells of each pixel: flat indices, and a row-normalized area-weight matrix for mean T
        hcells = self.heater & (col_h[:, None] >= 0)
        pid = np.where(hcells, col_h[:, None], -1).ravel()
        self.h_idx = [np.where(pid == i)[0] for i in range(N)]
        a = self.area.ravel()
        rows = np.concatenate([np.full(len(ix), i) for i, ix in enumerate(self.h_idx)])
        cols = np.concatenate(self.h_idx)
        vals = np.concatenate([a[ix] / a[ix].sum() for ix in self.h_idx])
        self.H = sp.csr_matrix((vals, (rows, cols)), shape=(N, self.nx * self.nz))
        self.h_area = [a[ix] for ix in self.h_idx]
        self.heater_w = self.area * (hcells & (col_h[:, None] == 0))   # Device API: pixel 0
        # passive property fields and interfaces, as Device
        self.k_passive = np.zeros((self.nx, self.nz))
        self.rhocp_passive = np.zeros((self.nx, self.nz))
        props = dict(S._PASSIVE)
        props.update({S.PASSIVE_NAMES[name]: v for name, v in p.passive})
        for code, (k, rho, cp) in props.items():
            self.k_passive[mat == code] = k
            self.rhocp_passive[mat == code] = rho * cp
        cls = S._CLASS[mat]
        G_pcm = p.G_tbc if p.G_tbc_pcm is None else p.G_tbc_pcm

        def r_iface(c1, c2):
            r = (c1 != c2) / p.G_tbc
            return np.where((c1 != c2) & ((c1 == S._CLASS[S.PCM]) | (c2 == S._CLASS[S.PCM])), 1.0 / G_pcm, r)
        self.hx1 = (self.dx[:-1] / 2)[:, None]
        self.hx2 = (self.dx[1:] / 2)[:, None]
        self.Rx = r_iface(cls[:-1, :], cls[1:, :])
        self.hz1 = (self.dz[:-1] / 2)[None, :]
        self.hz2 = (self.dz[1:] / 2)[None, :]
        self.Rz = r_iface(cls[:, :-1], cls[:, 1:])

    def _assemble(self, k, rhocp, dt):
        """Device's system plus a fixed-temperature left boundary (no symmetry plane)."""
        A, C, bbc = super()._assemble(k, rhocp, dt)
        gL = self.dz / (0.5 * self.dx[0] / k[0, :])
        A = A + sp.csc_matrix((gL, (np.arange(self.nz), np.arange(self.nz))), shape=A.shape)
        bbc = bbc.copy()
        bbc[0, :] += gL * self.p.T0
        return A, C, bbc

    # ...................................................................... readouts
    def pixel_reflectance(self, Xs, T):
        """Reflectance of every pixel (and of every probe in p.probes) for states Xs and field T."""
        R = np.array([self.reflectance(X, T, c0)[0] for X, c0 in zip(Xs, self.c0)])
        pr = {name: np.array([self.reflectance_probes(X, T, c0)[name] for X, c0 in zip(Xs, self.c0)])
              for name, _ in self.p.probes}
        return R, pr

    # .................................................................... simulation
    def simulate(self, pulses, t_end, X0=None, T_init=None, seed=None, dt_max=2e-3, dT_step=25.0, dX_step=0.1,
                 keep_maps=(), optics=True):
        """Run one event. pulses: one Pulse (nominal power per unit length at T0) or None per pixel.

        X0: list of initial crystalline-fraction blocks (default all fully crystalline).
        optics=False skips the per-step reflectance (final states can be read with pixel_reflectance).
        Per-pixel traces have shape (n_steps + 1, n_pix); X_final, T_peak, melted, t_above_Tm are lists.
        """
        p = self.p
        N, nx, nz = self.n_pix, self.nx, self.nz
        pulses = [OFF if q is None else q for q in pulses]
        assert len(pulses) == N
        T = np.full((nx, nz), p.T0) if T_init is None else T_init.copy()
        X = ([np.ones((self.nxp, self.nzp)) for _ in range(N)] if X0 is None
             else [np.array(x, dtype=float) for x in X0])
        rng = np.random.default_rng(seed)
        nuc = [(np.exp(p.nuc_sigma * rng.standard_normal(x.shape) - 0.5 * p.nuc_sigma ** 2)
                if p.nuc_sigma > 0 else 1.0) for x in X]
        k = self.k_passive.copy()
        rhocp = self.rhocp_passive.copy()
        bps = np.concatenate([q.breakpoints for q in pulses])
        bps = np.unique(np.concatenate([bps[(bps > 0) & (bps < t_end)], [t_end]]))
        keep_maps = sorted(keep_maps)
        maps = []
        Q_lat = [np.zeros_like(x) for x in X]
        dt_max = _lattice_floor(dt_max)
        dt = _lattice_floor(1e-9)
        t, n_rej, n_steps = 0.0, 0, 0
        w_p = self.dx_p[:, None] * self.dz_p[None, :]
        w_p = w_p / w_p.sum()
        melted = [np.zeros(x.shape, dtype=bool) for x in X]
        t_above = [np.zeros(x.shape) for x in X]
        T_peak = [T[b].copy() for b in self.blocks]
        names = ["P", "P_nom", "V", "I", "R_heater", "T_heater", "T_heater_max", "T_pcm_mean", "T_pcm_max",
                 "T_pcm_min", "X_mean", "liq_frac"] + (["R"] + [f"R_{n}" for n, _ in p.probes] if optics else [])
        rec = {k_: [] for k_ in ["t"] + names}
        s_ser, R0, L_h = p.r_series, p.heater_R0, p.heater_L
        q_dens = 1.0 / (p.w_heater * p.t_si)
        Tf = T.ravel()

        def _record(P, P_nom, rho):
            rec["t"].append(t)
            rec["P"].append(P)
            rec["P_nom"].append(P_nom)
            V = R0 * (1 + s_ser) * np.sqrt(np.maximum(P_nom, 0.0) * L_h / R0)
            rec["V"].append(V)
            rec["I"].append(V / (R0 * (rho + s_ser)))
            rec["R_heater"].append(R0 * rho)
            Tr = T.ravel()
            rec["T_heater"].append(self.H @ Tr)
            rec["T_heater_max"].append(np.array([Tr[ix].max() for ix in self.h_idx]))
            Tps = [T[b] for b in self.blocks]
            rec["T_pcm_mean"].append(np.array([(tp * w_p).sum() for tp in Tps]))
            rec["T_pcm_max"].append(np.array([tp.max() for tp in Tps]))
            rec["T_pcm_min"].append(np.array([tp.min() for tp in Tps]))
            rec["X_mean"].append(np.array([(x * w_p).sum() for x in X]))
            rec["liq_frac"].append(np.array([((tp > p.Tm) * w_p).sum() for tp in Tps]))
            if optics:
                R, pr = self.pixel_reflectance(X, T)
                rec["R"].append(R)
                for name, _ in p.probes:
                    rec[f"R_{name}"].append(pr[name])

        rho0 = 1 + p.tcr * (self.H @ Tf - p.T0)
        _record(np.zeros(N), np.zeros(N), rho0)
        t_wall = time.perf_counter()
        cp_c = p.cp_low if p.cp_cr is None else p.cp_cr
        while t < t_end * (1 - 1e-12):
            for x, b in zip(X, self.blocks):
                k[b], rhocp[b] = self._pcm_props(x, T[b])
            nb = bps[np.searchsorted(bps, t * (1 + 1e-12) + 1e-18)]
            step = min(dt, nb - t)
            cacheable = step == dt
            rho = 1 + p.tcr * (self.H @ T.ravel() - p.T0)     # heater resistance / R0, per pixel
            P_nom = np.array([float(q(t + step)) for q in pulses])
            if s_ser == 0:
                P = P_nom / rho
            else:
                P = P_nom * rho * (1 + s_ser) ** 2 / (rho + s_ser) ** 2
            A, C, bbc = self._assemble(k, rhocp, step)
            Q = np.zeros(nx * nz)
            for i, (ix, ar) in enumerate(zip(self.h_idx, self.h_area)):
                if P[i] != 0.0:
                    Q[ix] = P[i] * q_dens * ar
            Q = Q.reshape(nx, nz)
            for ql, b in zip(Q_lat, self.blocks):
                Q[b] += ql * self.area[b]
            rhs = (C / step * T + Q + bbc).ravel()
            Tn = self._solve(A, rhs, T.ravel(), step, cacheable).reshape(nx, nz)
            dT = Tn - T
            bad = np.abs(dT).max() > dT_step
            if not bad:
                for x, b in zip(X, self.blocks):
                    Tp, Tpn = T[b], Tn[b]
                    if np.any((x > 1e-3) & (Tpn - Tp > p.melt_halfwidth) & (Tpn > p.Tm - p.melt_halfwidth)
                              & (Tp < p.Tm + p.melt_halfwidth)):
                        bad = True
                        break
            if bad and step > DT_UNIT * 1.0001:
                dt = _lattice_floor(0.5 * step)
                n_rej += 1
                continue
            gmax = 0.0
            for i, b in enumerate(self.blocks):
                Tpn = Tn[b]
                X[i], gain = self._kinetics(X[i], Tpn, step, nuc[i])
                dH = np.clip(p.dHf - (p.cp_high - cp_c) * (p.Tm - Tpn), p.dHc, p.dHf)
                Q_lat[i] = p.rho_pcm * dH * gain / step
                melted[i] |= Tpn > p.Tm
                t_above[i] += step * (Tpn > p.Tm)
                np.maximum(T_peak[i], Tpn, out=T_peak[i])
                gmax = max(gmax, float(gain.max()))
            T, t = Tn, t + step
            n_steps += 1
            _record(P, P_nom, rho)
            while keep_maps and t >= keep_maps[0]:
                maps.append((t, [x.copy() for x in X], T.copy()))
                keep_maps.pop(0)
            fac = 2.0 if (np.abs(dT).max() < 0.25 * dT_step and gmax < 0.25 * dX_step) else 1.0
            if gmax > dX_step:
                fac = dX_step / gmax
            if not cacheable:
                after = bps[bps > t * (1 + 1e-12)]
                seg = (after[0] - t) if len(after) else t_end
                dt = min(dt, max(seg / 50, DT_UNIT))
                fac = min(fac, 1.0)
            dt = _lattice_floor(min(dt * fac, dt_max))
        out = {k_: np.asarray(v) for k_, v in rec.items()}
        out["X_final"] = X
        out["T_final"] = T
        out["T_peak"] = T_peak
        out["melted"] = melted
        out["t_above_Tm"] = t_above
        out["melt_frac"] = np.array([(m * w_p).sum() for m in melted])
        out["amorph_frac"] = np.array([((x < 0.5) * w_p).sum() for x in X])
        out["maps"] = maps
        out["n_steps"], out["n_rejected"] = n_steps, n_rej
        out["wall_s"] = time.perf_counter() - t_wall
        return out


def run_event(dev, pulses, t_win, X0=None, seed=None, optics=False):
    """One event: simulate t_win, then let the row cool until every PCM block is below T_SETTLE.

    Returns final states and the room-temperature reflectance of every pixel (and every probe)."""
    r = dev.simulate(pulses, t_win, X0=X0, seed=seed, optics=optics)
    X, T = r["X_final"], r["T_final"]
    T_peak = [tp.copy() for tp in r["T_peak"]]
    melted = [m.copy() for m in r["melted"]]
    n_steps, wall, extra = r["n_steps"], r["wall_s"], 0.0
    while max(T[b].max() for b in dev.blocks) > T_SETTLE and extra < T_SETTLE_MAX:
        span = 50e-6 if extra < 100e-6 else 200e-6
        rs = dev.simulate([None] * dev.n_pix, span, X0=X, T_init=T, optics=False)
        X, T = rs["X_final"], rs["T_final"]
        for i in range(dev.n_pix):
            np.maximum(T_peak[i], rs["T_peak"][i], out=T_peak[i])
            melted[i] |= rs["melted"][i]
        n_steps += rs["n_steps"]
        wall += rs["wall_s"]
        extra += span
    T0 = np.full_like(T, dev.p.T0)
    R_f, pr = dev.pixel_reflectance(X, T0)
    w = dev.dx_p[:, None] * dev.dz_p[None, :]
    w = w / w.sum()
    out = dict(trace=r, X_final=X, Xf_mean=np.array([(x * w).sum() for x in X]), R_final=R_f,
               melt_frac=np.array([(m * w).sum() for m in melted]), melted=melted,
               T_pcm_peak=np.array([tp.max() for tp in T_peak]), n_steps=n_steps, wall=wall, t_extra=extra,
               settled=bool(max(T[b].max() for b in dev.blocks) <= T_SETTLE))
    out.update({f"R_final_{k}": v for k, v in pr.items()})
    return out


def to_norm_grid_full(dev, X):
    """A pixel's crystalline map on its native cells -> normalized (2 NS, NU) grid over its whole width
    (left edge to right edge; the map is not symmetric once the neighbours differ)."""
    from gen_dataset import NS, NU
    a_p = 0.5 * dev.p.w_heater * dev.p.pcm_frac
    b = dev.blocks[0][0]
    xs = (dev.xc[b] - dev.centres[0]) / a_p
    zs = (dev.zc[dev.jp0:dev.jp1] - dev.ze[dev.jp0]) / (dev.ze[dev.jp1] - dev.ze[dev.jp0])
    s = (np.arange(2 * NS) + 0.5) / NS - 1.0
    u = (np.arange(NU) + 0.5) / NU
    tmp = np.array([np.interp(u, zs, X[i]) for i in range(dev.nxp)])
    return np.array([np.interp(s, xs, tmp[:, j]) for j in range(NU)]).T


def response_matrix(dev, width, P_probe, t_on=1e-6, rise=20e-9, stat="T_pcm_mean"):
    """Linear thermal coupling: S[j, i] = rise of pixel j's PCM temperature (stat: its mean over the block,
    or T_pcm_max) at the end of a width-long pulse on pixel i, per unit nominal power (K per W/m), at a
    low probe power (no melting). The row is mirror-symmetric, so only the first half of the pixels are
    fired. With the mean, kappa = S[j, i] / S[j, j] predicts the shift of a pixel's level threshold when
    its neighbours fire with it to within a few % of the shift (results/pcm_array_kappa.json); the peak
    overstates it up to twofold, since it sits at the near edge."""
    N = dev.n_pix
    S = np.zeros((N, N))
    t_e = t_on + rise + width
    for i in range((N + 1) // 2):
        pulses = [Pulse.trapezoid(t_on, rise, width, rise, P_probe) if j == i else None for j in range(N)]
        r = dev.simulate(pulses, t_e + 1e-9, optics=False)
        S[:, i] = np.array([np.interp(t_e, r["t"], r[stat][:, j]) for j in range(N)]) - dev.p.T0
        S[::-1, N - 1 - i] = S[:, i]
    return S / P_probe


# ----------------------------------------------------------------------------- checks
def _check_single(args):
    """One pixel: ArrayDevice (full domain) against Device (half domain), deterministic kinetics."""
    import closed_loop as CL
    import gen_dataset_v2 as G
    i, A = args
    _, dd = CL.test_devices(i + 1)[i]
    dd = dict(dd, nuc_sigma=0.0)
    p = G.device_params(dd)
    P = A * G.Onset(Device(G.device_params(dict(dd, **CL.NOMINAL))))(20e-6)
    pulse = Pulse.trapezoid(CL.T_ON, CL.RISE, 20e-6, CL.FALL, P)
    d1 = Device(p)
    r1 = d1.simulate(pulse, 60e-6)
    da = ArrayDevice(p, 1, 3e-6)
    ra = da.simulate([pulse], 60e-6)
    tg = np.linspace(0, 60e-6, 601)
    cmp = {}
    for key in ("T_heater", "T_pcm_max", "X_mean", "R"):
        a = np.interp(tg, r1["t"], r1[key])
        b = np.interp(tg, ra["t"], ra[key][:, 0])
        cmp[key] = float(np.abs(a - b).max())
    return dict(i=i, A=A, nx_half=d1.nx, nx_full=da.nx, maxdiff=cmp,
                Xf=(d1.x_mean(r1["X_final"]), da.x_mean(ra["X_final"][0])),
                wall=(r1["wall_s"], ra["wall_s"]))


def _check_pair(args):
    """Three pixels, centre at its own A*(0.5), neighbours idle or fired with the same pulse."""
    import closed_loop as CL
    import gen_dataset_v2 as G
    i, gap, A, fire = args
    _, dd = CL.test_devices(i + 1)[i]
    p = G.device_params(dd)
    P = A * G.Onset(Device(G.device_params(dict(dd, **CL.NOMINAL))))(20e-6)
    pulse = Pulse.trapezoid(CL.T_ON, CL.RISE, 20e-6, CL.FALL, P)
    dev = ArrayDevice(p, 3, gap)
    ev = run_event(dev, [pulse if fire else None, pulse, pulse if fire else None], 61e-6, seed=0)
    return dict(i=i, gap=gap, A=A, fire=fire, Xf=ev["Xf_mean"].tolist(), R=ev["R_final"].tolist(),
                T_peak=ev["T_pcm_peak"].tolist(), nx=dev.nx, wall=ev["wall"])


def _timing(n):
    import closed_loop as CL
    import gen_dataset_v2 as G
    _, dd = CL.test_devices(3)[2]
    p = G.device_params(dd)
    P = 1.1 * G.Onset(Device(G.device_params(dict(dd, **CL.NOMINAL))))(20e-6)
    dev = ArrayDevice(p, n, 3e-6)
    pulses = [Pulse.trapezoid(CL.T_ON + 3e-6 * (j % 3), CL.RISE, 20e-6, CL.FALL, P * (0.9 + 0.05 * j))
              for j in range(n)]
    t = time.perf_counter()
    ev = run_event(dev, pulses, 61e-6, seed=0)
    return dict(n=n, nx=dev.nx, nz=dev.nz, wall=time.perf_counter() - t, steps=ev["n_steps"])


REACH_A0 = {(2, 2e-6): 1.11, (2, 3e-6): 1.0925, (2, 5e-6): 1.085, (1, 2e-6): 1.105, (1, 3e-6): 1.095,
            (1, 5e-6): 1.09}
REACH_CASES = ["idle", "+1", "+2", "+3", "+-1", "+-2", "+-3", "all"]


def _reach(args):
    """Seven pixels, the centre (3) at its A*(0.5); fire with it the pixels named by case, same pulse."""
    import closed_loop as CL
    import gen_dataset_v2 as G
    i, gap, case = args
    A = REACH_A0[(i, gap)]
    _, dd = CL.test_devices(i + 1)[i]
    p = G.device_params(dd)
    P = A * G.Onset(Device(G.device_params(dict(dd, **CL.NOMINAL))))(20e-6)
    pulse = Pulse.trapezoid(CL.T_ON, CL.RISE, 20e-6, CL.FALL, P)
    fire = {3}
    if case == "all":
        fire = set(range(7))
    elif case.startswith("+-"):
        k = int(case[2:])
        fire |= {3 - k, 3 + k}
    elif case.startswith("+"):
        fire |= {3 + int(case[1:])}
    dev = ArrayDevice(p, 7, gap)
    ev = run_event(dev, [pulse if j in fire else None for j in range(7)], 61e-6, seed=0)
    return dict(i=i, gap=gap, A=A, case=case, Xf=ev["Xf_mean"].tolist(), R=ev["R_final"].tolist(), wall=ev["wall"])


def reach(workers):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    jobs = [(i, g, c) for (i, g) in REACH_A0 for c in REACH_CASES]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_reach, jobs))
    print("centre X_final (idle neighbours ~0.47-0.49; tolerance +-0.1)")
    print("dev gap  " + " ".join(f"{c:>6s}" for c in REACH_CASES))
    for (i, g) in REACH_A0:
        row = {r["case"]: r["Xf"][3] for r in res if r["i"] == i and r["gap"] == g}
        print(f"{i:3d} {g*1e6:3.0f}  " + " ".join(f"{row[c]:6.3f}" for c in REACH_CASES))
    path = os.path.join(HERE, "results", "pcm_array_reach.json")
    json.dump(res, open(path, "w"), indent=1)
    print("wrote", path)


KAPPA_CASES = [(i, g) for i in (2, 1, 5, 4) for g in (2e-6, 3e-6, 5e-6, 10e-6)]


def _kappa(args):
    """Three pixels: the centre's A*(0.5) (amp_20us grid) with the neighbours idle and fired with the same
    pulse, and the linear coupling kappa = S[1, 0] / S[1, 1] from response_matrix (mean and peak)."""
    import closed_loop as CL
    import gen_dataset_v2 as G
    from pulse_knobs import A_GRID
    i, gap = args
    _, dd = CL.test_devices(i + 1)[i]
    p = G.device_params(dd)
    P1 = G.Onset(Device(G.device_params(dict(dd, **CL.NOMINAL))))(20e-6)
    dev = ArrayDevice(p, 3, gap)
    astar = {}
    for fire in (False, True):
        cache = {}

        def xf(j):
            if j not in cache:
                pu = Pulse.trapezoid(CL.T_ON, CL.RISE, 20e-6, CL.FALL, A_GRID[j] * P1)
                cache[j] = float(run_event(dev, [pu if fire else None, pu, pu if fire else None], 61e-6,
                                           seed=0)["Xf_mean"][1])
            return cache[j]
        lo, hi = 0, len(A_GRID) - 1
        if xf(lo) <= 0.5:
            astar[fire] = float(A_GRID[lo])
            continue
        while hi - lo > 1:
            m = (lo + hi) // 2
            if xf(m) <= 0.5:
                hi = m
            else:
                lo = m
        astar[fire] = float(A_GRID[hi])
    on = G.Onset(Device(p))(20e-6)
    kap = {}
    for stat in ("T_pcm_mean", "T_pcm_max"):
        S = response_matrix(dev, 20e-6, 0.3 * on, CL.T_ON, CL.RISE, stat)
        kap[stat] = float(S[1, 0] / S[1, 1])
    k_meas = (astar[False] / astar[True] - 1) / 2       # A_idle = A_fired (1 + 2 kappa)
    return dict(i=i, W=dd["W"], gap=gap, A_idle=astar[False], A_fired=astar[True], kappa_measured=k_meas,
                kappa_mean=kap["T_pcm_mean"], kappa_max=kap["T_pcm_max"])


def kappa(workers):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_kappa, KAPPA_CASES))
    print("A*(0.5) idle -> both neighbours fired; kappa from the shift vs the linear coupling (mean / peak PCM T)")
    for r in res:
        floor = "  (fired A* at the grid floor)" if r["A_fired"] <= 0.85 else ""
        print(f"dev {r['i']} W {r['W']*1e6:5.1f} um gap {r['gap']*1e6:4.1f} um  A* {r['A_idle']:.4f} -> {r['A_fired']:.4f}"
              f"  kappa {r['kappa_measured']:.3f}  mean {r['kappa_mean']:.3f}  peak {r['kappa_max']:.3f}{floor}")
    path = os.path.join(HERE, "results", "pcm_array_kappa.json")
    json.dump(res, open(path, "w"), indent=1)
    print("wrote", path)


def check(workers):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        out["single"] = list(ex.map(_check_single, [(2, 1.085), (1, 1.09), (5, 1.19), (4, 1.20)]))
        for r in out["single"]:
            print(f"single dev {r['i']} A {r['A']}: nx {r['nx_half']} -> {r['nx_full']}  max|diff| "
                  + "  ".join(f"{k} {v:.2e}" for k, v in r["maxdiff"].items())
                  + f"  X_final {r['Xf'][0]:.4f} / {r['Xf'][1]:.4f}  wall {r['wall'][0]:.1f} / {r['wall'][1]:.1f} s")
        # centre amplitudes: A*(0.5) with idle neighbours from the mirror-pair scan (passive neighbour PCM)
        A0 = {(2, 2e-6): 1.11, (2, 3e-6): 1.0925, (2, 5e-6): 1.085, (1, 2e-6): 1.105, (1, 3e-6): 1.095,
              (1, 5e-6): 1.09}
        jobs = [(i, g, A, f) for (i, g), A in A0.items() for f in (False, True)]
        out["pair"] = list(ex.map(_check_pair, jobs))
        for r in out["pair"]:
            print(f"pair dev {r['i']} gap {r['gap']*1e6:.0f} um A {r['A']} neighbours {'fired' if r['fire'] else 'idle '}"
                  f"  X_final {np.round(r['Xf'], 3).tolist()}  T_pcm_peak {np.round(r['T_peak']).tolist()}"
                  f"  nx {r['nx']}  wall {r['wall']:.1f} s")
        out["timing"] = list(ex.map(_timing, [1, 3, 5, 8, 12]))
        for r in out["timing"]:
            print(f"timing {r['n']:2d} pixels: grid {r['nx']} x {r['nz']}  {r['steps']} steps  {r['wall']:.1f} s")
    path = os.path.join(HERE, "results", "pcm_array_check.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "reach", "kappa"])
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    dict(check=check, reach=reach, kappa=kappa)[a.cmd](a.workers)
