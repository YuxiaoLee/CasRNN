"""Several doped-Si strip heaters under ONE continuous PCM film: can drive timing write patterns?

Feasibility study for using thermal crosstalk as a writing tool. Heaters sit at x = i * pitch
(pitch = w_heater + gap, as pcm_array.ArrayDevice). Unlike ArrayDevice, the PCM (with its cap) is one
continuous film that runs over every heater and every gap and `margin` beyond the outer heaters, so the
written amorphous region can sit anywhere along x, including between heaters. Everything else (heat
equation, Joule heating with TCR, kinetics, optics per column) is ArrayDevice / pcm_sim.Device.

The film is one PCM block: simulate() takes X0 as a one-element list, and X_final / T_peak / melted
are one-element lists covering the whole film. Heater quantities (P, T_heater, ...) stay per heater.

Usage:
  taskset -c 0-7,12-31 python -u film_write.py smoke
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp

import pcm_sim as S
from pcm_sim import Pulse, _graded, _uniform
from pcm_array import ArrayDevice, OFF, T_SETTLE, T_SETTLE_MAX

HERE = os.path.dirname(os.path.abspath(__file__))


class FilmArrayDevice(ArrayDevice):
    def __init__(self, params, n_heat, gap, margin=1e-6, melt_only=False):
        self.margin = float(margin)
        self.melt_only = bool(melt_only)
        super().__init__(params, n_heat, gap)

    def _kinetics(self, X, T, dt, nuc_mult):
        """melt_only: cells above the melt window become amorphous and nothing crystallizes (no
        nucleation, no growth, no crystallization heat). The melting latent heat is kept (apparent
        heat capacity). Enough for where the film melted, which is all the pattern study reads."""
        if not self.melt_only:
            return super()._kinetics(X, T, dt, nuc_mult)
        X = np.where(T >= self.p.Tm + self.p.melt_halfwidth, 0.0, X)
        return X, np.zeros_like(X)

    def _build_grid(self):
        p = self.p
        N = self.n_pix
        a_h = 0.5 * p.w_heater
        hf, hp = p.h_x_fine, p.h_x_pcm
        m = self.margin
        self.pitch = p.w_heater + self.gap
        self.centres = np.arange(N) * self.pitch
        heat = np.concatenate([_graded(-a_h, 0.0, hf, hp, fine="both"), _graded(0.0, a_h, hf, hp, fine="both")[1:]])
        gapt = _graded(0.0, self.gap, hf, hp, fine="both")          # PCM resolution in the gaps too
        marg = _graded(0.0, m, hf, hp, fine="both") if m > 0 else np.array([0.0])
        far = _graded(0.0, p.x_max_factor * p.w_heater - a_h - m, 2 * hf, p.h_x_far, fine="a")
        x_l = self.centres[0] - a_h - m
        x_r = self.centres[-1] + a_h + m
        segs = [x_l - far[::-1], self.centres[0] - a_h - m + marg[1:]]
        for i, c in enumerate(self.centres):
            segs.append(c + heat[1:])
            if i < N - 1:
                segs.append(c + a_h + gapt[1:])
        segs += [self.centres[-1] + a_h + marg[1:], x_r + far[1:]]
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
        dist = np.abs(self.xc[:, None] - self.centres[None, :])
        near = dist.argmin(1)
        dmin = dist[np.arange(self.nx), near]
        col_h = np.where(dmin < a_h, near, -1)
        in_film = (self.xc > x_l) & (self.xc < x_r)
        X, Z = col_h[:, None], self.zc[None, :]
        mat = np.full((self.nx, self.nz), S.SIN, dtype=int)
        mat = np.where(Z < -p.t_box, S.SUB, mat)
        mat = np.where((Z >= -p.t_box) & (Z < 0), S.BOX, mat)
        mat = np.where((Z >= 0) & (Z < z_ox0), np.where(X >= 0, S.HEATER, S.FILL), mat)
        mat = np.where((Z >= z_ox0) & (Z < z_p0), S.OX, mat)
        mat = np.where((Z >= z_p0) & (Z < z_p1), np.where(in_film[:, None], S.PCM, S.SIN), mat)
        mat = np.where((Z >= z_p1) & (Z < z_a1), S.ALOX, mat)
        self.mat = mat
        self.area = self.dx[:, None] * self.dz[None, :]
        jp = np.where((self.zc >= z_p0) & (self.zc < z_p1))[0]
        self.jp0, self.jp1 = jp[0], jp[-1] + 1
        self.nzp = self.jp1 - self.jp0
        cols = np.where(in_film)[0]
        assert np.all(np.diff(cols) == 1)
        self.c0 = [int(cols[0])]
        self.nxp = len(cols)
        self.blocks = [(slice(self.c0[0], self.c0[0] + self.nxp), slice(self.jp0, self.jp1))]
        self.pcm = self.blocks[0]
        b0 = self.blocks[0][0]
        self.dx_p = self.dx[b0]
        self.x_p = self.xc[b0]
        self.dxc_p = np.diff(self.xc[b0])
        self.dzc_p = np.diff(self.zc[self.jp0:self.jp1])
        self.dz_p = self.dz[self.jp0:self.jp1]
        self.heater = mat == S.HEATER
        self.ox_cols = mat[b0] == S.OX
        self.box_cols = mat[b0] == S.BOX
        # the gap columns have no heater: Device's optics averages the heater T over heater cells, so
        # mark the heater layer (heater or fill) for the optics instead
        self.heater_layer = (Z >= 0) & (Z < z_ox0) & np.ones((self.nx, 1), dtype=bool)
        hcells = self.heater & (col_h[:, None] >= 0)
        pid = np.where(hcells, col_h[:, None], -1).ravel()
        self.h_idx = [np.where(pid == i)[0] for i in range(N)]
        a = self.area.ravel()
        rows = np.concatenate([np.full(len(ix), i) for i, ix in enumerate(self.h_idx)])
        cols_ = np.concatenate(self.h_idx)
        vals = np.concatenate([a[ix] / a[ix].sum() for ix in self.h_idx])
        self.H = sp.csr_matrix((vals, (rows, cols_)), shape=(N, self.nx * self.nz))
        self.h_area = [a[ix] for ix in self.h_idx]
        self.heater_w = self.area * (hcells & (col_h[:, None] == 0))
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

    # ...................................................................... readouts
    def amorphous_depth(self, X):
        """Amorphous thickness fraction per film column, sum_z (1 - X) dz / t_pcm."""
        return ((1 - X) * self.dz_p[None, :]).sum(1) / self.dz_p.sum()

    def r_complex(self, X, lam, heater_rows=None):
        """Room-temperature complex reflection coefficient per film column at wavelength(s) lam.

        Column stack as Device._reflectance_col, but the layer under the oxide is the doped heater only
        in heater columns and the oxide fill in the gaps (heater_rows: bool per column, default from
        the grid)."""
        p = self.p
        lam = np.atleast_1d(np.asarray(lam, dtype=float))[:, None]
        ncol = self.nxp
        cs = slice(self.c0[0], self.c0[0] + ncol)
        if heater_rows is None:
            heater_rows = self.heater[cs].any(1)
        T0 = np.full((ncol, self.nzp), p.T0)
        npcm = self._pcm_index(X, T0, lam)
        n_sin = self._passive_nk("sin", lam, p.n_sin)
        n_alox = self._passive_nk("alox", lam, p.n_alox)
        n_ox = self._passive_nk("ox", lam, p.n_ox)
        n_si = self._passive_nk("si", lam, p.n_si)
        n_heat = n_si + (p.n_heater - p.n_si)
        n_mid = np.where(heater_rows[None, :], n_heat, n_ox)
        shape = (lam.shape[0], ncol)
        layers = [(n_sin, p.t_sin), (n_alox, p.t_alox)]
        for j in reversed(range(self.nzp)):
            layers.append((npcm[..., j], self.dz_p[j]))
        layers += [(n_ox, p.t_ox), (n_mid, p.t_si), (n_ox, p.t_box)]
        M = np.broadcast_to(np.eye(2, dtype=complex), shape + (2, 2)).copy()
        for n, d in layers:
            n = np.broadcast_to(np.asarray(n, dtype=complex), shape)
            delta = 2 * np.pi * n * d / lam
            c, s = np.cos(delta), np.sin(delta)
            mm = np.empty(shape + (2, 2), dtype=complex)
            mm[..., 0, 0], mm[..., 0, 1] = c, -1j * s / n
            mm[..., 1, 0], mm[..., 1, 1] = -1j * n * s, c
            M = M @ mm
        ns = np.broadcast_to(np.asarray(n_si, dtype=complex), shape)
        B = M[..., 0, 0] + M[..., 0, 1] * ns
        Cc = M[..., 1, 0] + M[..., 1, 1] * ns
        return (B - Cc) / (B + Cc)


def run_film(dev, pulses, t_win, X0=None, seed=None):
    """One write: simulate t_win, then cool until the film is below T_SETTLE. pulses: one per heater."""
    X0 = [np.ones((dev.nxp, dev.nzp))] if X0 is None else [np.asarray(X0, dtype=float)]
    r = dev.simulate(pulses, t_win, X0=X0, seed=seed, optics=False)
    X, T = r["X_final"], r["T_final"]
    T_peak, melted = r["T_peak"][0].copy(), r["melted"][0].copy()
    extra, wall = 0.0, r["wall_s"]
    b = dev.blocks[0]
    while T[b].max() > T_SETTLE and extra < T_SETTLE_MAX:
        span = 50e-6 if extra < 100e-6 else 200e-6
        rs = dev.simulate([None] * dev.n_pix, span, X0=X, T_init=T, optics=False)
        X, T = rs["X_final"], rs["T_final"]
        np.maximum(T_peak, rs["T_peak"][0], out=T_peak)
        melted |= rs["melted"][0]
        extra += span
        wall += rs["wall_s"]
    return dict(X=X[0], T_peak=T_peak, melted=melted, wall=wall, t_extra=extra,
                T_heater_max=r["T_heater"].max(0), settled=bool(T[b].max() <= T_SETTLE))


def melt_depth(dev, T_peak, T_thr=None):
    """Melted thickness fraction per column from the peak-temperature map (continuous in the drive)."""
    T_thr = dev.p.Tm if T_thr is None else T_thr
    zc = dev.zc[dev.jp0:dev.jp1]
    zf0, zf1 = dev.ze[dev.jp0], dev.ze[dev.jp1]
    zz = np.concatenate([[zf0], zc, [zf1]])
    zs = np.linspace(zf0, zf1, 601)
    return np.array([(np.interp(zs, zz, np.concatenate([[Tz[0]], Tz, [Tz[-1]]])) > T_thr).mean()
                     for Tz in T_peak])


def base_params(geom=None, **over):
    """Nominal-material GSST device (closed_loop.NOMINAL) on the first test chain's electrics, with the
    geometry overridden by geom (keys of gen_dataset_v2's device dict, e.g. W, t_pcm, t_box)."""
    import closed_loop as CL
    import gen_dataset_v2 as G
    _, dd = CL.test_devices(1)[0]
    d = dict(dd, **CL.NOMINAL)
    d.update(geom or {})
    p = G.device_params(d)
    for k, v in over.items():
        setattr(p, k, v)
    return p


def melt_threshold(dev, i, width, rise=20e-9):
    """Linear estimate of heater i's power (W/m) that brings the film peak to Tm at the end of a
    rectangular pulse of `width`, others off."""
    P_probe = 0.05 * 1.5e5 * (dev.p.w_heater / 200e-6) + 1e2
    pulses = [None] * dev.n_pix
    pulses[i] = Pulse.trapezoid(0.0, rise, width, rise, P_probe)
    r = dev.simulate(pulses, width + rise, X0=[np.ones((dev.nxp, dev.nzp))], optics=False, dt_max=50e-9)
    S_ = (r["T_pcm_max"][:, 0] - dev.p.T0) / P_probe
    return (dev.p.Tm - dev.p.T0) / S_.max()


def bisect_threshold(dev, amps_rel, width, t_on=0.1e-6, rise=20e-9, lo=None, hi=None, tol=0.003):
    """Scale s (W/m) such that pulses s * amps_rel just melt the film (max melt depth > 0).

    The bracket starts around the linear estimate of the first driven heater (overdriven writes are slow)."""
    if lo is None or hi is None:
        est = melt_threshold(dev, int(np.argmax(np.asarray(amps_rel) > 0)), width, rise)
        lo, hi = 0.7 * est, 1.15 * est

    def melts(s):
        pul = [Pulse.trapezoid(t_on, rise, width, rise, s * a) if a > 0 else None for a in amps_rel]
        r = dev.simulate(pul, t_on + width + 1e-6, X0=[np.ones((dev.nxp, dev.nzp))], optics=False)
        return r["T_peak"][0].max() > dev.p.Tm
    while not melts(hi):
        lo, hi = hi, 1.3 * hi
    while melts(lo):
        lo, hi = 0.75 * lo, lo
    while hi / lo - 1 > tol:
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if melts(mid) else (mid, hi)
    return hi


def _write(dev, amps, delays, width, t_on=0.1e-6, rise=20e-9, seed=0):
    """Melt-depth profile of one write from a crystalline film: heater k gets amps[k] W/m from
    t_on + delays[k] for `width`."""
    pul = [Pulse.trapezoid(t_on + d, rise, width, rise, a) if a > 0 else None for a, d in zip(amps, delays)]
    t_end = t_on + max(delays) + width + max(1e-6, 0.5 * width)
    r = dev.simulate(pul, t_end, X0=[np.ones((dev.nxp, dev.nzp))], seed=seed, optics=False)
    return melt_depth(dev, r["T_peak"][0])


def _regime(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    W, gap, t_pcm, width, K, n_pts, seed = args
    t0 = time.time()
    p = base_params(dict(W=W, t_pcm=t_pcm, t_box=2e-6), tcr=0.0, r_series=0.0)
    dev = FilmArrayDevice(p, K, gap, melt_only=True)
    one = [0.0] * K
    one[K // 2] = 1.0
    P1 = bisect_threshold(dev, one, width, tol=0.01)
    Pall = bisect_threshold(dev, [1.0] * K, width, tol=0.01)
    rng = np.random.default_rng(seed)
    pts = []
    for _ in range(n_pts):
        a = P1 * rng.uniform(0.95, 1.35, K)
        d = rng.uniform(0.0, width, K)
        base = _write(dev, a, d, width)
        cols = []
        for k in range(K):                      # amplitude: +-2 % of P1, central difference
            h = 0.02 * P1
            ap, am = a.copy(), a.copy()
            ap[k] += h
            am[k] -= h
            # derivative scaled to the sampled amplitude range (0.4 P1), like the delays to their range
            cols.append((_write(dev, ap, d, width) - _write(dev, am, d, width)) / (2 * h) * (0.4 * P1))
        for k in range(K):                      # delay: +-5 % of the width, scaled to the full range
            h = 0.05 * width
            dp, dm = d.copy(), d.copy()
            dp[k] += h
            dm[k] = max(0.0, dm[k] - h)
            cols.append((_write(dev, a, dp, width) - _write(dev, a, dm, width)) / (dp[k] - dm[k]) * width)
        J = np.array(cols).T * np.sqrt(dev.dx_p / dev.dx_p.mean())[:, None]   # rows: columns of the film
        sv_a = np.linalg.svd(J[:, :K], compute_uv=False)
        sv_all = np.linalg.svd(J, compute_uv=False)
        pts.append(dict(amps_rel=(a / P1).tolist(), delays_rel=(d / width).tolist(),
                        melt_cols=int((base > 0).sum()), n_regions=int(((base[1:] > 0) & (base[:-1] == 0)).sum()
                                                                     + (base[0] > 0)),
                        gap_melted=bool(np.any(base[_gap_cols(dev)] > 0)),
                        sv_amp=sv_a.tolist(), sv_all=sv_all.tolist()))
    return dict(W=W, gap=gap, t_pcm=t_pcm, width=width, K=K, P1=P1, P_all_rel=Pall / P1,
                points=pts, wall=time.time() - t0)


def _dof(args):
    """Local dimension of the written melt-depth profile, with a numerical noise floor.

    Central secants of the melt-depth profile in each heater's amplitude (+-da of P1) and delay
    (+-dd of the width), each scaled to its sampled range. The null column shifts every pulse by the
    same +-dd: physically the pattern is unchanged, so its size is the numerical noise of a delay
    column (adaptive time steps)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    W, gap, t_pcm, width, K, n_pts, seed, da, dd = args
    t0 = time.time()
    p = base_params(dict(W=W, t_pcm=t_pcm, t_box=2e-6), tcr=0.0, r_series=0.0)
    dev = FilmArrayDevice(p, K, gap, melt_only=True)
    P1 = melt_threshold(dev, K // 2, width) * 1.03      # linear estimate (bisected: ~3 % higher)
    rng = np.random.default_rng(seed)
    wcol = np.sqrt(dev.dx_p / dev.dx_p.mean())
    pts = []
    for _ in range(n_pts):
        a = P1 * rng.uniform(1.0, 1.35, K)
        d = rng.uniform(dd, 1.0 - dd, K) * width
        base = _write(dev, a, d, width)
        cols = []
        for k in range(K):
            h = da * P1
            ap, am = a.copy(), a.copy()
            ap[k] += h
            am[k] -= h
            cols.append((_write(dev, ap, d, width) - _write(dev, am, d, width)) / (2 * h) * (0.35 * P1))
        for k in range(K):
            h = dd * width
            dp, dm = d.copy(), d.copy()
            dp[k] += h
            dm[k] -= h
            cols.append((_write(dev, a, dp, width) - _write(dev, a, dm, width)) / (2 * h) * width)
        h = dd * width
        null = (_write(dev, a, d + h, width) - _write(dev, a, d - h, width)) / (2 * h) * width
        J = np.array(cols).T * wcol[:, None]
        nn = float(np.linalg.norm(null * wcol))
        pts.append(dict(amps_rel=(a / P1).tolist(), delays_rel=(d / width).tolist(),
                        melt_cols=int((base > 0).sum()), mean_depth=float(base.mean()),
                        col_norms=np.linalg.norm(J, axis=0).tolist(), null_norm=nn,
                        sv_amp=np.linalg.svd(J[:, :K], compute_uv=False).tolist(),
                        sv_all=np.linalg.svd(J, compute_uv=False).tolist()))
    return dict(W=W, gap=gap, t_pcm=t_pcm, width=width, K=K, P1=P1, da=da, dd=dd, points=pts,
                wall=time.time() - t0)


def dof(workers, tag):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = [(1.5e-6, 1.5e-6, t, w, 4, 2, 2, 0.04, 0.15)
            for t, w in ((220e-9, 0.2e-6), (60e-9, 1e-6), (60e-9, 5e-6), (220e-9, 5e-6))]
    out = []
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_dof, j) for j in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            out.append(r)
            msg = []
            for q in r["points"]:
                sa, sl, nn = np.asarray(q["sv_amp"]), np.asarray(q["sv_all"]), q["null_norm"]
                thr = max(0.05 * sl[0], 3 * nn)
                msg.append(f"[amp {int((sa > thr).sum())} / all {int((sl > thr).sum())}; sv/sv0 "
                           + " ".join(f"{v / sl[0]:.3f}" for v in sl) + f"; noise/sv0 {nn / sl[0]:.3f}; "
                           + "delay-col/amp-col " + f"{np.mean(q['col_norms'][4:]) / np.mean(q['col_norms'][:4]):.2f}]")
            print(f"t {r['t_pcm']*1e9:.0f} nm width {r['width']*1e6:4.1f} us gap {r['gap']*1e6:.1f}: "
                  + " ".join(msg) + f" ({r['wall']:.0f}s)", flush=True)
    path = os.path.join(HERE, "results", f"film_dof{tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("->", path)


def _gap_cols(dev):
    a_h = 0.5 * dev.p.w_heater
    d = np.abs(dev.x_p[:, None] - dev.centres[None, :]).min(1)
    inner = (dev.x_p > dev.centres[0]) & (dev.x_p < dev.centres[-1])
    return np.where(inner & (d > a_h))[0]


def regime(workers):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(W, gap, t, width, 4, 3, 1)
            for W in (1.5e-6,) for gap in (0.5e-6, 1.5e-6) for t in (60e-9, 220e-9)
            for width in (0.2e-6, 1e-6, 5e-6, 20e-6)]
    out = []
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_regime, j) for j in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            out.append(r)
            def rank(sv, f=0.05):
                sv = np.asarray(sv)
                return int((sv > f * sv[0]).sum()) if sv[0] > 0 else 0
            ra = [rank(q["sv_amp"]) for q in r["points"]]
            rl = [rank(q["sv_all"]) for q in r["points"]]
            print(f"W {r['W']*1e6:.1f} gap {r['gap']*1e6:.1f} t {r['t_pcm']*1e9:.0f} nm width {r['width']*1e6:5.1f} us: "
                  f"P1 {r['P1']:.0f} W/m, all-together {r['P_all_rel']:.3f}x, regions {[q['n_regions'] for q in r['points']]}, "
                  f"gap melted {[q['gap_melted'] for q in r['points']]}, rank amp {ra} / amp+delay {rl} "
                  f"({r['wall']:.0f}s)", flush=True)
    path = os.path.join(HERE, "results", "film_regime.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("->", path)


def smoke():
    t0 = time.time()
    p = base_params(dict(W=1.5e-6, t_pcm=220e-9, t_box=2e-6), tcr=0.0, r_series=0.0)
    dev = FilmArrayDevice(p, 2, 1.0e-6)
    print(f"grid {dev.nx} x {dev.nz}, film columns {dev.nxp} x {dev.nzp}, build {time.time() - t0:.1f}s", flush=True)
    for width in (200e-9, 1e-6):
        t1 = time.time()
        P_th = bisect_threshold(dev, [1.0, 0.0], width)
        P_both = bisect_threshold(dev, [1.0, 1.0], width)
        print(f"  both heaters together melt at {P_both / P_th:.3f} x the single threshold", flush=True)
        print(f"width {width * 1e6:.1f} us: single-heater threshold {P_th:.4g} W/m ({time.time() - t1:.1f}s)", flush=True)
        for m1, m2 in ((1.2, 0.0), (0.5 * (1 + P_both / P_th), 0.5 * (1 + P_both / P_th)), (1.2, 1.2), (1.2, 0.8)):
            pul = [Pulse.trapezoid(0.1e-6, 20e-9, width, 20e-9, m * P_th) if m > 0 else None for m in (m1, m2)]
            t1 = time.time()
            out = run_film(dev, pul, width + 2e-6)
            a = dev.amorphous_depth(out["X"])
            md = melt_depth(dev, out["T_peak"])
            xs = dev.x_p * 1e6
            amor = xs[a > 0.5]
            span = f"{amor.min():.2f}..{amor.max():.2f} um" if len(amor) else "none"
            prof = " ".join(f"{v:.2f}" for v in md[::12])
            print(f"  m=({m1:.3f},{m2:.3f}): amorphous(>50% depth) {span}, mean depth {a.mean():.3f}, "
                  f"max melt depth {md.max():.2f}, settled {out['settled']}, {time.time() - t1:.1f}s\n     melt depth every 12 cols: {prof}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "regime", "dof"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if args.cmd == "regime":
        regime(args.workers)
    elif args.cmd == "dof":
        dof(args.workers, args.tag)
    if args.cmd == "smoke":
        smoke()
