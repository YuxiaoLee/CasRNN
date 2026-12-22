"""Isothermal check that the growth front of pcm_sim moves at u(T) (WORLD_CHECK.md, kinetics check)."""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import gen_array as GA, gen_dataset_v2 as G
from pcm_sim import Device
names, devs = GA.split_devices("test", 24)
dev = Device(G.device_params(dict(devs[5][1])))
p = dev.p
xc = np.cumsum(dev.dx_p) - dev.dx_p / 2; zc = np.cumsum(dev.dz_p) - dev.dz_p / 2
Tiso = 800.0; u = float(dev.growth_speed(np.array([Tiso]))[0])
T = np.full((dev.nxp, dev.nzp), Tiso); nuc0 = np.zeros_like(T)
def run(X, amount, t_pred):
    a0 = amount(X); dt = t_pred / 400; t = 0.0; out = {}
    while t < 4 * t_pred:
        X, _ = dev._kinetics(X, T, dt, nuc0); t += dt
        f = amount(X) / a0
        for q in (0.5, 0.1, 0.01):
            if f <= q and q not in out: out[q] = t / t_pred
    return out
x0, w = xc[len(xc)//3], 1.0e-6
X = np.where(((xc >= x0) & (xc < x0 + w))[:, None], 0.0, 1.0) * np.ones_like(T)
lat = lambda X: ((1 - X) * dev.dx_p[:, None] * dev.dz_p[None, :]).sum()
w_eff = lat(X) / p.t_pcm
print("lateral  remaining 50/10/1 % at t/t_close =", {k: round(v, 2) for k, v in run(X, lat, w_eff / (2 * u)).items()}, "(ideal 0.5/0.9/0.99)")
h = 0.5 * p.t_pcm
X2 = np.where((zc >= p.t_pcm - h)[None, :], 0.0, 1.0) * np.ones_like(T)
print("vertical remaining 50/10/1 % at t/t_close =", {k: round(v, 2) for k, v in run(X2, lat, h / u).items()}, "(ideal 0.5/0.9/0.99)")
