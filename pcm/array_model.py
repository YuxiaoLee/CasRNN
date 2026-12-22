"""Learned model of a row of strip pixels fired together (gen_array.py data): the final state of every pixel.

Inputs
  per pixel  fired, amplitude A (nominal-onset units, 0 if idle), the linear effective drive
             u_i = sum_j K_ij A_j over the fired pixels (K = S / diag(S), S from the nominal-material coupling
             of the known geometry: the nominal_S command), and the initial mean X
  per row    the known geometry and electrics (train_v2.KNOWN + ELEC, log where log-sampled) and log gap,
             z-scored on the training devices; a latent material code z (dimension --dz)
As in train_latent.py, z comes from an encoder of the 17 hidden material parameters during training (a
conditional VAE with privileged information, KL weight --beta); at test the parameters are not used: z = 0
is a typical device and the codes of training devices are candidates for Bayesian reweighting.
Network: a token per pixel (MLP of its inputs, plus a learned position) and the row embedding added to each;
a transformer encoder over the N tokens; a head gives each pixel's final map (2 NS x NU, sigmoid). Loss on
fired pixels: MSE on the map + MSE on its mean. --no_u drops the physics feature u (does the network add
anything beyond linear superposition?).
--phys (hybrid) adds the physics prediction as a pixel input: the device's isolated switching curve (X vs
isolated drive, piecewise linear through its X = 0.95 / 0.5 / 0.05 thresholds, phys_x) at the pixel's
isolated-equivalent drive u_i x S_ii / S_iso (idle pixels: their X0), and the three thresholds as row inputs.
In a planner the candidates bring their own curves (array_plan.py).

Usage:
  taskset -c 0-7,12-31 python -u array_model.py nominal_S --split val [--workers 24]
  taskset -c 0-7,12-31 python -u array_model.py train [--dz 4 --beta 1e-3 --steps 30000 --no_u --phys --seed 0]
  (--smoke: train on 80 % of the val devices and evaluate on the rest)
Results: results/runs_array.jsonl; checkpoints/array_dz<dz>_b<beta>_s<seed>[_nou][_phys].pt.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn

import closed_loop as CL
import gen_array as GA
import gen_dataset_v2 as G
import train_v2 as V
from pcm_array import ArrayDevice, response_matrix
from pcm_sim import Device

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoints")
KNOWN = V.known_names(True)
EVAL_BS = 256


# ----------------------------------------------------------------------------- nominal coupling
def _snom(args):
    chain, dd, gap = args
    nom = dict(dd, **CL.NOMINAL)
    onset_nom = G.Onset(Device(G.device_params(nom)))(GA.WIDTH)
    P = 0.3 * onset_nom
    S = response_matrix(ArrayDevice(G.device_params(nom), GA.N_PIX, gap), GA.WIDTH, P, CL.T_ON, CL.RISE)
    S1 = response_matrix(ArrayDevice(G.device_params(nom), 1, gap), GA.WIDTH, P, CL.T_ON, CL.RISE)[0, 0]
    return chain, S, S1


def nominal_S(split, workers):
    """The coupling matrix a controller can compute: true geometry, nominal material."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    z = np.load(os.path.join(GA.OUT, f"array_{split}.npz"))
    names = [str(s) for s in z["dev_names"]]
    jobs = [(int(c), dict(zip(names, map(float, d))), float(g)) for c, d, g in zip(z["chain"], z["dev"], z["gap"])]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_snom, jobs))
    path = os.path.join(GA.OUT, f"S_nom_{split}.npz")
    np.savez(path, chain=np.array([r[0] for r in res]), S_nom=np.stack([r[1] for r in res]),
             S_iso_nom=np.array([r[2] for r in res]))
    S_true = z["S"]
    K = lambda S: S / np.diagonal(S, axis1=1, axis2=2)[:, :, None]
    err = np.abs(K(np.stack([r[1] for r in res])) - K(S_true))
    print(f"wrote {path}; |K_nominal - K_true| max {err.max():.4f}, mean off-diagonal {err.sum() / (err.size - err.shape[0] * err.shape[1]):.5f}")


def phys_x(th, a):
    """Mean X of an isolated pixel at drives a (G,) for curves th (C, 3) of thresholds at X = 0.95 / 0.5 / 0.05
    (nominal-onset units) -> (C, G): piecewise linear through them, continued with the end slopes to 1 and 0."""
    r95, r50, r05 = th[:, :1], th[:, 1:2], th[:, 2:3]
    a = np.asarray(a, dtype=float)[None, :]
    lo_seg = 0.95 - 0.45 * (a - r95) / np.maximum(r50 - r95, 1e-3)
    hi_seg = 0.5 - 0.45 * (a - r50) / np.maximum(r05 - r50, 1e-3)
    return np.clip(np.where(a <= r50, lo_seg, hi_seg), 0.0, 1.0)


# ----------------------------------------------------------------------------- data
class ArrayData:
    def __init__(self, split, dev="cuda", phys=False):
        z = np.load(os.path.join(GA.OUT, f"array_{split}.npz"))
        sn = np.load(os.path.join(GA.OUT, f"S_nom_{split}.npz"))
        assert np.array_equal(sn["chain"], z["chain"])
        names = [str(s) for s in z["dev_names"]]
        self.names = names
        D, E, N = z["fired"].shape
        self.D, self.E, self.N = D, E, N
        p = z["dev"].astype(np.float64)
        tp = lambda n: np.log(p[:, names.index(n)]) if n in V.LOG_PARAMS else p[:, names.index(n)]
        self.row_raw = np.stack([tp(n) for n in KNOWN] + [np.log(z["gap"])], -1)
        self.hid_raw = np.stack([tp(n) for n in names if n not in KNOWN], -1)
        K = sn["S_nom"] / np.diagonal(sn["S_nom"], axis1=1, axis2=2)[:, :, None]
        fired, A = z["fired"], z["A"]
        Af = A * fired
        u = np.einsum("dij,dej->dei", K, Af)
        self.pix = np.stack([fired.astype(np.float64), A, u, z["X0_mean"]], -1).astype(np.float32)   # D,E,N,4
        if phys:                      # + the physics prediction (D,E,N,5) and the curve thresholds in the row
            th = z["r_iso"] * (z["onset_true"] / z["onset_nom"])[:, None]
            sink = sn["S_iso_nom"][:, None] / np.diagonal(sn["S_nom"], axis1=1, axis2=2)
            a = u / sink[:, None, :]
            ph = np.stack([phys_x(th[d:d + 1], a[d].ravel())[0].reshape(E, N) for d in range(D)])
            ph = np.where(fired, ph, z["X0_mean"])
            self.pix = np.concatenate([self.pix, ph[..., None].astype(np.float32)], -1)
            self.row_raw = np.concatenate([self.row_raw, th], -1)
        self.phys = phys
        self.fired = fired
        self.Xf_map = z["Xf_map"].astype(np.float32).reshape(D, E, N, -1)
        self.Xf_mean = z["Xf_mean"].astype(np.float32)
        self.chain = z["chain"]
        self.device = dev

    def finalize(self, train_dev, ref=None):
        src = self if ref is None else ref
        ti = train_dev if ref is None else np.arange(ref.D)
        self.stats = {}
        for k in ("row", "hid"):
            raw = getattr(src, k + "_raw")[ti]
            mu, sd = raw.mean(0), raw.std(0) + 1e-9
            self.stats[k] = (mu, sd)
            setattr(self, k, ((getattr(self, k + "_raw") - mu) / sd).astype(np.float32))
        g = lambda a: torch.tensor(np.asarray(a), device=self.device)
        self.g_row, self.g_hid, self.g_pix = g(self.row), g(self.hid), g(self.pix)
        self.g_fired, self.g_map, self.g_mean = g(self.fired), g(self.Xf_map), g(self.Xf_mean)

    def batch(self, d, e, no_u=False):
        pix = self.g_pix[d, e]
        if no_u:
            pix = torch.cat([pix[..., :2], torch.zeros_like(pix[..., 2:3]), pix[..., 3:]], -1)
        return pix, self.g_row[d], self.g_hid[d]


# ----------------------------------------------------------------------------- model
class ArrayNet(nn.Module):
    def __init__(self, n_pix_in, n_row, n_hid, dz, n_out, N, d=128, layers=4, heads=4):
        super().__init__()
        self.dz, self.n_out = dz, n_out
        self.enc = nn.Sequential(nn.Linear(n_hid, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(),
                                 nn.Linear(128, 2 * dz))
        self.tok = nn.Sequential(nn.Linear(n_pix_in + 1, d), nn.GELU(), nn.Linear(d, d))
        self.row = nn.Sequential(nn.Linear(n_row + dz, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.zeros(N, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, n_out))

    def encode(self, hid):
        mu, lv = self.enc(hid).chunk(2, -1)
        return mu, lv.clamp(-10.0, 4.0)

    def forward(self, pix, row, z):
        """pix (B, N, 4), row (B, n_row), z (B, dz) -> final maps (B, N, n_out) in [0, 1]."""
        x = torch.cat([pix, (pix[..., 0] * pix[..., 1]).unsqueeze(-1)], -1)
        h = self.tok(x) + self.pos + self.row(torch.cat([row, z], -1)).unsqueeze(1)
        return torch.sigmoid(self.head(self.tf(h)))


def kl(mu, lv):
    return 0.5 * (mu ** 2 + lv.exp() - 1.0 - lv)


def ck_name(dz, beta, seed, no_u=False, tag="", phys=False):
    return (f"array_dz{dz}_b{beta:g}_s{seed}" + ("_nou" if no_u else "") + ("_phys" if phys else "")
            + (f"_{tag}" if tag else ""))


def save(model, D, path, no_u):
    torch.save(dict(state=model.state_dict(), stats={k: (v[0].tolist(), v[1].tolist()) for k, v in D.stats.items()},
                    dims=(D.pix.shape[-1], D.row.shape[-1], D.hid.shape[-1], model.dz, model.n_out, D.N),
                    no_u=no_u, phys=D.phys), path)


def load(path, device="cuda"):
    """(model, stats, no_u); stats[k] = (mean, sd) of the row and hidden inputs on the training devices;
    model.phys says whether it takes the physics prediction (--phys)."""
    ck = torch.load(path, map_location=device)
    m = ArrayNet(*ck["dims"]).to(device)
    m.load_state_dict(ck["state"])
    m.phys = ck.get("phys", False)
    stats = {k: (np.array(v[0]), np.array(v[1])) for k, v in ck["stats"].items()}
    return m.eval(), stats, ck["no_u"]


def row_features(dd, gap):
    """Raw (unnormalized) row inputs of a device dict and gap, in the order ArrayData uses."""
    tp = lambda n: np.log(dd[n]) if n in V.LOG_PARAMS else dd[n]
    return np.array([tp(n) for n in KNOWN] + [np.log(gap)])


@torch.no_grad()
def evaluate(model, D, devs, no_u, mode):
    """Mean |error| of the final mean X over fired pixels; mode 'post' (z from the true material, an
    upper bound) or 'zero' (z = 0, a typical device)."""
    model.eval()
    d_all = np.repeat(devs, D.E)
    e_all = np.tile(np.arange(D.E), len(devs))
    pred, true, fired = [], [], []
    for i in range(0, len(d_all), EVAL_BS):
        d = torch.tensor(d_all[i:i + EVAL_BS], device=D.device)
        e = torch.tensor(e_all[i:i + EVAL_BS], device=D.device)
        pix, row, hid = D.batch(d, e, no_u)
        mu, _ = model.encode(hid)
        o = model(pix, row, mu if mode == "post" else torch.zeros_like(mu))
        pred.append(o.mean(-1).cpu().numpy())
        true.append(D.g_mean[d, e].cpu().numpy())
        fired.append(D.g_fired[d, e].cpu().numpy())
    model.train()
    p, t, f = (np.concatenate(a) for a in (pred, true, fired))
    err = np.abs(p - t)[f]
    mid = (t[f] > 0.05) & (t[f] < 0.95)
    return dict(mae=float(err.mean()), within_0p1=float((err <= 0.1).mean()), mae_mid=float(err[mid].mean()),
                n=int(f.sum()), n_mid=int(mid.sum()))


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.smoke:
        D = ArrayData("val", phys=args.phys)
        perm = np.random.default_rng(0).permutation(D.D)
        tr, va = perm[: int(0.8 * D.D)], perm[int(0.8 * D.D):]
        D.finalize(tr)
        Dv, vdev = D, va
    else:
        D = ArrayData("train", phys=args.phys)
        tr = np.arange(D.D)
        D.finalize(tr)
        Dv = ArrayData("val", phys=args.phys)
        Dv.finalize(None, ref=D)
        vdev = np.arange(Dv.D)
    model = ArrayNet(D.pix.shape[-1], D.row.shape[-1], D.hid.shape[-1], args.dz, D.Xf_map.shape[-1], D.N).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    name = ck_name(args.dz, args.beta, args.seed, args.no_u, "smoke" if args.smoke else args.tag, args.phys)
    os.makedirs(CKPT, exist_ok=True)
    best, t0 = 1e9, time.time()
    for step in range(1, args.steps + 1):
        d = torch.tensor(np.random.choice(tr, args.bs), device=D.device)
        e = torch.randint(0, D.E, (args.bs,), device=D.device)
        pix, row, hid = D.batch(d, e, args.no_u)
        mu, lv = model.encode(hid)
        zs = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        o = model(pix, row, zs)
        f = D.g_fired[d, e].float()
        m_map = ((o - D.g_map[d, e]) ** 2).mean(-1)
        m_mean = (o.mean(-1) - D.g_mean[d, e]) ** 2
        loss = ((m_map + m_mean) * f).sum() / f.sum() + args.beta * kl(mu, lv).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, Dv, vdev, args.no_u, "post")
            ev0 = evaluate(model, Dv, vdev, args.no_u, "zero")
            print(f"step {step:6d} loss {loss.item():.4f}  val |dX| post {ev['mae']:.4f} (mid {ev['mae_mid']:.4f},"
                  f" <=0.1 {ev['within_0p1']:.3f})  z=0 {ev0['mae']:.4f} (mid {ev0['mae_mid']:.4f})"
                  f"  {(time.time()-t0)/60:.1f} min", flush=True)
            if ev["mae"] < best:
                best = ev["mae"]
                save(model, D, os.path.join(CKPT, name + ".pt"), args.no_u)
    model.load_state_dict(torch.load(os.path.join(CKPT, name + ".pt"))["state"])
    out = dict(name=name, args=vars(args), post=evaluate(model, Dv, vdev, args.no_u, "post"),
               zero=evaluate(model, Dv, vdev, args.no_u, "zero"))
    with open(os.path.join(HERE, "results", "runs_array.jsonl"), "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["nominal_S", "train"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--dz", type=int, default=4)
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_u", action="store_true")
    ap.add_argument("--phys", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "nominal_S":
        nominal_S(a.split, a.workers)
    else:
        train(a)
