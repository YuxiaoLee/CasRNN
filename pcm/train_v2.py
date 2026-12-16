"""Sequence models on dataset v2 (gen_dataset_v2.py): the three tasks proposed in reports/.

Tasks (--task)
  design   Surrogate for pulse and device design. Known: every device and material parameter, the
           initial phase map, the whole drive. Predicts the final phase map, peak-temperature and
           time-above-Tm maps, final scalars (X mean, melted and amorphous fractions, peak GSST and
           heater temperatures), an overdrive-risk flag, and the traces (auxiliary).
  early    Early decision from in-pulse signals. Known: the device design (geometry, sheet
           resistance), the initial phase map, the planned drive, reflectance before the pulse.
           Hidden: the material parameters. Observed: the --obs channels up to a fraction f of the
           drive span (f random in training). Predicts the final map (anchored head), the final
           scalars with an uncertainty, the risk and the traces (the part after the observation
           point is the forecast). Scored at f = 0, 0.25, 0.5, 0.75, 1.
  observe  Observability: as early, but the whole 50 us window is observed. Also predicts the hidden
           initial and final maps and the hidden material parameters (inversion). Compare --obs sets.

Observation channels (--obs, comma separated): I (heater current), R1550 (1550 nm reflectance),
Rband (reflectance averaged over the 0.6-1.7 um camera band).
--known_elec moves the heater TCR and the series resistance from the hidden to the known inputs of
early and observe: both are measurable electrically before any switching pulse (RESULTS_v2.md, Section 8:
without them the plan-only model's error follows the TCR). Checkpoints get the suffix _elec.
Map heads (--head, design task): anchored (default; X_f = (1-m)(X0 + (1-X0) c) + m r with per-cell
melt m, crystallization c and regrowth r, so an untouched cell keeps X0 exactly) or free (logits
around X0 as in v1).

Usage: taskset -c 0-7,12-31 python -u train_v2.py --task design [--ood width] [--steps 20000]
Results are appended to results/runs_v2.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "v2", "pcm_switch_v2.npz")
RESULTS = os.path.join(HERE, "results")
T0, RISK_T = 297.15, 1300.0
KNOWN = ["W", "L_heater", "t_box", "t_si", "t_ox", "t_pcm", "t_alox", "t_sin", "pcm_frac", "R_sheet"]
ELEC = ["tcr", "r_series"]      # heater TCR and series resistance: measurable on the bench, no switching needed


def known_names(elec=False):
    return KNOWN + (ELEC if elec else [])


def ck_suffix(elec=False):
    return "_elec" if elec else ""
LOG_PARAMS = {"W", "L_heater", "t_pcm", "k_liq", "G_tbc_pcm", "tau_nose", "tau_low", "u_max"}
TRACE_NAMES = ["T_heater", "T_heater_max", "T_pcm_max", "X_mean", "liq_frac", "R_1550", "R_band", "I_norm",
               "P_diss_norm"]
FIN_NAMES = ["Xf_mean", "melt_frac", "amorph_frac", "T_pcm_peak", "T_heater_peak"]
OBS_CH = {"I": "I_norm", "R1550": "R_1550", "Rband": "R_band"}
F_EVAL = (0.0, 0.25, 0.5, 0.75, 1.0)


# ----------------------------------------------------------------------------- data
class V2Data:
    def __init__(self, path, dev="cuda", known=None):
        known = KNOWN if known is None else known
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        ch, names = meta["channels"], meta["dev_names"]
        self.meta, self.dev_names, self.T, self.dt = meta, names, int(meta["nt"]), float(meta["dt"])
        tr = d["trace"].astype(np.float32)
        p = d["dev"].astype(np.float64)
        col = lambda n: tr[:, :, ch.index(n)]
        P = lambda n: p[:, names.index(n)]
        Vmax = col("V").max(1).clip(1e-6)
        Pmax = col("P_nom").max(1).clip(1e-6)
        R0 = P("R_sheet") * P("L_heater") / P("W")
        tn = lambda x: (x - T0) / 1000.0
        self.drive = np.stack([col("V") / Vmax[:, None], col("P_nom") / Pmax[:, None]], -1)
        I_norm = col("I") * (R0 / Vmax)[:, None]
        self.trace = np.stack([tn(col("T_heater")), tn(col("T_heater_max")), tn(col("T_pcm_max")), col("X_mean"),
                               col("liq_frac"), col("R_1550"), col("R_band"), I_norm,
                               col("P_diss") / Pmax[:, None]], -1).astype(np.float32)
        # static parameters: log where log-sampled, z-scored later on the training split
        tp = np.stack([np.log(P(n)) if n in LOG_PARAMS else P(n) for n in names], -1)
        self.params_raw = p
        self.known_cols = [names.index(n) for n in known]
        self.hidden_cols = [i for i, n in enumerate(names) if n not in known]
        self.tparams = tp
        self.extra = np.stack([np.log(Vmax), np.log(Pmax), d["R0"], d["R0_band"]], -1)
        self.X0 = d["X0"].reshape(len(tr), -1).astype(np.float32)
        self.Xf = d["Xf"].reshape(len(tr), -1).astype(np.float32)
        self.Tpeak = tn(d["Tpeak"].reshape(len(tr), -1)).astype(np.float32)
        self.tabove = np.log1p(d["tabove"].reshape(len(tr), -1) / 1e-6).astype(np.float32)   # log(1 + t/us)
        self.fin = np.stack([d["Xf_mean"], d["melt_frac"], d["amorph_frac"], tn(d["T_pcm_peak"]),
                             tn(d["T_heater_peak"])], -1).astype(np.float32)
        self.risk = (np.maximum(d["T_pcm_peak"], d["T_heater_peak"]) > RISK_T).astype(np.float32)
        pul = d["pulses"]
        on = pul[:, :, 4] > 0
        t_s = np.where(on, pul[:, :, 0], np.inf).min(1)
        t_e = np.where(on, pul[:, :, 0] + pul[:, :, 1] + pul[:, :, 2] + pul[:, :, 3], -np.inf).max(1)
        self.t_s, self.t_e = t_s, t_e
        self.chain, self.family, self.init = d["chain"], d["family"], d["init"]
        self.X0_mean = d["X0_mean"]
        self.resp = d["resp"] if "resp" in d else None
        self.P_nom = col("P_nom")
        n = len(tr)
        split = self.chain % 10
        self.idx = dict(train=np.nonzero(split < 8)[0], val=np.nonzero(split == 8)[0], test=np.nonzero(split == 9)[0])
        self.n, self.device = n, dev

    def finalize(self, train_idx, ref=None):
        """z-score parameters and extras on the training split, then move everything to the GPU.
        ref: another V2Data whose training split sets the statistics instead (a model trained on a
        supplemented dataset then sees the inputs closed_loop.Plans builds from dataset v2)."""
        src, ti = (self, train_idx) if ref is None else (ref, ref.idx["train"])
        mu, sd = src.tparams[ti].mean(0), src.tparams[ti].std(0) + 1e-9
        self.params = ((self.tparams - mu) / sd).astype(np.float32)
        mu, sd = src.extra[ti].mean(0), src.extra[ti].std(0) + 1e-9
        self.extra_n = ((self.extra - mu) / sd).astype(np.float32)
        g = lambda a: torch.tensor(np.asarray(a), device=self.device)
        for k in ("drive", "trace", "params", "extra_n", "X0", "Xf", "Tpeak", "tabove", "fin", "risk"):
            setattr(self, "g_" + k, g(getattr(self, k)))
        self.g_ts, self.g_te = g(self.t_s.astype(np.float32)), g(self.t_e.astype(np.float32))


DEVICE_SPLITS = ("width", "kinetics", "box")
X0_KNOWN = ("design", "early")   # observe infers the initial map


def ood_masks(D, kind):
    p = lambda n: D.params_raw[:, D.dev_names.index(n)]
    if kind == "width":
        return p("W") < 60e-6, p("W") >= 100e-6
    if kind == "kinetics":
        return p("u_max") < 0.01, p("u_max") >= 0.03
    if kind == "box":
        return p("t_box") < 2.2e-6, p("t_box") >= 2.6e-6
    if kind == "family":          # bursts of short pulses never seen in training
        burst = D.family == D.meta["families"].index("burst")
        return ~burst, burst
    if kind == "init":            # smooth random initial fields never seen in training
        field = D.init == D.meta["init_kinds"].index("field")
        return ~field, field
    raise ValueError(kind)


def linear_baseline(D, idx):
    """Green's-function baseline (reports/): the device's linear step response (from the generator)
    convolved with the drive; power droop from the TCR and series resistance by explicit iteration.
    No latent heat, no phase-dependent properties. Returns the peak GSST and heater temperatures (K)."""
    p = lambda n: D.params_raw[idx, D.dev_names.index(n)]
    S = D.resp[idx]                                             # (n, 400, 2): K per W/m
    S = np.concatenate([S, np.repeat(S[:, -1:], D.T - S.shape[1], 1)], 1)
    dS = np.diff(np.concatenate([np.zeros_like(S[:, :1]), S], 1), axis=1)   # step -> pulse response
    tcr, s = p("tcr"), p("r_series")
    P_nom = D.P_nom[idx].astype(np.float64)
    n, T = P_nom.shape
    dT = np.zeros((n, T, 2))
    P = np.zeros((n, T))
    for k in range(T):
        rho = 1 + tcr * (dT[:, k - 1, 1] if k else 0.0)
        P[:, k] = P_nom[:, k] * rho * (1 + s) ** 2 / (rho + s) ** 2
        dT[:, k:, :] += P[:, k, None, None] * dS[:, : T - k, :]
    return T0 + dT[:, :, 0].max(1), T0 + dT[:, :, 1].max(1)


def baseline_metrics(D, idx, prefix="lin_"):
    Tp, Th = linear_baseline(D, idx)
    Tm = D.params_raw[idx, D.dev_names.index("Tm")]
    melted = D.fin[idx, 1] > 0
    return {f"{prefix}mae_T_pcm_peak": float(np.abs(Tp - (D.fin[idx, 3] * 1000 + T0)).mean()),
            f"{prefix}mae_T_heater_peak": float(np.abs(Th - (D.fin[idx, 4] * 1000 + T0)).mean()),
            f"{prefix}auroc_melt": auroc(melted, Tp - Tm),
            f"{prefix}acc_melt": float(((Tp > Tm) == melted).mean()),
            f"{prefix}auroc_risk": auroc(D.risk[idx], np.maximum(Tp, Th))}


# ----------------------------------------------------------------------------- model
class GRUNet(nn.Module):
    def __init__(self, n_in, static_dim, x0_known, head, n_hidden_params=0, hidden=192, layers=2):
        super().__init__()
        self.s = nn.Sequential(nn.Linear(static_dim, 128), nn.GELU(), nn.Linear(128, 64))
        self.h0 = nn.Linear(64, layers * hidden)
        self.inp = nn.Linear(n_in + 64, hidden)
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True)
        self.trace_head = nn.Sequential(nn.Linear(hidden + 64, hidden), nn.GELU(), nn.Linear(hidden, len(TRACE_NAMES)))
        self.x0_known, self.head_kind = x0_known, head
        n_map = 3 * 512 if (head == "anchored" and x0_known) else 512
        self.sizes = dict(Xf=n_map, Tpeak=512, tabove=512, X0=0 if x0_known else 512, fin_mu=len(FIN_NAMES),
                          fin_lv=len(FIN_NAMES), risk=1, hid=n_hidden_params)
        n_out = sum(self.sizes.values())
        self.fin = nn.Sequential(nn.Linear(hidden + 64 + (512 if x0_known else 0), 768), nn.GELU(),
                                 nn.Linear(768, 768), nn.GELU(), nn.Linear(768, n_out))
        if head == "anchored" and x0_known:      # start from "nothing happens": m = c = r ~ 0
            with torch.no_grad():
                self.fin[-1].bias[:n_map] = -4.0
        self.layers, self.hidden = layers, hidden

    def forward(self, x, static, X0=None):
        e = self.s(static)
        h0 = torch.tanh(self.h0(e)).view(-1, self.layers, self.hidden).transpose(0, 1).contiguous()
        z = self.inp(torch.cat([x, e[:, None].expand(-1, x.shape[1], -1)], -1))
        hs, _ = self.gru(z, h0)
        out = dict(trace=self.trace_head(torch.cat([hs, e[:, None].expand(-1, x.shape[1], -1)], -1)))
        return self.finish(torch.cat([hs[:, -1], e] + ([X0] if self.x0_known else []), -1), X0, out)

    def finish(self, summ, X0, out):
        """The final outputs (maps, scalars, risk) from the summary vector; shared with train_latent.StaticNet."""
        o = torch.split(self.fin(summ), list(self.sizes.values()), -1)
        o = dict(zip(self.sizes, o))
        if self.x0_known and self.head_kind == "anchored":
            m, c, r = torch.sigmoid(o["Xf"]).chunk(3, -1)
            out["Xf"] = (1 - m) * (X0 + (1 - X0) * c) + m * r
        elif self.x0_known:
            out["Xf"] = torch.sigmoid(o["Xf"] + 4.0 * (X0 - 0.5))
        else:
            out["Xf"] = torch.sigmoid(o["Xf"])
            out["X0"] = torch.sigmoid(o["X0"])
        out["Tpeak"], out["tabove"] = o["Tpeak"], o["tabove"]
        out["fin_mu"], out["fin_lv"] = o["fin_mu"], o["fin_lv"].clamp(-12.0, 4.0)
        out["risk"], out["hid"] = o["risk"][:, 0], o["hid"]
        return out


# ----------------------------------------------------------------------------- batches
def obs_index(D, idx, f):
    """Number of observed steps: up to t_s + f (t_e - t_s); f may be a tensor per event."""
    t = D.g_ts[idx] + f * (D.g_te[idx] - D.g_ts[idx])
    return torch.clamp(torch.ceil(t / D.dt), 0, D.T).long()


def make_inputs(D, idx, args, f=None):
    drive = D.g_drive[idx]
    obs_cols = [TRACE_NAMES.index(OBS_CH[o]) for o in args.obs_list]
    parts = [drive]
    if obs_cols:
        obs = D.g_trace[idx][:, :, obs_cols]
        if args.task == "early":
            n_obs = obs_index(D, idx, f)
            mask = (torch.arange(D.T, device=drive.device)[None, :] < n_obs[:, None]).float()
        else:
            mask = torch.ones(drive.shape[:2], device=drive.device)
        parts += [obs * mask[..., None], mask[..., None]]
    x = torch.cat(parts, -1)
    if args.task in X0_KNOWN:
        X0 = D.g_X0[idx]
        pooled = F.avg_pool2d(X0.view(-1, 1, 32, 16), 4).flatten(1)      # 8 x 4 summary of the map
        params = D.g_params[idx] if args.task == "design" else D.g_params[idx][:, D.known_cols]
        static = torch.cat([params, pooled, D.g_extra_n[idx]], -1)       # extra: drive amplitude, R0
        return x, static, X0
    static = torch.cat([D.g_params[idx][:, D.known_cols], D.g_extra_n[idx]], -1)
    return x, static, None


def static_dim(D, args):
    n = len(D.dev_names) if args.task == "design" else len(D.known_cols)
    return n + (32 if args.task in X0_KNOWN else 0) + D.extra.shape[1]


def n_inputs(args):
    k = len(args.obs_list)
    return 2 + (k + 1 if k else 0)


def losses(D, idx, out, args):
    L = {}
    L["trace"] = F.smooth_l1_loss(out["trace"], D.g_trace[idx], beta=0.01)
    L["Xf"] = F.l1_loss(out["Xf"], D.g_Xf[idx])
    if args.task == "design":
        L["Tpeak"] = 0.5 * F.l1_loss(out["Tpeak"], D.g_Tpeak[idx])
        L["tabove"] = 0.2 * F.l1_loss(out["tabove"], D.g_tabove[idx])
    y = D.g_fin[idx]
    L["fin"] = 0.2 * (0.5 * (out["fin_lv"] + (y - out["fin_mu"]) ** 2 / out["fin_lv"].exp())).mean()
    L["risk"] = 0.2 * F.binary_cross_entropy_with_logits(out["risk"], D.g_risk[idx])
    if args.task == "observe":
        L["X0"] = F.l1_loss(out["X0"], D.g_X0[idx])
        L["hid"] = 0.2 * F.mse_loss(out["hid"], D.g_params[idx][:, D.hidden_cols])
    return L


# ----------------------------------------------------------------------------- metrics
def auroc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


@torch.no_grad()
def predict(model, D, idx, args, f=None, bs=512):
    model.eval()
    outs = []
    for i in range(0, len(idx), bs):
        b = torch.tensor(idx[i:i + bs], device=D.device)
        ff = None if f is None else torch.full((len(b),), float(f), device=D.device)
        x, s, X0 = make_inputs(D, b, args, ff)
        o = model(x, s, X0)
        outs.append({k: v.float().cpu().numpy() for k, v in o.items() if v.numel()})
    model.train()
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def metrics(D, idx, o, args, prefix=""):
    m = {}
    fin = D.fin[idx]
    for j, n in enumerate(FIN_NAMES):
        scale = 1000.0 if n.startswith("T_") else 1.0
        m[f"{prefix}mae_{n}"] = float(np.abs(o["fin_mu"][:, j] - fin[:, j]).mean() * scale)
        sd = np.exp(0.5 * o["fin_lv"][:, j])
        m[f"{prefix}cov90_{n}"] = float((np.abs(o["fin_mu"][:, j] - fin[:, j]) < 1.645 * sd).mean())
    m[f"{prefix}auroc_risk"] = auroc(D.risk[idx], o["risk"])
    m[f"{prefix}mae_Xf_map"] = float(np.abs(o["Xf"] - D.Xf[idx]).mean())
    sw = np.abs(D.fin[idx, 0] - D.X0_mean[idx]) > 0.02
    if sw.any():
        m[f"{prefix}mae_Xf_mean_switched"] = float(np.abs(o["fin_mu"][sw, 0] - fin[sw, 0]).mean())
    if args.task == "design":
        m[f"{prefix}mae_Tpeak_map_K"] = float(np.abs(o["Tpeak"] - D.Tpeak[idx]).mean() * 1000)
        for j, n in enumerate(TRACE_NAMES):
            scale = 1000.0 if n.startswith("T_") else 1.0
            m[f"{prefix}trace_{n}"] = float(np.abs(o["trace"][:, 1:, j] - D.trace[idx, 1:, j]).mean() * scale)
        unsw = ~sw
        if unsw.any():   # untouched events: does the map stay at X0?
            m[f"{prefix}mae_Xf_map_unchanged"] = float(np.abs(o["Xf"][unsw] - D.Xf[idx][unsw]).mean())
    if args.task == "observe":
        m[f"{prefix}mae_X0_map"] = float(np.abs(o["X0"] - D.X0[idx]).mean())
        m[f"{prefix}mae_X0_mean"] = float(np.abs(o["X0"].mean(1) - D.X0_mean[idx]).mean())
        hp = D.params[idx][:, D.hidden_cols]
        for j, c in enumerate(D.hidden_cols):
            r2 = 1 - ((o["hid"][:, j] - hp[:, j]) ** 2).mean() / (hp[:, j].var() + 1e-12)
            m[f"{prefix}r2_{D.dev_names[c]}"] = float(r2)
    return m


def future_metrics(D, idx, o, f, prefix):
    """Trace error on the steps after the observation point t_s + f (t_e - t_s)."""
    b = torch.tensor(idx, device=D.device)
    n = obs_index(D, b, torch.full((len(b),), float(f), device=D.device)).cpu().numpy()
    fut = np.arange(D.T)[None, :] >= np.maximum(n, 1)[:, None]
    fut[:, 0] = False
    m = {}
    for name in ("T_heater", "T_pcm_max", "X_mean", "R_1550"):
        j = TRACE_NAMES.index(name)
        scale = 1000.0 if name.startswith("T_") else 1.0
        m[f"{prefix}future_{name}"] = float(np.abs(o["trace"][:, :, j] - D.trace[idx][:, :, j])[fut].mean() * scale)
    return m


# ----------------------------------------------------------------------------- training
def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    D = V2Data(args.data, known=known_names(args.known_elec))
    tr, va, te = D.idx["train"], D.idx["val"], D.idx["test"]
    va_all = va
    id_m = ood_m = None
    if args.ood != "none":
        id_m, ood_m = ood_masks(D, args.ood)
        tr, va = tr[id_m[tr]], va[id_m[va]]
    if args.n_train:
        tr = np.random.default_rng(args.seed).permutation(tr)[: args.n_train]
    D.finalize(tr)
    hid = len(D.hidden_cols) if args.task == "observe" else 0
    model = GRUNet(n_inputs(args), static_dim(D, args), args.task in X0_KNOWN, args.head, hid).to(D.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    rng = np.random.default_rng(args.seed)
    best, best_state, t0 = np.inf, None, time.time()
    for step in range(1, args.steps + 1):
        b = torch.tensor(rng.choice(tr, args.batch), device=D.device)
        f = torch.rand(len(b), device=D.device) * 1.1 if args.task == "early" else None
        x, s, X0 = make_inputs(D, b, args, f)
        L = losses(D, b, model(x, s, X0), args)
        loss = sum(L.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            # model selection on accuracy: the final-state NLL is replaced by the MAE of its mean, so a
            # collapsing variance on unseen devices cannot decide the checkpoint (it did in the first runs)
            with torch.no_grad():
                model.eval()
                terms = {}
                for i in range(0, len(va), 512):
                    bv = torch.tensor(va[i:i + 512], device=D.device)
                    fv = torch.full((len(bv),), 0.5, device=D.device) if args.task == "early" else None
                    ov = model(*make_inputs(D, bv, args, fv))
                    Lv = losses(D, bv, ov, args)
                    Lv["fin"] = 0.2 * F.l1_loss(ov["fin_mu"], D.g_fin[bv])
                    for k_, t_ in Lv.items():
                        terms[k_] = terms.get(k_, 0.0) + float(t_) * len(bv)
                model.train()
                terms = {k_: t_ / len(va) for k_, t_ in terms.items()}
                v = sum(terms.values())
            if v < best:
                best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
            print(f"  step {step:6d}  train {float(loss):.4f}  val {v:.4f}  ("
                  + " ".join(f"{k_} {t_:.4f}" for k_, t_ in terms.items()) + f")  ({time.time() - t0:.0f} s)", flush=True)
    model.load_state_dict(best_state)
    res = dict(task=args.task, obs=args.obs, head=args.head, ood=args.ood, n_train=len(tr), steps=args.steps,
               seed=args.seed, tag=args.tag, known_elec=args.known_elec, data=os.path.relpath(args.data, HERE),
               train_s=time.time() - t0,
               params=sum(p.numel() for p in model.parameters()))
    parts = [("", te)]
    if args.ood != "none":
        # OOD events never enter training or early stopping. Device-level splits hold out whole chains,
        # so every OOD event is unseen; event-level splits (family, init) use the val and test chains,
        # whose devices are unseen too. ID is always the test chains.
        pool = np.arange(len(D.fin)) if args.ood in DEVICE_SPLITS else np.concatenate([te, va_all])
        parts = [("id_", te[id_m[te]]), ("ood_", pool[ood_m[pool]])]
    for prefix, idx in parts:
        res[f"{prefix}n_test"] = len(idx)
        if args.task == "design" and D.resp is not None:
            res.update(baseline_metrics(D, idx, prefix + "lin_"))
            o = predict(model, D, idx, args)
            melted = D.fin[idx, 1] > 0
            res[f"{prefix}auroc_melt"] = auroc(melted, o["fin_mu"][:, 1])
            res[f"{prefix}acc_melt"] = float(((o["fin_mu"][:, 1] > 0.005) == melted).mean())
        if args.task == "early":
            for f in F_EVAL:
                o = predict(model, D, idx, args, f)
                res.update(metrics(D, idx, o, args, f"{prefix}f{f:g}_"))
                res.update(future_metrics(D, idx, o, f, f"{prefix}f{f:g}_"))
        else:
            res.update(metrics(D, idx, predict(model, D, idx, args), args, prefix))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "runs_v2.jsonl"), "a") as fh:
        fh.write(json.dumps(res) + "\n")
    if args.save:
        os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
        name = f"v2_{args.task}_{args.obs.replace(',', '+') or 'none'}_{args.head}_{args.ood}{ck_suffix(args.known_elec)}_s{args.seed}"
        torch.save(best_state, os.path.join(HERE, "checkpoints", name + ".pt"))
    return res


def report(res):
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()}, indent=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["design", "early", "observe"], default="design")
    ap.add_argument("--obs", default=None, help="observed channels: I,R1550,Rband (default: I for early, "
                                                  "I,R1550 for observe, none for design)")
    ap.add_argument("--head", choices=["anchored", "free"], default="anchored")
    ap.add_argument("--ood", choices=["none", "width", "kinetics", "box", "family", "init"], default="none")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--n_train", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--known_elec", action="store_true", help="heater TCR and series resistance known")
    args = ap.parse_args()
    if args.task == "design" and args.known_elec:
        ap.error("the design task already knows every parameter")
    if args.obs is None:
        args.obs = {"design": "", "early": "I", "observe": "I,R1550"}[args.task]
    args.obs_list = [o for o in args.obs.split(",") if o]
    if args.task == "design" and args.obs_list:
        ap.error("the design task observes nothing")
    if args.task != "design" and not args.obs_list:
        args.obs_list = []
    report(train(args))


if __name__ == "__main__":
    main()
