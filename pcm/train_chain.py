"""Multi-event inference on dataset v2: what earlier pulses on a device say about the next one.

One event cannot identify the GSST thermal, melting or kinetic parameters (RESULTS_v2.md, Section 6).
Here the network also sees the k most recent earlier events of the same chain (k = 0..5, one device).
Each context event gives its drive, the current and both reflectance traces, the pre-pulse
reflectances and 8x4 summaries of its initial and final phase maps (a readout after every pulse).
A set encoder turns them into a device embedding, which
  * predicts the 19 hidden device and material parameters, and
  * conditions the early-decision model for the target event (geometry and initial map known,
    current observed up to a fraction f of the drive span, as in train_v2.py --task early --obs=I).
Only earlier events are used: a later event starts from (a SET-modified copy of) the target's final
state, so it would leak the answer.

--known_elec: heater TCR and series resistance known for every event (train_v2.py --known_elec);
checkpoints get the suffix _elec and the single-event references are the _elec models.

Usage: taskset -c 0-7,12-31 python -u train_chain.py [--steps 20000] [--no_xf] [--known_elec] [--save]
Results are appended to results/runs_chain.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_v2 as V

HERE = V.HERE
CTX_CH = ["I_norm", "R_1550", "R_band"]
K_MAX = 5
K_EVAL = (0, 1, 2, 3)          # on targets with at least three earlier events
F_EVAL = (0.0, 0.5)


class ChainData:
    """V2Data plus the chain structure: ev[c, j] is the dataset index of event j of chain c."""

    def __init__(self, path, known=None):
        self.D = D = V.V2Data(path, known=known)
        ev_no = np.load(path)["event"]
        chains = np.unique(D.chain)
        self.ev = np.full((chains.max() + 1, ev_no.max() + 1), -1)
        self.ev[D.chain, ev_no] = np.arange(len(D.chain))
        assert (self.ev[chains] >= 0).all(), "incomplete chains"
        self.event = ev_no

    def finalize(self, train_idx):
        D = self.D
        D.finalize(train_idx)
        g = lambda a: torch.tensor(np.asarray(a), device=D.device)
        cols = [V.TRACE_NAMES.index(n) for n in CTX_CH]
        self.g_ctx_seq = torch.cat([D.g_drive, D.g_trace[:, :, cols]], -1)            # (N, T, 5)
        pool = lambda m: F.avg_pool2d(m.view(-1, 1, 32, 16), 4).flatten(1)
        self.g_ctx_static = torch.cat([D.g_params[:, D.known_cols], D.g_extra_n, pool(D.g_X0), pool(D.g_Xf)], -1)
        self.g_ev = g(self.ev)
        self.g_event = g(self.event)
        self.g_chain = g(D.chain)

    def context(self, tgt, k):
        """Indices (B, K_MAX) of the k most recent earlier events of each target and a mask."""
        j = self.g_event[tgt]
        pos = j[:, None] - torch.arange(1, K_MAX + 1, device=tgt.device)[None, :]        # j-1, j-2, ...
        mask = (torch.arange(K_MAX, device=tgt.device)[None, :] < k[:, None]) & (pos >= 0)
        idx = self.g_ev[self.g_chain[tgt][:, None], pos.clamp(min=0)]
        return idx, mask


class ChainNet(nn.Module):
    def __init__(self, n_static_ctx, n_static_tgt, n_hidden_params, no_xf=False, emb=128):
        super().__init__()
        self.no_xf = no_xf
        self.cs = nn.Sequential(nn.Linear(n_static_ctx, 128), nn.GELU(), nn.Linear(128, 64))
        self.cin = nn.Linear(len(CTX_CH) + 2 + 64, 128)
        self.cgru = nn.GRU(128, 128, 1, batch_first=True)
        self.cout = nn.Sequential(nn.Linear(256 + 64, 256), nn.GELU(), nn.Linear(256, emb))
        self.phi = nn.Sequential(nn.Linear(emb, emb), nn.GELU(), nn.Linear(emb, emb))
        self.empty = nn.Parameter(torch.zeros(emb))
        self.par = nn.Sequential(nn.Linear(emb + 1, 256), nn.GELU(), nn.Linear(256, n_hidden_params))
        self.tgt = V.GRUNet(4, n_static_tgt + emb + 1, True, "anchored", 0)

    def device_embedding(self, seq, static, mask):
        """seq (B, K, T, 5), static (B, K, S), mask (B, K) -> (B, emb + 1)."""
        B, K = mask.shape
        if self.no_xf:
            static = static.clone()
            static[..., -32:] = 0.0
        e = self.cs(static.flatten(0, 1))
        x = self.cin(torch.cat([seq.flatten(0, 1), e[:, None].expand(-1, seq.shape[2], -1)], -1))
        hs, _ = self.cgru(x)
        z = self.cout(torch.cat([hs.mean(1), hs.amax(1), e], -1))                    # pooled: no 500-step gradient path
        z = self.phi(z).view(B, K, -1)
        m = mask.float()[..., None]
        n = m.sum(1)
        d = torch.where(n > 0, (z * m).sum(1) / n.clamp(min=1), self.empty[None].expand(B, -1))
        return torch.cat([d, torch.log1p(n) / np.log(1 + K_MAX)], -1)

    def forward(self, x, static, X0, ctx_seq, ctx_static, mask):
        d = self.device_embedding(ctx_seq, ctx_static, mask)
        out = self.tgt(x, torch.cat([static, d], -1), X0)
        out["hid"] = self.par(d)
        return out


def batch(C, tgt, k, f, args):
    D = C.D
    x, s, X0 = V.make_inputs(D, tgt, args, f)
    ci, cm = C.context(tgt, k)
    return x, s, X0, C.g_ctx_seq[ci], C.g_ctx_static[ci], cm


def losses(C, tgt, out, args):
    D = C.D
    L = V.losses(D, tgt, out, args)
    L["hid"] = 0.2 * F.mse_loss(out["hid"], D.g_params[tgt][:, D.hidden_cols])
    return L


@torch.no_grad()
def predict(model, C, tgt_np, k, f, args, bs=64):
    model.eval()
    outs = []
    for i in range(0, len(tgt_np), bs):
        tgt = torch.tensor(tgt_np[i:i + bs], device=C.D.device)
        kk = torch.full((len(tgt),), k, device=tgt.device)
        ff = torch.full((len(tgt),), float(f), device=tgt.device)
        o = model(*batch(C, tgt, kk, ff, args))
        outs.append({k_: v.float().cpu().numpy() for k_, v in o.items() if v.numel()})
    model.train()
    return {k_: np.concatenate([o[k_] for o in outs]) for k_ in outs[0]}


def r2(pred, true):
    return 1 - ((pred - true) ** 2).mean(0) / (true.var(0) + 1e-12)


def train(args):
    torch.manual_seed(args.seed)
    C = ChainData(args.data, known=V.known_names(args.known_elec))
    D = C.D
    tr, va, te = D.idx["train"], D.idx["val"], D.idx["test"]
    C.finalize(tr)
    model = ChainNet(C.g_ctx_static.shape[1], V.static_dim(D, args), len(D.hidden_cols), args.no_xf).to(D.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    rng = np.random.default_rng(args.seed)
    va_t = va[C.event[va] >= 1]
    best, best_state, t0 = np.inf, None, time.time()
    for step in range(1, args.steps + 1):
        tgt = torch.tensor(rng.choice(tr, args.batch), device=D.device)
        j = C.g_event[tgt]
        k = torch.minimum(torch.floor(torch.rand(len(tgt), device=D.device) * (K_MAX + 1)).long(), j)
        f = torch.rand(len(tgt), device=D.device) * 1.1
        L = losses(C, tgt, model(*batch(C, tgt, k, f, args)), args)
        loss = sum(L.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            with torch.no_grad():       # all earlier events, f = 0.5; accuracy terms (no NLL)
                model.eval()
                terms = {}
                for i in range(0, len(va_t), 64):
                    b = torch.tensor(va_t[i:i + 64], device=D.device)
                    ff = torch.full((len(b),), 0.5, device=D.device)
                    o = model(*batch(C, b, C.g_event[b], ff, args))
                    Lv = losses(C, b, o, args)
                    Lv["fin"] = 0.2 * F.l1_loss(o["fin_mu"], D.g_fin[b])
                    for k_, t_ in Lv.items():
                        terms[k_] = terms.get(k_, 0.0) + float(t_) * len(b)
                model.train()
                terms = {k_: t_ / len(va_t) for k_, t_ in terms.items()}
                v = sum(terms.values())
            if v < best:
                best, best_state = v, {k_: t_.detach().clone() for k_, t_ in model.state_dict().items()}
            print(f"  step {step:6d}  train {float(loss):.4f}  val {v:.4f}  ("
                  + " ".join(f"{k_} {t_:.4f}" for k_, t_ in terms.items()) + f")  ({time.time() - t0:.0f} s)",
                  flush=True)
    model.load_state_dict(best_state)
    res = dict(no_xf=args.no_xf, known_elec=args.known_elec, n_train=len(tr), steps=args.steps, seed=args.seed, tag=args.tag,
               train_s=time.time() - t0, params=sum(p.numel() for p in model.parameters()))
    res.update(evaluate(model, C, te, args))
    os.makedirs(V.RESULTS, exist_ok=True)
    with open(os.path.join(V.RESULTS, "runs_chain.jsonl"), "a") as fh:
        fh.write(json.dumps(res) + "\n")
    if args.save:
        os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
        torch.save(best_state, os.path.join(HERE, "checkpoints",
                                            f"chain_{'noxf' if args.no_xf else 'xf'}{V.ck_suffix(args.known_elec)}_s{args.seed}.pt"))
    return res


def evaluate(model, C, te, args):
    D = C.D
    res = {}
    t3 = te[C.event[te] >= 3]               # same targets for every k <= 3
    res["n_t3"] = len(t3)
    for k in K_EVAL:
        for f in F_EVAL:
            o = predict(model, C, t3, k, f, args)
            res.update(V.metrics(D, t3, o, args, f"k{k}_f{f:g}_"))
    t5 = te[C.event[te] == 5]               # one target per test device, k up to 5
    res["n_t5"] = len(t5)
    hp = D.params[t5][:, D.hidden_cols]
    for k in range(K_MAX + 1):
        o = predict(model, C, t5, k, 0.0, args)
        for c, v in zip(D.hidden_cols, r2(o["hid"], hp)):
            res[f"k{k}_r2_{D.dev_names[c]}"] = float(v)
        res[f"k{k}_t5_mae_T_pcm_peak"] = float(np.abs(o["fin_mu"][:, 3] - D.fin[t5, 3]).mean() * 1000)
        res[f"k{k}_t5_mae_Xf_mean"] = float(np.abs(o["fin_mu"][:, 0] - D.fin[t5, 0]).mean())
    res.update(references(C, t3, args))
    return res


def references(C, t3, args):
    """The single-event models of train_v2.py on the same targets: early (current, no history) and
    design (every parameter known, a lower bound)."""
    D = C.D
    res = {}
    for name, task, obs in (("early_I", "early", "I"), ("design", "design", "")):
        sfx = V.ck_suffix(args.known_elec) if task == "early" else ""      # design knows everything anyway
        ck = os.path.join(HERE, "checkpoints", f"v2_{task}_{obs or 'none'}_anchored_none{sfx}_s0.pt")
        if not os.path.exists(ck):
            continue
        a = SimpleNamespace(task=task, obs=obs, obs_list=[o for o in obs.split(",") if o], head="anchored")
        m = V.GRUNet(V.n_inputs(a), V.static_dim(D, a), True, "anchored", 0).to(D.device)
        m.load_state_dict(torch.load(ck, map_location=D.device))
        for f in (F_EVAL if task == "early" else (None,)):
            o = V.predict(m, D, t3, a, f)
            tag = f"ref_{name}" + ("" if f is None else f"_f{f:g}")
            res.update(V.metrics(D, t3, o, SimpleNamespace(task="early"), tag + "_"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=V.DATA)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_xf", action="store_true", help="hide the context events' final maps")
    ap.add_argument("--known_elec", action="store_true", help="heater TCR and series resistance known")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    args.task, args.obs, args.obs_list, args.head = "early", "I", ["I"], "anchored"
    res = train(args)
    show = [f"k{k}_f{f:g}_{m}" for k in K_EVAL for f in F_EVAL for m in ("mae_T_pcm_peak", "mae_Xf_mean")]
    show += [k for k in res if k.startswith("ref_") and k.endswith(("mae_T_pcm_peak", "mae_Xf_mean"))]
    print(json.dumps({k: round(res[k], 4) for k in show if k in res}, indent=0))

if __name__ == "__main__":
    main()
