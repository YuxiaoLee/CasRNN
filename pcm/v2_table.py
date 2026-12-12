"""Markdown tables from results/runs_v2.jsonl (train_v2.py).

    python v2_table.py [--tag v2a]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(tag):
    runs = {}
    for line in open(os.path.join(HERE, "results", "runs_v2.jsonl")):
        r = json.loads(line)
        if r.get("tag") == tag:   # latest run per configuration wins
            runs[(r["task"], r["obs"], r["head"], r["ood"])] = r
    return runs


def f(v, fmt):
    return "–" if v is None else format(v, fmt)


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def design(runs):
    rs = {h: runs.get(("design", "", h, "none")) for h in ("anchored", "free")}
    if not any(rs.values()):
        return
    print("### Design surrogate (test split, chains held out)\n")
    items = [("heater T trace (K)", "trace_T_heater", ".2f"), ("GSST T_max trace (K)", "trace_T_pcm_max", ".2f"),
             ("X(t) trace", "trace_X_mean", ".4f"), ("R1550(t) trace", "trace_R_1550", ".4f"),
             ("Rband(t) trace", "trace_R_band", ".4f"), ("GSST peak T (K)", "mae_T_pcm_peak", ".1f"),
             ("heater peak T (K)", "mae_T_heater_peak", ".1f"), ("melt AUROC", "auroc_melt", ".3f"),
             ("melt accuracy", "acc_melt", ".3f"), ("overdrive-risk AUROC", "auroc_risk", ".3f"),
             ("final X mean", "mae_Xf_mean", ".4f"), ("final X mean, switched", "mae_Xf_mean_switched", ".4f"),
             ("final X map", "mae_Xf_map", ".4f"), ("final X map, unchanged events", "mae_Xf_map_unchanged", ".4f"),
             ("peak-T map (K)", "mae_Tpeak_map_K", ".1f"), ("final X 90 % coverage", "cov90_Xf_mean", ".3f")]
    lin = rs["anchored"] or rs["free"]
    rows = []
    for name, key, fmt in items:
        rows.append([name] + [f(r.get(key) if r else None, fmt) for r in rs.values()]
                    + [f(lin.get("lin_" + key), fmt)])
    table(["metric (MAE unless stated)", "GRU, anchored head", "GRU, free head", "linear Green's function"], rows)


def ood(runs):
    splits = [k for k in ("width", "kinetics", "box", "family", "init") if ("design", "", "anchored", k) in runs]
    if not splits:
        return
    print("### Held-out regions (anchored head; ID = in-range test chains, OOD = held-out region)\n")
    rows = []
    for k in splits:
        r = runs[("design", "", "anchored", k)]
        g = lambda key, fmt: f"{f(r.get('id_' + key), fmt)} / {f(r.get('ood_' + key), fmt)}"
        rows.append([k, f"{r.get('id_n_test')} / {r.get('ood_n_test')}", g("trace_T_heater", ".1f"),
                     g("mae_T_pcm_peak", ".1f"), g("lin_mae_T_pcm_peak", ".1f"), g("auroc_melt", ".3f"),
                     g("lin_auroc_melt", ".3f"), g("mae_Xf_mean", ".4f"), g("mae_Xf_mean_switched", ".4f")])
    table(["split", "n test", "heater T trace (K)", "GSST peak T (K)", "linear: peak T (K)", "melt AUROC",
           "linear: melt AUROC", "final X", "final X, switched"], rows)


def early(runs):
    obs = [o for o in ("", "I", "R1550", "I,R1550") if ("early", o, "anchored", "none") in runs]
    if not obs:
        return
    print("### Early decision (initial map known, material parameters hidden; observed until fraction f "
          "of the drive span; test split)\n")
    for key, name, fmt in [("mae_Xf_mean", "final X mean, MAE", ".4f"),
                           ("mae_Xf_mean_switched", "final X mean on switched events, MAE", ".4f"),
                           ("mae_melt_frac", "melted fraction, MAE", ".4f"),
                           ("mae_T_pcm_peak", "GSST peak T, MAE (K)", ".1f"),
                           ("auroc_risk", "overdrive-risk AUROC", ".3f"),
                           ("cov90_Xf_mean", "final X, 90 % interval coverage", ".3f"),
                           ("future_T_heater", "heater T after the observation point, MAE (K)", ".1f"),
                           ("future_X_mean", "X(t) after the observation point, MAE", ".4f")]:
        print(f"**{name}**\n")
        rows = []
        for o in obs:
            r = runs[("early", o, "anchored", "none")]
            rows.append([o or "plan only"] + [f(r.get(f"f{x:g}_{key}"), fmt) for x in (0, .25, .5, .75, 1)])
        table(["observed", "f = 0", "0.25", "0.5", "0.75", "1"], rows)


def observe(runs):
    obs = [o for o in ("I", "R1550", "I,R1550", "I,Rband", "I,R1550,Rband") if ("observe", o, "anchored", "none") in runs]
    if not obs:
        return
    print("### Observability: hidden initial map, device and material parameters from drive + sensors\n")
    rs = [runs[("observe", o, "anchored", "none")] for o in obs]
    items = [("initial X mean", "mae_X0_mean", ".4f"), ("initial X map", "mae_X0_map", ".4f"),
             ("final X mean", "mae_Xf_mean", ".4f"), ("final X map", "mae_Xf_map", ".4f"),
             ("GSST peak T (K)", "mae_T_pcm_peak", ".1f")]
    table(["MAE"] + obs, [[n] + [f(r.get(k), fmt) for r in rs] for n, k, fmt in items])
    names = sorted({k[3:] for r in rs for k in r if k.startswith("r2_")},
                   key=lambda n: -max(r.get("r2_" + n, -9) for r in rs))
    table(["R² of hidden parameter"] + obs, [[n] + [f(r.get("r2_" + n), ".2f") for r in rs] for n in names])


def chain(tag):
    path = os.path.join(HERE, "results", "runs_chain.jsonl")
    if not os.path.exists(path):
        return
    rs = [json.loads(l) for l in open(path)]
    rs = [r for r in rs if r.get("tag") == tag]
    if not rs:
        return
    groups = {"with final maps": [r for r in rs if not r["no_xf"]], "without final maps": [r for r in rs if r["no_xf"]]}
    mean = lambda rr, k: float(np.mean([r[k] for r in rr if k in r])) if any(k in r for r in rr) else None
    print(f"### Multi-event: k earlier events of the same device as context (targets with >= 3 earlier events, "
          f"n = {rs[0]['n_t3']}; mean over seeds)\n")
    items = [("mae_T_pcm_peak", "GSST peak T (K)", ".1f"), ("mae_Xf_mean", "final X", ".4f"),
             ("mae_Xf_mean_switched", "final X, switched", ".4f"), ("mae_melt_frac", "melted fraction", ".4f"),
             ("auroc_risk", "risk AUROC", ".3f"), ("cov90_Xf_mean", "final X 90 % coverage", ".3f")]
    head = ["context", "f"] + [n for _, n, _ in items]
    rows = []
    for gname, rr in groups.items():
        if not rr:
            continue
        for k in (0, 1, 2, 3):
            for fv in (0, 0.5):
                rows.append([f"{gname}, k = {k} (n seeds {len(rr)})" if fv == 0 else "", f"{fv:g}"]
                            + [f(mean(rr, f"k{k}_f{fv:g}_{key}"), fmt) for key, _, fmt in items])
    r0 = groups["with final maps"] or rs
    for name, pre in (("early model, current, no history", "ref_early_I_f0"), ("", "ref_early_I_f0.5"),
                      ("design model, all parameters known", "ref_design")):
        fv = "0.5" if pre.endswith("0.5") else ("0" if "early" in pre else "–")
        rows.append([name, fv] + [f(mean(r0, f"{pre}_{key}"), fmt) for key, _, fmt in items])
    table(head, rows)
    names = sorted({k.split("_r2_")[1] for k in r0[0] if "_r2_" in k}, key=lambda n: -mean(r0, f"k5_r2_{n}"))
    print(f"R² of the hidden parameters vs k (one target per test device, n = {r0[0]['n_t5']}; with final maps)\n")
    table(["parameter"] + [f"k = {k}" for k in range(6)],
          [[n] + [f(mean(r0, f"k{k}_r2_{n}"), ".2f") for k in range(6)] for n in names[:6]]
          + [["others (min to max at k = 5)", "", "", "", "", "",
              f"{min(mean(r0, f'k5_r2_{n}') for n in names[6:]):.2f} to {max(mean(r0, f'k5_r2_{n}') for n in names[6:]):.2f}"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2a")
    ap.add_argument("--chain_tag", default="c1")
    a = ap.parse_args()
    runs = load(a.tag)
    design(runs)
    ood(runs)
    early(runs)
    observe(runs)
    chain(a.chain_tag)


if __name__ == "__main__":
    main()
