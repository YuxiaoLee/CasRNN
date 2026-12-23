"""
Mean and spread over training seeds of the geometry model's scores, for the error bars of PR #10.

sweep.py writes results/sweep_<file>_s<seed>.json for each --train_seed. At every window present in all
the seeds given, this reports the mean and standard deviation over seeds of R^2 on the fixed target and
of the S(f) NMSE of the completed trace, for the FD-PINN without poles trained with each seed (sweep.py's
--nogeo_prefixes runs), FD-PINN + geometry and the Gaussian fusion, and the same for the geometry alone
(no simulation). The last column is the change of FD-PINN + geometry against the FD-PINN trained with the
same seed, taken per seed and then averaged. Ridge and plain truncation do not depend on the seed.

From the repo root, once sweep.py has run for each seed:
    python freeform_train/GeoCNN/seeds.py --train_seeds 42,43,44

Writes freeform_train/GeoCNN/results/seeds.md and seeds.json.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = (("nogeo", "FD-PINN, no poles"), ("learned", "FD-PINN + geometry"), ("gauss", "Gaussian fusion"))


def ms(v, n):
    """Mean ± sample standard deviation, n decimals."""
    v = np.asarray(v, float)
    return f"{v.mean():.{n}f} ± {v.std(ddof=1):.{n}f}" if len(v) > 1 else f"{v.mean():.{n}f}"


def summarize(runs):
    seeds = sorted(runs)
    rows = {s: {r["prefix"]: r for r in runs[s]["rows"]} for s in seeds}
    common = sorted(set.intersection(*[{p for p, r in rows[s].items()
                                        if all(r.get(f"{m}_r2") is not None for m, _ in METHODS)} for s in seeds]))
    first = runs[seeds[0]]
    d, (T0, T) = first["deembed_fs"], first["target"]
    g = [runs[s]["geometry_only"] for s in seeds]
    out = dict(mat=first["mat"], seeds=seeds, windows=[],
               geometry_only=dict(r2=[x["target"]["r2"] for x in g], s=[x["s_nmse_model"] for x in g]))
    lines = [f"### {first['mat']}" + (f", de-embedded by {d:g} fs (simulation time = window + {d:g} fs)" if d else ""), "",
             f"Mean ± standard deviation over training seeds {', '.join(map(str, seeds))} ({first['n_test']} test "
             "traces each). Ridge and truncation do not depend on the seed.", "",
             f"Geometry only, no simulation: R² {ms(out['geometry_only']['r2'], 3)}, S(f) NMSE "
             f"{ms(out['geometry_only']['s'], 4)}.", ""]
    if not common:
        return out, lines + ["No window has every method in every seed.", ""]
    for p in common:
        r0 = rows[seeds[0]][p]
        w = dict(prefix=p, window_fs=r0["window_fs"], sim_time_fs=r0["sim_time_fs"], ridge_r2=r0.get("ridge_r2"),
                 s_ridge=r0.get("s_ridge"), s_truncation=r0["s_truncation"],
                 s_change_learned_vs_nogeo=[rows[s][p]["s_learned"] / rows[s][p]["s_nogeo"] - 1.0 for s in seeds])
        for m, _ in METHODS:
            w[f"{m}_r2"] = [rows[s][p][f"{m}_r2"] for s in seeds]
            w[f"s_{m}"] = [rows[s][p][f"s_{m}"] for s in seeds]
        out["windows"].append(w)
    fmt = lambda v, n: "–" if v is None else f"{v:.{n}f}"
    lines += [f"R² = 1 − MSE / MSE(predict zero) on the fixed target y[{T0}:{T}]:", "",
              "| Window (fs) | Simulation (fs) | Ridge | " + " | ".join(lab for _, lab in METHODS) + " |",
              "|---|---|---|" + "---|" * len(METHODS)]
    for w in out["windows"]:
        lines.append(f"| {w['window_fs']:.1f} | {w['sim_time_fs']:.1f} | {fmt(w['ridge_r2'], 3)} | "
                     + " | ".join(ms(w[f"{m}_r2"], 3) for m, _ in METHODS) + " |")
    lines += ["", "S(f) NMSE over the untapered band: plain truncation stops at the window, the others complete the "
              "recorded trace. The last column is the change of FD-PINN + geometry against the FD-PINN with the same "
              "seed:", "",
              "| Window (fs) | Simulation (fs) | Truncation | Ridge | " + " | ".join(lab for _, lab in METHODS)
              + " | Change, + geometry |", "|---|---|---|---|" + "---|" * (len(METHODS) + 1)]
    for w in out["windows"]:
        ch = 100 * np.asarray(w["s_change_learned_vs_nogeo"])
        chs = f"{ch.mean():+.0f}% ± {ch.std(ddof=1):.0f}%" if len(ch) > 1 else f"{ch.mean():+.0f}%"
        lines.append(f"| {w['window_fs']:.1f} | {w['sim_time_fs']:.1f} | {w['s_truncation']:.4f} | {fmt(w['s_ridge'], 4)} | "
                     + " | ".join(ms(w[f"s_{m}"], 4) for m, _ in METHODS) + f" | {chs} |")
    return out, lines + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stems", default="freeform_data_deembed20fs,freeform_data",
                    help="dataset files whose sweeps to combine (names without .mat)")
    ap.add_argument("--train_seeds", default="42,43,44")
    ap.add_argument("--out_dir", default=HERE)
    args = ap.parse_args()
    seeds = [int(s) for s in args.train_seeds.split(",")]
    summary, text = [], []
    for stem in args.stems.split(","):
        runs = {s: json.load(open(p)) for s in seeds
                if os.path.exists(p := os.path.join(args.out_dir, "results", f"sweep_{stem}_s{s}.json"))}
        missing = sorted(set(seeds) - set(runs))
        if len(runs) < 2:
            text += [f"### {stem}", "", f"Fewer than two seeds found (missing: {missing}), so no spread.", ""]
            continue
        out, lines = summarize(runs)
        if missing:
            lines.insert(2, f"Missing seeds: {missing}.")
        summary.append(out)
        text += lines
    md = "\n".join(text)
    print(md)
    with open(os.path.join(args.out_dir, "results", "seeds.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(args.out_dir, "results", "seeds.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[saved] freeform_train/GeoCNN/results/seeds.md and seeds.json")


if __name__ == "__main__":
    main()
