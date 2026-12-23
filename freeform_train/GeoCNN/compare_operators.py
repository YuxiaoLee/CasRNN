"""
How much the scores move when an operator built from the data (model/operators.py) replaces the exact one.

sweep.py writes results/sweep_<file>_s<seed>.json with the generator's operator and
results/sweep_<file>_<operator>_s<seed>.json with an estimated one. At every window they share, this
tabulates R^2 on the fixed target and the S(f) NMSE of the completed trace for the FD-PINN without
geometry, FD-PINN + geometry and the Gaussian fusion, and the geometry alone, with each operator and the
change against the exact one. These are single runs (one training seed): read the changes against the
spread over seeds in results/seeds.md.

From the repo root, once sweep.py has run with each operator:
    python freeform_train/GeoCNN/compare_operators.py --operators excitation,dft --train_seed 42

Writes freeform_train/GeoCNN/results/operators.md and operators.json.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = (("nogeo", "FD-PINN, no poles"), ("learned", "FD-PINN + geometry"), ("gauss", "Gaussian fusion"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stems", default="freeform_data_deembed20fs,freeform_data",
                    help="dataset files whose sweeps to compare (names without .mat)")
    ap.add_argument("--operators", default="excitation,dft")
    ap.add_argument("--train_seed", type=int, default=42)
    ap.add_argument("--out_dir", default=HERE)
    args = ap.parse_args()
    ops = args.operators.split(",")
    res = lambda name: os.path.join(args.out_dir, "results", name)
    text, summary = [], []
    for stem in args.stems.split(","):
        exact_path = res(f"sweep_{stem}_s{args.train_seed}.json")
        if not os.path.exists(exact_path):
            text += [f"### {stem}", "", f"No sweep with the exact operator ({os.path.basename(exact_path)}).", ""]
            continue
        runs = {"exact": json.load(open(exact_path))}
        runs.update({op: json.load(open(res(f"sweep_{stem}_{op}_s{args.train_seed}.json"))) for op in ops
                     if os.path.exists(res(f"sweep_{stem}_{op}_s{args.train_seed}.json"))})
        names = list(runs)
        rows = {n: {r["prefix"]: r for r in runs[n]["rows"]} for n in names}
        windows = sorted(set.intersection(*[{p for p, r in rows[n].items()
                                             if all(r.get(f"{m}_r2") is not None for m, _ in METHODS)} for n in names]))
        first = runs["exact"]
        d, (T0, T) = first["deembed_fs"], first["target"]
        head = "| Window (fs) | Method | " + " | ".join("exact operator" if n == "exact" else n for n in names) + " |"
        rule = "|---|---|" + "---|" * len(names)
        g = {n: runs[n]["geometry_only"] for n in names}
        geo = ", ".join(f"{n}: R² {g[n]['target']['r2']:.3f}, S(f) NMSE {g[n]['s_nmse_model']:.4f}" for n in names)
        lines = [f"### {first['mat']}" + (f", de-embedded by {d:g} fs" if d else ""), "",
                 f"Training seed {args.train_seed}; missing operators: "
                 f"{', '.join(sorted(set(ops) - set(runs))) or 'none'}. Geometry only, no simulation: {geo}.", "",
                 f"R² on the fixed target y[{T0}:{T}] (change against the exact operator):", "", head, rule]
        out = dict(mat=first["mat"], train_seed=args.train_seed, operators=names, windows=windows, rows=[])
        for p in windows:
            for m, label in METHODS:
                v0 = rows["exact"][p][f"{m}_r2"]
                cells = [f"{v0:.3f}"] + [f"{rows[n][p][f'{m}_r2']:.3f} ({rows[n][p][f'{m}_r2'] - v0:+.3f})" for n in names[1:]]
                lines.append(f"| {rows['exact'][p]['window_fs']:.1f} | {label} | " + " | ".join(cells) + " |")
                out["rows"].append(dict(prefix=p, method=m, **{f"{n}_r2": rows[n][p][f"{m}_r2"] for n in names},
                                        **{f"{n}_s": rows[n][p][f"s_{m}"] for n in names}))
        lines += ["", "S(f) NMSE of the completed trace over the untapered band (change against the exact operator):", "",
                  head, rule]
        for p in windows:
            for m, label in METHODS:
                v0 = rows["exact"][p][f"s_{m}"]
                cells = [f"{v0:.4f}"] + [f"{rows[n][p][f's_{m}']:.4f} ({100 * (rows[n][p][f's_{m}'] / v0 - 1):+.0f}%)"
                                         for n in names[1:]]
                lines.append(f"| {rows['exact'][p]['window_fs']:.1f} | {label} | " + " | ".join(cells) + " |")
        text += lines + [""]
        summary.append(out)
    md = "\n".join(text)
    print(md)
    with open(res("operators.md"), "w") as f:
        f.write(md + "\n")
    with open(res("operators.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[saved] freeform_train/GeoCNN/results/operators.md and operators.json")


if __name__ == "__main__":
    main()
