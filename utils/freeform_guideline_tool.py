import argparse
import os
import sys
from typing import Optional

import numpy as np
from scipy.io import loadmat

# Allow running from project root: python utils/xxx.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.fid import fit_fid_components_np, svd_hankel_decompose_np  # noqa: E402
from utils.freeform_svd_viz import load_freeform_channel, plot_svd_decomposition, resolve_from_utils_dir  # noqa: E402


def estimate_alpha_from_history_1d(
    y: np.ndarray,
    *,
    dt_fs: float,
    window: int = 80,
    eps: float = 1e-8,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    l = int(y.shape[0])
    w = max(8, min(window, l // 2))
    seg_prev = y[l - 2 * w : l - w]
    seg_last = y[l - w : l]
    rms_prev = float(np.sqrt(np.mean(seg_prev**2) + eps))
    rms_last = float(np.sqrt(np.mean(seg_last**2) + eps))
    alpha = -((np.log(rms_last + eps) - np.log(rms_prev + eps)) / (w * dt_fs))
    return float(np.clip(alpha, alpha_min, alpha_max))


def _format_arr(x: np.ndarray) -> str:
    return "[" + ", ".join(f"{v:.6g}" for v in np.asarray(x).reshape(-1)) + "]"


def _load_split(mat_path: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    mat = loadmat(mat_path)
    if split not in mat:
        raise KeyError(f"{mat_path} missing split var '{split}'")
    if "t" not in mat:
        raise KeyError(f"{mat_path} missing 't'")
    x = np.asarray(mat[split], dtype=np.float64)
    t_all = np.asarray(mat["t"], dtype=np.float64).squeeze()
    if x.ndim != 3:
        raise ValueError(f"Unexpected data shape {x.shape}, expected [N, C, T]")
    return x, t_all


def _default_mat_path() -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(base_dir, "..", "dataset", "freeform_data.mat"))


def _build_sample_base(args: argparse.Namespace) -> str:
    filename = f"figs/freeform_sample_{args.split}_idx{args.idx}_ch{args.channel}_k{args.n_components}.png"
    return resolve_from_utils_dir(args.out_path, filename)


def _plot_sample_summary(
    *,
    t_fs: np.ndarray,
    y: np.ndarray,
    y_svd: np.ndarray,
    y_fit: Optional[np.ndarray],
    idx: int,
    channel: int,
    split: str,
    save_path: str,
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    base = os.path.splitext(os.path.abspath(save_path))[0]
    out_path = base + "_summary.png"

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    axes[0].plot(t_fs, y, label="raw", linewidth=1.0, color="tab:blue")
    axes[0].plot(t_fs, y_svd, label="svd recon", linewidth=1.0, color="tab:orange")
    if y_fit is not None:
        axes[0].plot(t_fs, y_fit, label="fid fit", linewidth=1.0, color="tab:green", alpha=0.95)
    axes[0].set_title(f"Freeform {split} idx={idx} ch={channel} | sample validation")
    axes[0].set_ylabel("amplitude")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(t_fs, y - y_svd, linewidth=0.9, color="tab:red")
    axes[1].set_ylabel("raw - svd")
    axes[1].grid(True, alpha=0.3)

    if y_fit is not None:
        axes[2].plot(t_fs, y_svd - y_fit, linewidth=0.9, color="tab:purple")
        axes[2].set_ylabel("svd - fid")
    else:
        axes[2].plot(t_fs, y, linewidth=0.9, color="0.5")
        axes[2].set_ylabel("raw")
    axes[2].set_xlabel("time (fs)")
    axes[2].grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def run_sample(args: argparse.Namespace) -> None:
    mat_path = args.mat_path or _default_mat_path()
    t_fs, y = load_freeform_channel(mat_path, args.split, args.idx, args.channel, args.n_take)

    svd_out = svd_hankel_decompose_np(
        t_fs=t_fs,
        y=y,
        n_components=args.svd_rank,
        L=args.svd_L,
        subtract_mean=bool(args.subtract_mean),
        return_component_series=True,
    )
    mean = float(y.mean()) if bool(args.subtract_mean) else 0.0
    y_svd = svd_out["y_recon"] + mean

    fid_out = None
    if not args.skip_fid:
        fid_out = fit_fid_components_np(
            t_fs=t_fs,
            y=y_svd,
            n_components=args.n_components,
            omega_init_band_thz=(args.omega_min_thz, args.omega_max_thz),
            max_nfev=args.max_nfev,
            subtract_mean=bool(args.subtract_mean),
        )
        y_fit = fid_out["y_fit"] + mean if bool(args.subtract_mean) else fid_out["y_fit"]
    else:
        y_fit = None

    plot_base = _build_sample_base(args)
    out1, out2 = plot_svd_decomposition(
        t_fs=t_fs,
        y_work=svd_out["y_work"],
        y_recon=svd_out["y_recon"],
        component_series=svd_out["component_series"],
        singular_values=svd_out["singular_values"],
        weights=svd_out["weights"],
        idx=args.idx,
        channel=args.channel,
        split=args.split,
        save_path=plot_base,
    )
    out3 = _plot_sample_summary(
        t_fs=t_fs,
        y=y,
        y_svd=y_svd,
        y_fit=y_fit,
        idx=args.idx,
        channel=args.channel,
        split=args.split,
        save_path=plot_base,
    )

    alpha_svd = estimate_alpha_from_history_1d(y_svd, dt_fs=args.dt_fs, window=args.window)
    print(f"[sample] split={args.split} idx={args.idx} ch={args.channel}")
    print(f"[sample] svd_rank={args.svd_rank} svd_L={svd_out['L']} rmse_svd={svd_out['rmse']:.6f}")
    print(f"[sample] alpha_svd={alpha_svd:.6f}")
    if fid_out is not None:
        print(f"[sample] rmse_fid={fid_out['rmse']:.6f} success={fid_out['success']} status={fid_out['status']}")
        print(f"[sample] A={_format_arr(fid_out['A'])}")
        print(f"[sample] alpha={_format_arr(fid_out['alpha'])}")
        print(f"[sample] omega(rad/fs)={_format_arr(fid_out['omega'])}")
        print(f"[sample] phi(rad)={_format_arr(fid_out['phi'])}")
    print(f"[plot] saved: {out1}")
    print(f"[plot] saved: {out2}")
    print(f"[plot] saved: {out3}")


def run_build_svd_alpha(args: argparse.Namespace) -> None:
    mat_path = args.mat_path or _default_mat_path()
    x, t_all = _load_split(mat_path, args.split)
    t = t_all[: args.n_take]
    n_total = x.shape[0]
    n_use = n_total if args.max_samples <= 0 else min(n_total, int(args.max_samples))
    n_channels = x.shape[1]
    alpha_svd = np.zeros((n_total, n_channels), dtype=np.float32)

    print(
        f"[build-svd-alpha] split={args.split} N={n_total} use={n_use} "
        f"C={n_channels} svd_rank={args.svd_rank} svd_L={args.svd_L}"
    )

    for i in range(n_use):
        if (i % args.progress_every) == 0:
            print(f"  {i}/{n_use}")
        for ch in range(n_channels):
            y = x[i, ch, : args.n_take] * 10.0
            mean = float(y.mean()) if bool(args.subtract_mean) else 0.0
            out = svd_hankel_decompose_np(
                t_fs=t,
                y=y,
                n_components=args.svd_rank,
                L=args.svd_L,
                subtract_mean=bool(args.subtract_mean),
                return_component_series=False,
            )
            y_svd = out["y_recon"] + mean
            alpha_svd[i, ch] = estimate_alpha_from_history_1d(y_svd, dt_fs=args.dt_fs, window=args.window)

    out_name = f"figs/alpha_svd_freeform_{args.split}_n{args.n_take}_r{args.svd_rank}_dt{args.dt_fs}fs.npz"
    out_path = resolve_from_utils_dir(args.out_path, out_name)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        alpha_svd=alpha_svd,
        dt_fs=float(args.dt_fs),
        n_take=int(args.n_take),
        r=int(args.svd_rank),
        svd_L=args.svd_L,
        window=int(args.window),
        subtract_mean=bool(args.subtract_mean),
        split=args.split,
    )
    print(f"[build-svd-alpha] saved: {out_path}")


def run_build_fid_guideline(args: argparse.Namespace) -> None:
    mat_path = args.mat_path or _default_mat_path()
    x, t_all = _load_split(mat_path, args.split)
    if args.end_idx > x.shape[-1] or args.end_idx > t_all.shape[0]:
        raise ValueError(
            f"Requested window [{args.start_idx}, {args.end_idx}) exceeds available length "
            f"data={x.shape[-1]}, t={t_all.shape[0]}"
        )

    t_fit = t_all[args.start_idx : args.end_idx]
    n_total, n_channels, _ = x.shape
    n_use = n_total if args.max_samples <= 0 else min(n_total, int(args.max_samples))
    k = int(args.n_components)
    shape = (n_total, n_channels, k)
    A_all = np.full(shape, np.nan, dtype=np.float32)
    alpha_all = np.full(shape, np.nan, dtype=np.float32)
    omega_all = np.full(shape, np.nan, dtype=np.float32)
    phi_all = np.full(shape, np.nan, dtype=np.float32)
    rmse_all = np.full((n_total, n_channels), np.nan, dtype=np.float32)
    success_all = np.zeros((n_total, n_channels), dtype=bool)
    status_all = np.full((n_total, n_channels), -999, dtype=np.int32)

    print(
        f"[build-fid-guideline] split={args.split} N={n_total} use={n_use} "
        f"C={n_channels} window=[{args.start_idx},{args.end_idx}) "
        f"K={k} svd_rank={args.svd_rank} svd_L={args.svd_L}"
    )

    for i in range(n_use):
        if args.progress_every > 0 and (i % args.progress_every) == 0:
            print(f"  {i}/{n_use}")
        for ch in range(n_channels):
            y = x[i, ch, args.start_idx : args.end_idx] * 10.0
            try:
                svd_out = svd_hankel_decompose_np(
                    t_fs=t_fit,
                    y=y,
                    n_components=args.svd_rank,
                    L=args.svd_L,
                    subtract_mean=bool(args.subtract_mean),
                    return_component_series=False,
                )
                mean = float(y.mean()) if bool(args.subtract_mean) else 0.0
                y_svd = svd_out["y_recon"] + mean
                out = fit_fid_components_np(
                    t_fs=t_fit,
                    y=y_svd,
                    n_components=k,
                    omega_init_band_thz=(args.omega_min_thz, args.omega_max_thz),
                    max_nfev=args.max_nfev,
                    subtract_mean=bool(args.subtract_mean),
                )
            except Exception as exc:
                print(f"  [warn] fit failed at sample={i} ch={ch}: {exc}")
                continue

            A_all[i, ch] = out["A"].astype(np.float32)
            alpha_all[i, ch] = out["alpha"].astype(np.float32)
            omega_all[i, ch] = out["omega"].astype(np.float32)
            phi_all[i, ch] = out["phi"].astype(np.float32)
            rmse_all[i, ch] = np.float32(out["rmse"])
            success_all[i, ch] = bool(out["success"])
            status_all[i, ch] = int(out["status"])

    computed_mask = np.zeros((n_total, n_channels), dtype=bool)
    computed_mask[:n_use, :] = True
    valid_mask = computed_mask & success_all

    out_name = (
        f"figs/fid_guideline_freeform_{args.split}_{args.start_idx}_{args.end_idx}_"
        f"k{k}_svdr{args.svd_rank}.npz"
    )
    out_path = resolve_from_utils_dir(args.out_path, out_name)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        A_ref=A_all,
        alpha_ref=alpha_all,
        omega_ref=omega_all,
        phi_ref=phi_all,
        rmse=rmse_all,
        success=success_all,
        status=status_all,
        valid_mask=valid_mask,
        computed_mask=computed_mask,
        split=args.split,
        start_idx=int(args.start_idx),
        end_idx=int(args.end_idx),
        n_components=k,
        svd_rank=int(args.svd_rank),
        svd_L=args.svd_L,
        omega_min_thz=float(args.omega_min_thz),
        omega_max_thz=float(args.omega_max_thz),
        max_nfev=int(args.max_nfev),
        subtract_mean=bool(args.subtract_mean),
    )
    print(f"[build-fid-guideline] saved: {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified Freeform SVD/FID tool for single-sample validation and training-file generation."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--mat_path", type=str, default=None, help="Path to freeform_data.mat")
    common.add_argument("--split", type=str, choices=["train", "test"], default="train")
    common.add_argument("--subtract_mean", action="store_true", default=True)
    common.add_argument("--no_subtract_mean", action="store_true", default=False)
    common.add_argument("--svd_L", type=int, default=None, help="Hankel window L")
    common.add_argument("--omega_min_thz", type=float, default=250.0)
    common.add_argument("--omega_max_thz", type=float, default=500.0)
    common.add_argument("--max_nfev", type=int, default=2000)
    common.add_argument("--out_path", type=str, default=None, help="Relative paths resolve under utils/")

    sample = subparsers.add_parser("sample", parents=[common], help="Validate and visualize one sample")
    sample.add_argument("--idx", type=int, default=20000)
    sample.add_argument("--channel", type=int, default=0)
    sample.add_argument("--n_take", type=int, default=2000)
    sample.add_argument("--n_components", type=int, default=16, help="FID components")
    sample.add_argument("--svd_rank", type=int, default=16)
    sample.add_argument("--dt_fs", type=float, default=0.1)
    sample.add_argument("--window", type=int, default=80)
    sample.add_argument("--skip_fid", action="store_true", default=False)
    sample.set_defaults(func=run_sample)

    svd_alpha = subparsers.add_parser("build-svd-alpha", parents=[common], help="Build alpha_svd training file")
    svd_alpha.add_argument("--n_take", type=int, default=400)
    svd_alpha.add_argument("--svd_rank", type=int, default=16)
    svd_alpha.add_argument("--dt_fs", type=float, default=0.1)
    svd_alpha.add_argument("--window", type=int, default=80)
    svd_alpha.add_argument("--max_samples", type=int, default=0)
    svd_alpha.add_argument("--progress_every", type=int, default=200)
    svd_alpha.set_defaults(func=run_build_svd_alpha)

    fid = subparsers.add_parser("build-fid-guideline", parents=[common], help="Build SVD->FID training file")
    fid.add_argument("--start_idx", type=int, default=400)
    fid.add_argument("--end_idx", type=int, default=1200)
    fid.add_argument("--n_components", type=int, default=16)
    fid.add_argument("--svd_rank", type=int, default=16)
    fid.add_argument("--max_samples", type=int, default=1)
    fid.add_argument("--progress_every", type=int, default=100)
    fid.set_defaults(func=run_build_fid_guideline)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.no_subtract_mean:
        args.subtract_mean = False
    args.func(args)


if __name__ == "__main__":
    main()
