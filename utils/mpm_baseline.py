"""Matrix-pencil (harmonic inversion) baseline vs ridge on the Cas_RNN dielectric / graphene tasks.

For each trace: fit damped complex exponentials to y[fit_start:p] (the end of the prefix), then
extrapolate over the target window. Fit start and SVD rank threshold are picked on a train subset.
Errors are in the training loaders' scaled units (x1000 for the dielectric sets) and as NMSE.
"""
import numpy as np, scipy.io as sio, json, sys

def mpm_extrap(y, n_pred, tol, pencil_frac=0.33, max_rank=60):
    L = len(y)
    P = max(2, int(L * pencil_frac))
    H = np.lib.stride_tricks.sliding_window_view(y, P + 1)          # (L-P) x (P+1)
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    M = int(min(max_rank, max(1, np.sum(s > tol * s[0]))))
    V = Vt[:M].T                                                      # (P+1) x M
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    z = np.where(np.abs(z) > 1.0, z / np.abs(z), z)                   # no growing modes
    n = np.arange(L)
    A = z[None, :] ** n[:, None]
    a = np.linalg.lstsq(A, y.astype(complex), rcond=None)[0]
    m = np.arange(L, L + n_pred)
    return np.real((z[None, :] ** m[:, None]) @ a)

def run_mpm(X, p, q, fit_start, tol):
    out = np.empty((X.shape[0], q - p))
    for i, x in enumerate(X):
        out[i] = mpm_extrap(x[fit_start:p], q - p, tol)
    return out

def ridge(Xtr, Xte, p0, p, q, lams):
    A, B = Xtr[:, p0:p], Xtr[:, p:q]
    n = len(A); k = int(0.85 * n)
    best = None
    for lam in lams:
        G = A[:k].T @ A[:k]; s = lam * np.trace(G) / G.shape[0]
        W = np.linalg.solve(G + s * np.eye(G.shape[0]), A[:k].T @ B[:k])
        e = np.mean((A[k:] @ W - B[k:]) ** 2)
        if best is None or e < best[0]: best = (e, lam)
    lam = best[1]
    G = A.T @ A; s = lam * np.trace(G) / G.shape[0]
    W = np.linalg.solve(G + s * np.eye(G.shape[0]), A.T @ B)
    return Xte[:, p0:p] @ W, lam

sets = {
    "Dielectric":     ("dataset/Ex_data_average_final_set.mat", "Ex_train_a", "Ex_test_a", 1000.0, 100, 300, 1700),
    "New_Dielectric": ("dataset/dataset.mat", "train_data", "test_data", 1000.0, 100, 500, 2500),
    "Graphene":       ("graphene_train/data_process/dataset_app3_new_5_diff.mat", "train_m5", "test_m5", 100.0, 0, 150, 600),
}
res = {}
for name, (path, ktr, kte, sc, p0, p, q) in sets.items():
    d = sio.loadmat(path); Xtr = d[ktr] * sc; Xte = d[kte] * sc
    Y = Xte[:, p:q]; var = np.mean(Y ** 2)
    r_pred, lam = ridge(Xtr, Xte, p0, p, q, [1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
    sub = Xtr[np.random.default_rng(0).choice(len(Xtr), min(300, len(Xtr)), replace=False)]
    grid = []
    for fs in sorted(set([p0, (p0 + p) // 2, p - (p - p0) // 3, p - (p - p0) // 5])):
        for tol in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
            pr = run_mpm(sub, p, q, fs, tol)
            grid.append((float(np.mean((pr - sub[:, p:q]) ** 2)), fs, tol))
    grid.sort()
    _, fs, tol = grid[0]
    m_pred = run_mpm(Xte, p, q, fs, tol)
    zero = var
    blocks = np.array_split(np.arange(q - p), 4)
    def blk(pr): return [float(np.mean((pr[:, b] - Y[:, b]) ** 2) / np.mean(Y[:, b] ** 2)) for b in blocks]
    res[name] = dict(scale=sc, window=[p0, p, q], predict_zero_mse=float(zero),
                     ridge_mse=float(np.mean((r_pred - Y) ** 2)), ridge_lam=lam, ridge_block_nmse=blk(r_pred),
                     mpm_mse=float(np.mean((m_pred - Y) ** 2)), mpm_fit_start=int(fs), mpm_tol=tol,
                     mpm_block_nmse=blk(m_pred),
                     mpm_median_sample_nmse=float(np.median(np.mean((m_pred - Y) ** 2, 1) / np.mean(Y ** 2, 1))),
                     tuning_top3=grid[:3])
    print(name, json.dumps(res[name], indent=1), flush=True)
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "utils/results/mpm_baseline.json", "w"), indent=1)
