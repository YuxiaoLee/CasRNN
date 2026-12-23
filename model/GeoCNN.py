"""
Geometry -> S(f) model for the freeform dataset, and its fusion with an observed window.

GeoCNN reads a structure's 64x64 unit-cell image and predicts its complex spectrum S(f) for the three
channels (xx, xy, yy) on the in-band FFT bins of model/FD_PINN.py's ForwardOperator. Every trace of
the dataset is that operator applied to S (y = M s, exact to float32), so a predicted spectrum is
also a predicted trace, with no simulation at all.

The CNN uses the symmetries the zeroth-order response has exactly:
  * the cell is periodic: circular padding everywhere, random circular shifts in training, and global
    average pooling, so a shift by a multiple of the total stride (8 pixels) changes nothing;
  * a 180 degree rotation about the normal leaves the Jones matrix unchanged (R(180) = -1), so the
    image is rotated by 180 degrees at random in training (and predictions average both);
  * the diagonal mirror (image transpose) swaps xx and yy, and keeps xy only if the stored xy equals
    yx. That is not checked on this dataset, so it is off by default (--aug c2t turns it on).

Spectra are predicted in a frame with a fixed port delay removed, S(f) exp(+i 2 pi f tau0) with
tau0 = 20 fs (the frame of freeform_data_deembed20fs.mat), where the phase turns slowly across the
band. Training targets are recovered from the stored traces by least squares on the operator, which
reproduces them to float32 precision; the last in-band bin, where the taper is zero, does not enter
any trace and is left out (`valid_bins`).

GaussianFusion combines the CNN with an observed window y[0:p]. With the prior s ~ N(mu, Sigma), mu
the CNN's prediction and Sigma the covariance of its errors on the validation set (shrunk toward its
diagonal), and y[0:p] = M_p s + noise, the posterior mean is

    s_post = mu + L (sigma^2 I + B^T B)^-1 B^T (y[0:p] - M_p mu),    B = M_p L,  Sigma = L L^T,

computed once per window for every structure. The window pins the spectral directions it sees, and
the prior fills in the ones it is blind to; the three channels share one prior, so a channel's window
also informs the others. With the population mean and covariance as the prior (no geometry), the same
formula is the best linear predictor from the window, a check on the machinery.

GeoFDPINN is the learned alternative: the FD-PINN (model/FD_PINN.py, free head) whose correction also
sees the CNN's spectrum, so training decides how far to trust the geometry at each window.
"""
import hashlib
import math

import numpy as np
import torch
import torch.nn as nn

from model.FD_PINN import FDPINN

SCALE = 10.0  # EMDataset / prefix_sweep_ols.py units


# ---------------------------------------------------------------------------- operator in real form
def real_matrix(A, scale=SCALE, valid=None):
    """A [T, F] complex (y = Re A S, unscaled) -> M [T, 2F'] float64 with y * scale = M s, where
    s = (Re S_0, Im S_0, Re S_1, ...) over the valid bins (the layout of FD_PINN.real_matrix)."""
    A = A if valid is None else A[:, valid]
    M = np.empty((A.shape[0], 2 * A.shape[1]))
    M[:, 0::2] = scale * A.real
    M[:, 1::2] = -scale * A.imag
    return M


def valid_bins(A, rel=1e-4):
    """Bins whose operator column is above rel x the largest: the ones a trace depends on."""
    n = np.linalg.norm(A, axis=0)
    return n > rel * n.max()


def to_real(S):
    """S [..., F'] complex -> [..., 2F'] real, interleaved (Re, Im)."""
    out = np.empty(S.shape[:-1] + (2 * S.shape[-1],))
    out[..., 0::2], out[..., 1::2] = S.real, S.imag
    return out


def to_complex(s):
    return s[..., 0::2] + 1j * s[..., 1::2]


def spectra_from_traces(Y, M, chunk=4096):
    """Least-squares spectra of traces Y [N, C, T] (x10 units) on M [T, 2F'] -> s [N, C, 2F'] and
    the worst relative reconstruction error max|M s - y| / max|y| over all traces."""
    Q, R = np.linalg.qr(M)
    P = np.linalg.solve(R, Q.T)                      # pinv(M), [2F', T]
    N, C, T = Y.shape
    s = np.empty((N, C, M.shape[1]))
    worst = 0.0
    for i in range(0, N, chunk):
        y = np.asarray(Y[i:i + chunk], dtype=np.float64)
        si = y @ P.T
        s[i:i + chunk] = si
        err = np.abs(si @ M.T - y).max(axis=-1) / np.maximum(np.abs(y).max(axis=-1), 1e-30)
        worst = max(worst, float(err.max()))
    return s, worst


def frame_factor(f_bins, from_fs, to_fs):
    """Multiply a spectrum de-embedded by from_fs to get it de-embedded by to_fs instead."""
    return np.exp(2j * np.pi * f_bins * (to_fs - from_fs) * 1e-3)


def frame_rotation(f_bins, from_fs, to_fs, n_channels):
    """Real [D, D] matrix that applies frame_factor to stacked (Re, Im) vectors of n_channels
    channels: s' = R s, and a covariance moves as R Sigma R^T."""
    z = frame_factor(np.asarray(f_bins), from_fs, to_fs)
    n = 2 * z.size
    R1 = np.zeros((n, n))
    i = np.arange(z.size)
    R1[2 * i, 2 * i], R1[2 * i, 2 * i + 1] = z.real, -z.imag
    R1[2 * i + 1, 2 * i], R1[2 * i + 1, 2 * i + 1] = z.imag, z.real
    return np.kron(np.eye(n_channels), R1)


def array_hash(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------- the CNN
class PeriodicBlock(nn.Module):
    """Residual block with circular padding (a periodic cell has no edges)."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, padding_mode="circular", bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, padding_mode="circular", bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.act = nn.GELU()
        self.short = None
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + (x if self.short is None else self.short(x)))


class GeoCNN(nn.Module):
    """Image [B, 1, 64, 64] (0/1) -> S [B, C, F, 2] (real, imaginary) in the model's frame.

    Four stages of `blocks` periodic residual blocks at widths w, 2w, 4w, 8w (the last three start
    with stride 2), global average pooling and a two-layer head. The output is de-standardized with
    the training targets' per-component mean and standard deviation (buffers, set by set_target_stats).
    """

    def __init__(self, n_channels=3, n_bins=50, width=32, blocks=2, hidden=512, dropout=0.1):
        super().__init__()
        self.C, self.F = n_channels, n_bins
        w = [width, 2 * width, 4 * width, 8 * width]
        layers = [nn.Conv2d(1, w[0], 3, 1, 1, padding_mode="circular", bias=False), nn.BatchNorm2d(w[0]), nn.GELU()]
        c_in = w[0]
        for i, c in enumerate(w):
            for j in range(blocks):
                layers.append(PeriodicBlock(c_in, c, stride=2 if (i > 0 and j == 0) else 1))
                c_in = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(c_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_channels * n_bins * 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)          # starts at the training mean spectrum
        self.register_buffer("t_mean", torch.zeros(n_channels * n_bins * 2))
        self.register_buffer("t_std", torch.ones(n_channels * n_bins * 2))

    def set_target_stats(self, mean, std):
        self.t_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.t_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def forward(self, img):
        x = 2.0 * img - 1.0
        h = self.body(x).mean(dim=(-2, -1))
        out = self.head(h) * self.t_std + self.t_mean
        return out.view(-1, self.C, self.F, 2)


def random_symmetry(img, S=None, transpose=False, generator=None):
    """Per-sample random circular shift and 180 degree rotation of img [B, 1, H, W]; with transpose,
    also a random transpose, which swaps channels 0 and 2 (xx, yy) of the targets S [B, C, F, 2]."""
    B, _, H, W = img.shape
    dev = img.device
    sh = torch.randint(0, H, (B,), device=dev, generator=generator)
    sw = torch.randint(0, W, (B,), device=dev, generator=generator)
    ih = (torch.arange(H, device=dev)[None, :] + sh[:, None]) % H
    iw = (torch.arange(W, device=dev)[None, :] + sw[:, None]) % W
    img = img[torch.arange(B, device=dev)[:, None, None], 0, ih[:, :, None], iw[:, None, :]].unsqueeze(1)
    rot = torch.rand(B, device=dev, generator=generator) < 0.5
    img = torch.where(rot[:, None, None, None], img.flip(-1, -2), img)
    if transpose:
        tr = torch.rand(B, device=dev, generator=generator) < 0.5
        img = torch.where(tr[:, None, None, None], img.transpose(-1, -2), img)
        if S is not None:
            S = torch.where(tr[:, None, None, None], S[:, [2, 1, 0]], S)
    return img, S


TTA_SHIFTS = ((0, 0), (4, 4), (0, 4), (4, 0))


@torch.no_grad()
def predict(model, imgs, device, bs=512, tta=True):
    """S [N, C, F] complex (numpy) for images [N, H, W] (0/1), averaged over 180 degree rotations and
    four shifts that are not multiples of the stride (the rest give the same output)."""
    model.eval()
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.as_tensor(np.asarray(imgs[i:i + bs]), dtype=torch.float32, device=device).unsqueeze(1)
        views = [x] if not tta else [torch.roll(v, s, dims=(-2, -1)) for v in (x, x.flip(-1, -2)) for s in TTA_SHIFTS]
        y = torch.stack([model(v) for v in views]).mean(0).double().cpu().numpy()
        out.append(y[..., 0] + 1j * y[..., 1])
    return np.concatenate(out)


# ---------------------------------------------------------------------------- fusion with a window
class GaussianFusion:
    """Posterior mean of the spectrum given a Gaussian prior and the observed window y[0:p].

    Vectors s stack the three channels' valid bins as (Re, Im) pairs: s [N, C * 2F']. The operator
    acts on each channel alike, so M_p = I_C (x) M[0:p]. Sigma is the prior covariance (from
    residuals or from the population), shrunk toward its diagonal by `shrink`. With B = M_p L and
    B^T B = V diag(lam) V^T, the update is s_post = mu + ((r B V) / (lam + sigma^2)) (L V)^T for the
    window residuals r = y[0:p] - M_p mu, so every noise level costs one small product.
    """

    def __init__(self, M, Sigma, shrink=0.0):
        self.M = np.asarray(M, dtype=np.float64)          # [T, 2F'] per channel
        D = Sigma.shape[0]
        self.C = D // self.M.shape[1]
        Sigma = (1.0 - shrink) * Sigma + shrink * np.diag(np.diag(Sigma))
        self.L = np.linalg.cholesky(Sigma + 1e-12 * np.trace(Sigma) / D * np.eye(D))
        self._p, self._w = None, None

    @staticmethod
    def residual_cov(R):
        """Mean (the bias) and covariance of residuals R [N, D] (true - predicted)."""
        bias = R.mean(0)
        Rc = R - bias
        return bias, Rc.T @ Rc / (len(R) - 1)

    def window(self, p):
        """(B V, lam, L V) for the window y[0:p]; lam is the spectrum of B^T B."""
        if self._p != p:
            B = np.kron(np.eye(self.C), self.M[:p]) @ self.L      # [C p, D]
            lam, V = np.linalg.eigh(B.T @ B)
            self._p, self._w = p, (B @ V, np.clip(lam, 0.0, None), self.L @ V)
        return self._w

    def observe(self, s, p):
        """The window y[0:p] of every channel that spectra s [N, D] produce: [N, C p]."""
        N = s.shape[0]
        return (np.ascontiguousarray(s).reshape(N * self.C, -1) @ self.M[:p].T).reshape(N, -1)

    def posterior_cov(self, p, rel_sigma2):
        """Posterior covariance of s given the window y[0:p]: L L^T - (L V) diag(lam / (lam + sigma^2)) (L V)^T.
        Under one prior covariance it is the same for every structure; stopping.py scales it per structure."""
        BV, lam, U = self.window(p)
        s2 = rel_sigma2 * lam.mean()
        return self.L @ self.L.T - (U * (lam / (lam + s2))) @ U.T

    def scale_stats(self, mu, y_obs, p, rel_sigma2, kappa=10.0):
        """Evidence about each structure's prior scale from its window. With B = M_p L = U_B diag(sqrt(lam)) V^T,
        the window residual projected on U_B has components w_j ~ N(0, scale (lam_j + sigma^2)); the directions
        the window measures (lam_j > kappa sigma^2) give q = sum_j w_j^2 / (lam_j + sigma^2), about scale times
        their number. Returns (q [N], number of those directions)."""
        BV, lam, U = self.window(p)
        s2 = rel_sigma2 * lam.mean()
        use = lam > kappa * s2
        w2 = ((y_obs - self.observe(mu, p)) @ BV[:, use]) ** 2 / lam[use]
        return (w2 / (lam[use] + s2)).sum(1), int(use.sum())

    def update(self, mu, y_obs, p, rel_sigma2):
        """Posterior means [N, D] for priors mu [N, D] and observed windows y_obs [N, C p]; the noise
        variance is rel_sigma2 x the mean diagonal of B^T B."""
        BV, lam, U = self.window(p)
        return mu + (((y_obs - self.observe(mu, p)) @ BV) / (lam + rel_sigma2 * lam.mean())) @ U.T


def choose_fusion(M, p, t_end, mu, s_true, y_obs, sigma_grid, shrink_grid, Sigma=None, folds=3, seed=0):
    """Pick the shrinkage and noise level of a fusion at window p on validation structures.

    mu, s_true [N, D]: prior means and true spectra; y_obs [N, C p]: their observed windows. The score
    is the MSE of the predicted traces y[p:t_end], computed exactly from the spectral error through the
    operator's Gram matrix on that span. With Sigma=None the prior covariance is the residual
    covariance, so it is estimated and scored on different folds (cross-fitting); a given Sigma (the
    population prior) is scored on all structures. Returns (shrink, rel_sigma2, scores [shrink, sigma]).
    """
    C = mu.shape[1] // M.shape[1]
    Wspan = M[p:t_end].T @ M[p:t_end]
    N = len(mu)
    if Sigma is None:
        fold = np.empty(N, dtype=int)
        fold[np.random.default_rng(seed).permutation(N)] = np.arange(N) % folds
        splits = [(fold != k, fold == k) for k in range(folds)]
    else:
        splits = [(None, np.ones(N, dtype=bool))]
    scores = np.zeros((len(shrink_grid), len(sigma_grid)))
    for fit, hold in splits:
        if Sigma is None:
            bias, S = GaussianFusion.residual_cov(s_true[fit] - mu[fit])
        else:
            bias, S = 0.0, Sigma
        m = mu[hold] + bias
        for i, lam_s in enumerate(shrink_grid):
            fu = GaussianFusion(M, S, shrink=lam_s)
            BV, lam, U = fu.window(p)
            Z = (y_obs[hold] - fu.observe(m, p)) @ BV
            for j, g in enumerate(sigma_grid):
                E = (m + (Z / (lam + g * lam.mean())) @ U.T - s_true[hold]).reshape(-1, Wspan.shape[0])
                scores[i, j] += float(((E @ Wspan) * E).sum()) / (C * (t_end - p))
    i, j = np.unravel_index(np.argmin(scores), scores.shape)
    return shrink_grid[i], sigma_grid[j], scores / N


# ---------------------------------------------------------------------------- the FD-PINN given the geometry
class GeoFDPINN(FDPINN):
    """The FD-PINN (model/FD_PINN.py, free head) whose correction also sees the geometry CNN's spectrum.

    The linear part is the FD-PINN's: the closed-form estimate of S from the window alone (ridge_init),
    kept fixed. The MLP that predicts the correction gets the whitened window and S_lin, as in the
    FD-PINN, plus geo [B, geo_dim], the CNN's predicted spectrum for the structure, standardized. Only its
    first layer is wider, and its geometry columns start at zero, while everything else starts with the
    FD-PINN's own initial weights and random stream (for the same seed). The untrained model is therefore
    exactly the FD-PINN, and training gives the geometry weight only where it lowers the loss.
    """

    def __init__(self, operator, geo_dim, **kw):
        kw["head"] = "free"
        super().__init__(operator, **kw)
        first = self.inp[0]
        self.geo_dim = int(geo_dim)
        state = torch.get_rng_state()                 # keep the FD-PINN's random stream for training
        wide = nn.Linear(first.in_features + self.geo_dim, first.out_features)
        torch.set_rng_state(state)
        with torch.no_grad():
            wide.weight.zero_()
            wide.weight[:, :first.in_features] = first.weight
            wide.bias.copy_(first.bias)
        self.inp[0] = wide

    def encode(self, prefix, z=None, geo=None):
        z = self.features(prefix) if z is None else z
        x = z[:, self.mlp_idx] if self.mlp_idx is not None else z
        if self.mlp_sees_linear:
            s = self.linear_part(z)
            x = torch.cat([x, torch.cat([s.real, s.imag], -1).flatten(1) / self.slin_scale], 1)
        return self.norm(self.blocks(self.inp(torch.cat([x, geo], 1))))

    def spectrum(self, prefix, geo):
        z = self.features(prefix)
        h = self.encode(prefix, z, geo)
        f = self.op.f_bins
        a = self.s_head(self.head_gain * h).view(prefix.shape[0], self.C, f.numel(), 2)
        S = torch.complex(a[..., 0], a[..., 1])
        S = S * torch.exp(torch.complex(torch.zeros_like(f), -2.0 * math.pi * 1e-3 * f * self.tau_eff))
        if self.skip is not None:
            S = S + self.linear_part(z)
        return S, {}

    def forward(self, prefix, geo, t0=0, t1=None):
        S, params = self.spectrum(prefix, geo)
        return self.op(S, t0, t1), S, params
