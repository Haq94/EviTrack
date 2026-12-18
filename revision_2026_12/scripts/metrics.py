"""Metrics for causal inference engines against the exact grid reference.

All per-trajectory metrics are computed from (particles, normalised weights)
at each step. Aggregation follows the paper: pre-DD and post-DD windows of
+-20 steps around the reference DD time.
"""
from __future__ import annotations
import numpy as np
from scipy.special import logsumexp

LOG2PI = np.log(2 * np.pi)


def basin_mass(rec_z, rec_logw, z_true):
    """Posterior mass on the correct basin (sign of the true z_t; all dims)."""
    w = np.exp(rec_logw)  # [B,T,P]
    corr = np.all(np.sign(rec_z) == np.sign(z_true)[:, :, None, :], axis=-1)
    return (w * corr).sum(-1)  # [B,T]


def correct_present(rec_z, rec_logw, z_true, wmin=1e-12):
    corr = np.all(np.sign(rec_z) == np.sign(z_true)[:, :, None, :], axis=-1)
    alive = np.exp(rec_logw) > wmin
    return (corr & alive).any(-1)  # [B,T]


def n_unique_basins(rec_z, rec_logw, wmin=1e-12):
    """Number of distinct sign patterns among particles with weight > wmin."""
    s = (rec_z >= 0).astype(np.int64)
    code = (s * (2 ** np.arange(s.shape[-1]))).sum(-1)  # [B,T,P]
    alive = np.exp(rec_logw) > wmin
    B, T, P = code.shape
    out = np.zeros((B, T), dtype=np.int64)
    maxc = 2 ** s.shape[-1]
    for c in range(maxc):
        out += ((code == c) & alive).any(-1)
    return out


def latent_mse(rec_z, rec_logw, z_true):
    w = np.exp(rec_logw)[..., None]
    m = (w * rec_z).sum(2)
    return ((m - z_true) ** 2).sum(-1)


def w1_to_grid(rec_z, rec_logw, filt, zgrid):
    """1-D Wasserstein-1 between weighted particles and grid posterior, dim 0."""
    B, T, P, _ = rec_z.shape
    cdf_g = np.cumsum(filt[:, :, 0, :], -1)  # [B,T,G]
    zs = rec_z[..., 0]
    w = np.exp(rec_logw)
    # particle CDF evaluated on the grid
    order = np.argsort(zs, -1)
    zs_s = np.take_along_axis(zs, order, -1)
    w_s = np.take_along_axis(w, order, -1)
    cw = np.cumsum(w_s, -1)
    out = np.zeros((B, T))
    h = zgrid[1] - zgrid[0]
    for b in range(B):
        for t in range(T):
            k = np.searchsorted(zs_s[b, t], zgrid, side="right")
            cp = np.where(k > 0, cw[b, t][np.maximum(k - 1, 0)], 0.0)
            out[b, t] = np.abs(cp - cdf_g[b, t]).sum() * h
    return out


def predictive_ll(model, rec_z, rec_logw, x, H, ts, M=20, seed=0):
    """Mixture predictive log density log p(x_{t+H} | x_{1:t}) estimated with
    M transition rollouts per particle: logsumexp_i [log w_i + log mean_m
    N(x_{t+H}; h(z^{(i,m)}_{t+H}), sigma_x^2)]. Returns [B, len(ts)].
    Also returns predictive-mean squared error."""
    rng = np.random.default_rng(seed)
    B, T, P, dz = rec_z.shape
    pll = np.full((B, len(ts)), np.nan)
    mse = np.full((B, len(ts)), np.nan)
    for i, t in enumerate(ts):
        if t + H >= T:
            continue
        z = np.repeat(rec_z[:, t].astype(np.float64)[:, :, None, :], M, axis=2)  # [B,P,M,dz]
        for _ in range(H):
            z = model.sample_trans(rng, z)
        xf = x[:, t + H][:, None, None, :]
        le = model.logp_emit(xf, z)  # [B,P,M]
        lp = logsumexp(le, axis=2) - np.log(M)
        pll[:, i] = logsumexp(rec_logw[:, t].astype(np.float64) + lp, axis=1)
        mean = (np.exp(rec_logw[:, t])[:, :, None] * model.emit_mean(z).mean(2)).sum(1)
        mse[:, i] = np.nansum((mean - x[:, t + H]) ** 2, -1)
    return pll, mse


def window_masks(t_dd, T, half=20):
    """pre-DD: t in [t_dd-half, t_dd); post: [t_dd, t_dd+half]; 1-indexed t_dd
    converted to 0-indexed steps."""
    B = t_dd.shape[0]
    tt = np.arange(T)[None, :]
    td0 = (t_dd - 1)[:, None]
    pre = (tt >= td0 - half) & (tt < td0)
    post = (tt >= td0) & (tt <= td0 + half)
    return pre, post
