"""Causal sequential inference engines, vectorised over trajectories (B) and
particles/hypotheses (P). Every engine is called with the same model and
observation array and returns per-step particle sets and normalised weights.

EviTrack follows inference/evitrack.py from the original repository:
  t=1: draw K hypotheses from the prior;
  t>1: each parent draws C children from the transition; scores accumulate;
       global step (t % G == 0): keep top-K of all K*C children by score;
       otherwise: keep the best child of each parent (local pruning).
  Prediction weights: softmax of the same score (weight_mode == prune_score).
Baselines (campaign additions): SIS, bootstrap PF (ESS-adaptive and
every-step), auxiliary PF, resample-move PF (lag-L independent MH
rejuvenation), locally-optimal (guided) PF, beam search (= EviTrack with G=1),
random beam control.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.special import logsumexp

LOG2PI = np.log(2 * np.pi)


def normalise(logw):
    return logw - logsumexp(logw, axis=-1, keepdims=True)


def ess(logw_norm):
    return 1.0 / np.sum(np.exp(2 * logw_norm), axis=-1)


def systematic_resample(rng, logw_norm):
    """logw_norm [B,P] -> idx [B,P]"""
    B, P = logw_norm.shape
    w = np.exp(logw_norm)
    cs = np.cumsum(w, axis=1)
    cs[:, -1] = 1.0
    u = (rng.random((B, 1)) + np.arange(P)[None, :]) / P
    idx = np.empty((B, P), dtype=np.int64)
    for b in range(B):
        idx[b] = np.searchsorted(cs[b], u[b])
    return np.minimum(idx, P - 1)


def take(arr, idx):
    """arr [B,P,...], idx [B,Q] -> [B,Q,...]"""
    return np.take_along_axis(arr, idx.reshape(idx.shape + (1,) * (arr.ndim - 2)), axis=1)


class Recorder:
    def __init__(self, B, T, P, dz, keep_history=False):
        self.z = np.zeros((B, T, P, dz), dtype=np.float32)
        self.logw = np.zeros((B, T, P), dtype=np.float32)
        self.ess = np.zeros((B, T), dtype=np.float32)
        self.cost = dict(transition=0, emission=0)
        self.wall = 0.0

    def rec(self, t, z, logw):
        self.z[:, t] = z
        self.logw[:, t] = logw
        self.ess[:, t] = ess(logw)


# ---------------------------------------------------------------- EviTrack
def run_evitrack(model, x, rng, K=32, C=2, G=10 ** 9, score="J", sigma_bg=1.0,
                 local="best"):
    """local: "best" (EviTrack) or "random" (random-beam control)."""
    B, T, _ = x.shape
    dz = model.dz
    rec = Recorder(B, T, K, dz)
    t0 = time.perf_counter()

    def bg_init(z):
        return np.sum(-0.5 * (z / sigma_bg) ** 2 - np.log(sigma_bg) - 0.5 * LOG2PI, -1)

    def bg_trans(z, zp):
        return np.sum(-0.5 * ((z - zp) / sigma_bg) ** 2 - np.log(sigma_bg) - 0.5 * LOG2PI, -1)

    # t = 1
    z = model.sample_prior(rng, (B, K))
    le = model.logp_emit(x[:, 0][:, None, :], z)
    lp = model.logp_prior(z)
    S = {"J": le + lp, "E": le, "TBD": le + lp - bg_init(z)}[score]
    rec.cost["emission"] += B * K
    # original code applies a global top-K at t=1, which orders hypotheses by
    # score; we sort too so that noise streams align in the equivalence test.
    o = np.argsort(-S, axis=1, kind="stable")
    z, S = take(z, o), np.take_along_axis(S, o, axis=1)
    rec.rec(0, z, normalise(S))
    for t in range(1, T):
        zc = np.repeat(z, C, axis=1)  # [B, K*C, dz] parents repeated
        Sc = np.repeat(S, C, axis=1)
        zn = model.sample_trans(rng, zc)
        le = model.logp_emit(x[:, t][:, None, :], zn)
        rec.cost["transition"] += B * K * C
        rec.cost["emission"] += B * K * C
        if score == "J":
            Sn = Sc + le + model.logp_trans(zn, zc)
        elif score == "E":
            Sn = Sc + le
        else:
            Sn = Sc + le + model.logp_trans(zn, zc) - bg_trans(zn, zc)
        if (t + 1) % G == 0:
            idx = np.argsort(-Sn, axis=1)[:, :K]
        else:
            g = Sn.reshape(B, K, C)
            if local == "best":
                j = np.argmax(g, axis=2)
            else:
                j = rng.integers(0, C, size=(B, K))
            idx = np.arange(K)[None, :] * C + j
        z = take(zn, idx)
        S = np.take_along_axis(Sn, idx, axis=1)
        rec.rec(t, z, normalise(S))
    rec.wall = time.perf_counter() - t0
    return rec


# ---------------------------------------------------------------- particle filters
def run_pf(model, x, rng, N=64, resample="ess", ess_frac=0.5):
    """resample in {"never" (SIS), "ess", "always"}"""
    B, T, _ = x.shape
    rec = Recorder(B, T, N, model.dz)
    t0 = time.perf_counter()
    z = model.sample_prior(rng, (B, N))
    logw = normalise(model.logp_emit(x[:, 0][:, None, :], z))
    rec.cost["emission"] += B * N
    rec.rec(0, z, logw)
    for t in range(1, T):
        if resample == "always" or (resample == "ess" and True):
            e = ess(logw)
            do = np.ones(B, bool) if resample == "always" else (e < ess_frac * N)
            if do.any():
                idx = systematic_resample(rng, logw[do])
                z[do] = take(z[do], idx)
                logw[do] = -np.log(N)
        z = model.sample_trans(rng, z)
        logw = normalise(logw + model.logp_emit(x[:, t][:, None, :], z))
        rec.cost["transition"] += B * N
        rec.cost["emission"] += B * N
        rec.rec(t, z, logw)
    rec.wall = time.perf_counter() - t0
    return rec


def run_apf(model, x, rng, N=64):
    """Auxiliary PF (Pitt & Shephard 1999), first-stage weights use the
    emission likelihood at the transition mean; resample every step."""
    B, T, _ = x.shape
    rec = Recorder(B, T, N, model.dz)
    t0 = time.perf_counter()
    z = model.sample_prior(rng, (B, N))
    logw = normalise(model.logp_emit(x[:, 0][:, None, :], z))
    rec.cost["emission"] += B * N
    rec.rec(0, z, logw)
    for t in range(1, T):
        xt = x[:, t][:, None, :]
        mu = model.trans_mean(z)
        lfirst = model.logp_emit(xt, mu)
        idx = systematic_resample(rng, normalise(logw + lfirst))
        zp = take(z, idx)
        lf = np.take_along_axis(lfirst, idx, axis=1)
        z = model.sample_trans(rng, zp)
        logw = normalise(model.logp_emit(xt, z) - lf)
        rec.cost["transition"] += B * N
        rec.cost["emission"] += 2 * B * N
        rec.rec(t, z, logw)
    rec.wall = time.perf_counter() - t0
    return rec


def run_resample_move(model, x, rng, N=64, L=10, n_moves=2, ess_frac=0.5):
    """Bootstrap PF + rejuvenation: after resampling, each particle proposes a
    fresh lag-L path z_{t-L+1:t} from the transition prior conditioned on
    z_{t-L} (independent Metropolis-Hastings), accepted with probability
    min(1, exp(sum_lag loglik_new - sum_lag loglik_old)). This targets the
    filtering path posterior and can move a particle between wells."""
    B, T, _ = x.shape
    rec = Recorder(B, T, N, model.dz)
    t0 = time.perf_counter()
    hist = np.zeros((B, N, T, model.dz))
    z = model.sample_prior(rng, (B, N))
    hist[:, :, 0] = z
    logw = normalise(model.logp_emit(x[:, 0][:, None, :], z))
    rec.cost["emission"] += B * N
    rec.rec(0, z, logw)
    for t in range(1, T):
        z = model.sample_trans(rng, z)
        hist[:, :, t] = z
        logw = normalise(logw + model.logp_emit(x[:, t][:, None, :], z))
        rec.cost["transition"] += B * N
        rec.cost["emission"] += B * N
        e = ess(logw)
        do = e < ess_frac * N
        if do.any():
            idx = systematic_resample(rng, logw[do])
            hist[do] = take(hist[do], idx)
            logw[do] = -np.log(N)
            s = max(0, t - L + 1)
            sub = hist[do]  # [b, N, T, dz]
            xs = x[do][:, None, s:t + 1, :]
            for _ in range(n_moves):
                old = sub[:, :, s:t + 1]
                ll_old = model.logp_emit(xs, old).sum(-1)
                new = np.empty_like(old)
                prev = sub[:, :, s - 1] if s > 0 else None
                for j in range(t + 1 - s):
                    if prev is None:
                        new[:, :, j] = model.sample_prior(rng, new.shape[:2])
                    else:
                        new[:, :, j] = model.sample_trans(rng, prev)
                    prev = new[:, :, j]
                ll_new = model.logp_emit(xs, new).sum(-1)
                acc = np.log(rng.random(ll_new.shape)) < (ll_new - ll_old)
                sub[:, :, s:t + 1] = np.where(acc[..., None, None], new, old)
                nb = int(do.sum())
                rec.cost["transition"] += nb * N * (t + 1 - s)
                rec.cost["emission"] += nb * N * (t + 1 - s)
            hist[do] = sub
            z = hist[:, :, t].copy()
        rec.rec(t, z, logw)
    rec.wall = time.perf_counter() - t0
    return rec


def run_guided_pf(model, x, rng, N=64, Q=33, width=5.0, ess_frac=0.5):
    """Locally optimal proposal p(z_t | z_{t-1}, x_t), computed by quadrature on
    a Q-point grid spanning mu +- width*sigma_z per latent dim (dims are
    independent). Incremental weight = log p(x_t | z_{t-1})."""
    B, T, _ = x.shape
    c = model.cfg
    rec = Recorder(B, T, N, model.dz)
    t0 = time.perf_counter()
    off = np.linspace(-width, width, Q) * c.sigma_z
    h = off[1] - off[0]
    z = model.sample_prior(rng, (B, N))
    logw = normalise(model.logp_emit(x[:, 0][:, None, :], z))
    rec.cost["emission"] += B * N
    rec.rec(0, z, logw)
    for t in range(1, T):
        e = ess(logw)
        do = e < ess_frac * N
        if do.any():
            idx = systematic_resample(rng, logw[do])
            z[do] = take(z[do], idx)
            logw[do] = -np.log(N)
        mu = model.trans_mean(z)  # [B,N,dz]
        grid = mu[..., None] + off  # [B,N,dz,Q]
        lp = -0.5 * (off / c.sigma_z) ** 2 - np.log(c.sigma_z) - 0.5 * LOG2PI
        xt = x[:, t][:, None, :, None]
        r = (xt - model.emit_mean(grid)) / c.sigma_x
        le = -0.5 * r ** 2 - np.log(c.sigma_x) - 0.5 * LOG2PI
        le = np.where(np.isnan(xt), 0.0, le)
        lj = lp + le + np.log(h)  # [B,N,dz,Q]
        lnorm = logsumexp(lj, axis=-1)  # [B,N,dz]
        pr = np.exp(lj - lnorm[..., None])
        cs = np.cumsum(pr, -1)
        u = rng.random(cs.shape[:-1] + (1,))
        k = np.minimum((cs < u).sum(-1), Q - 1)
        z = np.take_along_axis(grid, k[..., None], -1)[..., 0] + (rng.random(k.shape) - 0.5) * h
        logw = normalise(logw + lnorm.sum(-1))
        rec.cost["transition"] += B * N * Q
        rec.cost["emission"] += B * N * Q
        rec.rec(t, z, logw)
    rec.wall = time.perf_counter() - t0
    return rec


def run_method(name, spec, model, x, seed):
    rng = np.random.default_rng(seed)
    kind = spec["kind"]
    kw = {k: v for k, v in spec.items() if k != "kind"}
    if kind == "evitrack":
        return run_evitrack(model, x, rng, **kw)
    if kind == "pf":
        return run_pf(model, x, rng, **kw)
    if kind == "apf":
        return run_apf(model, x, rng, **kw)
    if kind == "rm":
        return run_resample_move(model, x, rng, **kw)
    if kind == "guided":
        return run_guided_pf(model, x, rng, **kw)
    raise ValueError(kind)
