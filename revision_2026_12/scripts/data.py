"""Dataset construction with an exact grid reference posterior, batched.

Delayed-disambiguation (DD) time follows the original repository
(data/doublewell_1d_dataset.py, estimate_disambiguation_time_quadrature):
first t with |P(z_t>=0|x_{1:t}) - P(z_t<0|x_{1:t})| > tau, tau=0.8 (i.e. the
filtering mass on one basin exceeds 0.9). The paper text describes this as
"posterior probability of the correct basin exceeds tau"; we record both and
report the discrepancy.
For D-dim models the DD time is the first t at which every dimension has
disambiguated.
"""
from __future__ import annotations
import numpy as np


class BatchedGrid:
    def __init__(self, model, zmin=-4.5, zmax=4.5, G=900):
        self.m = model
        c = model.cfg
        self.z = np.linspace(zmin, zmax, G)
        self.h = self.z[1] - self.z[0]
        mu = model.trans_mean(self.z)
        diff = self.z[:, None] - mu[None, :]
        K = np.exp(-0.5 * diff ** 2 / c.sigma_z ** 2)
        K /= K.sum(axis=0, keepdims=True)
        self.K = K  # K[i,j] = p(z_i | z_j)
        self.hz = model.emit_mean(self.z)
        p0 = np.exp(-0.5 * ((self.z - c.z0_mean) / c.z0_std) ** 2)
        self.p0 = p0 / p0.sum()
        self._KH = {}

    def lik(self, x):
        """x [...] -> L [..., G] (NaN -> ones)"""
        c = self.m.cfg
        L = np.exp(-0.5 * (x[..., None] - self.hz) ** 2 / c.sigma_x ** 2) / np.sqrt(2 * np.pi * c.sigma_x ** 2)
        return np.where(np.isnan(x)[..., None], 1.0, L)

    def filter(self, x):
        """x [B,T,D] -> filt [B,T,D,G] float32, loginc [B,T]"""
        B, T, D = x.shape
        G = self.z.size
        filt = np.empty((B, T, D, G), dtype=np.float32)
        loginc = np.zeros((B, T))
        p = np.broadcast_to(self.p0, (B * D, G)).copy()  # rows
        xs = x.transpose(0, 2, 1).reshape(B * D, T)
        for t in range(T):
            L = self.lik(xs[:, t])
            q = L * p
            s = q.sum(1)
            obs = ~np.isnan(xs[:, t])
            li = np.where(obs, np.log(np.maximum(s, 1e-300)), 0.0)
            loginc[:, t] = li.reshape(B, D).sum(1)
            q /= np.maximum(s, 1e-300)[:, None]
            filt[:, t] = q.reshape(B, D, G)
            p = q @ self.K.T
        return filt, loginc

    def KH(self, H):
        if H not in self._KH:
            self._KH[H] = np.linalg.matrix_power(self.K, H)
        return self._KH[H]

    def predictive_logpdf(self, filt, x, H, ts):
        """log p(x_{t+H} | x_{1:t}) for 0-indexed t in ts; filt [B,T,D,G];
        returns [B, len(ts)]"""
        KH = self.KH(H)
        B = filt.shape[0]
        out = np.zeros((B, len(ts)))
        for i, t in enumerate(ts):
            if t + H >= x.shape[1]:
                out[:, i] = np.nan
                continue
            p = filt[:, t].astype(np.float64) @ KH.T  # [B,D,G]
            L = self.lik(x[:, t + H])  # [B,D,G]
            out[:, i] = np.log(np.maximum((p * L).sum(-1), 1e-300)).sum(-1)
        return out

    def pos_mass(self, filt):
        return filt[..., self.z >= 0].sum(-1)  # [B,T,D]


def dd_time(pos_mass, z_true, tau=0.8, mode="massdiff"):
    """pos_mass [B,T,D]; returns [B] 1-indexed DD time (-1 never)."""
    if mode == "massdiff":
        ok = np.all(np.abs(2 * pos_mass - 1) > tau, axis=2)
    else:
        Pc = np.where(z_true >= 0, pos_mass, 1 - pos_mass)
        ok = np.all(Pc > tau, axis=2)
    out = np.full(ok.shape[0], -1)
    has = ok.any(1)
    out[has] = ok[has].argmax(1) + 1
    return out


def build_binned_dataset(model, T, bins, per_bin, seed=0, batch=400, tau=0.8,
                         max_batches=400, grid_kw=None, verbose=True):
    """Simulate until each DD bin (lo, hi) (lo <= t_DD < hi) has per_bin
    trajectories. Returns dict with x, z, t_dd, t_dd_correct09, bin, seeds."""
    grid = BatchedGrid(model, **(grid_kw or {}))
    rng = np.random.default_rng(seed)
    got = {b: [] for b in bins}
    n_sim = 0
    for it in range(max_batches):
        z, x = model.simulate(rng, T, batch)
        filt, _ = grid.filter(x)
        pm = grid.pos_mass(filt)
        td = dd_time(pm, z, tau=tau, mode="massdiff")
        tdc = dd_time(pm, z, tau=0.9, mode="correct")
        n_sim += batch
        for i in range(batch):
            for b in bins:
                if b[0] <= td[i] < b[1] and len(got[b]) < per_bin:
                    got[b].append((x[i], z[i], td[i], tdc[i]))
        if verbose:
            print(f"[data] sims={n_sim} " + " ".join(f"{b}:{len(v)}" for b, v in got.items()), flush=True)
        if all(len(v) >= per_bin for v in got.values()):
            break
    X, Z, TD, TDC, BIN = [], [], [], [], []
    for bi, b in enumerate(bins):
        for (xi, zi, ti, tci) in got[b]:
            X.append(xi); Z.append(zi); TD.append(ti); TDC.append(tci); BIN.append(bi)
    return dict(x=np.array(X), z=np.array(Z), t_dd=np.array(TD), t_dd_correct09=np.array(TDC),
                bin=np.array(BIN), bins=np.array(bins), n_simulated=n_sim,
                data_seed=seed, tau=tau)
