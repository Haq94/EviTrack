"""State-space models for the EviTrack revision campaign.

All models are vectorised over leading axes. Latent z has trailing dim dz;
observations x have trailing dim dx. Missing observations are NaN.

DoubleWell reproduces data/synthetic_tasks/doublewell_1d.py from the original
EviTrack repository exactly (drift uses grad U = 4V/a^4 z (z^2 - a^2)).
Extensions (campaign additions): asymmetric wells/prior, D-dimensional
independent double wells, observation occlusion windows.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import numpy as np

LOG2PI = np.log(2 * np.pi)


@dataclass
class DoubleWellConfig:
    a: float = 3.0
    V: float = 0.06
    dt: float = 1.0
    sigma_z: float = 0.05
    d: float = 2.0
    n: int = 1
    sigma_x: float = 0.12
    z0_mean: float = 0.0
    z0_std: float = 1.0
    dz: int = 1
    # asymmetry (campaign extension): linear tilt b*z added to the potential,
    # so U(z) = V/a^4 (z^2-a^2)^2 + tilt*z  -> grad adds `tilt`.
    tilt: float = 0.0
    # occlusion windows (campaign extension): list of (start, end) 1-indexed,
    # inclusive-exclusive, during which x_t is unobserved.
    occlusions: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class DoubleWell:
    def __init__(self, cfg: DoubleWellConfig):
        self.cfg = cfg
        self.dz = cfg.dz
        self.dx = cfg.dz

    # ---- dynamics ----
    def trans_mean(self, z):
        c = self.cfg
        grad = (4.0 * c.V / c.a ** 4) * z * (z ** 2 - c.a ** 2) + c.tilt
        return z - grad * c.dt

    def emit_mean(self, z):
        c = self.cfg
        out = np.where(np.abs(z) <= c.d, z ** (2 * c.n), z)
        return out

    # ---- sampling ----
    def sample_prior(self, rng, shape):
        c = self.cfg
        return c.z0_mean + c.z0_std * rng.standard_normal(shape + (self.dz,))

    def sample_trans(self, rng, z):
        return self.trans_mean(z) + self.cfg.sigma_z * rng.standard_normal(z.shape)

    # ---- densities (summed over trailing dim) ----
    def logp_prior(self, z):
        c = self.cfg
        r = (z - c.z0_mean) / c.z0_std
        return np.sum(-0.5 * r ** 2 - np.log(c.z0_std) - 0.5 * LOG2PI, axis=-1)

    def logp_trans(self, z, z_prev):
        c = self.cfg
        r = (z - self.trans_mean(z_prev)) / c.sigma_z
        return np.sum(-0.5 * r ** 2 - np.log(c.sigma_z) - 0.5 * LOG2PI, axis=-1)

    def logp_emit(self, x, z):
        """x broadcastable to z. NaN x contributes 0 (missing)."""
        c = self.cfg
        r = (x - self.emit_mean(z)) / c.sigma_x
        ll = -0.5 * r ** 2 - np.log(c.sigma_x) - 0.5 * LOG2PI
        ll = np.where(np.isnan(x), 0.0, ll)
        return np.sum(ll, axis=-1)

    # ---- data ----
    def simulate(self, rng, T, B=1):
        z = np.empty((B, T, self.dz))
        x = np.empty((B, T, self.dx))
        z[:, 0] = self.sample_prior(rng, (B,))
        for t in range(1, T):
            z[:, t] = self.sample_trans(rng, z[:, t - 1])
        x[:] = self.emit_mean(z) + self.cfg.sigma_x * rng.standard_normal(z.shape)
        for (s, e) in self.cfg.occlusions:
            x[:, s - 1:e - 1] = np.nan
        return z, x


class GridFilter:
    """Exact (to quadrature) filtering/prediction for 1-D models, applied per
    latent dimension (exact for the independent D-dim double well).
    Used as the reference posterior."""

    def __init__(self, model: DoubleWell, zmin=-4.5, zmax=4.5, G=1200):
        self.m = model
        self.z = np.linspace(zmin, zmax, G)
        self.dzg = self.z[1] - self.z[0]
        c = model.cfg
        mu = model.trans_mean(self.z)
        diff = self.z[:, None] - mu[None, :]
        K = np.exp(-0.5 * diff ** 2 / c.sigma_z ** 2) / np.sqrt(2 * np.pi * c.sigma_z ** 2)
        self.K = K * self.dzg  # column-stochastic approx
        self.K /= self.K.sum(axis=0, keepdims=True)
        self.hz = model.emit_mean(self.z)

    def run(self, x):
        """x: [T, dx]. Returns filt [T, dz, G], pred [T, dz, G] (pred[t] = p(z_t|x_<t)),
        loglik increments [T] (log p(x_t | x_<t))."""
        c = self.m.cfg
        T = x.shape[0]
        D = self.m.dz
        G = self.z.size
        p0 = np.exp(-0.5 * ((self.z - c.z0_mean) / c.z0_std) ** 2)
        p0 /= p0.sum()
        filt = np.empty((T, D, G))
        pred = np.empty((T, D, G))
        inc = np.zeros(T)
        for k in range(D):
            p = p0.copy()
            for t in range(T):
                pred[t, k] = p
                xt = x[t, k]
                if np.isnan(xt):
                    pf = p
                else:
                    L = np.exp(-0.5 * (xt - self.hz) ** 2 / c.sigma_x ** 2) / np.sqrt(2 * np.pi * c.sigma_x ** 2)
                    s = np.sum(L * p)
                    inc[t] += np.log(max(s, 1e-300))
                    pf = L * p / max(s, 1e-300)
                filt[t, k] = pf
                p = self.K @ pf
        return filt, pred, inc

    def smooth(self, x, filt, pred):
        """Forward-backward smoothing marginals [T, dz, G] (non-causal reference)."""
        T, D, G = filt.shape
        sm = np.empty_like(filt)
        for k in range(D):
            sm[-1, k] = filt[-1, k]
            for t in range(T - 2, -1, -1):
                ratio = sm[t + 1, k] / np.maximum(pred[t + 1, k], 1e-300)
                sm[t, k] = filt[t, k] * (self.K.T @ ratio)
                sm[t, k] /= sm[t, k].sum()
        return sm

    def predictive_logpdf(self, filt_t, x_future, H):
        """log p(x_{t+H} | x_{1:t}) for one time t; filt_t [D,G]; x_future [dx]."""
        c = self.m.cfg
        out = 0.0
        for k in range(self.m.dz):
            p = filt_t[k]
            for _ in range(H):
                p = self.K @ p
            xt = x_future[k]
            if np.isnan(xt):
                continue
            L = np.exp(-0.5 * (xt - self.hz) ** 2 / c.sigma_x ** 2) / np.sqrt(2 * np.pi * c.sigma_x ** 2)
            out += np.log(max(np.sum(L * p), 1e-300))
        return out

    def disambiguation_time(self, filt, z_true, tau_prob=0.9, mode="correct"):
        """First 1-indexed t where posterior mass on the correct basin (sign of
        true z_t per dim; all dims must satisfy) exceeds tau_prob.
        mode="massdiff": original code's |P+ - P-| > tau (sign-agnostic).
        Returns -1 if never."""
        pos = self.z >= 0
        T, D, _ = filt.shape
        Ppos = filt[:, :, pos].sum(-1)  # [T, D]
        if mode == "massdiff":
            ok = np.all(np.abs(2 * Ppos - 1) > tau_prob, axis=1)
        else:
            sgn = z_true >= 0
            Pc = np.where(sgn, Ppos, 1 - Ppos)
            ok = np.all(Pc > tau_prob, axis=1)
        idx = np.flatnonzero(ok)
        return int(idx[0] + 1) if idx.size else -1
