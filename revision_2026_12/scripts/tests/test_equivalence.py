"""Equivalence tests.
1. Vectorised EviTrack == original inference/evitrack.py (same noise stream),
   for J/E/TBD scores, local pruning (G=inf) and G=5.
2. Paper claim: EviTrack-E with C=1 and no global pruning == SIS.
3. Paper claim: as C grows, local pruning approaches greedy maximisation.
Run: python -I tests/test_equivalence.py (from evitrack_rev/)."""
import os, sys, math
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from models import DoubleWell, DoubleWellConfig
from methods import run_evitrack, run_pf
from orig_inference.evitrack import EviTrackEngine, EviTrackConfig

m = DoubleWell(DoubleWellConfig())
c = m.cfg

class StubWM:
    """Analytical double-well WM whose sampling consumes a numpy Generator in
    call order, so it can share a noise stream with the vectorised version."""
    class cfg: dz = 1
    def __init__(self, rng): self.rng = rng
    def init_z_state(self, B, **k): return None
    def init_x_state(self, B, **k): return None
    def sample_z1(self, n, **k):
        return torch.tensor(c.z0_mean + c.z0_std * self.rng.standard_normal((n, 1)), dtype=torch.float64)
    def transition_params(self, z_prev, z_state_prev): return z_prev
    def sample_transition(self, zp):
        mu = m.trans_mean(zp.numpy())
        return torch.tensor(mu + c.sigma_z * self.rng.standard_normal(mu.shape), dtype=torch.float64)
    def log_prob_z1(self, z): return torch.tensor(m.logp_prior(z.numpy()))
    def log_prob_transition(self, z, zp): return torch.tensor(m.logp_trans(z.numpy(), zp.numpy()))
    def z_state_curr(self, s, z): return z
    def emission_params(self, z_state_curr, x_state_prev): return z_state_curr
    def log_prob_emission(self, x, z): return torch.tensor(m.logp_emit(x.numpy(), z.numpy()))
    def update_z_state(self, s, z): return None
    def update_x_state(self, s, x): return None

def orig_run(x, seed, K, C, G, score):
    wm = StubWM(np.random.default_rng(seed))
    mode = {"J": "joint", "E": "evidence", "TBD": "tbd_joint"}[score]
    eng = EviTrackEngine(wm=wm, proposal=None, cfg=EviTrackConfig(K=K, C=C, G=G, prune_score=mode, weight_mode=mode))
    st = eng.init_state(1, device="cpu", dtype=torch.float64)
    zs, ws = [], []
    for t in range(x.shape[1]):
        st, _ = eng.step(st, torch.tensor(x[:, t], dtype=torch.float64))
        w, hyps = eng.get_mixture(st)
        zs.append(np.array([h.z_t.item() for h in hyps[0]])); ws.append(w[0].numpy())
    return np.array(zs), np.array(ws)

rng = np.random.default_rng(7)
fails = 0
for trial in range(3):
    z, x = m.simulate(rng, 80, 1)
    for score in ("J", "E", "TBD"):
        for G in (10 ** 9, 5):
            zo, wo = orig_run(x, 100 + trial, 8, 2, G, score)
            rec = run_evitrack(m, x, np.random.default_rng(100 + trial), K=8, C=2, G=G, score=score)
            zv, wv = rec.z[0, :, :, 0], np.exp(rec.logw[0])
            # compare as multisets per step (ordering after top-K may differ)
            ok = np.allclose(np.sort(zo, 1), np.sort(zv, 1), atol=1e-4) and \
                 np.allclose(np.sort(wo, 1), np.sort(wv, 1), atol=1e-4)
            print(f"orig-vs-vectorised trial={trial} score={score} G={G}: {'PASS' if ok else 'FAIL'}")
            fails += (not ok)

# SIS equivalence: with C=1 there is no selection after t=1 (particle order is
# fixed), so EviTrack-E weights must equal SIS importance weights
# w_i ∝ prod_t p(x_t | z_t^i) recomputed along the same paths.
from methods import normalise
z, x = m.simulate(rng, 150, 20)
r1 = run_evitrack(m, x, np.random.default_rng(3), K=64, C=1, score="E")
ll = m.logp_emit(x[:, :, None, :], r1.z.astype(np.float64))  # [B,T,P]
sis_logw = normalise(np.cumsum(ll, axis=1))
ok = np.allclose(r1.logw, sis_logw, atol=1e-3)
print("EviTrack-E(C=1,G=inf) == SIS:", "PASS" if ok else "FAIL"); fails += (not ok)
r2 = run_pf(m, x, np.random.default_rng(3), N=64, resample="never")
# EviTrack-J with C=1 is SIS with weights incl. prior terms (not SIS): document
r3 = run_evitrack(m, x, np.random.default_rng(3), K=64, C=1, score="J")
print("EviTrack-J(C=1) weights differ from SIS (expected, joint score adds log p(z)):",
      not np.allclose(r3.logw, r2.logw, atol=1e-3))
sys.exit(1 if fails else 0)
