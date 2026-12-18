"""Round 4 (Dec 18): univariate nonstationary growth model (UNGM), the standard bimodal benchmark for
particle filters (Kitagawa 1987; Gordon, Salmond & Smith 1993; Carlin et al. 1992).

    x_t = x_{t-1}/2 + 25 x_{t-1}/(1 + x_{t-1}^2) + 8 cos(1.2 t) + v_t,   v_t ~ N(0, 10)
    y_t = x_t^2 / 20 + w_t,                                              w_t ~ N(0, 1)
    x_0 ~ N(0, 5)

y only sees x^2, so the sign of x is ambiguous at every step and is resolved through the dynamics
(the cos forcing breaks the symmetry).  The engines in methods.py are time-homogeneous, so time is
carried as a second, deterministic state coordinate tau (tau_0 = 0, tau_t = tau_{t-1} + 1).  Every
hypothesis shares the same tau, so it adds the same constant to every score and changes no ranking or
weight.  GuidedPF is left out (it assumes the double-well emission).

Reference: exact grid filter on x (G points on [-L, L]), shared across trajectories per step.
Metrics per trajectory, averaged over t = 1..T:
  BA      = posterior mass on the true sign of x_t (method),   BA_ref the same for the grid filter
  |BA-ref| mean absolute gap to the grid filter's sign mass
  RMSE    = |posterior mean - grid posterior mean|  (error w.r.t. the exact filter, not the truth)
  amb_BA  = BA restricted to "ambiguous" steps, where the grid filter has 0.1 < P(x>0) < 0.9 at the
            previous step (the steps where keeping both signs matters)

python ungm.py data ; python ungm.py infer --seeds 0-4 --only ... ; python ungm.py agg
"""
import argparse, json, os, sys, time
import numpy as np
EVI = "/home/user/campaign/code/evitrack_rev"
sys.path.insert(0, EVI)
from methods import run_method  # noqa: E402
import run as R  # noqa: E402

LOG2PI = np.log(2 * np.pi)
QV, RW, P0 = 10.0, 1.0, 5.0


class UNGM:
    dz, dx = 2, 1

    def f(self, z):
        x, tau = z[..., :1], z[..., 1:]
        return x / 2 + 25 * x / (1 + x ** 2) + 8 * np.cos(1.2 * (tau + 1))

    def trans_mean(self, z):
        return np.concatenate([self.f(z), z[..., 1:] + 1], -1)

    def emit_mean(self, z):
        return z[..., :1] ** 2 / 20

    def sample_prior(self, rng, shape):
        x = np.sqrt(P0) * rng.standard_normal(shape + (1,))
        return np.concatenate([x, np.zeros_like(x)], -1)

    def sample_trans(self, rng, z):
        m = self.trans_mean(z)
        m[..., :1] += np.sqrt(QV) * rng.standard_normal(m[..., :1].shape)
        return m

    def logp_prior(self, z):
        x = z[..., 0]
        return -0.5 * x ** 2 / P0 - 0.5 * np.log(P0) - 0.5 * LOG2PI

    def logp_trans(self, z, zp):
        r = z[..., 0] - self.f(zp)[..., 0]
        return -0.5 * r ** 2 / QV - 0.5 * np.log(QV) - 0.5 * LOG2PI

    def logp_emit(self, x, z):
        r = x[..., 0] - self.emit_mean(z)[..., 0]
        ll = -0.5 * r ** 2 / RW - 0.5 * np.log(RW) - 0.5 * LOG2PI
        return np.where(np.isnan(x[..., 0]), 0.0, ll)

    def simulate(self, rng, T, B):
        z = np.zeros((B, T, 2)); z[:, 0] = self.sample_prior(rng, (B,))
        for t in range(1, T):
            z[:, t] = self.sample_trans(rng, z[:, t - 1])
        y = self.emit_mean(z) + np.sqrt(RW) * rng.standard_normal((B, T, 1))
        return z, y


def grid_filter(y, G=1601, L=40.0):
    """Exact (grid) filter. Returns P(x_t>0 | y_1:t) [B,T] and posterior mean [B,T]."""
    B, T, _ = y.shape
    g = np.linspace(-L, L, G); dg = g[1] - g[0]
    m = UNGM()
    def lik(t):
        r = y[:, t, 0][:, None] - g[None, :] ** 2 / 20
        return np.exp(-0.5 * r ** 2 / RW)
    p = np.exp(-0.5 * g ** 2 / P0)[None, :] * lik(0); p /= p.sum(1, keepdims=True)
    pos = np.zeros((B, T)); mean = np.zeros((B, T))
    pos[:, 0] = p[:, g > 0].sum(1); mean[:, 0] = p @ g
    for t in range(1, T):
        mu = m.f(np.stack([g, np.full(G, t - 1.0)], -1))[:, 0]           # mean from each grid point
        K = np.exp(-0.5 * (g[None, :] - mu[:, None]) ** 2 / QV)          # [from, to]
        K /= K.sum(1, keepdims=True)
        p = (p @ K) * lik(t); p /= p.sum(1, keepdims=True)
        pos[:, t] = p[:, g > 0].sum(1); mean[:, t] = p @ g
    return pos, mean


SUITE = {k: v for k, v in R.suites()["main"].items() if v["kind"] != "guided"}
SUITE.update({k: v for k, v in R.suites()["compute"].items()})
SUITE.update({"RandomBeam-K128": dict(kind="evitrack", K=128, C=2, score="J", local="random"),
              "EviTrack-E-K128": dict(kind="evitrack", K=128, C=2, score="E"),
              "APF-N256": dict(kind="apf", N=256),
              "EviTrack-J-K128-G5": dict(kind="evitrack", K=128, C=2, G=5, score="J"),
              "EviTrack-J-K128-G1": dict(kind="evitrack", K=128, C=2, G=1, score="J"),
              "EviTrack-J-K128-C8": dict(kind="evitrack", K=128, C=8, score="J"), "ResampleMove-N256": dict(kind="rm", N=256, L=10, n_moves=2)})
# round-4 ablation: beam size under global pruning every step, and pruning interval at K=128
SUITE.update({f"EviTrack-J-K{k}-G1": dict(kind="evitrack", K=k, C=2, G=1, score="J") for k in (8, 32, 512)})
SUITE.update({f"EviTrack-J-K128-G{g}": dict(kind="evitrack", K=128, C=2, G=g, score="J") for g in (2, 10, 20)})


def cmd_data(a):
    rng = np.random.default_rng(a.data_seed)
    z, y = UNGM().simulate(rng, a.T, a.B)
    t0 = time.time(); pos, mean = grid_filter(y)
    os.makedirs(a.root, exist_ok=True)
    np.savez_compressed(os.path.join(a.root, "dataset.npz"), z=z, y=y, pos_ref=pos, mean_ref=mean)
    sgn = z[..., 0] > 0
    ba_ref = np.where(sgn, pos, 1 - pos)
    amb = np.zeros_like(pos, bool); amb[:, 1:] = (pos[:, :-1] > 0.1) & (pos[:, :-1] < 0.9)
    meta = dict(T=a.T, B=a.B, data_seed=a.data_seed, grid_seconds=time.time() - t0, BA_ref=float(ba_ref.mean()),
                ambiguous_step_fraction=float(amb.mean()), BA_ref_ambiguous=float(ba_ref[amb].mean()),
                model=f"UNGM, v~N(0,{QV:g}), w~N(0,1), x0~N(0,5)")
    json.dump(meta, open(os.path.join(a.root, "dataset_meta.json"), "w"), indent=2); print(meta)


def cmd_infer(a):
    ds = dict(np.load(os.path.join(a.root, "dataset.npz"))); z, y = ds["z"], ds["y"]
    for name in a.only.split(","):
        for s in R.parse_seeds(a.seeds):
            od = os.path.join(a.root, "runs", name); os.makedirs(od, exist_ok=True)
            fp = os.path.join(od, f"seed_{s}.npz")
            if os.path.exists(fp):
                continue
            rec = run_method(name, SUITE[name], UNGM(), y, seed=s)
            w = np.exp(rec.logw); xs = rec.z[..., 0]
            posm = (w * (xs > 0)).sum(-1); mean = (w * xs).sum(-1)
            alive_pos = ((xs > 0) & (w > 1e-12)).any(-1); alive_neg = ((xs <= 0) & (w > 1e-12)).any(-1)
            np.savez_compressed(fp, pos=posm.astype(np.float32), mean=mean.astype(np.float32),
                                both=(alive_pos & alive_neg), ess=rec.ess)
            json.dump(dict(method=name, seed=s, P=int(rec.z.shape[2]), cost=rec.cost, wall=rec.wall),
                      open(fp.replace(".npz", ".json"), "w"))
            print(f"[ungm] {name} s{s} P={rec.z.shape[2]} {rec.wall:.1f}s", flush=True)


def cmd_agg(a):
    ds = dict(np.load(os.path.join(a.root, "dataset.npz")))
    sgn = ds["z"][..., 0] > 0; pref = ds["pos_ref"]
    ba_ref = np.where(sgn, pref, 1 - pref)
    amb = np.zeros_like(pref, bool); amb[:, 1:] = (pref[:, :-1] > 0.1) & (pref[:, :-1] < 0.9)
    rows = {}
    for name in sorted(os.listdir(os.path.join(a.root, "runs"))):
        per = []
        for f in sorted(os.listdir(os.path.join(a.root, "runs", name))):
            if not f.endswith(".npz"): continue
            d = np.load(os.path.join(a.root, "runs", name, f))
            ba = np.where(sgn, d["pos"], 1 - d["pos"])
            per.append(dict(BA=ba.mean(), gap=np.abs(d["pos"] - pref).mean(), amb_BA=ba[amb].mean(),
                            rmse_vs_ref=np.sqrt(np.mean((d["mean"] - ds["mean_ref"]) ** 2)),
                            both_signs_amb=d["both"][amb].mean()))
        P = json.load(open(os.path.join(a.root, "runs", name, "seed_0.json")))["P"] if os.path.exists(os.path.join(a.root, "runs", name, "seed_0.json")) else -1
        rows[name] = {k: (float(np.mean([p[k] for p in per])), float(np.std([p[k] for p in per]))) for k in per[0]}
        rows[name].update(n_seeds=len(per), P=P)
    print(f"UNGM: reference BA {ba_ref.mean():.3f}, on ambiguous steps {ba_ref[amb].mean():.3f} ({amb.mean():.1%} of steps)")
    print(f"{'method':22s} P     n  BA            amb_BA        |P-ref|  RMSE-vs-ref  both-signs@amb")
    for n in sorted(rows, key=lambda n: rows[n]["gap"][0]):
        r = rows[n]
        print(f"{n:22s} {r['P']:<5d} {r['n_seeds']}  {r['BA'][0]:.3f}±{r['BA'][1]:.3f}  {r['amb_BA'][0]:.3f}±{r['amb_BA'][1]:.3f}  {r['gap'][0]:.3f}    {r['rmse_vs_ref'][0]:.2f}         {r['both_signs_amb'][0]:.2f}")
    json.dump(dict(BA_ref=float(ba_ref.mean()), BA_ref_amb=float(ba_ref[amb].mean()), amb_frac=float(amb.mean()), methods=rows),
              open(os.path.join(a.root, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "infer", "agg"])
    ap.add_argument("--T", type=int, default=100); ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--data_seed", type=int, default=0); ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--only", default=""); ap.add_argument("--root", default="/home/user/r3/evi/results/ungm")
    ap.add_argument("--qv", type=float, default=10.0, help="process noise variance (10 = standard UNGM)")
    a = ap.parse_args()
    QV = a.qv
    if a.qv != 10.0 and a.root.endswith("ungm"):
        a.root = a.root + f"_qv{a.qv:g}"
    {"data": cmd_data, "infer": cmd_infer, "agg": cmd_agg}[a.cmd](a)
