"""Campaign round 2 (Dec 17): diagnosis of the high-dimensional loss and
blockwise (coordinate-factorised) variants.

  python run_fact.py fact --task dw4d --seeds 0-4 --only EviTrack-F,SIS-F
  python run_fact.py diag --task dw4d --seeds 0-2 --only EviTrack-J,SIS

fact: runs a 1-D engine per latent coordinate (valid because both the
transition and the emission of the D-dim double well factorise over
coordinates) and represents the joint filter as the product of the
per-coordinate weighted particle sets. Basin mass is the product of the
per-coordinate masses; predictive log densities add over coordinates.
Cost: D coordinate propagations count as one vector propagation, so the
recorded cost is the mean over coordinates and equals the joint method's.
Output: results/<task>/runs/<name>/seed_<s>.npz (same fields as run.py).

diag: reruns a joint engine and records, per trajectory, (i) oracle coverage
(any particle with the correct sign pattern, whatever its weight) at the DD
step, (ii) per-coordinate marginal mass on the correct sign, averaged over
coordinates, in the post-DD window, (iii) per-coordinate latent squared error.
Output: results/<task>/diag/<name>_seed<s>.npz
"""
import argparse, json, os, sys, time, platform
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R
import metrics as M
from models import DoubleWell, DoubleWellConfig
from data import BatchedGrid
from methods import run_method
from metrics import window_masks

ev = lambda **k: dict(kind="evitrack", **k)
FACT = {
    "EviTrack-F": ev(K=32, C=2, score="J"),
    "RandomBeam-F": ev(K=32, C=2, score="J", local="random"),
    "SIS-F": dict(kind="pf", N=64, resample="never"),
    "BPF-F": dict(kind="pf", N=64, resample="ess", ess_frac=0.5),
    "GuidedPF-F": dict(kind="guided", N=64, Q=33),
}
JOINT_EXTRA = {
    "EviTrack-J-K16-C4": ev(K=16, C=4, score="J"),
    "EviTrack-J-K8-C8": ev(K=8, C=8, score="J"),
    "EviTrack-J-K128": ev(K=128, C=2, score="J"),
    "EviTrack-J-K512": ev(K=512, C=2, score="J"),
    "SIS-N256": dict(kind="pf", N=256, resample="never"),
    "SIS-N1024": dict(kind="pf", N=1024, resample="never"),
}


def spec_of(name):
    if name in FACT:
        return FACT[name]
    if name in JOINT_EXTRA:
        return JOINT_EXTRA[name]
    return R.suites()["main"][name]


def run_fact(task, name, seed, ds, grid, H_list=(1, 5, 10), M_roll=20):
    model = R.make_model(task)
    D = model.dz
    cfg1 = dict(R.TASKS[task]["cfg"]); cfg1["dz"] = 1
    m1 = DoubleWell(DoubleWellConfig(**cfg1))
    x, z, t_dd = ds["x"], ds["z"], ds["t_dd"]
    B, T, _ = x.shape
    half = 20
    lo = max(0, int(t_dd.min()) - 1 - half); hi = min(T - 1, int(t_dd.max()) - 1 + half)
    ts = np.arange(lo, hi + 1)
    out = dict(ba=np.ones((B, T)), present=np.ones((B, T), bool), n_basins=np.ones((B, T), np.int64),
               lat_mse=np.zeros((B, T)), ess=np.zeros((B, T)), pll_ts=ts)
    for H in H_list:
        out[f"pll_H{H}"] = np.zeros((B, len(ts))); out[f"mse_H{H}"] = np.zeros((B, len(ts)))
    cost = dict(transition=0, emission=0); wall = 0.0; P = None
    for k in range(D):
        rec = run_method(name, spec_of(name), m1, x[:, :, k:k + 1], seed=seed * 1000 + k)
        zk = z[:, :, k:k + 1]
        out["ba"] *= M.basin_mass(rec.z, rec.logw, zk)
        out["present"] &= M.correct_present(rec.z, rec.logw, zk)
        out["n_basins"] *= M.n_unique_basins(rec.z, rec.logw)
        out["lat_mse"] += M.latent_mse(rec.z, rec.logw, zk)
        out["ess"] += rec.ess / D
        for H in H_list:
            pll, mse = M.predictive_ll(m1, rec.z, rec.logw, x[:, :, k:k + 1], H, ts, M=M_roll, seed=seed + 1000 * H + 7 * k)
            out[f"pll_H{H}"] += pll; out[f"mse_H{H}"] += mse
        for c in cost:
            cost[c] += rec.cost[c] / D
        wall += rec.wall; P = rec.z.shape[2]
    pm = grid.pos_mass(ds["filt"])
    ref_c = np.where(z >= 0, pm, 1 - pm)
    out["ba_ref"] = np.prod(ref_c, axis=-1)
    for kk in ("ba", "lat_mse", "ess", "ba_ref") + tuple(f"pll_H{H}" for H in H_list) + tuple(f"mse_H{H}" for H in H_list):
        out[kk] = out[kk].astype(np.float32)
    out["n_basins"] = np.minimum(out["n_basins"], 32767).astype(np.int16)
    return out, cost, wall, P


def run_diag(task, name, seed, ds):
    model = R.make_model(task)
    x, z, t_dd = ds["x"], ds["z"], ds["t_dd"]
    B, T, D = z.shape
    rec = run_method(name, spec_of(name), model, x, seed=seed)
    sgn_ok = np.sign(rec.z) == np.sign(z)[:, :, None, :]  # [B,T,P,D]
    w = np.exp(rec.logw)[..., None]
    marg = (w * sgn_ok).sum(2)  # [B,T,D]
    b = np.arange(B); td = t_dd - 1
    oracle = sgn_ok.all(-1).any(-1)  # [B,T]
    _, post = window_masks(t_dd, T)
    pm = post.astype(float)
    marg_post = ((marg.mean(-1) * pm).sum(1) / pm.sum(1))
    alive = (np.exp(rec.logw) > 1e-12).sum(-1)  # [B,T]
    m = (w * rec.z).sum(2)
    se = (m - z) ** 2  # [B,T,D]
    return dict(oracle_at_dd=oracle[b, td], oracle_at_dd_minus1=oracle[b, np.maximum(td - 1, 0)],
                marg_post=marg_post, marg_curve=marg.mean(-1).astype(np.float32),
                alive_at_dd=alive[b, td], alive_curve=alive.astype(np.int16),
                se_coord=se.mean(-1).astype(np.float32), joint_ba_at_dd=M.basin_mass(rec.z, rec.logw, z)[b, td])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fact", "joint", "diag"])
    ap.add_argument("--task", default="dw4d")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--only", required=True)
    a = ap.parse_args()
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", a.task)
    ds = dict(np.load(os.path.join(base, "dataset.npz"), allow_pickle=True))
    grid = BatchedGrid(R.make_model(a.task))
    for name in a.only.split(","):
        for s in R.parse_seeds(a.seeds):
            t0 = time.time()
            if a.cmd == "diag":
                od = os.path.join(base, "diag"); os.makedirs(od, exist_ok=True)
                fp = os.path.join(od, f"{name}_seed{s}.npz")
                if os.path.exists(fp):
                    continue
                np.savez_compressed(fp, **run_diag(a.task, name, s, ds))
            else:
                od = os.path.join(base, "runs", name); os.makedirs(od, exist_ok=True)
                fp = os.path.join(od, f"seed_{s}.npz")
                if os.path.exists(fp):
                    continue
                if a.cmd == "fact":
                    ev_, cost, wall, P = run_fact(a.task, name, s, ds, grid)
                else:
                    model = R.make_model(a.task)
                    rec = run_method(name, spec_of(name), model, ds["x"], seed=s)
                    ev_ = R.evaluate(model, grid, ds, rec, seed=s, do_w1=False)
                    cost, wall, P = rec.cost, rec.wall, int(rec.z.shape[2])
                np.savez_compressed(fp, **ev_)
                json.dump(dict(method=name, spec=spec_of(name), seed=s, task=a.task, wall_inference_s=wall,
                               wall_total_s=time.time() - t0, cost=cost, B=int(ds["x"].shape[0]), P=P,
                               factorised=a.cmd == "fact", host=platform.node(), python=platform.python_version()),
                          open(fp.replace(".npz", ".json"), "w"), indent=2)
            print(f"[{a.task}] {a.cmd} {name} seed={s} {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
