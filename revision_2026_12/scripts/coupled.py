"""Round 3 (Dec 18): interacting-coordinate double well.

dw4d/dw8d factorise over coordinates, so a per-coordinate filter is exact there. Here the drift of each
coordinate is pulled toward its ring neighbours,
    mu_k(z) = z_k - dt*grad U(z_k) + J * (0.5*(z_{k-1}+z_{k+1}) - z_k),
so the exact filter no longer factorises and sign patterns are correlated a priori. Emission, noise and
U are those of dw4d. No exact grid exists in 4-D, so the reference posterior is a bootstrap PF with
N_ref particles (multinomial resampling at ESS < N/2), run per trajectory.

DD time: first t at which the reference mass on the true sign pattern exceeds 0.9 (the "correct" mode,
the paper-text definition; dw4d used the per-coordinate mass-difference rule, which needs a grid).

python coupled.py data  --J 0.03 --D 4
python coupled.py infer --J 0.03 --D 4 --seeds 0-4 --only EviTrack-J,SIS,...
"""
import argparse, json, os, sys, time
import numpy as np
EVI = "/home/user/campaign/code/evitrack_rev"
sys.path.insert(0, EVI)
from models import DoubleWell, DoubleWellConfig
from methods import run_method, normalise, ess, systematic_resample, take
import metrics as M
from run_fact import FACT, JOINT_EXTRA
import run as R


class CoupledDoubleWell(DoubleWell):
    def __init__(self, cfg, J):
        super().__init__(cfg); self.J = float(J)

    def trans_mean(self, z):
        base = super().trans_mean(z)
        if self.J == 0 or z.shape[-1] == 1:
            return base
        nb = 0.5 * (np.roll(z, 1, axis=-1) + np.roll(z, -1, axis=-1))
        return base + self.J * (nb - z)


def make(D, J):
    return CoupledDoubleWell(DoubleWellConfig(dz=D), J)


def ref_bpf(model, x, z_true, N, rng, chunk=50):
    """Returns ref mass on true sign pattern [B,T] and per-coordinate positive mass [B,T,D]."""
    B, T, D = x.shape
    out_ba = np.zeros((B, T), np.float32); out_pm = np.zeros((B, T, D), np.float32)
    for b0 in range(0, B, chunk):
        xb = x[b0:b0 + chunk]; zb = z_true[b0:b0 + chunk]; Bb = xb.shape[0]
        z = model.sample_prior(rng, (Bb, N))
        logw = normalise(model.logp_emit(xb[:, 0][:, None, :], z))
        for t in range(T):
            if t > 0:
                e = ess(logw); do = e < 0.5 * N
                if do.any():
                    idx = systematic_resample(rng, logw[do]); z[do] = take(z[do], idx); logw[do] = -np.log(N)
                z = model.sample_trans(rng, z)
                logw = normalise(logw + model.logp_emit(xb[:, t][:, None, :], z))
            w = np.exp(logw)
            corr = np.all(np.sign(z) == np.sign(zb[:, t])[:, None, :], -1)
            out_ba[b0:b0 + Bb, t] = (w * corr).sum(-1)
            out_pm[b0:b0 + Bb, t] = (w[..., None] * (z >= 0)).sum(1)
    return out_ba, out_pm


def cmd_data(a):
    model = make(a.D, a.J); T = 200
    bins = [(30, 110), (110, 170)] if a.D == 4 else [(30, 140), (140, 190)]
    per_bin = a.per_bin
    rng = np.random.default_rng(a.data_seed); rng_ref = np.random.default_rng(a.data_seed + 1)
    got = {b: [] for b in bins}; n_sim = 0; t0 = time.time()
    while not all(len(v) >= per_bin for v in got.values()) and n_sim < 20000:
        z, x = model.simulate(rng, T, 200); n_sim += 200
        ba, pm = ref_bpf(model, x, z, a.N_ref, rng_ref)
        hit = ba > 0.9
        td = np.where(hit.any(1), hit.argmax(1) + 1, T + 1)
        for i in range(200):
            for b in bins:
                if b[0] <= td[i] < b[1] and len(got[b]) < per_bin:
                    got[b].append((x[i], z[i], td[i], ba[i], pm[i]))
        print(f"[data] sims={n_sim} " + " ".join(f"{b}:{len(v)}" for b, v in got.items()), f"{time.time()-t0:.0f}s", flush=True)
    X, Z, TD, BA, PM, BIN = [], [], [], [], [], []
    for bi, b in enumerate(bins):
        for r in got[b][:per_bin]:
            X.append(r[0]); Z.append(r[1]); TD.append(r[2]); BA.append(r[3]); PM.append(r[4]); BIN.append(bi)
    out = os.path.join(a.root, f"dw{a.D}c_J{a.J:g}"); os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "dataset.npz"), x=np.array(X), z=np.array(Z), t_dd=np.array(TD),
                        ba_ref=np.array(BA), pm_ref=np.array(PM), bin=np.array(BIN), bins=np.array(bins))
    # sign-pattern statistics of the true trajectories at the end (how coupled the patterns are)
    s = np.sign(np.array(Z)[:, -1]); agree = float(np.mean(s == np.roll(s, 1, -1)))
    json.dump(dict(D=a.D, J=a.J, N_ref=a.N_ref, n_simulated=n_sim, per_bin=per_bin, bins=bins,
                   neighbour_sign_agreement_final=agree, seconds=time.time() - t0,
                   dd_definition="first t with reference BPF mass on the true sign pattern > 0.9"),
              open(os.path.join(out, "dataset_meta.json"), "w"), indent=2)
    print("neighbour sign agreement", agree)


SUITE = {**R.suites()["main"], **JOINT_EXTRA}


def run_factorised(name, model, x, z, seed):
    """Per-coordinate engine on the UNcoupled 1-D model (what -F did on dw4d); misspecified here."""
    m1 = DoubleWell(DoubleWellConfig(dz=1)); B, T, D = x.shape
    ba = np.ones((B, T)); present = np.ones((B, T), bool); lat = np.zeros((B, T)); essv = np.zeros((B, T))
    wall = 0.0; cost = dict(transition=0, emission=0)
    for k in range(D):
        rec = run_method(name, FACT[name], m1, x[:, :, k:k + 1], seed=seed * 1000 + k)
        zk = z[:, :, k:k + 1]
        ba *= M.basin_mass(rec.z, rec.logw, zk); present &= M.correct_present(rec.z, rec.logw, zk)
        lat += M.latent_mse(rec.z, rec.logw, zk); essv += rec.ess / D; wall += rec.wall
        for c in cost: cost[c] += rec.cost[c] / D
    return dict(ba=ba.astype(np.float32), present=present, lat_mse=lat.astype(np.float32), ess=essv.astype(np.float32)), cost, wall


def cmd_infer(a):
    root = os.path.join(a.root, f"dw{a.D}c_J{a.J:g}")
    ds = dict(np.load(os.path.join(root, "dataset.npz"))); model = make(a.D, a.J)
    x, z = ds["x"], ds["z"]
    for name in a.only.split(","):
        for s in R.parse_seeds(a.seeds):
            od = os.path.join(root, "runs", name); os.makedirs(od, exist_ok=True)
            fp = os.path.join(od, f"seed_{s}.npz")
            if os.path.exists(fp):
                continue
            t0 = time.time()
            if name in FACT:
                ev, cost, wall = run_factorised(name, model, x, z, s); P = FACT[name].get("K", FACT[name].get("N"))
            else:
                rec = run_method(name, SUITE[name], model, x, seed=s)
                ev = dict(ba=M.basin_mass(rec.z, rec.logw, z).astype(np.float32), present=M.correct_present(rec.z, rec.logw, z),
                          lat_mse=M.latent_mse(rec.z, rec.logw, z).astype(np.float32), ess=rec.ess.astype(np.float32))
                cost, wall, P = rec.cost, rec.wall, int(rec.z.shape[2])
            np.savez_compressed(fp, **ev)
            json.dump(dict(method=name, seed=s, D=a.D, J=a.J, P=P, cost=cost, wall_inference_s=wall), open(fp.replace(".npz", ".json"), "w"))
            print(f"[infer] {name} s{s} {time.time()-t0:.0f}s", flush=True)


def cmd_agg(a):
    root = os.path.join(a.root, f"dw{a.D}c_J{a.J:g}")
    ds = dict(np.load(os.path.join(root, "dataset.npz"))); t_dd = ds["t_dd"]; B, T = ds["x"].shape[:2]
    pre, post = M.window_masks(t_dd, T)
    def pt(arr, mk):
        m = mk.astype(float); return (np.nan_to_num(arr) * m).sum(1) / np.maximum(m.sum(1), 1)
    rows = {}
    after = np.arange(T)[None, :] >= (t_dd - 1)[:, None]
    print(f"dw{a.D}c J={a.J}: reference BA_post {pt(ds['ba_ref'], post).mean():.3f}")
    for name in sorted(os.listdir(os.path.join(root, "runs"))):
        per = []
        for f in sorted(os.listdir(os.path.join(root, "runs", name))):
            if not f.endswith(".npz"): continue
            d = np.load(os.path.join(root, "runs", name, f))
            per.append(dict(BA_pre=pt(d["ba"], pre).mean(), BA_post=pt(d["ba"], post).mean(),
                            gap_post=pt(np.abs(d["ba"] - ds["ba_ref"]), post).mean(),
                            present_dd=d["present"][np.arange(B), t_dd - 1].mean(),
                            survive=np.all(d["present"] | ~after, 1).mean(), latMSE_post=pt(d["lat_mse"], post).mean()))
        k = per[0].keys()
        rows[name] = {kk: (float(np.mean([p[kk] for p in per])), float(np.std([p[kk] for p in per]))) for kk in k}
        rows[name]["n_seeds"] = len(per)
    order = sorted(rows, key=lambda n: -rows[n]["BA_post"][0])
    print(f"{'method':22s} n  BA_post        BA_pre   |BA-ref|post  present@DD survive latMSE_post")
    for n in order:
        r = rows[n]
        print(f"{n:22s} {r['n_seeds']} {r['BA_post'][0]:.3f}±{r['BA_post'][1]:.3f}  {r['BA_pre'][0]:.3f}   {r['gap_post'][0]:.3f}         {r['present_dd'][0]:.3f}      {r['survive'][0]:.3f}   {r['latMSE_post'][0]:.3f}")
    json.dump(dict(reference_BA_post=float(pt(ds['ba_ref'], post).mean()), methods=rows), open(os.path.join(root, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "infer", "agg"])
    ap.add_argument("--D", type=int, default=4); ap.add_argument("--J", type=float, default=0.03)
    ap.add_argument("--N_ref", type=int, default=20000); ap.add_argument("--per_bin", type=int, default=100)
    ap.add_argument("--data_seed", type=int, default=0); ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--only", default=""); ap.add_argument("--root", default="/home/user/r3/evi/results")
    a = ap.parse_args()
    {"data": cmd_data, "infer": cmd_infer, "agg": cmd_agg}[a.cmd](a)
