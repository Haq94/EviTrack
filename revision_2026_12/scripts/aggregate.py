"""Aggregate EviTrack revision runs into tables (every number re-derived from runs/*.npz).
python3 aggregate.py --task dw1d [--suite main]
Per seed: average over trajectories (and over window steps) -> then mean +- std over seeds,
plus a 95% bootstrap CI over trajectories pooled across seeds for the headline metrics.
"""
import argparse, glob, json, os
import numpy as np
from metrics import window_masks
import run as R


def per_traj(a, mask):
    m = mask.astype(float)
    return (np.nan_to_num(a) * m).sum(1) / np.maximum(m.sum(1), 1)


def load(task, name):
    fs = sorted(glob.glob(f"results/{task}/runs/{name}/seed_*.npz"))
    return [(f, dict(np.load(f)), json.load(open(f.replace(".npz", ".json")))) for f in fs]


def summarise(task, names, out_csv, tau=None):
    ds = np.load(f"results/{task}/dataset.npz", allow_pickle=True)
    t_dd, bins = ds["t_dd"], ds["bin"]; B, T = ds["x"].shape[:2]
    if tau is not None:  # DD-threshold sensitivity: recompute t_DD on the same trajectories
        from data import dd_time
        from data import BatchedGrid
        grid = BatchedGrid(R.make_model(task))
        pm = grid.pos_mass(ds["filt"])
        t_dd = dd_time(pm, ds["z"], tau=tau, mode="massdiff")
        edges = ds["bins"]
        bins = np.full(B, -1)
        for bi, (lo, hi) in enumerate(edges):
            bins[(t_dd >= lo) & (t_dd < hi if bi < len(edges) - 1 else t_dd <= hi)] = bi
    pre, post = window_masks(t_dd, T)
    ref = dict(np.load(f"results/{task}/reference_pll.npz"))
    rows = []
    for name in names:
        runs = load(task, name)
        if not runs:
            continue
        per_seed = []
        traj_pool = {}
        for f, d, meta in runs:
            ts = d["pll_ts"]
            pre_p = pre[:, ts]; post_p = post[:, ts]
            r = {}
            for w, mk, mkp in (("pre", pre, pre_p), ("post", post, post_p)):
                r[f"BA_{w}"] = per_traj(d["ba"], mk)
                r[f"BAref_gap_{w}"] = per_traj(np.abs(d["ba"] - d["ba_ref"]), mk)
                r[f"latMSE_{w}"] = per_traj(d["lat_mse"], mk)
                r[f"ESS_{w}"] = per_traj(d["ess"], mk) / meta["P"]
                if "w1" in d:
                    r[f"W1_{w}"] = per_traj(d["w1"], mk)
                for H in (1, 5, 10):
                    r[f"PLL{H}_{w}"] = per_traj(d[f"pll_H{H}"], mkp)
                    r[f"PLLgap{H}_{w}"] = per_traj(ref[f"pll_H{H}"] - d[f"pll_H{H}"], mkp)  # >=0 ideally
                    r[f"MSE{H}_{w}"] = per_traj(d[f"mse_H{H}"], mkp)
            # survival: correct basin carried by >=1 hypothesis at every step after DD
            after = np.arange(T)[None, :] >= (t_dd - 1)[:, None]
            r["lost_after_DD"] = ((d["present"] == 0) & after).any(1).astype(float)
            r["absent_at_T"] = (d["present"][:, -1] == 0).astype(float)
            # disambiguation latency: first t >= t_dd-1 with BA>0.9, minus (t_dd-1); censored at T
            hit = (d["ba"] > 0.9) & after
            first = np.where(hit.any(1), hit.argmax(1), T)
            r["latency"] = (first - (t_dd - 1)).astype(float)
            per_seed.append({k: float(v.mean()) for k, v in r.items()})
            for k, v in r.items():
                traj_pool.setdefault(k, []).append(v)
            per_seed[-1]["wall_s"] = meta["wall_inference_s"]
            per_seed[-1]["bytes"] = meta.get("bytes_particles", float("nan"))
            for bi in range(len(ds["bins"])):
                sel = bins == bi
                for k in ("BA_pre", "BA_post", "PLL1_pre", "PLL1_post", "lost_after_DD"):
                    per_seed[-1][f"{k}_bin{bi}"] = float(r[k][sel].mean())
        keys = per_seed[0].keys()
        row = {"method": name, "n_seeds": len(per_seed)}
        rng = np.random.default_rng(0)
        for k in keys:
            v = np.array([p[k] for p in per_seed])
            row[k] = float(v.mean()); row[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        for k in ("BA_post", "PLL1_post", "W1_post", "lost_after_DD", "PLLgap1_post"):
            if k in traj_pool:
                pool = np.mean(np.stack(traj_pool[k]), 0)  # per trajectory, averaged over seeds
                bs = [pool[rng.integers(0, len(pool), len(pool))].mean() for _ in range(1000)]
                row[k + "_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        rows.append(row)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    json.dump(rows, open(out_csv.replace(".csv", ".json"), "w"), indent=1)
    import csv
    cols = sorted({k for r in rows for k in r if not k.endswith("_ci")}, key=lambda c: (c != "method", c))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--task", default="dw1d"); ap.add_argument("--suite", default="main")
    ap.add_argument("--tau", type=float, default=None)
    a = ap.parse_args()
    names = list(R.suites()[a.suite])
    tag = "" if a.tau is None else f"_tau{a.tau}"
    rows = summarise(a.task, names, f"results/{a.task}/tables/{a.suite}{tag}.csv", tau=a.tau)
    hdr = ["BA_pre", "BA_post", "PLL1_pre", "PLL1_post", "PLLgap1_post", "W1_post", "lost_after_DD", "latency", "ESS_post", "wall_s"]
    print(f"{'method':22s} n " + " ".join(f"{h:>14s}" for h in hdr))
    for r in rows:
        print(f"{r['method']:22s} {r['n_seeds']} " + " ".join(
            f"{r.get(h, float('nan')):7.3f}±{r.get(h + '_sd', 0):<6.3f}" for h in hdr))
