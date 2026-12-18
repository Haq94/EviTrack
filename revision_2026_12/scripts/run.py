"""EviTrack revision experiments.

Usage:
  python run.py data   --task dw1d  --out results/dw1d
  python run.py infer  --task dw1d  --out results/dw1d --suite main --seeds 0-9
  python run.py smoke

Every run writes results/<task>/runs/<method>/seed_<s>.npz with per-trajectory
metric arrays and a JSON sidecar with config, cost and wall-clock time.
"""
from __future__ import annotations
import argparse, json, os, sys, time, platform
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import DoubleWell, DoubleWellConfig
from data import BatchedGrid, build_binned_dataset
from methods import run_method
import metrics as M

TASKS = {
    # paper benchmark (arXiv 2605.19283 Table 1; drift as in the original code)
    "dw1d": dict(cfg=dict(), T=200, bins=[(30, 80), (80, 140), (140, 170)], per_bin=100),
    # asymmetric: tilted potential favours the negative well; prior mean shifted
    "dw1d_asym": dict(cfg=dict(tilt=0.004, z0_mean=0.3), T=200, bins=[(30, 80), (80, 140), (140, 170)], per_bin=100),
    # occlusion: observations missing for t in [60, 90)
    "dw1d_occ": dict(cfg=dict(occlusions=[(60, 90)]), T=200, bins=[(30, 80), (80, 140), (140, 170)], per_bin=100),
    # higher-dimensional: 4 independent wells (16 joint modes)
    "dw4d": dict(cfg=dict(dz=4), T=200, bins=[(30, 110), (110, 170)], per_bin=100),
    # 8-dim (256 joint modes)
    "dw8d": dict(cfg=dict(dz=8), T=200, bins=[(30, 140), (140, 190)], per_bin=60),
}


def suites():
    S = {}
    ev = lambda **k: dict(kind="evitrack", **k)
    S["main"] = {
        "EviTrack-J": ev(K=32, C=2, score="J"),
        "EviTrack-E": ev(K=32, C=2, score="E"),
        "EviTrack-TBD": ev(K=32, C=2, score="TBD"),
        "SIS": dict(kind="pf", N=64, resample="never"),
        "BPF": dict(kind="pf", N=64, resample="ess", ess_frac=0.5),
        "BPF-always": dict(kind="pf", N=64, resample="always"),
        "APF": dict(kind="apf", N=64),
        "ResampleMove-L10": dict(kind="rm", N=64, L=10, n_moves=2),
        "GuidedPF": dict(kind="guided", N=64, Q=33),
        "BeamSearch(G=1)": ev(K=32, C=2, G=1, score="J"),
        "RandomBeam": ev(K=32, C=2, score="J", local="random"),
    }
    S["compute"] = {f"BPF-N{n}": dict(kind="pf", N=n, resample="ess", ess_frac=0.5) for n in (16, 64, 256, 1024)}
    S["compute"].update({f"SIS-N{n}": dict(kind="pf", N=n, resample="never") for n in (16, 64, 256, 1024)})
    S["compute"].update({f"EviTrack-J-K{k}": ev(K=k, C=2, score="J") for k in (8, 32, 128, 512)})
    S["ablC"] = {f"EviTrack-J-K{64 // c}-C{c}": ev(K=64 // c, C=c, score="J") for c in (1, 2, 4, 8, 16)}
    S["ablC"].update({f"EviTrack-J-K32-C{c}": ev(K=32, C=c, score="J") for c in (1, 4, 8)})
    S["ablG"] = {f"EviTrack-J-G{g}": ev(K=32, C=2, G=g, score="J") for g in (1, 5, 10, 20, 50)}
    S["ablK"] = {f"EviTrack-J-K{k}-C2": ev(K=k, C=2, score="J") for k in (4, 8, 16, 64)}
    return S


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(v) for v in s.split(",")]


def make_model(task):
    return DoubleWell(DoubleWellConfig(**TASKS[task]["cfg"]))


def cmd_data(args):
    spec = TASKS[args.task]
    model = make_model(args.task)
    t0 = time.time()
    ds = build_binned_dataset(model, spec["T"], spec["bins"], spec["per_bin"], seed=args.data_seed)
    os.makedirs(args.out, exist_ok=True)
    grid = BatchedGrid(model)
    filt, loginc = grid.filter(ds["x"])
    np.savez_compressed(os.path.join(args.out, "dataset.npz"), **ds, filt=filt, loginc=loginc, zgrid=grid.z)
    meta = dict(task=args.task, model=model.cfg.to_dict(), T=spec["T"], bins=spec["bins"], per_bin=spec["per_bin"],
                n_simulated=int(ds["n_simulated"]), data_seed=args.data_seed, seconds=time.time() - t0,
                dd_definition="first t with |P(z>=0)-P(z<0)| > 0.8 under exact grid filter (original code)",
                dd_correct09_agreement=float(np.mean(ds["t_dd"] == ds["t_dd_correct09"])))
    json.dump(meta, open(os.path.join(args.out, "dataset_meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


def evaluate(model, grid, ds, rec, H_list=(1, 5, 10), M_roll=20, seed=0, half=20, do_w1=True):
    x, z = ds["x"], ds["z"]
    B, T, _ = x.shape
    t_dd = ds["t_dd"]
    out = {}
    out["ba"] = M.basin_mass(rec.z, rec.logw, z).astype(np.float32)
    out["present"] = M.correct_present(rec.z, rec.logw, z)
    out["n_basins"] = M.n_unique_basins(rec.z, rec.logw).astype(np.int16)
    out["lat_mse"] = M.latent_mse(rec.z, rec.logw, z).astype(np.float32)
    out["ess"] = rec.ess
    # reference basin mass from the exact filter
    pm = grid.pos_mass(ds["filt"])
    ref_c = np.where(z >= 0, pm, 1 - pm)
    out["ba_ref"] = np.prod(ref_c, axis=-1).astype(np.float32) if model.dz > 1 else ref_c[..., 0].astype(np.float32)
    if do_w1 and model.dz == 1:
        out["w1"] = M.w1_to_grid(rec.z, rec.logw, ds["filt"], ds["zgrid"]).astype(np.float32)
    # PLL in +-half window around DD
    lo = max(0, int(t_dd.min()) - 1 - half)
    hi = min(T - 1, int(t_dd.max()) - 1 + half)
    ts = np.arange(lo, hi + 1)
    out["pll_ts"] = ts
    for H in H_list:
        pll, mse = M.predictive_ll(model, rec.z, rec.logw, x, H, ts, M=M_roll, seed=seed + 1000 * H)
        out[f"pll_H{H}"] = pll.astype(np.float32)
        out[f"mse_H{H}"] = mse.astype(np.float32)
    return out


def ref_metrics(model, grid, ds, H_list=(1, 5, 10), half=20):
    x = ds["x"]
    T = x.shape[1]
    t_dd = ds["t_dd"]
    lo = max(0, int(t_dd.min()) - 1 - half)
    hi = min(T - 1, int(t_dd.max()) - 1 + half)
    ts = np.arange(lo, hi + 1)
    out = {"pll_ts": ts}
    for H in H_list:
        out[f"pll_H{H}"] = grid.predictive_logpdf(ds["filt"], x, H, ts).astype(np.float32)
    return out


def cmd_infer(args):
    model = make_model(args.task)
    ds = dict(np.load(os.path.join(args.out, "dataset.npz"), allow_pickle=True))
    grid = BatchedGrid(model)
    if args.limit:
        for k in ("x", "z", "t_dd", "t_dd_correct09", "bin", "filt", "loginc"):
            ds[k] = ds[k][: args.limit]
    ref_path = os.path.join(args.out, "reference_pll.npz")
    if not os.path.exists(ref_path):
        np.savez_compressed(ref_path, **ref_metrics(model, grid, ds))
    S = suites()[args.suite]
    names = [n for n in S if (not args.only or n in args.only.split(","))]
    for name in names:
        for s in parse_seeds(args.seeds):
            od = os.path.join(args.out, "runs", name)
            os.makedirs(od, exist_ok=True)
            fp = os.path.join(od, f"seed_{s}.npz")
            if os.path.exists(fp) and not args.overwrite:
                continue
            t0 = time.time()
            rec = run_method(name, S[name], model, ds["x"], seed=s)
            ev = evaluate(model, grid, ds, rec, seed=s, do_w1=not args.no_w1)
            np.savez_compressed(fp, **ev)
            side = dict(method=name, spec=S[name], seed=s, task=args.task, wall_inference_s=rec.wall,
                        wall_total_s=time.time() - t0, cost=rec.cost, B=int(ds["x"].shape[0]),
                        P=int(rec.z.shape[2]), bytes_particles=int(rec.z.nbytes),
                        host=platform.node(), python=platform.python_version())
            json.dump(side, open(fp.replace(".npz", ".json"), "w"), indent=2)
            print(f"[{args.task}] {name} seed={s} infer={rec.wall:.1f}s total={time.time()-t0:.1f}s", flush=True)


def cmd_smoke(args):
    """CPU smoke test: tiny dataset, every method in the main suite, 1 seed."""
    model = DoubleWell(DoubleWellConfig())
    ds = build_binned_dataset(model, 120, [(20, 60), (60, 110)], 3, seed=123, verbose=False)
    grid = BatchedGrid(model)
    ds["filt"], ds["loginc"] = grid.filter(ds["x"])
    ds["zgrid"] = grid.z
    for name, spec in suites()["main"].items():
        rec = run_method(name, spec, model, ds["x"], seed=0)
        ev = evaluate(model, grid, ds, rec, M_roll=4)
        assert np.all(np.isfinite(ev["ba"])), name
        assert np.allclose(np.exp(rec.logw).sum(-1), 1, atol=1e-4), name
        print(f"ok {name:20s} BA_end={ev['ba'][:, -1].mean():.3f} PLL1={np.nanmean(ev['pll_H1']):.2f}")
    print("SMOKE OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "infer", "smoke"])
    ap.add_argument("--task", default="dw1d")
    ap.add_argument("--out", default=None)
    ap.add_argument("--suite", default="main")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--only", default="")
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no_w1", action="store_true")
    a = ap.parse_args()
    if a.out is None:
        a.out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", a.task)
    {"data": cmd_data, "infer": cmd_infer, "smoke": cmd_smoke}[a.cmd](a)
