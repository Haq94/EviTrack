"""Round 2 (Dec 17) EviTrack tables: diagnosis, compute-matched joint budgets, factorised variants.
Every number re-derived from results/<task>/runs/*/seed_*.npz and results/<task>/diag/*.npz."""
import os, sys, numpy as np
import aggregate as A
out = sys.argv[1]
LAB = {"EviTrack-J": r"EviTrack-J ($K{=}32,C{=}2$)", "SIS": r"SIS ($N{=}64$)", "RandomBeam": "Random-child control",
       "BPF": r"BPF, ESS$<N/2$", "GuidedPF": "Locally optimal proposal PF",
       "EviTrack-J-K128": r"EviTrack-J, $K{=}128,C{=}2$ ($2\times$ budget)", "EviTrack-J-K16-C4": r"EviTrack-J, $K{=}16,C{=}4$",
       "EviTrack-J-K8-C8": r"EviTrack-J, $K{=}8,C{=}8$", "SIS-N256": r"SIS, $N{=}256$ ($4\times$ budget)",
       "EviTrack-F": r"EviTrack-F ($K{=}32,C{=}2$ per coordinate)", "SIS-F": "SIS-F", "RandomBeam-F": "Random-child control-F",
       "BPF-F": "BPF-F", "GuidedPF-F": "Locally optimal proposal PF-F"}
GROUPS = [("Joint (as in the paper)", ["EviTrack-J", "SIS", "RandomBeam", "BPF", "GuidedPF"]),
          ("Joint, other budgets and splits", ["EviTrack-J-K128", "EviTrack-J-K16-C4", "EviTrack-J-K8-C8", "SIS-N256"]),
          ("Factorised over coordinates", ["EviTrack-F", "SIS-F", "RandomBeam-F", "BPF-F", "GuidedPF-F"])]
L = []
for task, nm, chance in (("dw4d", "4-D (16 joint modes)", "1/16"), ("dw8d", "8-D (256 joint modes)", "1/256")):
    have = {n: len([f for f in os.listdir(f"results/{task}/runs/{n}") if f.endswith(".npz")]) for n in os.listdir(f"results/{task}/runs")}
    names = [n for _, g in GROUPS for n in g if have.get(n, 0) >= 3]
    rows = {r["method"]: r for r in A.summarise(task, names, f"results/{task}/tables/round2.csv")}
    best = max((rows[n]["BA_post"], n) for n in rows)[1]
    L += [r"\begin{table}[H]", r"\centering", r"\small",
          r"\caption{" + nm + r": joint filters at other budgets and coordinate-factorised filters. Basin accuracy (chance " + chance
          + r") and one-step predictive log-likelihood after disambiguation, fraction of trajectories that lose the correct basin, wall time per run; mean $\pm$ s.d.\ over inference seeds (column $n$).}",
          r"\label{tab:rev-evi-fact-" + task + "}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lccccc}", r"\toprule",
          r"Method & $n$ & BA post & PLL$_1$ post & Lost basin & Wall (s) \\"]
    for gname, g in GROUPS:
        gg = [n for n in g if n in rows]
        if not gg: continue
        L += [r"\midrule", r"\multicolumn{6}{l}{\emph{" + gname + r"}} \\"]
        for n in gg:
            r = rows[n]; ba = f"{r['BA_post']:.3f}\\pm{r['BA_post_sd']:.3f}"
            if n == best: ba = r"\mathbf{" + ba + "}"
            L.append(f"{LAB[n]} & {r['n_seeds']} & ${ba}$ & ${r['PLL1_post']:.1f}\\pm{r['PLL1_post_sd']:.1f}$ & ${r['lost_after_DD']:.3f}$ & ${r['wall_s']:.1f}$ \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
# diagnosis table
L += [r"\begin{table}[H]", r"\centering", r"\small",
      r"\caption{Where the joint filters fail (3 inference seeds). Present: some hypothesis or particle has the correct sign in every coordinate at the disambiguation step, whatever its weight. "
      r"BA at DD: weight on the correct sign pattern at that step. Marginal: mean over coordinates of the weight on the correct sign, after disambiguation. "
      r"Alive: number of hypotheses or particles with normalised weight above $10^{-12}$ at the disambiguation step.}",
      r"\label{tab:rev-evi-diag}", r"\begin{tabular}{llcccc}", r"\toprule", r"Task & Method & Present & BA at DD & Marginal & Alive \\", r"\midrule"]
for task in ("dw4d", "dw8d"):
    for m in ("EviTrack-J", "SIS", "RandomBeam", "BPF"):
        v = {}
        for s in range(3):
            d = np.load(f"results/{task}/diag/{m}_seed{s}.npz")
            for k in ("oracle_at_dd", "joint_ba_at_dd", "marg_post", "alive_at_dd"): v.setdefault(k, []).append(float(np.nanmean(d[k])))
        g = lambda k: np.mean(v[k])
        L.append(f"{task[2]}-D & {LAB[m]} & {g('oracle_at_dd'):.3f} & {g('joint_ba_at_dd'):.3f} & {g('marg_post'):.3f} & {g('alive_at_dd'):.1f} \\\\")
    if task == "dw4d": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(out, "w").write("\n".join(L) + "\n"); print("wrote", out)
