# EviTrack revision experiments: how to reproduce

CPU only (Python 3.13, numpy 2.x, scipy). No GPU, no network access needed.
Run everything from this folder (`code/evitrack_rev/`).

## 1. Check the reimplementation against the original code
    python3 -I tests/test_equivalence.py
Checks, with the same noise stream:
- vectorised EviTrack equals the original `inference/evitrack.py` for the J, E and TBD scores, with local pruning (G=inf) and with G=5;
- EviTrack-E with C=1 and no global pruning equals SIS (a claim in the paper);
- as C grows, local pruning approaches greedy maximisation.
Result on Dec 11, 2026: every check passed.

## 2. Make the datasets
    python3 run.py data --task dw1d        # also dw1d_occ, dw1d_asym, dw4d, dw8d
Settings follow the paper's parameter table (a=3, V0=0.06, dt=1, sigma_z=0.05, d=2,
sigma_x=0.12, T=200, tau=0.8, 100 trajectories per t_DD bin (30,80), (80,140), (140,170)).
The drift is the one the original code uses, 4V0/a^4 z(z^2-a^2); see the correction
in the revised appendix. The dataset is freshly simulated, so numbers differ from the
submitted paper's dataset.

## 3. Run the methods
    python3 run.py infer --task dw1d --suite main --seeds 0-9
Suites: `main` (11 methods), `compute` (BPF/SIS at N=16..1024, EviTrack-J at K=8..512),
`ablC`, `ablG` (G in 1,5,10,20,50), `ablK` (K in 4..64).
`queue.sh` runs the whole set used in the revision in order.

## 4. Aggregate
    python3 aggregate.py --task dw1d --suite main
    python3 aggregate.py --task dw1d --suite main --tau 0.9   # re-derive t_DD at another threshold
Writes `results/<task>/tables/<suite>.csv` (mean and 95% CI over seeds).

## 5. Tables for the manuscript
    python3 ../tex/make_evi_tables.py
Writes `rev_tables_evi*.tex` into `manuscripts/EVI26/`.

## Notes
- Metrics follow the paper: post-disambiguation branch accuracy and predictive
  log-likelihood in a +/-20 step window around t_DD. Added: gap to the exact grid
  posterior, Wasserstein-1, lost-basin rate, latency, model evaluations, wall time.
- Model-evaluation counts are relative to SIS with N=64.
