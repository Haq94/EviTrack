# EviTrack revision experiments (Dec 2026)

Added on a separate branch. The original code is untouched. CPU only. Scripts
use absolute paths from the machine they ran on.

- `scripts/` re-implements the benchmark and checks equivalence with the
  original inference code (`scripts/tests/test_equivalence.py`).
- `results/dec11_dec17/`: 1-D, 4-D and 8-D double-well tables from earlier rounds.
- `results/r3_coupled/`: interacting-coordinate double well (`scripts/coupled.py`).

## Coupled double well (round 3)

Each coordinate's transition mean gets J * (mean of ring neighbours - z_k), so
the exact filter no longer factorises. Reference = bootstrap PF with 10k to 20k
particles; decision time = first t where reference mass on the true sign
pattern exceeds 0.9. 100 trajectories per bin, 5 seeds. "-F" methods run per
coordinate on the uncoupled 1-D model (misspecified). Metric: BA_post.

J = 0.01 (neighbour sign agreement 0.82, reference 0.946):
EviTrack-J-K512 0.484, EviTrack-J-K128 0.403, SIS-N1024 0.313,
EviTrack-J 0.284, EviTrack-F 0.269, SIS 0.224, BPF 0.116.

J = 0.004 (agreement 0.65, reference 0.957):
EviTrack-F 0.553, SIS-F 0.429, EviTrack-J-K128 0.356, EviTrack-J 0.277,
SIS 0.267, BPF 0.079.

Under weak coupling factorised EviTrack stays best. At J = 0.01 the factorised
gain disappears and joint EviTrack is the best joint method at equal cost.
EviTrack beats SIS at every matched budget; all methods remain well below the
reference. Full tables: `results/r3_coupled/*/summary.json`.

## Growth model benchmark, UNGM (round 4, `scripts/ungm.py`)

The standard bimodal particle-filter benchmark: x_t = x/2 + 25x/(1+x^2) + 8cos(1.2t) + v,
y_t = x^2/20 + w, w ~ N(0,1), x_0 ~ N(0,5). y only sees x^2, so the sign of x is ambiguous at every
step. Reference = exact grid filter. 200 trajectories of length 100, 5 seeds. BA = posterior mass on
the true sign (averaged over steps); |P-ref| = mean gap to the exact filter's sign probability.

Standard noise (v ~ N(0,10)); exact filter BA 0.749:

| Method | particles | BA | gap to exact |
|---|---|---|---|
| BPF | 1024 | 0.749 | 0.015 |
| BPF | 64 | 0.739 | 0.070 |
| EviTrack-J, global pruning every step (G=1) | 128 | 0.756 | 0.135 |
| Beam search (EviTrack G=1) | 32 | 0.752 | 0.149 |
| EviTrack-J (default, no global pruning) | 128 | 0.666 | 0.319 |
| SIS | 1024 | 0.660 | 0.321 |
| EviTrack-J (default) | 32 | 0.645 | 0.343 |

Low noise (v ~ N(0,1)); exact BA 0.858: BPF-1024 0.858 (gap 0.008), EviTrack-J-K128-G1 0.868
(gap 0.048), default EviTrack-J-K128 0.809 (gap 0.179), SIS-1024 0.804.

On UNGM the default EviTrack behaves like SIS: without resampling or frequent global pruning its
hypotheses lose one of the two signs (both signs alive on ambiguous steps: 26% vs 82 to 90% for BPF).
With global pruning every step it gets the highest sign accuracy of any method, above the exact
filter, which means it is overconfident (larger gap to the exact posterior than a 64-particle BPF).
This is a limitation worth stating: EviTrack's advantage is in the rare-disambiguation regime of the
double well, not on a benchmark where the sign is re-decided constantly.

### Ablation: global-pruning interval G and beam size K (round 4)

Gap to the exact filter's sign probability (lower is better), 5 seeds:

| Setting | standard noise | low noise |
|---|---|---|
| K=128, G=1 | 0.135 | 0.048 |
| K=128, G=2 | 0.189 | 0.074 |
| K=128, G=5 | 0.243 | 0.113 |
| K=128, G=10 | 0.273 | 0.139 |
| K=128, G=20 | 0.296 | 0.158 |
| K=128, default | 0.319 | 0.179 |
| K=8, G=1 | 0.187 | 0.121 |
| K=32, G=1 | 0.149 | 0.068 |
| K=512, G=1 | 0.125 | 0.040 |
| BPF, 64 particles | 0.070 | 0.038 |
| BPF, 1024 particles | 0.015 | 0.008 |

The gap shrinks steadily as global pruning gets more frequent and as the beam grows. At low noise,
EviTrack with K=512 and G=1 is close to a 64-particle BPF (0.040 vs 0.038). At standard noise it stays
about twice as far from the exact posterior as BPF-64. Note that BA above the exact filter's
(0.758 vs 0.749 for K=512, G=1) is a sign of overconfidence, not better inference: BA rewards putting
all mass on the more likely sign, which the exact posterior does not do.
