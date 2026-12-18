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
