# Matched comparisons with fixed policies

The numerical check uses Python 3.12.14 and the packages in [constraints-analysis.txt](../constraints-analysis.txt). From the repository root, run `python -B analysis/analyze_path_b.py --check`. It reads the six files below and [the base missions](missions.csv.gz), computes the full set of contrasts and compares the output with [the archived result](path_b_summary.json). A successful check matches all 473 same-host zero-send pairs. It does not train a model.

| File | Comparison |
|---|---|
| [Query and mask controls](path_b1_core.csv.gz) | Query budgets and dispatch eligibility with frozen weights |
| [Shortlist rules](path_b2_scale.csv.gz) and [largest instances](path_b2_scale_150.csv.gz) | Arrival-time ranking with and without priority for ready coalitions |
| [Shared corridors](path_b3_corridor.csv.gz) | Passive control with the same query budget |
| [Budget controls](path_b3_pybullet.csv.gz) and [same-host outcomes](path_b3_pybullet_samehost.csv.gz) | Shared-gate rigid-body simulations under matched budgets |

In the summary, `b3.pybullet_samehost` supplies the figures for Table 8 and Figure 8. The Linux reference and the zero-budget passive arm serve as diagnostic comparisons. The [base table builder](tables.py) uses only the original missions. Its `physics.tex` describes the zero-budget comparison.

For an independent copy of the print plot, use `python -B figures/results.py --only 8 --out outputs/plots` with Liberation Sans installed. Rounding of a few means and per-seed summaries can differ by one final digit under older numerical libraries. Keep the recorded results and use the specified environment for the exact check.

The simulator entry points are [run_path_b.py](run_path_b.py), [run_b2_150.py](run_b2_150.py) and [run_b3_pybullet_severe.py](run_b3_pybullet_severe.py). They use [model checkpoints](../models/) and the dependencies in [requirements.txt](../requirements.txt). Run them only in a separate working tree. New records go to `outputs/diagnostics`. Same-host comparisons require both arms to run on the same numerical stack.
