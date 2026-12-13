# SyncRev

**Learning when to commit in multi-robot rendezvous under uncertain arrivals**

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920) · Zhejiang University

[Technical supplement](supplementary/supplement.pdf) · [Highlights](supplementary/highlights.txt) · [Numerical results](data/analysis/) · [Experiment guide](code/dispatch/README.md) · [Citation](CITATION.cff)

![A lift and a gripper need to arrive together. A readiness test constrains waiting. The same strict graph policy completes more work with a shortlist at 150 robots.](figures/graphical_abstract.png)

A free robot can waste time at an empty station or hold up a team that needs just one more skill. SyncRev tests which teams can form before a graph policy ranks tasks. The same test helps order candidates for a large fleet. At a blocked gate, a warning lets each recipient choose between waiting and taking a detour.

The reported results come from simulation. The strict policy has the shortest mean capped return time among nonprivileged learned policies on four stochastic tests. At 150 robots the arrival shortlist adds 43.77 tasks for that policy. The classical PCFA adaptation still completes more. On 100 corridor missions the strict policy with the eight-slot severe-alert protocol reduces secondary contacts on all 100 after averaging across seeds. It cuts capped time on 84.

## Reproduce the archived comparisons

Use a fresh Python 3.11 or 3.12 environment at the repository root. No GPU, training or robotics simulator is needed for this step. The checksums apply to the distributed files before any local regeneration.

```bash
shasum -a 256 -c SHA256SUMS
python -m pip install -r requirements-analysis.txt
python analysis/paired.py
python analysis/diagnostics.py
python analysis/sensitivity.py
python analysis/timing.py
python analysis/bounds.py
python analysis/tables.py --out tmp/tables
python figures/results.py --out tmp/plots
python theory/verify_v3_theory.py
```

On Linux, `sha256sum -c SHA256SUMS` is equivalent. The figure and table scripts reuse the mission records, exported probe and timing summaries, and aggregated training curves. The supplement contains its tables inline and builds independently with `latexmk -pdf supplement.tex` in `supplementary/` using elsarticle and the standard TeX Live packages.

| Question | Evidence and analysis |
|---|---|
| Which teams can form and which actors finish? | Tables 1–3, S1 and Figure 4. Compare joint-mode strict S (`tgsr_mixed_strict`), permissive U (`tgsr_mixed`) and strict Horizon H* (`tgsr_strict_h`). |
| What changes when a large graph is cropped? | Figure 5, Tables S2–S3, [selection](data/selected_sparse.json), [probes](data/analysis/probe_summary.json) and [timings](data/analysis/latency_pooled.json). ETA and rate use the same limit of 16. |
| Does avoiding a closure save time? | Figures 6–7, Tables 4–5 and S4–S6. Pair the same missions under severe alerts and passive execution. Keep timeouts at 360 s. |
| Does the result transfer to rigid bodies? | Figure 8, Tables 6 and S7. Fixed-public-map and shared-gate tests use different missions. No physical robot is involved. |
| Why can recovery terminate? | [Proofs](supplementary/supplement.pdf), [stress records](data/stress/stress_960.json) and [finite checks](analysis/bounds.py). The tighter launch bound reuses the same runs. |

### Reading the data

* [missions.csv.gz](analysis/missions.csv.gz) holds 175,890 outcomes. Core contributes 46,190 including 3,000 validation cases, corridors 120,300 and PyBullet 9,400. The remaining 1,200 corridor records are deletion baselines. [deletions.csv.gz](analysis/deletions.csv.gz) contains their 7,667 individual message interventions. Repeated defaults in sweeps share cases. Row counts are not independent sample sizes.
* Filter by `suite` and design factors before grouping by `mission`. The actor seed is `train` and the learned sender seed is `gate`. Blank fields depend on the design. `wt` is weighted work. For Return (`makespan`), `time` is capped seconds and `success` records completion and return. In the corridor and shared-gate tests `contacts` counts distinct secondary robot encounters per closure summed over the mission. `sent` is the recorded communication count where supplied. `ready` and `stays` are ready opportunities and voluntary waits, with `partial` and `partial_stays` for the remaining eligible turns.
* [paired.py](analysis/paired.py) averages over replicates within each mission and uses 100,000 mission resamples with seed 271828. Deletion estimates divide the resampled sum of changes by the resampled number of deletions. Mission identifiers are sorted here. The original [statistical archive](data/analysis/statistics.json.gz) used encounter order for deletion clusters, which can slightly shift finite bootstrap endpoints. [sensitivity.py](analysis/sensitivity.py) also resamples matched training seeds using seed 314159. These are exploratory marginal intervals. [diagnostics.py](analysis/diagnostics.py) reconstructs waiting denominators, seed means, message counts and the contribution of each pair of return outcomes to the overall time difference.
* In the shared-gate comparisons, passive execution starts with zero slots. Enabling the alert budget changes task inputs and can enable extra turns even with no sends. For U in rigid-body Return, 108 of 200 pairs have no sends on either side. In 69 of those pairs the outcomes differ. The overall 19.83 s mean saving compares complete protocols. Grouping by realized traffic cannot identify the effect of information alone. Run [diagnostics.py](analysis/diagnostics.py) for the decomposition.
* The [original checks](theory/) retain the original experiment's numbering. They test algebra, sampled attention graphs and simulated single-decision costs. The analytical arguments and assumptions in the current supplement govern the results. In particular a check on a silent-channel identity does not validate a history-dependent posterior. [timing.py](analysis/timing.py) compares pooled calls on the one common 150-robot timing mission using [the projected latencies](analysis/timing.csv.gz). The [parity audit](data/analysis/trajectory_parity.json) records one FP32 mismatch out of 230 CPU/GPU pairs. A separate FP64 diagnostic does not change this result.

### Editable diagrams

In a disposable checkout, run `python figures/diagrams.py` with Arial and LibreOffice's `soffice` on the path. It rewrites the PowerPoint and PDF versions of Figures 1–3 and the graphical abstract. The timeline and network use native shapes. The station is an illustrative render, separate from the experimental simulator. To regenerate that image and its annotation coordinates first run `blender --background --factory-startup --python figures/scene.py` with Blender 5.2. PDF metadata, fonts and rasterization can vary by platform.

## Build and run the simulator

Use Python 3.11 with a C++17 compiler and Make. Select an appropriate PyTorch build for your hardware and install [runtime requirements](requirements.txt). Keep assertions enabled.

```bash
python -m pip install -r requirements.txt
make -B -C code test PYTHON=python
export PYTHONPATH="$PWD/code:$PWD/code/experiments"
python code/experiments/run_v3_train.py --plan
python code/dispatch/prepare_core.py plan
python code/dispatch/matrix.py plan
```

The [full run guide](code/dispatch/README.md) specifies Linux, device selection, training, required evaluation stages, input generation, checks and packaging. The original experiment used 107 training runs. The [15 exported actors](models/) and [six sender fits](data/push_training/) are a subset of the assets required for a fresh run. The full training logs, intermediate weights and raw execution archives are outside this repository. The `v3` identifiers preserve the experimental design. The revised analysis uses those same observations.

After a complete new run, `python analysis/extract.py --source runs --out tmp/projected` produces new compact records from the three cell directories. Keep these separate from the released records. For a fresh analysis, use a separate checkout with the new CSVs in `analysis/` and the corresponding summaries in `data/`. Do not mix training or evaluation generations.

The software is distributed under the [MIT license](LICENSE).
