# Scheduler selection and coalition readiness under uncertain arrivals in multi-robot rendezvous

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920) · Zhejiang University

[Technical supplement](supplementary/supplement.pdf) · [Highlights](supplementary/highlights.txt) · [Visual overview](supplementary/graphical_abstract_caption.txt) · [Experiment guide](code/dispatch/README.md) · [Citation](CITATION.cff)

**SyncRev** checks whether idle robots and reliable reservations can cover a task's skill requirements. This determines when a robot may wait and helps select tasks for the graph policy.

![A lift and a gripper must meet. The chart compares the full graph with two shortlists of 16 tasks.](figures/graphical_abstract.png)

The overview uses a Blender scene and editable PowerPoint objects. All comparisons use simulation records.

Under uncertain travel times, compare schedulers on the same missions and information budgets. A reversal relative to a deterministic dispatcher can persist even with no queries. To isolate communication, the rigid-body comparison uses the same host and an eight-slot budget for both arms.

At 150 robots and 500 tasks, we held S's weights fixed and replaced the full graph with a shortlist of 16 tasks ranked by predicted arrival (ETA). On average, S completed **43.77 more tasks in 120 s** and waited **9.01 s longer per robot** on site. Both rose on all 20 missions after averaging over five fits. Mean completions reached 291.18 with ETA and 330.40 with the classical PCFA comparator.

Release tag for this paper: `paper-20261227`.

## Verify the release and rebuild the results

Use a fresh Python 3.12 environment and **Liberation Sans** for the figures. Run from the repository root. On Linux replace the first command with `sha256sum -c SHA256SUMS`.

```bash
shasum -a 256 -c SHA256SUMS
python -m pip install -r requirements-analysis.txt -c constraints-analysis.txt
unset PYTHONOPTIMIZE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p tmp
python analysis/replay_summary.py
python analysis/certify.py
python analysis/consistency.py
python analysis/tables.py --out tmp/reference_tables
python analysis/analyze_path_b.py --check --out tmp/path_b_summary.json
python figures/results.py --out tmp/plots
```

[The six counterfactual data files and their analysis](analysis/README.md) cover query budgets, dispatch masks, shortlist rules and matched passive controls. Figure 8 and Table 8 compare the eight-slot arms. All 473 zero-send pairs agree on the same host. The estimated return-time differences for S and U have intervals spanning zero.

The original `tables.py` produces 18 diagnostic tables from the base records. Their unmatched passive controls are retained for attribution. Use `path_b_summary.json` for budget-matched comparisons. The figure command writes Figures 4–8 and S1–S2 (PDF and PNG). To compile the supplement, run `(cd supplementary && latexmk -pdf -outdir=../tmp/supplement supplement.tex)`.

For Figures 1–3 and the graphical abstract, run `python figures/diagrams.py` with LibreOffice's `soffice` on the path. **Use a disposable copy** because this overwrites [editable PowerPoint files and PDFs](figures/). Optionally rebuild the station illustration first with Blender 5.2 via `blender --background --factory-startup --python figures/scene.py`.

## Replay the initial decisions

The [paired rows](analysis/replay.csv.gz) and [slot scores](analysis/replay.npz) compare filtering full-graph scores with scoring the shortened graph again. The replay freezes each initial ledger without applying actions.

Across five scales, 130 ledgers × 8 focal robots × 3 policies × 5 fits × 2 rankings yield **31,200 paired rows**. Only 16,740 rows involved actual cropping. Matching the full graph, ETA and Rate (estimated completion rate) on the same observation, policy and fit gives 8,370 triples with both inputs shortened. In **632 triples**, no fixed ordering reproduces all three choices.

For fresh inference with the [15 actors](models/), add Make and a C++17 compiler. Keep the single-thread settings above. No PyTorch, PyBullet or GPU is needed.

```bash
make -C code native
python analysis/replay.py --first --out tmp/first.csv.gz
```

`--first` checks one ledger per scale (1,200 rows). Expect zero disagreements across [1,800 archived actions](data/analysis/probe_summary.json). The stability and ordering checks require the full replay and its companion `tmp/replay.npz`. The first eight observations per ledger are evaluated without applying the preceding actions. All eligible tasks are initially ready. This comparison tests selection within that class.

```bash
python analysis/replay.py --out tmp/replay.csv.gz
python analysis/certify.py --file tmp/replay.csv.gz
python analysis/consistency.py --file tmp/replay.csv.gz
```

## Read the mission comparisons

[175,890 rows](analysis/missions.csv.gz) cover 46,190 core runs including validation, 120,300 corridor records and 9,400 PyBullet runs. The corridor sweeps reuse 24,600 reference rows, leaving 95,700 distinct combinations of settings, missions and seeds. The fixed-layout and shared-gate physics tests use different depot criteria, as detailed in the supplement. Within each design, average fits before pairing missions. The fields `wt` and `awt` give completed weight and on-site waiting per robot. The standard Return tests count timeouts at 360 s. In the timing projection, the legacy `decision` column indexes evaluation calls, including re-evaluations with one reply withheld. Resample the [7,667 message deletions](analysis/deletions.csv.gz) by mission.

With S, severe alerts and SoftBayes reduced secondary contacts on all 100 corridor missions and shortened capped return time on 84. This compares the eight-slot protocol with passive execution. The budget can affect decisions even without transmissions. The matched comparison in [the diagnostic summary](analysis/path_b_summary.json) keeps the passive budget at eight.

| Analysis | Commands |
| --- | --- |
| Paired outcomes and disruption penalties | `python analysis/paired.py` and `python analysis/contrasts.py` |
| Waiting, alerts and sensitivity to training seeds | `python analysis/diagnostics.py` and `python analysis/sensitivity.py` |
| 186,922 timed policy calls including reply checks on one common 150-robot mission | `python analysis/timing.py` |
| Finite checks and symbolic identities | `python analysis/bounds.py` and `python theory/verify_v3_theory.py` |

The 95% intervals use 100,000 mission resamples (seed 271828). Crossed intervals independently resample matched fits (seed 314159). The [CPU/GPU comparison](data/analysis/trajectory_parity.json) matched 229 of 230 FP32 trajectories.

## Run new experiments

Use a separate Linux checkout and follow the [experiment guide](code/dispatch/README.md) for Python 3.11, [runtime dependencies](requirements.txt), CUDA training and evaluation. The exported actors and [six sender fits](data/push_training/) cover only part of the design, which requires 107 training runs. After a complete run, keep new records separate with `python analysis/extract.py --source runs --out tmp/projected`. The distributed analysis uses compact projections. Full cell archives and the remaining training checkpoints are not required to reproduce the tables or figures.

The software is distributed under the [MIT license](LICENSE).
