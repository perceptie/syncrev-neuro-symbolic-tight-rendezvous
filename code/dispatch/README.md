# Running the full SyncRev experimental design

Run the commands below from the repository root, in the same Bash session. They describe a **fresh experiment** using the V3 design. The plans are inexpensive. Training, simulation, paired timing and statistical analysis require substantial compute. For the archived results, read `data/analysis/` directly. Its two compressed JSON files can be read with Python's `gzip.open`.

## 1. Prepare one checkout and inspect the plans

Use Linux, Python 3.11, a C++17 compiler, Make, `taskset`, `nvidia-smi` and CUDA-capable PyTorch. The original environment used Python 3.11.17, PyTorch 2.6.0 with CUDA 12.4, NumPy 2.3.5, SciPy 1.16.3 and PyBullet 3.2.7. The physics guard checks the exact PyBullet version. The full schedule uses POSIX locks, forked processes and Linux CPU affinity. A CPU-only installation can inspect the plans.

Activate the intended Python environment first. Install a PyTorch build appropriate for the GPU driver before installing the other requirements. Build the two native libraries **before** running the plans, since the simulator loads `cosy_ops.so` at import. Keep Python assertions enabled throughout.

```bash
python -m pip install -r requirements.txt
make -B -C code native
export PYTHONPATH="$PWD/code:$PWD/code/experiments"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
unset PYTHONOPTIMIZE
python code/experiments/run_v3_train.py --plan
python code/dispatch/prepare_core.py plan
python code/dispatch/matrix.py plan
```

Use an empty `runs/` for a new experiment. Resume only in the same checkout with the same build, package versions, device assignments and inputs. The runners key cells by the runtime, input digests and resolved paths. Rebuilding libraries or moving an active run can invalidate its cache. The commands below use the default repository-local `runs/` throughout.

The release includes 15 exported NumPy actors under `models/` and six push gates under `data/push_training/`. The complete run needs all model families, best and final checkpoints, training logs and manifests. `common_v3.checkpoint` looks under `runs/train/<model>/<seed>/`. Copying the released actors, gate records or `data/selected_sparse.json` into `runs/` cannot recreate these inputs or their provenance.

## 2. Run stress checks, training and the core design

Choose authorized, available GPU devices for training. The example assumes two visible GPUs. With one GPU use only `--devices cuda:0`. The launcher assigns CPU affinity to each device worker. Each run trains for 240 updates with 12 environments and six simulation workers. Wait for each command to finish successfully before starting the next one.

```bash
python code/experiments/stress_v3.py --workers 6 --out runs/stress/stress_960.json
python code/experiments/run_v3_train.py --devices cuda:0 cuda:1
python code/experiments/run_v3_core_eval.py --device cpu --stages sparse_validation select
python code/experiments/run_v3_core_eval.py --device cpu --stages standard hard_shift
python code/dispatch/prepare_core.py scale
python code/dispatch/prepare_core.py freeze
```

- Expect 960 stress cases and 107 training runs over 27 configurations. The selection step scores 15 interfaces using validation missions 150001–150010. The extended protocol requires the local winner to be ETA with K = 16. If a new run selects differently, preserve that result and investigate before proceeding. Do not substitute the released winner.
- The explicit `--stages` lists matter. The default core runner would also write a smaller probe and a different latency experiment into the same directories. For this design only `dispatch/probe.py` and `dispatch/collate_timing.py` should write those cells.
- `prepare_core.py scale` calls the original evaluator for the blind scale interfaces. Five full-graph 150 × 500 `tgsr_mixed` cells use logical `cuda:0`, and the remaining 285 use CPU. The public driver runs the cells sequentially and preserves the original device allocation. It does not reproduce the original cluster's worker scheduling or backend benchmark.
- `freeze` checks the exact 1,365 specifications (300 validation, 620 standard, 155 hard shift, 290 scale), the cell stamps and training artifacts. It rebuilds the 24-update blocks by objective in `runs/analysis/training_block_summary.json` and records local digests in `runs/control/core_stop_sha256.json`. The latter covers the core cells, sparse choice, stress file, manifests, training logs and block summary. Historical cluster scheduling logs are outside this snapshot.

## 3. Train the gates and run the CPU extensions

The six shards fit two gate types at seeds 11, 22 and 33. The loop runs the shards one at a time with 12 workers each. Run them separately from the large CPU pools. Both matrix stages check that all six gate files and their local runtime records exist. Use a lower `WORKERS` value on smaller machines (valid range 1–72).

```bash
export CUDA_VISIBLE_DEVICES=""
WORKERS=64
(
    set -e
    for i in 0 1 2 3 4 5
    do
        python code/experiments/run_v3_comm_eval.py --stages train_push --workers 12 --shards 6 --shard "$i"
    done
    python code/dispatch/probe.py --workers "$WORKERS"
    python code/dispatch/matrix.py bench
    python code/dispatch/matrix.py comm --workers "$WORKERS"
    python code/dispatch/matrix.py pybullet --workers "$WORKERS"
)
```

The benchmark runs and caches one real corridor batch. Leave the communication and physics commands in separate Python processes so their no-PyTorch checks apply. The complete matrix uses the following counts.

| Output under `runs/` | Expected content |
|---|---|
| `probe/`, `complexity.json` | 75 cells, 3,600 probe rows and 135 complexity entries |
| `comm/` | 9,690 unique batches mapped to 12,150 cells, including shared default conditions |
| `pybullet/` | 248 static and 1,632 shared cells of five missions each, 9,400 rollouts at 60 Hz |
| `control/final/` | Both execution plans used for coverage checks |

## 4. Time paired CPU and GPU trajectories

Use CPUs in the process's allowed set. The original CPU run used cores 1–5 and pinned the GPU process to CPU 27. Adjust those IDs to the available hardware. Inspect `nvidia-smi` and select one idle physical GPU by its full UUID. Keep the same GPU for timing and diagnostic replay. The singleton visible GPU is logical `cuda:0`. The timing driver checks for competing compute processes and takes an exclusive project lease.

```bash
taskset -pc $$
python code/dispatch/stable.py cpu --cpus 1 2 3 4 5
nvidia-smi -L
nvidia-smi
read -r -p "Idle GPU UUID (GPU-...): " GPU_UUID
CUDA_VISIBLE_DEVICES="$GPU_UUID" taskset -c 27 python code/dispatch/stable.py cuda:0 --uuid "$GPU_UUID"
python code/dispatch/collate_timing.py > runs/control/final/hash_assertion.log 2>&1
```

Inspect the exit status and `runs/control/final/hash_assertion.log` before continuing. The symmetric protocol writes 460 device cells under `runs/timing_symmetric/`. Each training seed uses five missions per interface and scale, except the largest full-graph case, which uses one. Collation requires all 230 pairs and writes 25 latency cells, `analysis/latency_pooled.json` and `analysis/trajectory_parity.json` before its **final trajectory equality assertion**.

The archived FP32 run matched 229 of 230 pairs and failed that assertion. A fresh run can differ. Stop on missing cells, invalid digests or any earlier error. If only the final equality assertion fails, keep the failed result and diagnose it after the timing process has exited. Run the following command also on a complete match to record an empty mismatch list.

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" python code/dispatch/debug_parity.py --gpu "$GPU_UUID"
```

For each mismatched pair the diagnostic checks the original FP32 trajectories, locates the first differing action and compares FP64 replays. The four replay cells per mismatch live in `runs/parity_replay/`. Replay results are separate from the primary timing evidence. A failed parity audit remains a failure even if the FP64 trajectories match.

## 5. Analyze, package and verify locally

Run these commands only after all workers have finished. The analysis command checks coverage, source and input digests, logs and export diagnostics. The parallel analysis calls the existing pairing and resampling functions. Inspect the analysis log on failure. Create the completion marker only after a successful analysis. Proceed to packaging only on success.

```bash
python code/dispatch/final_analysis.py --workers "$WORKERS" > runs/control/final/analysis.log 2>&1 &&
    echo analysis_complete >> runs/control/final/analysis.log
```

```bash
python code/dispatch/pack_final.py --formal-only comm pybullet probe_latency &&
python code/dispatch/pack_final.py manifest &&
python - <<'PY'
import hashlib, json, tarfile
from pathlib import Path

root = Path("runs")
control = root / "control" / "final"
manifest = json.loads((control / "manifest.json").read_text())
for name, digest in manifest.items():
    with (root / name).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, name
for tag in ("comm", "pybullet", "probe_latency"):
    expected = json.loads((control / f"{tag}_members.json").read_text())
    with tarfile.open(root / "archives" / f"{tag}.tar.gz", "r|gz") as archive:
        for member in archive:
            assert member.isfile() and member.name in expected, member.name
            with archive.extractfile(member) as stream:
                digest = expected.pop(member.name)
                assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, member.name
    assert not expected, tag
print("Verified local manifest and three archive member lists")
PY
```

`manifest` rechecks the inputs recorded in `runs/analysis/sha256.json`. The verification block then reads each local archive without extracting it. The three extension archives do not include the full training tree or raw core cells. Keep `runs/` if future replay is required. The public procedure replaces the original host-specific process audit, file transfer and private report rendering with local digest checks. It produces analysis JSONs and local archives, with no server access.

### Historical pilot only

The preliminary FP32 pilot stopped after 30 CPU and 13 GPU cells. It used `timed.py` under `runs/timing/` before the symmetry rule was introduced. The original diagnostic order was CPU capture with `python code/dispatch/audit_actions.py`, GPU replay with `CUDA_VISIBLE_DEVICES="$GPU_UUID" python code/dispatch/audit_actions.py --gpu "$GPU_UUID"`, then `python code/dispatch/pilot.py` to check graph transpositions and negative controls. These checks require matching pilot inputs. See `data/analysis/pilot_summary.json` for the released record.

The default historical packer expects those 43 interrupted pilot cells and four diagnostic graphs. A new `timed.py` run schedules the entire design, so it cannot recreate the historical stopping point automatically. Use `--formal-only` for a fresh archive. It excludes only the two pilot directories and retains the full formal timing, probe, latency and mismatch-replay counts.
