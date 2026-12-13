"""Route blind scale cells and freeze local inputs for the extended analysis."""
import argparse
from collections import Counter
import hashlib
import json
import statistics

from common_v3 import CLASSICAL, MODELS, ROOT, SEEDS, atomic, canonical, provenance, sha
from final_analysis import verify
from run_v3_core_eval import blind_interfaces, design, evaluate, validation_design

RUNS = ROOT / "runs"


def core_specs():
    for spec in validation_design(SEEDS):
        yield dict(spec, device="cpu")
    for spec in design((*MODELS, *CLASSICAL), SEEDS):
        if spec["suite"] != "blind_scale":
            yield dict(spec, device="cpu")
            continue
        for item in blind_interfaces(spec, "eta", 16):
            gpu = (item["settings"]["n_agents"] == 150
                   and item["model"] == "tgsr_mixed" and "k" not in item)
            yield dict(item, device="cuda:0" if gpu else "cpu")


def training_blocks(rows):
    """V3 coverage calculation, split by objective within each 24-update block."""
    if [r["step"] for r in rows] != list(range(1, 241)):
        raise ValueError("expected updates 1 through 240")
    blocks = []
    for start in range(0, 240, 24):
        block = rows[start:start + 24]
        for mode in sorted({r["training_mode"] for r in block}):
            part = [r for r in block if r["training_mode"] == mode]
            episodes = sum(r["completed_episodes_this_update"] for r in part)
            episode_means = {}
            for key in ("mean_return", "weighted_throughput", "makespan", "success_rate", "idle_pct"):
                valid = [r for r in part if r.get(key) is not None and r["completed_episodes_this_update"]]
                mass = sum(r["completed_episodes_this_update"] for r in valid)
                total = sum(r[key] * r["completed_episodes_this_update"] for r in valid)
                episode_means[key] = total / mass if mass else None
            update_means = {}
            for key in ("policy_loss", "value_loss", "approx_joint_kl"):
                values = [r[key] for r in part if r.get(key) is not None]
                update_means[key] = statistics.mean(values) if values else None
            ready = sum(r["reserve_choices"]["available_turns"] for r in part)
            stay = sum(r["reserve_choices"]["available_stay"] for r in part)
            blocks.append(dict(first_update=start + 1, last_update=start + 24, mode=mode,
                               updates=len(part), episodes=episodes, episode_means=episode_means,
                               update_means=update_means, ready_turns=ready, ready_stay=stay,
                               ready_stay_rate=stay / ready if ready else None))
    return blocks


def freeze(specs):
    verify("core")
    files = sorted((RUNS / "core").glob("*.json"))
    actual = Counter(canonical(json.loads(p.read_text())["stamp"]["spec"]) for p in files)
    if actual != Counter(map(canonical, specs)):
        raise ValueError("core cells or devices differ from the full V3 design")
    stress = RUNS / "stress" / "stress_960.json"
    files.extend([RUNS / "selected_sparse.json", stress])
    if len(json.loads(stress.read_text())) != 960:
        raise ValueError("incomplete stress stage")
    blocks = []
    for name, (_, _, seeds, _) in sorted(MODELS.items()):
        for seed in seeds:
            folder = RUNS / "train" / name / str(seed)
            manifest = folder / "manifest.json"
            log = folder / "train_log.jsonl"
            doc = json.loads(manifest.read_text())
            spec = doc["spec"]
            if (spec["name"], spec["seed"], spec["updates"], spec["runtime"]) != (name, seed, 240, provenance()):
                raise ValueError(f"incompatible training run: {manifest}")
            for filename, expected in doc["files"].items():
                if sha(folder / filename) != expected:
                    raise ValueError(f"training artifact changed: {folder / filename}")
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            if rows[0]["step"] != 0:
                raise ValueError(f"missing initial validation: {log}")
            blocks.append(dict(model=name, seed=seed, blocks=training_blocks(rows[1:])))
            files.extend([manifest, log])
    summary = RUNS / "analysis" / "training_block_summary.json"
    snapshot = RUNS / "control" / "core_stop_sha256.json"
    digests = {str(p.relative_to(RUNS)): sha(p) for p in files}
    summary_hash = hashlib.sha256(canonical(blocks).encode()).hexdigest()
    digests[str(summary.relative_to(RUNS))] = summary_hash
    if summary.exists() and sha(summary) != summary_hash:
        raise ValueError(f"training summary differs: {summary}")
    if snapshot.exists() and json.loads(snapshot.read_text()) != digests:
        raise ValueError(f"refusing to replace an inconsistent snapshot: {snapshot}")
    if not summary.exists():
        atomic(summary, blocks)
    if not snapshot.exists():
        atomic(snapshot, digests)
    print(len(files) + 1, "frozen inputs,", len(blocks), "training runs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "scale", "freeze"))
    args = parser.parse_args()
    specs = list(core_specs())
    if args.stage == "plan":
        print(Counter((sp["suite"], sp["device"]) for sp in specs))
        return
    if not __debug__:
        parser.error("run with Python assertions enabled")
    choice = json.loads((RUNS / "selected_sparse.json").read_text())
    if choice["runtime"] != provenance() or (choice["winner"]["rank"], choice["winner"]["k"]) != ("eta", 16):
        raise ValueError("local validation did not select the V3 interface in this runtime")
    if args.stage == "freeze":
        freeze(specs)
        return
    import torch
    from syncrev.gpu_guard import acquire
    torch.set_num_threads(1)
    for spec in specs:
        if spec["suite"] == "blind_scale":
            device = spec.pop("device")
            if device == "cpu":
                evaluate(RUNS, spec, device)
            else:
                with acquire(device):
                    evaluate(RUNS, spec, device)


if __name__ == "__main__":
    main()
