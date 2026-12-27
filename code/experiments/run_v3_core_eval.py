"""Standard, shift, validation-only sparse selection, blind scale tests and diagnostics."""

import json
from itertools import product
import numpy as np
from common_v3 import (
    MODELS,
    SEEDS,
    canonical,
    lock,
    sha,
    model_seeds,
    eval_modes,
    CLASSICAL,
    SCALES,
    atomic,
    cell,
    checkpoint,
    parser,
    plan_counts,
)
from mission_v3 import mission

KVALUES = (16, 24, 32, 48, 64)
SPARSE_MODELS = ('tgsr_mixed', 'tgsr_mixed_strict', 'tgsr_strict_h')
VALIDATION_MODELS = ('tgsr_mixed', 'tgsr_strict_h')
SCALE_MODELS = (*SPARSE_MODELS, 'h1_cosy_h', 'syncrev_h', *CLASSICAL)
RANKS = ("eta", "cosy_rate", "cosy_gain")


def large_options(n, m):
    return dict(
        n_agents=n,
        n_tasks=m,
        mode="horizon",
        layout="multi_room",
        query_budget=max(8, round(2 * n / 3)),
    )


def design(names, seeds):
    for name in names:
        for s in model_seeds(name, seeds):
            base = dict(model=name, train_seed=s)
            for mode in eval_modes(name):
                for family, prob in [
                    ("MA-AT", 0.45),
                    ("SA-AT", 0.45),
                    ("SA-BT", 0.45),
                    ("MA-AT", 0.0),
                ]:
                    yield dict(
                        suite="standard",
                        first=200001,
                        count=50,
                        settings=dict(
                            mode=mode,
                            family=family,
                            p_disrupt=prob,
                            layout="rooms",
                            n_agents=12,
                            n_tasks=30,
                            t_cap=360.0,
                        ),
                        **base,
                    )
                yield dict(
                    suite="hard_shift",
                    first=200201,
                    count=30,
                    settings=dict(
                        mode=mode,
                        layout="rooms",
                        n_agents=12,
                        n_tasks=30,
                        p_disrupt=0.65,
                        rho_sev=0.55,
                        t_cap=360.0,
                    ),
                    **base,
                )
            if name not in SCALE_MODELS:
                continue
            for n, m in SCALES:
                yield dict(
                    suite="blind_scale",
                    first=200201,
                    count=20 if n >= 100 else 30,
                    settings=large_options(n, m),
                    **base,
                )


def evaluate(root, spec, device):
    name = spec["model"]
    s = spec["train_seed"]
    path = checkpoint(root, name, s, "pt") if s is not None else None

    def run():
        return [
            mission(
                name,
                i,
                spec["settings"],
                path,
                device,
                spec.get("k"),
                spec.get("rank", "eta"),
            )
            for i in range(spec["first"], spec["first"] + spec["count"])
        ]

    return cell(root, "core", dict(spec, device=device), run, [path] if path else [])


def validation_design(seeds):
    for rank, k, name, (n, m), s in product(RANKS, KVALUES, VALIDATION_MODELS, SCALES[-2:], seeds):
        yield dict(suite="sparse_validation", model=name, train_seed=s, first=150001,
                   count=10, k=k, rank=rank, settings=large_options(n, m))


def choose(root, seeds, device):
    import hashlib
    from common_v3 import provenance
    scores = {}
    for spec in validation_design(seeds):
        path = checkpoint(root, spec["model"], spec["train_seed"], "pt")
        stamp = dict(spec=dict(spec, device=device), runtime=provenance(),
                     inputs={str(path.resolve()): sha(path)})
        digest = hashlib.sha256(canonical(stamp).encode()).hexdigest()
        doc = json.loads((root / "core" / (digest + ".json")).read_text())
        rows = doc["result"]
        if (canonical(doc["stamp"]) != canonical(stamp)
                or doc["sha256"] != hashlib.sha256(canonical(rows).encode()).hexdigest()
                or [row["seed"] for row in rows] != list(range(150001, 150011))):
            raise ValueError("invalid sparse validation cell " + digest)
        scores.setdefault((spec["rank"], spec["k"]), []).append(
            np.mean([r["weighted_throughput"] / spec["settings"]["n_tasks"] for r in rows]))
    candidates = [dict(rank=rank, k=k, mean_wt_per_task=float(np.mean(values)))
                  for (rank, k), values in scores.items()]
    winner = max(candidates, key=lambda c: (c["mean_wt_per_task"], -c["k"], c["rank"] == "cosy_rate"))
    choice = dict(winner=winner, candidates=candidates, validation_seeds=list(range(150001,150011)),
                  models=list(VALIDATION_MODELS), train_seeds=list(seeds), runtime=provenance())
    target = root / "selected_sparse.json"
    with lock(target.with_suffix(".lock")):
        if target.exists() and json.loads(target.read_text()) != choice:
            raise ValueError("existing sparse selection differs")
        atomic(target, choice)
    return choice


def blind_interfaces(spec, rank, k):
    yield spec
    if spec["model"] in SPARSE_MODELS:
        for method in dict.fromkeys((rank, "eta", "cosy_rate")):
            yield dict(spec, k=k, rank=method)


def main():
    p = parser(__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--latency-devices", nargs="*", default=["cuda:0"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    stages = ("sparse_validation", "select", "standard", "hard_shift", "blind_scale", "probe", "latency")
    p.add_argument("--stages", nargs="+", choices=stages, default=stages)
    a = p.parse_args()
    if not 0 <= a.shard < a.shards:
        p.error("invalid shard")
    if a.shards != 1 and {"select", "latency"}.intersection(a.stages):
        p.error("run selection after all validation shards and latency exclusively")
    names = a.models or (*MODELS, *CLASSICAL)
    specs = [spec for spec in design(names, a.seeds) if spec["suite"] in a.stages]
    validation = list(validation_design(a.seeds)) if "sparse_validation" in a.stages else []
    diagnostic = list(product(a.seeds, SCALES))
    if a.plan:
        plan_counts([*validation, *specs, *(dict(suite=stage) for stage in ("probe", "latency")
                                            if stage in a.stages for _ in diagnostic)])
        return
    import torch
    from mission_v3 import load_model
    from syncrev.model import model_complexity
    from syncrev.gpu_guard import acquire
    from contextlib import nullcontext

    torch.set_num_threads(1)
    with acquire(a.device) if a.device.startswith("cuda") else nullcontext():
        for spec in validation[a.shard::a.shards]:
            evaluate(a.out, spec, a.device)
        if "select" in a.stages:
            choose(a.out, a.seeds, a.device)
        if {"blind_scale", "probe", "latency"}.intersection(a.stages):
            choice = json.loads((a.out / "selected_sparse.json").read_text())
            rank, k = choice["winner"]["rank"], choice["winner"]["k"]
        for spec in specs[a.shard::a.shards]:
            interfaces = blind_interfaces(spec, rank, k) if spec["suite"] == "blind_scale" else (spec,)
            for interface in interfaces:
                evaluate(a.out, interface, a.device)
    if "latency" in a.stages:
        table = []
        for name in names:
            if name not in CLASSICAL:
                path = checkpoint(a.out, name, a.seeds[0], "pt")
                config = load_model(path, "cpu").config
                table.extend(dict(model=name, n=n, m=m, **model_complexity(config, n, m)) for n,m in SCALES)
        atomic(a.out / "complexity.json", table)
    for s, (n, m) in diagnostic[a.shard::a.shards]:
        if not {"probe", "latency"}.intersection(a.stages):
            continue
        name = "tgsr_mixed"
        path = checkpoint(a.out, name, s, "pt")
        base = dict(model=name, train_seed=s, n=n, m=m, k=k, rank=rank)
        if "probe" in a.stages:
            from attention_probe_v3 import mission_probe
            cell(a.out, "probe", dict(base, suite="probe"),
                 lambda: mission_probe(load_model(path, "cpu"), name, n, m, 200201, k), [path])
        if "latency" in a.stages:
            from latency_v3 import profile_scale
            cell(a.out, "latency", dict(base, suite="latency", devices=a.latency_devices),
                 lambda: profile_scale(a.out, name, s, n, m, k, rank, a.latency_devices), [path])


if __name__ == "__main__":
    main()
