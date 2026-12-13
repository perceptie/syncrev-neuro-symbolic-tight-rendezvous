"""Blind paired corridor experiments and cost-preserving deletion replays."""

import json
import tempfile
from common_v3 import (
    atomic,
    cell,
    checkpoint,
    lock,
    parser,
    plan_counts,
    provenance,
    sha,
)
from syncrev.h2_policy import RolloutActor
from syncrev.h2_run import run
from syncrev.learned_push import LearnedPushGate
from train_learned_push import train

PROTOCOLS = (
    "oracle",
    "passive",
    "critical",
    "softcritical",
    "severe",
    "generic",
    "voi",
    "pull",
    "bi",
    "pribi",
)


def gate_file(root, protocol, seed):
    return root / "push_training" / f"{protocol}-{seed}.npz"


def ensure_gate(root, protocol, seed, workers):
    path = gate_file(root, protocol, seed)
    with lock(path.with_suffix(".lock")):
        info = path.with_suffix(".json")
        if info.exists():
            data = json.loads(info.read_text())
            if data["sha256"] != sha(path) or data["runtime"] != provenance():
                raise ValueError(f"incompatible learned gate {path}")
            return path
        gate, history = train(seed, protocol, workers=workers)
        assert {s for step in history for s in step["mission_seeds"]} == set(
            range(50001, 50061)
        )
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz") as tmp:
            gate.save(tmp.name)
            with open(tmp.name, "rb") as src, path.open("wb") as dest:
                dest.write(src.read())
        atomic(info, dict(runtime=provenance(), sha256=sha(path), history=history))
    return path


def conditions():
    for p in PROTOCOLS:
        yield dict(suite="fusion", protocol=p)
    for protocol in ("critical", "severe", "generic", "voi", "pribi"):
        for b in (0, 4, 8, 12, 20):
            yield dict(suite="budget", protocol=protocol, budget=b)
        for rate in (0.0, 0.30, 0.60):
            yield dict(suite="silence", protocol=protocol, p_silent=rate)
    for protocol in ("critical", "severe"):
        for payload in ("gate", "eta", "full"):
            yield dict(suite="payload", protocol=protocol, payload=payload)
    for protocol in ("critical", "severe", "generic"):
        for eps in (0.0, 0.1, 0.2, 0.3):
            yield dict(suite="severity", protocol=protocol, severity_noise=eps)
        for loss in (0.0, 0.1, 0.2, 0.3, 0.4):
            yield dict(suite="loss", protocol=protocol, packet_loss=loss)


def design(names, seeds):
    for name in names:
        for s in [None] if name == "pcfa" else seeds:
            for cfg in conditions():
                if cfg["suite"] == "fusion" or name == "tgsr_mixed":
                    yield dict(model=name, train_seed=s, **cfg)
            if name in ("tgsr_mixed", "pcfa"):
                for protocol in ("severe", "voi"):
                    yield dict(
                        model=name, train_seed=s, suite="deletion", protocol=protocol
                    )
                yield dict(model=name, train_seed=s, suite="learned", protocol="severe")
                for protocol in ("learned_hard", "learned_soft"):
                    for ps in (11, 22, 33):
                        base = dict(
                            model=name,
                            train_seed=s,
                            suite="learned",
                            protocol=protocol,
                            push_seed=ps,
                        )
                        yield base
                        if name == "tgsr_mixed":
                            for budget in (4, 12, 20):
                                yield dict(base, suite="budget", budget=budget)
                            for rate in (0., .60):
                                yield dict(base, suite="silence", p_silent=rate)


def replay(seed, name, protocol, kwargs):
    baseline = run(seed, name, protocol, **kwargs, audit=True)
    noop = run(seed, name, protocol, **kwargs, audit=True, drop=-1)
    if baseline != noop:
        raise AssertionError("no-op replay changed mission")
    interventions = []
    for mid, *_ in baseline["receipts"]:
        branch = run(seed, name, protocol, **kwargs, audit=True, drop=mid)
        if branch["dropped"] != mid or branch["pre"][mid] != baseline["pre"][mid]:
            raise AssertionError(
                "pre-receipt trajectory or cumulative send cost mismatch"
            )
        interventions.append(
            dict(
                mid=mid,
                delta_contacts=branch["collisions"] - baseline["collisions"],
                delta_time=branch["time"] - baseline["time"],
                delta_tasks=branch["tasks"] - baseline["tasks"],
                pre=branch["pre"][mid],
            )
        )
    return dict(
        seed=seed, noop_exact=True, reference=baseline, interventions=interventions
    )


def execute(root, spec, first, count, workers):
    name = spec["model"]
    s = spec["train_seed"]
    p = spec["protocol"]
    path = checkpoint(root, name, s) if s is not None else None
    gate = (
        ensure_gate(root, p, spec["push_seed"], workers)
        if "push_seed" in spec
        else None
    )
    cfg = dict(
        gamma=1.0,
        p_silent=spec.get("p_silent", 0.30),
        budget=spec.get("budget", 8),
        severity_noise=spec.get("severity_noise", 0.0),
        packet_loss=spec.get("packet_loss", 0.0),
        payload=spec.get("payload", "full"),
        push_gate=LearnedPushGate.load(gate) if gate else None,
    )

    def simulate():
        rows = []
        for seed in range(first, first + count):
            cfg["actor"] = RolloutActor(path) if path else None
            rows.append(
                replay(seed, name, p, cfg)
                if spec["suite"] == "deletion"
                else run(seed, name, p, **cfg)
            )
        return rows

    return cell(
        root,
        "comm",
        dict(spec, first=first, count=count),
        simulate,
        [f for f in (path, gate) if f],
    )


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--workers", type=int, default=4, help="CPU processes per ES fit")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--stages", nargs="+", choices=("train_push","fusion","budget","silence","severity","loss","payload","deletion","learned"))
    a = p.parse_args()
    specs = list(design(a.models or ("tgsr_mixed", "syncrev_m", "h1_cosy_m", "pcfa"), a.seeds))
    if a.stages:
        specs = [spec for spec in specs if spec["suite"] in a.stages]
    if a.plan:
        plan_counts(specs)
    else:
        if not 0 <= a.shard < a.shards:
            raise ValueError("invalid shard")
        if a.stages and "train_push" in a.stages:
            jobs = [(protocol, seed) for protocol in ("learned_hard","learned_soft") for seed in (11,22,33)]
            for protocol, seed in jobs[a.shard::a.shards]:
                ensure_gate(a.out, protocol, seed, a.workers)
        for spec in specs[a.shard :: a.shards]:
            for first in range(300001, 300101, 10):
                execute(a.out, spec, first, 10, a.workers)
