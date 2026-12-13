"""60 Hz CPU-only 3D transfer with NumPy checkpoints and fresh physics clients."""

import sys
from common_v3 import eval_modes, cell, checkpoint, env_flags, parser, plan_counts
from syncrev.c2_physics import one
from syncrev.pybullet_eval import PhysicsEnv
from syncrev.baselines import PCFAScreenBaseline
from syncrev.h2_policy import RolloutActor
from syncrev.learned_push import LearnedPushGate
from syncrev.numpy_policy import NumpySyncRevActor
from run_v3_comm_eval import ensure_gate


def design(names, seeds):
    for name in names:
        for s in [None] if name == "pcfa" else seeds:
            for mode in eval_modes(name):
                yield dict(
                    suite="static",
                    model=name,
                    train_seed=s,
                    mode=mode,
                    first=301,
                    count=20,
                )
            for mode in ("horizon", "makespan"):
                if name not in ("pcfa", "tgsr_mixed"):
                    continue
                for protocol in (
                    "passive",
                    "critical",
                    "severe",
                    "generic",
                    "learned_soft",
                ):
                    push_seeds = (11, 22, 33) if protocol == "learned_soft" else (None,)
                    for ps in push_seeds:
                        base = dict(
                            suite="shared",
                            model=name,
                            train_seed=s,
                            mode=mode,
                            first=401,
                            count=40,
                            protocol=protocol,
                            push_seed=ps,
                        )
                        yield dict(base, loss=0.0, severity_noise=0.0)
                        if name == "tgsr_mixed" and protocol in ("severe", "generic"):
                            for loss in (0.1, 0.2, 0.3):
                                yield dict(base, loss=loss, severity_noise=0.0)
                            yield dict(base, loss=0.0, severity_noise=0.2)


def run_static(name, path, seed, mode):
    policy = NumpySyncRevActor(path) if path else PCFAScreenBaseline()
    env = PhysicsEnv(
        seed, "rooms" if seed <= 310 else "aisles", mode=mode, **env_flags(name)
    )
    try:
        row = env.rollout_sequential(policy)
        assert env.hz == 60 and "torch" not in sys.modules
        return dict(
            seed=seed,
            metrics=row,
            physics_ticks=env.tick,
            home=int(sum(env.status == "home")),
            torch_loaded=False,
        )
    finally:
        env.close()


def execute(root, spec, workers):
    name = spec["model"]
    s = spec["train_seed"]
    path = checkpoint(root, name, s) if s is not None else None
    gate = (
        ensure_gate(root, "learned_soft", spec["push_seed"], workers)
        if spec.get("push_seed")
        else None
    )

    def simulate():
        assert "torch" not in sys.modules
        rows = []
        for seed in range(spec["first"], spec["first"] + spec["count"]):
            if spec["suite"] == "static":
                row = run_static(name, path, seed, spec["mode"])
            else:
                row = one(
                    (seed, name, spec["protocol"], spec["mode"]),
                    policy=RolloutActor(path) if path else None,
                    ckpt=path,
                    loss=spec["loss"],
                    severity_noise=spec["severity_noise"],
                    push_policy=LearnedPushGate.load(gate) if gate else None,
                )
            rows.append(row)
        assert "torch" not in sys.modules
        return rows

    return cell(root, "pybullet", spec, simulate, [x for x in (path, gate) if x])


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    specs = list(design(a.models or ("tgsr_mixed", "tgsr_mixed_strict", "tgsr_strict_h", "syncrev_h", "syncrev_m", "heteromrta_norev_h", "heteromrta_norev_m", "h1_cosy_h", "h1_cosy_m", "pcfa"), a.seeds))
    if a.plan:
        plan_counts(specs)
    else:
        if not 0 <= a.shard < a.shards:
            raise ValueError("invalid shard")
        for spec in specs[a.shard :: a.shards]:
            for first in range(spec["first"], spec["first"] + spec["count"], 5):
                execute(a.out, dict(spec, first=first, count=5), a.workers)
