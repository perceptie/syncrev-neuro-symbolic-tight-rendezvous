"""Antithetic evolution strategies on 60 dedicated training missions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from common_v3 import atomic
from syncrev.learned_push import LearnedPushGate
from syncrev.h2_run import run

TRAIN_SEEDS = tuple(range(50001, 50061))


def objective(job):
    vector, seeds, protocol = job
    gate = LearnedPushGate(vector)
    return np.mean(
        [
            -r["time"] - 360 * (1 - r["tasks"] / 30)
            for r in (
                run(s, "pcfa", protocol, 1.0, 0.30, 8, push_gate=gate) for s in seeds
            )
        ]
    )


def train(seed, protocol, generations=30, pairs=6, batch=6, workers=1):
    if generations * pairs * batch < 1 or not 1 <= batch <= 60:
        raise ValueError(
            "positive generations, pairs and 1..60 training missions required"
        )
    rng = np.random.default_rng(seed)
    w = LearnedPushGate.random(seed).weights
    order = rng.permutation(TRAIN_SEEDS)
    history = []
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for step in range(generations):
            seeds = [int(order[(step * batch + i) % 60]) for i in range(batch)]
            noise = rng.normal(size=(pairs, len(w)))
            sigma = 0.15
            jobs = [
                (w + sign * sigma * delta, seeds, protocol)
                for delta in noise
                for sign in (1, -1)
            ]
            returns = np.asarray(
                list(pool.map(objective, jobs) if pool else map(objective, jobs))
            ).reshape(pairs, 2)
            gradient = (returns[:, 0] - returns[:, 1]) @ noise / (2 * pairs * sigma)
            norm = np.linalg.norm(gradient)
            if norm:
                w += 0.1 * gradient / norm
            history.append(
                dict(
                    step=step + 1,
                    mission_seeds=seeds,
                    mean_return=float(returns.mean()),
                    gradient_norm=float(norm),
                )
            )
    return LearnedPushGate(w), history


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--protocol", choices=("learned_soft", "learned_hard"), required=True
    )
    p.add_argument("--seed", type=int, choices=(11, 22, 33), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    gate, history = train(a.seed, a.protocol, a.generations, workers=a.workers)
    gate.save(a.out)
    atomic(a.out.with_suffix(".json"), history)
