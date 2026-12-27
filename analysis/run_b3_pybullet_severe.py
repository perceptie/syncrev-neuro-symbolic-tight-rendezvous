"""Run same-host macOS PyBullet shared-gate severe arm for exact zero-drift pairing with passive_b8."""
from __future__ import annotations

import csv
import gzip
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
TRAIN_DIR = ROOT / "models"

sys.path[:0] = [str(CODE_DIR), str(CODE_DIR / "experiments")]

from common_v3 import SEEDS, env_flags  # noqa: E402
from syncrev.baselines import PCFAScreenBaseline, _View  # noqa: E402
from syncrev.h2_policy import RolloutActor  # noqa: E402

_CACHE: dict[tuple[str, int], RolloutActor] = {}


def get_actor(model: str, seed: int) -> RolloutActor:
    key = (model, seed)
    if key not in _CACHE:
        _CACHE[key] = RolloutActor(TRAIN_DIR / model / str(seed) / "best_actor.npz")
    return _CACHE[key]


def run_one(job: tuple) -> dict:
    from syncrev import c2_physics

    protocol, model, seed, mission_id, mode = job
    actor = None if model == "pcfa" else get_actor(model, seed)
    pcfa = PCFAScreenBaseline() if model == "pcfa" else None
    gate = env_flags(model).get("team_gate") if model != "pcfa" else None

    class SameHostSharedGate(c2_physics.SharedGate):
        def __init__(self):
            super().__init__(mission_id, protocol, actor, mode, packet_loss=0.0, severity_noise=0.0)
            self.team_gate = gate

    env = SameHostSharedGate()
    try:
        while not env.done:
            for i in env.begin_epoch():
                o = env.get_agent_obs(i)
                slots = np.flatnonzero(o["task_mask"])
                if len(slots) == 1 or (
                    len(slots) == 2 and slots[0] == 0 and env.commitment_for(i, slots[1]) == env.commitment[i]
                ):
                    t_act = int(slots[0])
                else:
                    t_act = actor.task(i, o) if actor is not None else pcfa._award(env, _View(o, i))
                env.apply_single_agent(i, t_act, 0)
            env.finish_epoch()
        m = env.metrics()
        return dict(
            suite="pybullet_samehost",
            protocol=protocol,
            model=model,
            train="" if seed is None else seed,
            mission=mission_id,
            mode=mode,
            budget=int(env.query_budget),
            wt=float(m["weighted_throughput"]),
            time=float(env.t),
            success=int(m["success"]),
            contacts=int(env.secondary),
            sent=len(env.ledger),
            awt=float(m["awt"]),
            idle=float(m["idle_pct"]),
        )
    finally:
        env.close()


def main():
    jobs = []
    for protocol in ("severe", "passive"):
        for mode in ("horizon", "makespan"):
            for mid in range(401, 441):
                jobs.append((protocol, "pcfa", None, mid, mode))
                for model in ("tgsr_mixed_strict", "tgsr_mixed"):
                    for s in SEEDS:
                        jobs.append((protocol, model, s, mid, mode))
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if idx % max(1, len(jobs) // 10) == 0 or idx == len(jobs):
                print(f"[B3-pb-samehost] {idx}/{len(jobs)} done in {time.perf_counter()-t0:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["protocol"], r["mode"], r["model"], str(r["train"]), r["mission"]))
    out = ROOT / "outputs" / "diagnostics" / "path_b3_pybullet_samehost.csv.gz"
    out.parent.mkdir(exist_ok=True, parents=True)
    with gzip.open(out, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
