"""Direct fault injection and stochastic bridge liveness. Default grid has 960 runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from syncrev.env import SyncRevEnv
from syncrev.faults import PermanentFaultEnv
from syncrev.corridor_env import CorridorEnv


class TransitionAudit(SyncRevEnv):
    def _travel(self, i, j):
        super()._travel(i, j)
        self.check_invariants()

    def check_invariants(self):
        assert np.count_nonzero(self.count) <= self.gates.k_open
        assert np.all(
            self.revisions <= np.floor(self.t / self.gates.tau_dwell) + self.feedback
        )


def run_case(case):
    regime, seed, option = case
    rng = np.random.default_rng(seed)
    if regime == "private_delay":
        mode, gate = option
        n, m = int(rng.integers(3, 9)), int(rng.integers(3, 12))
        env = TransitionAudit(
            n,
            m,
            ("SA-BT", "SA-AT", "MA-AT")[seed % 3],
            mode,
            ("open", "rooms", "aisles")[seed % 3],
            seed,
            cosy=True,
            reserve_graph=True,
            team_gate=gate,
            allow_voluntary_idle=True,
            k_open=1 + seed % 4,
            t_cap=5000.0,
        )
        while not env.done:
            for i in env.begin_epoch():
                obs = env.get_agent_obs(i)

                def choice(mask):
                    slots = np.flatnonzero(mask)
                    return int(
                        slots[0]
                        if seed % 3 == 0
                        else slots[-1]
                        if seed % 3 == 1
                        else rng.choice(slots)
                    )

                env.apply_single_agent(
                    i, choice(obs["task_mask"]), choice(obs["query_mask"])
                )
                env.check_invariants()
            env.finish_epoch()
            env.check_invariants()
        metrics = env.metrics()
        assert metrics["reserve_choices"]["available_stay"] == 0
    elif regime == "permanent_faults":
        env = PermanentFaultEnv(
            12,
            6,
            mode="makespan",
            layout="rooms",
            seed=seed,
            p_disrupt=0.0,
            allow_substitution=False,
            query_budget=0,
            t_cap=5000.0,
        )
        env.inject(option)
        while not env.done:
            env.step()
        metrics = env.metrics()
        assert env.faulted == env.evicted and len(env.eviction_log) == option
        assert env.evicted.isdisjoint(env._recovery_candidates())
        assert all(
            np.array_equal(env.position[i], pos)
            for i, pos in env.frozen_positions.items()
        )
        assert env._returned() and env.finished.all() and env.t <= env.bound()
        metrics.update(
            bound=env.bound(), faults=sorted(env.faulted), evictions=env.eviction_log
        )
    else:
        env = CorridorEnv(
            seed,
            "passive",
            gamma=1.0,
            dynamic_bridge=True,
            layout=option,
            n_agents=6,
            n_tasks=8,
            t_cap=2500.0,
        )
        # Public deterministic HGCM, including persistent focus and depot replans.
        while not env.done:
            env.step()
        metrics = env.metrics()
        assert env.finished.all() and env._returned()
        assert np.isinf(env.graph.tree(1, 0)[0]).any()
        metrics.update(
            contacts=sum(map(len, env.hits.values())),
            gate_intervals=len(env.terrain),
            bridge_retries=env.bridge_retries,
            nonfocus_evictions=env.nonfocus_evictions,
        )
    assert not metrics["deadlock"] and metrics["success"], (case, metrics)
    return dict(regime=regime, seed=seed, option=option, **metrics)


def cases(count):
    for seed in range(73300, 73300 + count):
        for mode in ("horizon", "makespan"):
            for gate in ("soft", "strict"):
                yield "private_delay", seed, (mode, gate)
        for faults in (1, 2):
            yield "permanent_faults", seed, faults
        for layout in ("rooms", "aisles"):
            yield "dynamic_bridges", seed, layout


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_case, cases(args.count)))
    assert len(rows) == 8 * args.count
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, allow_nan=False, indent=2))
    print(len(rows), "runs passed")
