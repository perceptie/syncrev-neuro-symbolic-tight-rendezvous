"""CPU counterfactuals with fixed checkpoints from models/ and simulator code from code/."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Single-threaded BLAS per worker for deterministic, contention-free execution.
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
TRAIN_DIR = ROOT / "models"

sys.path[:0] = [str(CODE_DIR), str(CODE_DIR / "experiments")]

from common_v3 import SEEDS, env_flags  # noqa: E402
from syncrev.baselines import PCFAScreenBaseline, _View  # noqa: E402
from syncrev.corridor_env import CorridorEnv  # noqa: E402
from syncrev.env import SyncRevEnv  # noqa: E402
from syncrev.eval_suite import instance_digest  # noqa: E402
from syncrev.h2_policy import RolloutActor  # noqa: E402
from syncrev.numpy_policy import NumpySyncRevActor  # noqa: E402
from syncrev.sparse import crop_tasks  # noqa: E402


class ArchiveUniform:
    """Match the two-step FP64 rounding in the archived Linux replay."""

    def __init__(self, rng):
        self.rng = rng

    def __getattr__(self, name):
        return getattr(self.rng, name)

    def uniform(self, low, high, size=None):
        return self.rng.random(size) * (high - low) + low


class ExactSyncRevEnv(SyncRevEnv):
    def _instance(self):
        rng = self.rng
        try:
            self.rng = ArchiveUniform(rng)
            return super()._instance()
        finally:
            self.rng = rng


_ACTOR_CACHE: dict[tuple[str, int], NumpySyncRevActor] = {}
_ROLLOUT_CACHE: dict[tuple[str, int], RolloutActor] = {}
_KEYS_CACHE: dict[tuple, str] | None = None


def load_keys() -> dict[tuple, str]:
    global _KEYS_CACHE
    if _KEYS_CACHE is None:
        keys = {}
        with gzip.open(ROOT / "analysis" / "instance_keys.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                p_val = None if r["p"] == "" else float(r["p"])
                keys[(r["suite"], r["mode"], r["family"], int(r["N"]), int(r["M"]), int(r["mission"]), p_val)] = r["digest"]
        _KEYS_CACHE = keys
    return _KEYS_CACHE


def get_actor(model: str, seed: int) -> NumpySyncRevActor:
    key = (model, seed)
    if key not in _ACTOR_CACHE:
        path = TRAIN_DIR / model / str(seed) / "best_actor.npz"
        _ACTOR_CACHE[key] = NumpySyncRevActor(path, dtype=np.float32)
    return _ACTOR_CACHE[key]


def get_rollout_actor(model: str, seed: int) -> RolloutActor:
    key = (model, seed)
    if key not in _ROLLOUT_CACHE:
        path = TRAIN_DIR / model / str(seed) / "best_actor.npz"
        _ROLLOUT_CACHE[key] = RolloutActor(path)
    return _ROLLOUT_CACHE[key]


def crop_tasks_custom(obs, k, rank_mode="eta", use_ready_priority=True):
    """Exact copy of syncrev.sparse.crop_tasks with optional ablation of ready-first sorting."""
    if k is None:
        return obs, None, None
    legal = np.flatnonzero(obs["task_mask"][1:]) + 1
    if len(legal) <= k:
        return obs, None, None
    a, t, edges = (obs[key] for key in ("agent_feats", "task_feats", "agent_task_edge"))
    focal = int(a[:, 11].argmax())
    ids = obs["task_ids"]
    eta = np.where(edges[focal, legal, 3] > 0.5, a[focal, 6], edges[focal, legal, 0])
    keys = [ids[legal - 1], eta]
    if edges.shape[-1] >= 13 and rank_mode != "eta":
        keys.append(-edges[focal, legal, 11 if rank_mode == "cosy_rate" else 10])
    if use_ready_priority and edges.shape[-1] > 13:
        keys.append(-edges[focal, legal, 13])
    ranked = np.lexsort(tuple(keys))
    slots = np.r_[0, np.sort(legal[ranked[:k]])]
    origin = a[focal, :2]
    scale = max(16.0, float(np.abs(a[:, :2] - origin).max()), float(np.abs(t[1:, 1:3] - origin).max()))
    commitment = edges[focal, :, 3].astype(bool)
    confirmed = (a[:, 10] > 0.5) & (a[:, 5] == 1)
    severe = (confirmed[:, None] & (edges[:, :, 3] > 0.5)).any(0)
    context = (scale, bool(commitment.any()), bool((severe & commitment).any()))
    graph = dict(
        obs,
        task_ids=ids[slots[1:] - 1],
        task_feats=t[slots],
        task_mask=obs["task_mask"][slots],
        agent_task_edge=np.ascontiguousarray(edges[:, slots, :]),
    )
    return graph, slots, context


def run_b1_job(job: tuple) -> dict:
    """Single B1 counterfactual kinematic rollout (no reply-audit overhead)."""
    arm, model, seed, suite, mode, family, p_disrupt, rho_sev, mission_id, gate_override, budget, force_no_query = job
    flags = dict(env_flags(model))
    if gate_override != "default":
        flags["team_gate"] = gate_override
    env = ExactSyncRevEnv(
        n_agents=12,
        n_tasks=30,
        family=family,
        mode=mode,
        layout="rooms",
        seed=mission_id,
        p_disrupt=p_disrupt,
        rho_sev=rho_sev,
        t_cap=360.0,
        query_budget=budget,
        **flags,
    )
    keys = load_keys()
    expected = keys[(suite, mode, family, 12, 30, mission_id, p_disrupt)]
    got = instance_digest(env)
    assert got == expected, f"Digest mismatch {job}: {got} != {expected}"

    actor = get_actor(model, seed)
    while not env.done:
        for i in env.begin_epoch():
            obs = env.get_agent_obs(i)
            tz, qz = actor.logits(obs)
            t_act = int(tz.argmax())
            q_act = 0 if force_no_query else int(qz.argmax())
            env.apply_single_agent(i, t_act, q_act)
        env.finish_epoch()
    m = env.metrics()
    rc = m["reserve_choices"]
    return dict(
        arm=arm,
        model=model,
        train=seed,
        suite=suite,
        mode=mode,
        family=family,
        p=p_disrupt,
        rho=rho_sev,
        mission=mission_id,
        team_gate=str(flags.get("team_gate")),
        budget=budget,
        force_no_query=int(force_no_query),
        wt=float(m["weighted_throughput"]),
        time=float(m["makespan"]),
        success=int(m["success"]),
        awt=float(m["awt"]),
        idle=float(m["idle_pct"]),
        sent=int(m["queries_used"]),
        ready=int(rc["available_turns"]),
        stays=int(rc["available_stay"]),
        partial=int(rc["unavailable_turns"]),
        partial_stays=int(rc["unavailable_stay"]),
        revisions=int(m["revisions_count"]),
    )


def run_b2_job(job: tuple) -> dict:
    """Single B2 shortlist truncation vs ready-first priority rollout."""
    arm, model, seed, n_agents, n_tasks, mission_id, k, rank_mode, use_ready = job
    flags = dict(env_flags(model))
    env = ExactSyncRevEnv(
        n_agents=n_agents,
        n_tasks=n_tasks,
        family="MA-AT",
        mode="horizon",
        layout="multi_room",
        seed=mission_id,
        query_budget=max(8, round(2 * n_agents / 3)),
        **flags,
    )
    keys = load_keys()
    expected = keys[("blind_scale", "horizon", "MA-AT", n_agents, n_tasks, mission_id, None)]
    got = instance_digest(env)
    assert got == expected, f"Digest mismatch {job}: {got} != {expected}"

    actor = get_actor(model, seed)
    cropped_turns = 0
    mixed_ready_cropped_turns = 0
    shortlist_diff_turns = 0
    while not env.done:
        for i in env.begin_epoch():
            obs = env.get_agent_obs(i)
            graph, slots, ctx = crop_tasks_custom(obs, k, rank_mode, use_ready_priority=use_ready)
            if slots is not None:
                cropped_turns += 1
                legal = np.flatnonzero(obs["task_mask"][1:]) + 1
                edges = obs["agent_task_edge"]
                if edges.shape[-1] > 13:
                    focal = int(obs["agent_feats"][:, 11].argmax())
                    rvals = edges[focal, legal, 13]
                    if (rvals > 0).any() and (rvals <= 0).any():
                        mixed_ready_cropped_turns += 1
                        _, slots_alt, _ = crop_tasks_custom(obs, k, rank_mode, use_ready_priority=not use_ready)
                        if not np.array_equal(slots, slots_alt):
                            shortlist_diff_turns += 1
                tz, qz = actor.logits(graph, ctx)
                t_act = int(slots[int(tz.argmax())])
            else:
                tz, qz = actor.logits(obs)
                t_act = int(tz.argmax())
            env.apply_single_agent(i, t_act, int(qz.argmax()))
        env.finish_epoch()
    m = env.metrics()
    rc = m["reserve_choices"]
    return dict(
        arm=arm,
        model=model,
        train=seed,
        N=n_agents,
        M=n_tasks,
        mission=mission_id,
        k=k,
        rank=rank_mode,
        use_ready=int(use_ready),
        wt=float(m["weighted_throughput"]),
        awt=float(m["awt"]),
        idle=float(m["idle_pct"]),
        ready=int(rc["available_turns"]),
        stays=int(rc["available_stay"]),
        partial=int(rc["unavailable_turns"]),
        partial_stays=int(rc["unavailable_stay"]),
        cropped_turns=cropped_turns,
        mixed_ready_cropped_turns=mixed_ready_cropped_turns,
        shortlist_diff_turns=shortlist_diff_turns,
    )


def run_b3_corridor_job(job: tuple) -> dict:
    """Budget-matched zero-send passive control (query_budget=8, protocol='passive') in kinematic corridors."""
    model, seed, mission_id, budget_override = job
    actor = None if model == "pcfa" else get_rollout_actor(model, seed)
    pcfa = PCFAScreenBaseline() if model == "pcfa" else None
    gate = env_flags(model).get("team_gate") if model != "pcfa" else None

    class BudgetMatchedCorridor(CorridorEnv):
        def __init__(self):
            super().__init__(
                mission_id,
                protocol="passive",
                gamma=1.0,
                p_silent=0.30,
                budget=budget_override,
                reserve_graph=bool(actor and actor.net.config.get("reserve_graph")),
                team_gate=gate,
                q_fit=(0.05, 0.9),
                payload="full",
                adaptive=False,
                cosy=bool(actor and actor.net.config.get("cosy", False)),
            )
            # Keep protocol="passive" (zero sends/pulls) while matching query_budget=8.
            self.query_budget = int(budget_override)
            self.budget = int(budget_override)

    env = BudgetMatchedCorridor()
    while not env.done:
        for i in env.begin_epoch():
            obs = env.get_agent_obs(i)
            query = env.pull_choice(i, obs)
            assert query == 0
            mask = obs["task_mask"]
            slots = np.flatnonzero(mask)
            if len(slots) == 1 or (
                len(slots) == 2 and slots[0] == 0 and env.commitment_for(i, slots[1]) == env.commitment[i]
            ):
                task = int(slots[0])
            elif actor is not None:
                task = actor.task(i, obs)
            else:
                task = pcfa._award(env, _View(obs, i))
            env.apply_single_agent(i, task, query)
        env.finish_epoch()
    assert len(env.sent) == 0 and env.budget == budget_override
    m = env.metrics()
    return dict(
        suite="corridor_passive_b8",
        model=model,
        train="" if seed is None else seed,
        mission=mission_id,
        mode="makespan",
        budget=budget_override,
        time=float(env.t),
        success=int(m["success"]),
        contacts=int(env.secondary),
        sent=len(env.sent),
        awt=float(m["awt"]),
        idle=float(m["idle_pct"]),
    )


def run_b3_pybullet_job(job: tuple) -> dict:
    """Budget-matched zero-send passive control (query_budget=8, protocol='passive') in PyBullet shared gates."""
    from syncrev import c2_physics  # lazy import inside worker

    model, seed, mission_id, mode, budget_override = job
    actor = None if model == "pcfa" else get_rollout_actor(model, seed)
    pcfa = PCFAScreenBaseline() if model == "pcfa" else None
    gate = env_flags(model).get("team_gate") if model != "pcfa" else None

    class BudgetMatchedSharedGate(c2_physics.SharedGate):
        def __init__(self):
            super().__init__(mission_id, "passive", actor, mode, packet_loss=0.0, severity_noise=0.0)
            self.team_gate = gate
            self.query_budget = int(budget_override)
            self.budget = int(budget_override)

    env = BudgetMatchedSharedGate()
    try:
        while not env.done:
            for i in env.begin_epoch():
                o = env.get_agent_obs(i)
                q = 0
                slots = np.flatnonzero(o["task_mask"])
                if len(slots) == 1 or (
                    len(slots) == 2 and slots[0] == 0 and env.commitment_for(i, slots[1]) == env.commitment[i]
                ):
                    t_act = int(slots[0])
                else:
                    t_act = actor.task(i, o) if actor is not None else pcfa._award(env, _View(o, i))
                env.apply_single_agent(i, t_act, q)
            env.finish_epoch()
        assert len(env.ledger) == 0 and env.budget == budget_override
        m = env.metrics()
        return dict(
            suite="pybullet_passive_b8",
            model=model,
            train="" if seed is None else seed,
            mission=mission_id,
            mode=mode,
            budget=budget_override,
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


def write_csv_gz(path: Path, rows: list[dict]):
    assert rows
    cols = list(rows[0].keys())
    with gzip.open(path, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def run_pool(fn, jobs, workers, label):
    t0 = time.perf_counter()
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            out.append(fut.result())
            if idx % max(1, len(jobs) // 10) == 0 or idx == len(jobs):
                print(f"[{label}] {idx}/{len(jobs)} done in {time.perf_counter()-t0:.1f}s", flush=True)
    return out


def build_b1_jobs():
    jobs = []
    # 1. Exact parity check (first 5 missions at p=0 and p=0.45 for S, U, H1-CoSy, Base)
    for p_val in (0.0, 0.45):
        for m in range(200001, 200006):
            for model in ("tgsr_mixed_strict", "tgsr_mixed", "h1_cosy_m", "syncrev_m"):
                for s in SEEDS:
                    jobs.append(("parity_B8", model, s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "default", 8, False))

    # 2. MA-AT Return p=0 and p=0.45 (all 50 missions, all 5 seeds)
    for p_val in (0.0, 0.45):
        for m in range(200001, 200051):
            for s in SEEDS:
                # Zero-query attribution (matching PCFA's 0 queries)
                jobs.append(("S_strict_B0", "tgsr_mixed_strict", s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "strict", 0, False))
                jobs.append(("U_soft_B0", "tgsr_mixed", s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "soft", 0, False))
                jobs.append(("H1_B0", "h1_cosy_m", s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "default", 0, False))
                jobs.append(("Base_B0", "syncrev_m", s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "default", 0, False))
                # Budget-feature preserved, forced q=0
                if p_val == 0.45:
                    jobs.append(("S_strict_B8_noq", "tgsr_mixed_strict", s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "strict", 8, True))
                    jobs.append(("U_soft_B8_noq", "tgsr_mixed", s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "soft", 8, True))
                # Fixed-weight execution mask swaps (at B=8 and B=0)
                jobs.append(("S_soft_B8", "tgsr_mixed_strict", s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "soft", 8, False))
                jobs.append(("U_strict_B8", "tgsr_mixed", s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "strict", 8, False))
                jobs.append(("S_soft_B0", "tgsr_mixed_strict", s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "soft", 0, False))
                jobs.append(("U_strict_B0", "tgsr_mixed", s, "standard", "makespan", "MA-AT", p_val, 0.35, m, "strict", 0, False))

    # 3. Shift Return p=0.65, rho=0.55 (all 30 missions, all 5 seeds)
    for m in range(200201, 200231):
        for s in SEEDS:
            jobs.append(("S_strict_B0", "tgsr_mixed_strict", s, "hard_shift", "makespan", "MA-AT", 0.65, 0.55, m, "strict", 0, False))
            jobs.append(("U_soft_B0", "tgsr_mixed", s, "hard_shift", "makespan", "MA-AT", 0.65, 0.55, m, "soft", 0, False))
            jobs.append(("H1_B0", "h1_cosy_m", s, "hard_shift", "makespan", "MA-AT", 0.65, 0.55, m, "default", 0, False))
            jobs.append(("Base_B0", "syncrev_m", s, "hard_shift", "makespan", "MA-AT", 0.65, 0.55, m, "default", 0, False))
            jobs.append(("S_soft_B8", "tgsr_mixed_strict", s, "hard_shift", "makespan", "MA-AT", 0.65, 0.55, m, "soft", 8, False))
            jobs.append(("U_strict_B8", "tgsr_mixed", s, "hard_shift", "makespan", "MA-AT", 0.65, 0.55, m, "strict", 8, False))

    # 4. MA-AT Horizon p=0.45 fixed-weight mask swaps (all 50 missions, all 5 seeds)
    for m in range(200001, 200051):
        for s in SEEDS:
            jobs.append(("S_soft_H_B8", "tgsr_mixed_strict", s, "standard", "horizon", "MA-AT", 0.45, 0.35, m, "soft", 8, False))
            jobs.append(("U_strict_H_B8", "tgsr_mixed", s, "standard", "horizon", "MA-AT", 0.45, 0.35, m, "strict", 8, False))
            jobs.append(("Hstar_soft_H_B8", "tgsr_strict_h", s, "standard", "horizon", "MA-AT", 0.45, 0.35, m, "soft", 8, False))
    return jobs


def build_b2_jobs(scales=("50", "100", "150")):
    jobs = []
    scale_map = {"50": (50, 150, 30), "100": (100, 300, 20), "150": (150, 500, 20)}
    for sc in scales:
        n, m_tasks, cnt = scale_map[sc]
        for mid in range(200201, 200201 + cnt):
            for s in SEEDS:
                # U: compare ready-first ETA vs pure ETA (no ready priority)
                jobs.append(("U_eta_no_ready", "tgsr_mixed", s, n, m_tasks, mid, 16, "eta", False))
                # Also verify U_eta_ready parity on first mission of each scale + run S_eta_no_ready
                jobs.append(("S_eta_no_ready", "tgsr_mixed_strict", s, n, m_tasks, mid, 16, "eta", False))
                if mid == 200201:
                    jobs.append(("U_eta_ready_parity", "tgsr_mixed", s, n, m_tasks, mid, 16, "eta", True))
                    jobs.append(("S_eta_ready_parity", "tgsr_mixed_strict", s, n, m_tasks, mid, 16, "eta", True))
    return jobs


def build_b3_corridor_jobs():
    jobs = []
    for mid in range(300001, 300101):
        jobs.append(("pcfa", None, mid, 8))
        for model in ("tgsr_mixed_strict", "tgsr_mixed"):
            for s in SEEDS:
                jobs.append((model, s, mid, 8))
    return jobs


def build_b3_pybullet_jobs():
    jobs = []
    for mode in ("horizon", "makespan"):
        for mid in range(401, 441):
            jobs.append(("pcfa", None, mid, mode, 8))
            for model in ("tgsr_mixed_strict", "tgsr_mixed"):
                for s in SEEDS:
                    jobs.append((model, s, mid, mode, 8))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("b1", "b2", "b3_corridor", "b3_pybullet", "b2_bench"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--scales", nargs="+", default=["50", "100", "150"])
    args = ap.parse_args()

    out_dir = ROOT / "outputs" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.part == "b1":
        jobs = build_b1_jobs()
        rows = run_pool(run_b1_job, jobs, args.workers, "B1")
        rows.sort(key=lambda r: (r["suite"], r["mode"], r["p"], r["arm"], r["model"], r["train"], r["mission"]))
        write_csv_gz(out_dir / "path_b1_core.csv.gz", rows)
    elif args.part == "b2_bench":
        t0 = time.perf_counter()
        r = run_b2_job(("bench", "tgsr_mixed", 11, 150, 500, 200201, 16, "eta", True))
        print(f"B2 150x500 single run (no reply audit): {time.perf_counter()-t0:.2f}s -> {r}", flush=True)
    elif args.part == "b2":
        jobs = build_b2_jobs(tuple(args.scales))
        rows = run_pool(run_b2_job, jobs, args.workers, "B2")
        rows.sort(key=lambda r: (r["N"], r["arm"], r["model"], r["train"], r["mission"]))
        write_csv_gz(out_dir / "path_b2_scale.csv.gz", rows)
    elif args.part == "b3_corridor":
        jobs = build_b3_corridor_jobs()
        rows = run_pool(run_b3_corridor_job, jobs, args.workers, "B3-corridor")
        rows.sort(key=lambda r: (r["model"], str(r["train"]), r["mission"]))
        write_csv_gz(out_dir / "path_b3_corridor.csv.gz", rows)
    elif args.part == "b3_pybullet":
        jobs = build_b3_pybullet_jobs()
        rows = run_pool(run_b3_pybullet_job, jobs, args.workers, "B3-pybullet")
        rows.sort(key=lambda r: (r["mode"], r["model"], str(r["train"]), r["mission"]))
        write_csv_gz(out_dir / "path_b3_pybullet.csv.gz", rows)


if __name__ == "__main__":
    main()
