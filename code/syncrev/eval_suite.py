"""Locked SyncRev E1–E5 evaluation. Run with python -B -m syncrev.eval_suite from code/."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from importlib import metadata
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from .env import SyncRevEnv
from .baselines import (OracleMILPBaseline, PCFAScreenBaseline, QueryRuleWrapper,
                        SyncGreedyBaseline, VoIGreedyBaseline)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evidence/experiments/final_results"
RUNS = ROOT / "runs_final"
if not RUNS.exists():
    RUNS = ROOT / "evidence/experiments/runs_final"

SEEDS = (11, 22, 33)
CORE = ("syncrev", "oracle_info_rl", "heteromrta_norev", "mappo_rev_allcomm")
ABL = ("no_query", "no_pcqa", "no_hgcm", "no_bayes", "no_rev", "no_edge", "no_priv_critic")
GREEDY, NO_SUB, SUB, PCFA = "SyncGreedy-NoRev", "PCFA-NoRev-NoSub", "PCFA-NoRev-Sub", "PCFA-Rev"
MILP, VOI = "OracleMILP", "VoIGreedy"
RULES = {"Native": "native", "NeverQ": "never", "PeriodicQ": "periodic", "ThreshQ": "threshold",
         "BestVoI": "best_voi", "ACDMTA": "acdmta_cert", "OracleQ": "oracle"}
SOLVER_SECONDS = 1.0
SCALES = ((10, 20), (25, 50), (50, 150), (100, 300), (150, 500))
INSTANCE_FIELDS = ("skills", "depots", "tasks", "requirements", "releases", "speeds", "durations", "weights")


@dataclass(frozen=True)
class Job:
    mode: str
    variant: str = "syncrev"
    train_seed: int | None = 11
    query_rule: str = "Native"
    family: str = "MA-AT"
    layout: str = "rooms"
    n_agents: int = 12
    n_tasks: int = 30
    horizon: float = 120.
    dt: float = 2.
    t_cap: float = 360.
    query_budget: int = 8
    comm_latency: float = 1.
    p_disrupt: float = .45
    rho_sev: float = .35
    delta_min: float = 25.
    mu_s: float = 1/2.5
    mu_l: float = 1/20
    entity_crn: bool = True
    reply_noise_std: float = 0.
    hide_regime_in_reply: bool = False
    prior_rho_belief: float | None = None
    first: int = 200001
    count: int = 50
    physics: bool = False
    checkpoint_mode: str | None = None
    profile: str | None = None

    @property
    def key(self):
        return hashlib.sha256(encode(asdict(self)).encode()).hexdigest()[:22]

    @property
    def checkpoint(self):
        return RUNS / (self.checkpoint_mode or self.mode) / self.variant / f"seed_{self.train_seed}" / (
            "best_actor.npz" if self.physics else "best_actor.pt")


def standard(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def encode(value):
    return json.dumps(value, default=standard, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text("".join(encode(row)+"\n" for row in data) if lines else encode(data)+"\n")
    temporary.replace(path)


def matrix():
    jobs = defaultdict(list)
    def add(table, condition, job, variants=CORE, rules=("Native",)):
        for v in variants:
            train_seeds = SEEDS[:2] if v.startswith("ablation_") else SEEDS if v in CORE else (None,)
            for s in train_seeds:
                for rule in rules:
                    j = replace(job, variant=v, train_seed=s, query_rule=rule)
                    jobs[j].append((table, condition))
    for mode in ("makespan", "horizon"):
        base = Job(mode)
        for family in ("MA-AT", "SA-BT", "SA-AT"):
            j = replace(base, family=family)
            condition = family+" stochastic"
            add("e1", condition, j, CORE+(GREEDY, SUB, PCFA))
            add("e1", condition, j, (VOI,), ("NeverQ",))
            if family == "MA-AT":
                add("e1", condition, j, (VOI,), ("OracleQ",))
                add("e1", condition, j, (NO_SUB, MILP))
        add("e1", "MA-AT deterministic", replace(base, p_disrupt=0.), CORE+(GREEDY, SUB, PCFA))
        ablations = ABL if mode == "makespan" else ABL[:4]
        add("e3", "MA-AT stochastic", base, ("syncrev",)+tuple("ablation_"+a for a in ablations))
        sweep = replace(base, first=200101)
        for budget in (0, 2, 4, 8, 12, 20):
            j = replace(sweep, query_budget=budget)
            add("e2", f"Budget {budget}", j, ("syncrev",), tuple(RULES))
            add("e2", f"Budget {budget}", j, ("oracle_info_rl",))
        for lag in (0., 1., 3., 5.):
            add("e2", f"Latency {lag:g}", replace(sweep, comm_latency=lag), ("syncrev",),
                ("Native", "ThreshQ", "BestVoI", "ACDMTA", "NeverQ"))
        for rho in (.15, .35, .55):
            j = replace(sweep, rho_sev=rho)
            add("e2", f"Severity {rho}", j, ("syncrev",), ("Native", "NeverQ", "ThreshQ"))
            add("e2", f"Severity {rho}", j, ("oracle_info_rl", "ablation_no_bayes"))
        for condition, params in (("Noisy hidden", dict(reply_noise_std=3., hide_regime_in_reply=True)),
                                  ("Prior 0.20", dict(prior_rho_belief=.20)),
                                  ("Prior 0.50", dict(prior_rho_belief=.50))):
            j = replace(sweep, **params)
            add("e2", condition, j, ("syncrev",), ("Native", "NeverQ", "ThreshQ"))
            add("e2", condition, j, ("ablation_no_bayes",))
        cross = replace(base, first=200201, count=30)
        for condition, params in (("Easy", dict(p_disrupt=.15, rho_sev=.20)), ("Medium", {}),
                                  ("Hard", dict(p_disrupt=.65, rho_sev=.55)), ("Layout-Aisles", dict(layout="aisles")),
                                  ("Layout-Open", dict(layout="open")), ("Skill-Shift", dict(n_agents=16, n_tasks=40))):
            add("e4", condition, replace(cross, **params), CORE+(PCFA,))
        for index, (n, m) in enumerate(SCALES):
            if mode == "makespan" and index > 2:
                continue
            j = replace(cross, layout="multi_room", n_agents=n, n_tasks=m, query_budget=max(8, round(2*n/3)),
                        t_cap=(360., 600., 1200.)[index] if mode=="makespan" else 360.,
                        count=10 if index >= (2 if mode=="makespan" else 3) else 30)
            add("e4", f"Scale {n}/{m}", j, ("syncrev", "heteromrta_norev", "mappo_rev_allcomm", PCFA, MILP))
            if mode == "horizon":
                for backend in ("cpu", "cuda"):
                    for v in ("syncrev", PCFA, MILP):
                        prof = replace(j, profile=backend, count=1, variant=v, train_seed=22 if v=="syncrev" else None)
                        jobs[prof].append(("profile", f"Scale {n}/{m}"))
    for first, layout in ((301, "rooms"), (311, "aisles")):
        j = Job("horizon", n_agents=10, n_tasks=16, first=first, count=10, layout=layout, physics=True)
        add("e5", layout, j, ("syncrev",), ("Native", "NeverQ", "ThreshQ", "BestVoI", "ACDMTA"))
        add("e5", layout, j, ("heteromrta_norev", "mappo_rev_allcomm", SUB, PCFA, VOI))
        jobs[replace(j, train_seed=33, checkpoint_mode="makespan")].append(("e5", layout))
    return jobs


def flags(job, frozen):
    if job.train_seed is not None:
        return frozen[job.variant]
    return {"allow_revision": job.variant not in (GREEDY, SUB, NO_SUB), "allow_substitution": job.variant != NO_SUB}


class ReceiptIntervention(SyncRevEnv):
    """Drop exactly one inbound valid packet, after the original send was charged."""
    drop = None
    dropped = None

    def _handle(self, kind, args):
        if kind == "reply" and self.drop is not None:
            i, j, leg, _, _ = args
            key = self._pending_ids[i, j]
            if key == self.drop:
                assert leg == self.leg[j] and self.commitment[j] >= 0
                self.dropped = (self.t, i, j, int(leg))
                self._pending_ids.pop((i, j))
                self._pending_legs.discard((j, leg))
                self._pending.pop((i, j))
                return
        super()._handle(kind, args)


class TrackedReceipt(ReceiptIntervention):
    """A fingerprint of every preceding ordered decision, including forced stays."""
    def __init__(self, **kwargs):
        self.prefix = hashlib.sha256()
        self.receipt_prefixes = {}
        super().__init__(**kwargs)

    def apply_single_agent(self, agent_id, task_action, query_action):
        self.prefix.update(struct.pack("<diii", self.t, agent_id, task_action, query_action))
        return super().apply_single_agent(agent_id, task_action, query_action)

    def _handle(self, kind, args):
        if kind=="reply":
            i,j,leg,_,_=args
            if leg==self.leg[j] and self.commitment[j]>=0:
                self.receipt_prefixes[self._pending_ids[i,j]] = self.prefix.hexdigest()
        return super()._handle(kind,args)


def make_env(job, seed, frozen, drop=None, track=False):
    env_flags = flags(job, frozen).copy()
    if job.physics:
        from .pybullet_eval import PhysicsEnv
        radius = env_flags.pop("view_radius", 2.)
        env = PhysicsEnv(seed, job.layout, job.n_agents, job.n_tasks, job.horizon, 60,
                         job.query_budget, job.comm_latency, radius,job.mode,job.t_cap)
        for key in ("cosy","reserve_graph","complete_feature","deadline","aligned_reward","team_gate"):
            if key in env_flags:setattr(env,key,env_flags.pop(key))
        divisor=env_flags.pop("open_divisor",None)
        if divisor is not None:env_flags["k_open"]=max(3,round(env.n_agents/divisor))
        env.gates = replace(env.gates, **env_flags)
        return env
    cfg = {key: value for key, value in asdict(job).items() if key not in
           ("variant", "train_seed", "query_rule", "first", "count", "physics", "profile", "checkpoint_mode")}
    env_class = TrackedReceipt if track else ReceiptIntervention
    env = env_class(seed=seed, **cfg, **env_flags)
    env.drop = drop
    return env


def instance_digest(env):
    h = hashlib.sha256()
    for key in INSTANCE_FIELDS:
        a = np.ascontiguousarray(getattr(env, key), dtype="<f8")
        h.update(key.encode())
        h.update(a.tobytes())
    if hasattr(env, "hazards"):
        h.update(encode(env.hazards).encode())
    return h.hexdigest()


def baseline(job):
    if job.variant == MILP:
        return OracleMILPBaseline(time_limit_s=SOLVER_SECONDS, rolling_time_limit_s=SOLVER_SECONDS)
    if job.variant == GREEDY:
        return SyncGreedyBaseline()
    if job.variant == VOI:
        base = VoIGreedyBaseline()
        return base if job.query_rule == "Native" else QueryRuleWrapper(base, RULES[job.query_rule])
    return PCFAScreenBaseline()


def torch_actor(job, device):
    from .model import SyncRevPolicy
    from .train import limit_torch_threads
    limit_torch_threads()
    model = SyncRevPolicy.load_checkpoint(job.checkpoint, device)
    assert model.variant == job.variant
    return model


def logits_actions(model, observations, numpy=False, single=False):
    """Equal graph shapes only, preserving the live per-robot order on each ledger."""
    groups = defaultdict(list)
    for i, o in enumerate(observations):
        groups[(len(o["agent_feats"]), len(o["task_feats"]))].append(i)
    actions = [None] * len(observations)
    for (n, m), indices in groups.items():
        chunk = 1 if single else max(1, min(64, 600_000 // (n*n+2*n*m+m*m)))
        for k in range(0, len(indices), chunk):
            sub = indices[k:k+chunk]
            obs = [observations[i] for i in sub]
            if numpy:
                t, q = model.logits(obs)
                pairs = np.stack((t.argmax(-1), q.argmax(-1)), axis=1)
            else:
                import torch
                with torch.inference_mode():
                    t, q = model.actor_logits(obs)
                    pairs = torch.stack((t.argmax(-1), q.argmax(-1)), dim=1).cpu().numpy()
            for i, pair in zip(sub, pairs):
                actions[i] = tuple(map(int, pair))
    return actions


def neural_episode_group(envs, model, job, *, single=False, traces=None, infer=None, observe=None):
    """Coroutines expose one live decision per episode. Fast lanes can cross epoch boundaries."""
    rule = None if job.query_rule == "Native" else QueryRuleWrapper(None, RULES[job.query_rule])
    has_query = model.config["use_query_head"] if job.physics else model.config.use_query_head
    def turns(env, index):
        while not env.done:
            order = env.begin_epoch()
            for i in order:
                if observe is not None:
                    observe(env, i, index)
                o = env.get_agent_obs(i)
                slots = np.flatnonzero(o["task_mask"])
                keys = list(env.reply_candidates(i))
                eligible = (has_query or rule is not None) and o["query_mask"][1:].any()
                # Withholding a receipt may unlock another commitment; always score such audit turns.
                if len(slots) == 1 and not eligible and not keys:
                    t, q = int(slots[0]), 0
                elif (not single and not eligible and not keys and len(slots)==2 and slots[0]==0
                      and env.commitment_for(i, slots[1])==env.commitment[i]):
                    t, q = 0, 0
                else:
                    obs = [o]
                    for key in keys:
                        with env.without_reply(i, key):
                            obs.append(env.get_agent_obs(i))
                    values = yield obs
                    t, q = values[0]
                    if rule is not None:
                        q = rule.query_for(env, i, o)
                    for key, (alt, _) in zip(keys, values[1:]):
                        env.audit_choice(i, key, t, alt)
                if traces is not None:
                    traces[index].append((env.t, int(i), env.commitment_for(i,t), q))
                env.apply_single_agent(i, t, q)
            env.finish_epoch()
    lanes = [(turns(env, i), None) for i, env in enumerate(envs)]
    while lanes:
        requests, flat = [], []
        for lane, values in lanes:
            try:
                obs = lane.send(values)
            except StopIteration:
                continue
            requests.append((lane, len(flat), len(obs)))
            flat.extend(obs)
        predictions = infer(flat) if infer else logits_actions(model, flat, numpy=job.physics, single=single)
        lanes = [(lane, predictions[start:start+size]) for lane, start, size in requests]


def one_episode(env, job, model, timings=None, trace=None):
    """Independent full sequential reference and synchronized single-episode latency path."""
    policy = baseline(job) if model is None else model
    rule = None if job.query_rule=="Native" or model is None else QueryRuleWrapper(None, RULES[job.query_rule])
    decide = getattr(policy, "decide_agent", None) or policy.act_agent
    def turn():
        for i in env.begin_epoch():
            start = time.perf_counter_ns()
            t, q = decide(env, i)
            if rule is not None:
                q = rule.query_for(env, i, env.get_agent_obs(i))
            if timings is not None:
                timings.append((time.perf_counter_ns()-start)/1e6)
            for key in env.reply_candidates(i):
                with env.without_reply(i, key):
                    alt, _ = decide(env, i)
                env.audit_choice(i, key, t, alt)
            if trace is not None:
                trace.append((env.t, int(i), env.commitment_for(i,t), int(q)))
            env.apply_single_agent(i, int(t), int(q))
        env.finish_epoch()
    while not env.done:
        turn()
    if job.variant != MILP:
        return {}
    solves = [r for r in policy.timings if r.get("replanned")]
    return dict(solver_replans=len(solves), solver_timeouts=sum(int(r["timed_out"]) for r in solves),
                solver_fallbacks=sum(int(r["solver_fallback"]) for r in solves), solver_records=solves,
                solver_budget_seconds=SOLVER_SECONDS)


def physics_features(env, job, seed):
    from .pybullet_eval import BOUNDARY, COLORS
    assert all(s["time"]==i for i,s in enumerate(env.history))
    if job.mode=="horizon":assert len(env.history)==121
    assert np.shape([r["xyz"] for r in env.history])==(len(env.history),job.n_agents,3)
    if job.mode=="makespan" and env.metrics()["success"]:
        assert env.finished.all() and np.all(np.linalg.norm(env.position-env.depots,axis=1)<=env.depot_radius)
    assert "torch" not in sys.modules
    counts = {name: sum(e["kind"]==name for e in env.events)
              for name in ("yield_begin", "block_detour", "drag_enter", "physical_service", "block_installed")}
    showcase = job.train_seed==22 and job.layout=="rooms" and job.checkpoint_mode is None and (
        (job.variant=="syncrev" and job.query_rule in ("Native", "NeverQ")) or job.variant=="heteromrta_norev")
    if showcase:
        save(OUT/"e5_pybullet"/"missions"/f"{seed}_{job.variant}_{job.query_rule}.json",
             dict(job=asdict(job), seed=seed, weights_sha256=sha(job.checkpoint), hz=env.hz,
                  units="metres and seconds; wall rectangles [center_x, center_y, half_x, half_y]",
                  hazards=env.hazards, walls=env.world.obstacles, boundary_walls=BOUNDARY, colors=COLORS,
                  instance={key:getattr(env,key) for key in INSTANCE_FIELDS},
                  chronology="state at physical integer-second sample", trajectories=env.history, events=env.events))
    return dict(depot_radius_m=env.depot_radius,physics_ticks=env.tick,home_count=int(np.sum(env.status=="home")),
                final_depot_distances_m=np.linalg.norm(env.position-env.depots,axis=1).tolist(),
                physical_home_events=sum(e["kind"]=="physical_home" for e in env.events),
                completed_service_events=counts["physical_service"],zero_torch="torch" not in sys.modules,
                pybullet=metadata.version("pybullet"), physics_hz=env.hz, total_travel_m=float(env.distance.sum()),
                contact_point_steps=env.contact_steps, ground_contact_point_steps=env.ground_contact_steps,
                **counts)


def metrics(env):
    data = env.metrics()
    data["flip_precision"] = data["decision_flips"]/data["queries_used"] if data["queries_used"] else None
    return data


def evaluate(job, device, frozen):
    checkpoint_hash = sha(job.checkpoint) if job.train_seed is not None else None
    model = None
    if job.physics:
        assert metadata.version("pybullet")=="3.2.7" and "torch" not in sys.modules
        if job.train_seed is not None:
            from .numpy_policy import NumpySyncRevActor
            model = NumpySyncRevActor(job.checkpoint)
            assert model.config["variant"]==job.variant
    elif job.train_seed is not None:
        model = torch_actor(job, job.profile or device)
    seeds = range(job.first, job.first+job.count)
    size = 1 if job.physics or job.profile or model is None else min(50, max(2, 2500//job.n_agents))
    rows = []
    for start in range(0, len(seeds), size):
        group = list(seeds[start:start+size])
        tick = time.perf_counter()
        envs = [make_env(job, seed, frozen) for seed in group]
        try:
            digests = [instance_digest(e) for e in envs]
            timers = [] if job.profile else None
            extras = {}
            if model is not None and not job.profile:
                neural_episode_group(envs, model, job)
            else:
                extras = one_episode(envs[0], job, model, timers)
            wall = time.perf_counter()-tick
            for seed, env, digest in zip(group, envs, digests):
                row = {**asdict(job), "job_id":job.key, "seed":seed, "instance_sha256":digest,
                       "checkpoint_sha256":checkpoint_hash, "env_flags":flags(job, frozen),
                       "inference_device":str(model.device) if model is not None and not job.physics else "cpu",
                       "batch_size_episodes":len(group), "group_wall_seconds":wall, **metrics(env), **extras}
                if timers is not None:
                    row.update(decision_ms=timers, episode_wall_seconds=wall)
                if job.physics:
                    row.update(physics_features(env, job, seed))
                if is_audit(job):
                    row["receipts"] = list(env.reply_audit.values())
                rows.append(row)
        finally:
            if job.physics:
                for env in envs:
                    env.close()
    return rows


def is_audit(job):
    return (not job.physics and job.first==200001 and job.family=="MA-AT" and job.p_disrupt==.45
            and job.variant=="syncrev" and job.train_seed==(33 if job.mode=="makespan" else 22))


def graph_key(o):
    """Only tensors read by the frozen actor, including both action masks."""
    from .model import OBS_KEYS
    digest=hashlib.sha256()
    for key in OBS_KEYS:
        a=np.ascontiguousarray(o[key])
        digest.update(encode(a.shape).encode())
        digest.update(a.tobytes())
    return digest.digest()


def replay_policy(model, job, factual, frozen):
    """Reuse an original greedy forward only on byte-identical actor inputs.

    Matmul kernels can resolve near-ties differently at different batch sizes.
    Reconstruct the original 50-lane forward batches and verify all receipts and endpoints.
    For a new input use a one-graph forward with the same weights. No outcomes enter the key.
    """
    seen={}
    conflicts=[]
    def record(obs):
        actions=logits_actions(model,obs)
        for o,a in zip(obs,actions):
            key=graph_key(o)
            if seen.setdefault(key,a)!=a:
                conflicts.append(key.hex())
        return actions
    envs=[make_env(job,r["seed"],frozen,track=True) for r in factual]
    neural_episode_group(envs,model,job,infer=record)
    for env,r in zip(envs,factual):
        assert metrics(env)=={k:r[k] for k in metrics(env)}, ("factual replay",r["seed"])
        assert encode(list(env.reply_audit.values()))==encode(r["receipts"]), ("factual receipts",r["seed"])
    assert not conflicts, ("identical input has conflicting factual responses",conflicts[:2])
    prefixes={r["seed"]:e.receipt_prefixes for r,e in zip(factual,envs)}
    counts=dict(factual_graphs=len(seen),reused_factual=0,new_single_graph_forwards=0)
    def replay(obs):
        values=[]
        for o in obs:
            a=seen.get(graph_key(o))
            if a is None:
                a=logits_actions(model,[o],single=True)[0]
                counts["new_single_graph_forwards"]+=1
            else:
                counts["reused_factual"]+=1
            values.append(a)
        return values
    return replay,prefixes,counts


def counterfactuals(job, factual, frozen, device):
    model = torch_actor(job, device)
    replay,prefixes,counts = replay_policy(model,job,factual,frozen)
    metric = "makespan" if job.mode=="makespan" else "weighted_throughput"
    configs = [(row, packet) for row in factual for packet in
               [None]+[r for r in row["receipts"] if r["delivered"] is not None]]
    results = []
    for begin in range(0,len(configs),50):
        batch = configs[begin:begin+50]
        envs = [make_env(job,r["seed"],frozen,p["id"] if p else None,track=True) for r,p in batch]
        neural_episode_group(envs,model,job,infer=replay)
        for (row,packet),env in zip(batch,envs):
            end = metrics(env)
            if packet is None:
                assert end=={k:row[k] for k in end}, "identical closed-loop replay diverged"
                assert env.receipt_prefixes==prefixes[row["seed"]]
            else:
                assert tuple(env.dropped)==(packet["delivered"],packet["requester"],packet["peer"],packet["leg"])
                assert env.receipt_prefixes[packet["id"]]==prefixes[row["seed"]][packet["id"]]
            results.append(dict(mode=job.mode,train_seed=job.train_seed,seed=row["seed"],query_id=packet["id"] if packet else None,
                                identical_input_control=packet is None,metric=metric,
                                factual=row[metric],withheld=end[metric],factual_minus_withheld=row[metric]-end[metric],
                                original_receipt=packet,withheld_metrics=end,
                                pre_receipt_action_sha256=prefixes[row["seed"]][packet["id"]] if packet else None))
    save(OUT/"interventions"/(job.key+"_graph_audit.json"),counts)
    return results


def preflight(device):
    from .model import VARIANTS, variant_env_kwargs
    from .train import VALIDATION_SEEDS, TRAIN_INSTANCE_SEEDS
    frozen = {v:variant_env_kwargs(v) for v in VARIANTS}
    save(OUT/"variant_env_flags.json", frozen)
    jobs = matrix()
    locked = {s for j in jobs for s in range(j.first,j.first+j.count)}
    assert not any(s in TRAIN_INSTANCE_SEEDS or s in VALIDATION_SEEDS for s in locked)
    assert len({j.checkpoint for j in jobs if j.train_seed is not None and not j.physics})==46
    parity = []
    for mode in ("horizon","makespan"):
        job = Job(mode,train_seed=22 if mode=="horizon" else 33)
        model = torch_actor(job,device)
        episodes = [make_env(job,s,frozen) for s in VALIDATION_SEEDS[:2]]
        traces = [[],[]]
        neural_episode_group(episodes,model,job,traces=traces)
        for i,seed in enumerate(VALIDATION_SEEDS[:2]):
            ref = make_env(job,seed,frozen)
            trace = []
            one_episode(ref,job,model,trace=trace)
            assert trace==traces[i] and metrics(ref)==metrics(episodes[i]), (mode,seed,"parity")
            parity.append(dict(mode=mode,seed=seed,train_seed=job.train_seed,turn_count=len(trace),
                               action_discrepancies=0,metric_discrepancies=0,
                               commitment_query_trace_sha256=hashlib.sha256(encode(trace).encode()).hexdigest(),
                               checkpoint_sha256=sha(job.checkpoint)))
    save(OUT/"matrix.json", [{"id":j.key,"job":asdict(j),"tables":tables} for j,tables in jobs.items()])
    import torch
    save(OUT/"dev_parity.json",dict(comparisons=parity,device=str(device),numpy=np.__version__,torch=torch.__version__,
                                    device_name=torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
                                    validation_seeds=list(VALIDATION_SEEDS),training_range=[TRAIN_INSTANCE_SEEDS.start,TRAIN_INSTANCE_SEEDS.stop-1],
                                    units="canonical commitment ID and query token per ordered robot turn; all episode metrics",
                                    code_sha256={p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}))
    print("Two-mode development parity passed:", parity, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","physics","fast","profile","audit"))
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args = parser.parse_args()
    if args.action=="preflight":
        return preflight(args.device)
    if not (OUT/"dev_parity.json").is_file():
        raise RuntimeError("development parity must pass first")
    frozen = json.loads((OUT/"variant_env_flags.json").read_text())
    jobs = [j for j in matrix() if (
        j.physics if args.action=="physics" else bool(j.profile) if args.action=="profile" else
        is_audit(j) if args.action=="audit" else not j.physics and not j.profile)]
    for index, j in enumerate(jobs):
        if index % args.shards != args.shard:
            continue
        dest = OUT / ("interventions" if args.action=="audit" else "raw") / (j.key+".jsonl")
        if dest.exists():
            continue
        start = time.perf_counter()
        if args.action=="audit":
            factual = [json.loads(s) for s in (OUT/"raw"/(j.key+".jsonl")).read_text().splitlines()]
            rows = counterfactuals(j,factual,frozen,args.device)
        else:
            rows = evaluate(j,args.device,frozen)
            assert [r["seed"] for r in rows]==list(range(j.first,j.first+j.count))
        save(dest,rows,lines=True)
        print(args.action,index+1,len(jobs),j.key,j.mode,j.variant,j.train_seed,j.query_rule,
              len(rows),round(time.perf_counter()-start,2),flush=True)


if __name__=="__main__":
    main()

