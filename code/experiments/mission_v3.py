"""Run a single paired, sequential-core mission. Return public actions and timing hashes."""

from functools import lru_cache
import hashlib
import struct
import time
import numpy as np
from common_v3 import env_flags
from syncrev.baselines import PCFAScreenBaseline, SyncGreedyBaseline, VoIGreedyBaseline
from syncrev.env import SyncRevEnv
from syncrev.eval_suite import instance_digest
from syncrev.sparse import crop_tasks, predict_prepared


@lru_cache(maxsize=4)
def load_model(path, device):
    from syncrev.model import SyncRevPolicy

    return SyncRevPolicy.load_checkpoint(path, device)


def mission(
    name,
    seed,
    settings,
    path=None,
    device="cpu",
    k=None,
    rank="cosy_rate",
    profile=False,
):
    import torch

    opts = dict(settings)
    env = SyncRevEnv(seed=seed, **opts, **env_flags(name))
    baseline = {
        "pcfa": PCFAScreenBaseline,
        "greedy": SyncGreedyBaseline,
        "voi": VoIGreedyBaseline,
    }.get(name)
    policy = baseline() if baseline else load_model(path, device)
    decisions = hashlib.sha256()
    timings = []
    extraction = []

    def choose(env, i):
        if baseline:
            return policy.decide_agent(env, i)
        if profile and device.startswith("cuda"):
            torch.cuda.synchronize(device)
        if profile:
            started = time.perf_counter_ns()
        obs = env.get_agent_obs(i)
        if profile:
            observed = time.perf_counter_ns()
        actions = predict_prepared(policy, [crop_tasks(obs, k, rank)])[0]
        if profile:
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            extraction.append((observed - started) / 1e6)
            timings.append((time.perf_counter_ns() - started) / 1e6)
        return actions

    while not env.done:
        for i in env.begin_epoch():
            t, q = choose(env, i)
            for key in env.reply_candidates(i):
                with env.without_reply(i, key):
                    alt, _ = choose(env, i)
                env.audit_choice(i, key, t, alt)
            env.apply_single_agent(i, t, q)
            decisions.update(struct.pack("<diii", env.t, i, t, q))
        env.finish_epoch()
        decisions.update(np.asarray(env.position, dtype="<f8").tobytes())
        decisions.update(np.asarray(env.commitment, dtype="<i4").tobytes())
    row = dict(
        seed=seed,
        instance=instance_digest(env),
        trajectory=decisions.hexdigest(),
        **env.metrics(),
    )
    if profile:
        row["latency_ms"] = timings
        row["cosy_ms"] = extraction
    return row
