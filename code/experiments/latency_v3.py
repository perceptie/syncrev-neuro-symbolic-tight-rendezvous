"""Inclusive Full/Top-K rollout latency and paired CPU/CUDA trajectory hashes."""

import os
import platform
import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from common_v3 import checkpoint
from mission_v3 import load_model, mission
from syncrev.gpu_guard import acquire
from syncrev.model import model_complexity


def cpu_name():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def assert_idle(uuid):
    pid_lines = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
    other = [int(s) for s in pid_lines.splitlines() if s.strip().isdigit() and int(s) != os.getpid()]
    if other:
        raise RuntimeError(f"exclusive latency unavailable on {uuid}, other compute PIDs {other}")


def summary(values):
    a = np.asarray(values)
    return dict(calls=len(a), mean_ms=float(a.mean()), p50_ms=float(np.median(a)),
                p95_ms=float(np.quantile(a, .95)), pct_below_15_ms=float(100 * (a < 15).mean()))


def profile_scale(root, name, s, n, m, k, rank, devices):
    import torch
    path = checkpoint(root, name, s, "pt")
    opts = dict(layout="multi_room", mode="horizon", n_agents=n, n_tasks=m, query_budget=max(8, round(2*n/3)))
    results = {}
    seeds = list(range(200201, 200206))
    for device in dict.fromkeys(["cpu", *devices]):
        with acquire(device, exclusive=True) if device != "cpu" else nullcontext():
            hardware = cpu_name()
            if device != "cpu":
                props = torch.cuda.get_device_properties(device)
                hardware = props.name
                uuid = str(props.uuid)
                gpu_uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
                assert_idle(gpu_uuid)
            interfaces = {}
            for label, limit in (("Full", None), ("Top-K", k)):
                rows = []
                for seed in seeds:
                    if device != "cpu":
                        assert_idle(gpu_uuid)
                    rows.append(mission(name, seed, opts, path, device, limit, rank, True))
                hashes = [r["trajectory"] for r in rows]
                if device != "cpu" and hashes != results["cpu"][label]["hashes"]:
                    raise AssertionError(f"CPU/CUDA trajectory mismatch for {label}, {n}x{m}, train seed {s}")
                interfaces[label] = dict(hardware=hardware, hashes=hashes, seeds=seeds,
                    total_ms=summary(np.concatenate([r["latency_ms"] for r in rows])),
                    cosy_ms=summary(np.concatenate([r["cosy_ms"] for r in rows])),
                    per_mission=[dict(seed=r["seed"], total_ms=summary(r["latency_ms"]),
                                      cosy_ms=summary(r["cosy_ms"])) for r in rows])
                if device != "cpu":
                    assert_idle(gpu_uuid)
                    interfaces[label]["trajectory_matches"] = len(seeds)
            results[device] = interfaces
    config = load_model(path, "cpu").config
    return dict(full=model_complexity(config,n,m), retained=model_complexity(config,n,min(k,m)), devices=results)
