"""Shared V3 designs, provenance and atomic, process-safe experiment cells."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from functools import lru_cache
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import tempfile
import time

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
SEEDS = (11, 22, 33, 44, 55)
SCALES = ((10, 20), (25, 50), (50, 150), (100, 300), (150, 500))
CLASSICAL = ("pcfa", "greedy", "voi")
SHORT_SEEDS = SEEDS[:3]
MODELS = {
    "tgsr_mixed": ("vsr", "mixed", SEEDS, ["--team-gate", "soft"]),
    "tgsr_mixed_strict": ("vsr", "mixed", SEEDS, ["--team-gate", "strict"]),
    "tgsr_strict_h": ("vsr", "horizon", SEEDS, ["--team-gate", "strict"]),
}
for prefix, variant in (("h1_cosy", "cosy"), ("syncrev", "syncrev"),
                        ("mappo_rev", "mappo_rev_allcomm"), ("heteromrta_norev", "heteromrta_norev"),
                        ("oracle_info_rl", "oracle_info_rl")):
    for suffix, mode in (("h", "horizon"), ("m", "makespan")):
        MODELS[f"{prefix}_{suffix}"] = (variant, mode, SEEDS, [] if variant == "cosy" else ["--reward-type", "base"])
CORE = tuple(MODELS)
for name, opts in (
    ("vsr_masked_h", ["--hide-complete"]), ("vsr_obs_h", []),
    ("softpen_02_h", ["--soft-stay-penalty", "0.2"]),
    ("softpen_10_h", ["--soft-stay-penalty", "1.0"]),
    ("softpen_50_h", ["--soft-stay-penalty", "5.0"]),
):
    MODELS[name] = ("vsr", "horizon", SHORT_SEEDS, opts)
for name, opts in (
    ("abl_no_edge_bias", ["--no-edge-bias"]), ("abl_no_bidir_attn", ["--no-bidir-attn"]),
    ("abl_no_swiglu", ["--no-swiglu"]), ("abl_no_priv_critic", ["--no-priv-critic"]),
    ("abl_no_aligned", ["--reward-type", "base"]),
    ("cap_d64", ["--d-model", "64", "--heads", "4"]),
    ("cap_d256", ["--d-model", "256", "--heads", "8"]),
    ("cap_l1", ["--layers", "1"]), ("cap_l3", ["--layers", "3"]),
):
    MODELS[name] = ("vsr", "mixed", SHORT_SEEDS, ["--team-gate", "soft", *opts])


def model_seeds(name, requested):
    if name in CLASSICAL:
        return (None,)
    return tuple(seed for seed in requested if seed in MODELS[name][2])


def eval_modes(name):
    if name in CLASSICAL or name == "tgsr_strict_h" or MODELS[name][1] == "mixed":
        return ("horizon", "makespan")
    return (MODELS[name][1],)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


@lru_cache(maxsize=1)
def provenance():
    files = sorted(
        p
        for folder in ("syncrev", "experiments")
        for p in (CODE / folder).glob("*")
        if p.suffix in (".py", ".cpp", ".hpp", ".so")
    )
    files.append(CODE / "Makefile")
    versions = {}
    for pkg in ("numpy", "scipy", "torch", "pybullet"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return dict(
        source=hashlib.sha256(
            canonical({str(p.relative_to(CODE)): sha(p) for p in files}).encode()
        ).hexdigest(),
        python=sys.version,
        packages=versions,
    )


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(canonical(obj))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def cell(root, stage, spec, fn, inputs=()):
    """Verify source, inputs and result contents on reuse. Flock is released on crash."""
    stamp = dict(
        spec=spec,
        runtime=provenance(),
        inputs={str(Path(p).resolve()): sha(p) for p in inputs},
    )
    key = hashlib.sha256(canonical(stamp).encode()).hexdigest()
    path = root / stage / (key + ".json")
    with lock(path.with_suffix(".lock")):
        if path.exists():
            doc = json.loads(path.read_text())
            if doc["sha256"] != hashlib.sha256(
                canonical(doc["result"]).encode()
            ).hexdigest() or doc["stamp"] != json.loads(canonical(stamp)):
                raise ValueError(f"cell integrity failure {path}")
            return doc["result"]
        started = time.monotonic()
        result = fn()
        atomic(
            path,
            dict(
                stamp=stamp,
                elapsed=time.monotonic() - started,
                result=result,
                sha256=hashlib.sha256(canonical(result).encode()).hexdigest(),
            ),
        )
        return result


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument(
        "--plan", action="store_true", help="print the design without running cells"
    )
    p.add_argument("--models", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    return p


def checkpoint(root, name, seed, ext="npz"):
    folder = root / "train" / name / str(seed)
    file = folder / f"best_actor.{ext}"
    manifest = json.loads((folder / "manifest.json").read_text())
    if sha(file) != manifest["files"][file.name]:
        raise ValueError(f"checkpoint digest mismatch {file}")
    return file


def env_flags(name):
    """Deployment switches recorded by the from-scratch design, without torch import."""
    variant, _, _, options = MODELS.get(name, (name, None, (), []))
    result = {}
    if variant in ("cosy", "vsr"):
        result.update(cosy=True, deadline=True, open_divisor=2.5)
    if variant == "vsr":
        result.update(
            reserve_graph=True,
            allow_voluntary_idle=True,
            complete_feature="--hide-complete" not in options,
        )
    if "--team-gate" in options:
        result["team_gate"] = options[options.index("--team-gate") + 1]
    if variant in ("heteromrta_norev", "ablation_no_rev", "greedy"):
        result["allow_revision"] = False
    if variant == "mappo_rev_allcomm":
        result.update(
            use_hgcm_hysteresis=False, use_bayesian_belief=False, view_radius=8.0
        )
    if variant == "oracle_info_rl":
        result["oracle_full_info"] = True
    if variant == "ablation_no_bayes":
        result["use_bayesian_belief"] = False
    if variant == "ablation_no_hgcm":
        result.update(use_open_cap=False, use_hgcm_hysteresis=False)
    return result


def plan_counts(specs):
    counts = Counter(s["suite"] for s in specs)
    print(json.dumps(dict(sorted(counts.items())), indent=2))
