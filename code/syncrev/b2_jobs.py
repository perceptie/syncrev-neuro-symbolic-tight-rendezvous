"""Atomic shared-gate results and explicit checkpoint-based rollout jobs."""

import json
import os
from pathlib import Path
import tempfile

from .h2_policy import RolloutActor
from .h2_run import run


def writer(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def execute(
    seed, controller, protocol, budget=8, silence=0.30, *, weights=None, **kwargs
):
    actor = RolloutActor(weights) if weights is not None else None
    return run(seed, controller, protocol, 1.0, silence, budget, actor=actor, **kwargs)
