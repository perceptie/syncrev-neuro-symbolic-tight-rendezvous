"""Cooperative shared training leases and exclusive timing leases per physical GPU."""

import fcntl
from pathlib import Path


def acquire(device="cuda:0", exclusive=False, blocking=True):
    import torch

    dev = torch.device(device)
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    uuid = torch.cuda.get_device_properties(dev).uuid
    folder = Path(__file__).resolve().parents[2] / "runs" / "locks"
    folder.mkdir(parents=True, exist_ok=True)
    lease = (folder / f"gpu-{uuid}.lock").open("a+")
    flags = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    try:
        fcntl.flock(lease, flags if blocking else flags | fcntl.LOCK_NB)
    except BaseException:
        lease.close()
        raise
    return lease
