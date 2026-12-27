"""Train 240 updates from scratch. Each device worker has a disjoint CPU affinity."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
from common_v3 import CODE, MODELS, atomic, env_flags, lock, model_seeds, parser, provenance, sha


def audit_pair(pt, npz, flags):
    import numpy as np
    import torch
    from syncrev.env import SyncRevEnv
    from syncrev.model import SyncRevPolicy, batch_obs
    from syncrev.numpy_policy import NumpySyncRevActor

    model = SyncRevPolicy.load_checkpoint(pt).double()
    actor = NumpySyncRevActor(npz, dtype=np.float64)
    error = 0.0
    flips = turns = 0
    for mode in ("horizon", "makespan"):
        env = SyncRevEnv(6, 9, seed=100001, mode=mode, **flags)
        with torch.inference_mode():
            for _ in range(3):
                if env.done:
                    break
                for i in env.begin_epoch():
                    obs = env.get_agent_obs(i)
                    tensors = [
                        t.double() if t.is_floating_point() else t
                        for t in batch_obs(obs, "cpu")
                    ]
                    expected = model.actor(tensors)[:2]
                    logits = actor.logits(obs)
                    for a, b in zip(expected, logits):
                        error = max(error, float(np.abs(a.numpy()[0] - b).max()))
                        flips += int(int(a.argmax()) != b.argmax())
                    env.apply_single_agent(i, *[int(v.argmax()) for v in logits])
                    turns += 1
                env.finish_epoch()
    if not turns or error >= 1e-12 or flips:
        raise AssertionError((turns, error, flips))
    return dict(turns=turns, max_abs=error, argmax_flips=flips)


def train_one(root, name, seed, device, cpus, args):
    variant, mode, _, opts = MODELS[name]
    profile = "mixed20" if mode == "mixed" else "rooms12"
    reward = opts[opts.index("--reward-type") + 1] if "--reward-type" in opts else "aligned"
    final = root / "train" / name / str(seed)
    spec = dict(
        name=name,
        variant=variant,
        seed=seed,
        options=opts,
        train_mode=mode, validation_profile=profile, validate_every=args.validate_every,
        reward_type=reward, warm_start=None, open_divisor=2.5,
        updates=args.updates,
        num_workers=args.sim_workers,
        num_envs=args.envs,
        min_best_step=args.min_best_step,
        vram_mib=args.vram_mib,
        device=device,
        runtime=provenance(),
    )
    with lock(final.parent / (str(seed) + ".lock")):
        if final.exists():
            manifest = json.loads((final / "manifest.json").read_text())
            if manifest["spec"] != spec or not all(
                sha(final / k) == v for k, v in manifest["files"].items()
            ):
                raise ValueError(
                    f"existing training directory has incompatible inputs or artifacts: {final}"
                )
            return
        with tempfile.TemporaryDirectory(dir=final.parent) as tmp:
            folder = Path(tmp) / "training"
            cmd = [
                sys.executable,
                "-m",
                "syncrev.train",
                "--variant",
                variant,
                "--out",
                str(folder),
                "--warm-start",
                "None",
                "--mode",
                mode,
                "--validation-profile",
                profile,
                "--seed",
                str(seed),
                "--updates",
                str(args.updates),
                "--validate-every",
                str(args.validate_every),
                "--min-best-step",
                str(args.min_best_step),
                "--device",
                device,
                "--num-workers",
                str(args.sim_workers),
                "--num-envs",
                str(args.envs),
                "--vram-mib",
                str(args.vram_mib),
                *(["--reward-type", reward] if "--reward-type" not in opts else []),
                "--validate-initial",
                "--open-divisor",
                "2.5",
                *opts,
            ]
            if cpus:
                cmd = ["taskset", "-c", ",".join(map(str, cpus)), *cmd]
            subprocess.run(cmd, cwd=CODE, check=True)
            audits = {
                role: audit_pair(
                    folder / f"{role}_actor.pt",
                    folder / f"{role}_actor.npz",
                    env_flags(name),
                )
                for role in ("best", "final")
            }
            files = {p.name: sha(p) for p in folder.iterdir() if p.is_file()}
            atomic(
                folder / "manifest.json", dict(spec=spec, files=files, exports=audits)
            )
            os.replace(folder, final)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    p.add_argument("--updates", type=int, default=240)
    p.add_argument("--sim-workers", type=int, default=6)
    p.add_argument("--num-envs", "--envs", dest="envs", type=int, default=12)
    p.add_argument("--validate-every", type=int, default=24)
    p.add_argument("--min-best-step", type=int, default=24)
    p.add_argument("--vram-mib", type=int, default=1536)
    a = p.parse_args()
    jobs = [(n, s) for n in a.models or MODELS for s in model_seeds(n, a.seeds)]
    if a.plan:
        print(
            json.dumps(
                dict(
                    jobs=len(jobs),
                    models=a.models or list(MODELS),
                    seeds=a.seeds,
                    devices=a.devices,
                )
            )
        )
    else:
        import torch

        torch.set_num_threads(1)
        available = (
            sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
        )

        def wave(index):
            for n, s in jobs[index :: len(a.devices)]:
                train_one(
                    a.out.resolve(),
                    n,
                    s,
                    a.devices[index],
                    available[index :: len(a.devices)],
                    a,
                )

        with ThreadPoolExecutor(len(a.devices)) as pool:
            list(pool.map(wave, range(len(a.devices))))
