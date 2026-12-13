"""Reconstruct focal cross-attention on the same pre-action ledger for every interface."""

import numpy as np
import torch
from common_v3 import SCALES, checkpoint, env_flags, parser, atomic
from syncrev.env import SyncRevEnv
from syncrev.model import batch_obs, SyncRevPolicy
from syncrev.sparse import crop_tasks


def measures(raw, graph, selected):
    focal = int(graph["agent_feats"][:, 11].argmax())
    legal = graph["task_mask"][1:]
    edges = graph["agent_task_edge"][focal, 1:]
    ready = edges[:, 13] > 0.5 if edges.shape[-1] > 13 else None
    raw = raw.astype(np.float64)
    # Prop. 1 compares real task tokens. Report the unconditioned STAY mass too.
    prob = raw[:, 1:] / raw[:, 1:].sum(-1, keepdims=True)
    p = prob[:, legal]
    mass = p.sum(-1)
    conditional = p / np.maximum(mass[:, None], 1e-300)
    entropy = -(conditional * np.log(np.maximum(conditional, 1e-300))).sum(-1)
    return dict(
        legal_mass=float(mass.mean()),
        illegal_mass=float(1.0 - mass.mean()),
        complete_legal_mass=float(prob[:, legal & ready].sum(-1).mean())
        if ready is not None
        else None,
        max_legal_prob=float(p.max(-1).mean()) if p.size else None,
        top5_legal_mass=float(np.sort(p, axis=-1)[:, -5:].sum(-1).mean()),
        normalized_legal_entropy=float(entropy.mean() / np.log(p.shape[1]))
        if p.shape[1] > 1
        else None,
        stay_mass=float(raw[:, 0].mean()),
        selected_action_rank_in_attn=float(
            (1 + (raw > raw[:, selected, None]).sum(-1)).mean()
        ),
    )


@torch.inference_mode()
def probe(model, obs, k, rank):
    graph, slots, context = crop_tasks(obs, k, rank)
    focal = int(graph["agent_feats"][:, 11].argmax())
    captured = []

    def capture(attention, inputs):
        q, memory, bias = inputs
        heads = attention.heads

        def split(x):
            return x.unflatten(-1, (heads, -1)).transpose(1, 2)

        q = split(attention.q(q[:, focal : focal + 1]))
        key = split(attention.k(memory))
        scores = (q @ key.transpose(-1, -2)) / np.sqrt(q.shape[-1])
        if bias is not None:
            scores += bias[:, :, focal : focal + 1]
        captured.append(scores[0, :, 0].softmax(-1).cpu().numpy())

    handles = [
        layer.at.register_forward_pre_hook(capture) for layer in model.actor.layers
    ]
    try:
        ctx = (
            torch.as_tensor([context], device=model.device, dtype=torch.float32)
            if context
            else None
        )
        logits = model.actor(batch_obs(graph, model.device), public_context=ctx)[0]
        selected = int(logits.argmax())
    finally:
        for handle in handles:
            handle.remove()
    return [
        dict(
            layer=j,
            selected_action=int(slots[selected]) if slots is not None else selected,
            cropped=slots is not None,
            **measures(p, graph, selected),
        )
        for j, p in enumerate(captured)
    ]


def mission_probe(model, name, n, m, seed, k, agents=8):
    env = SyncRevEnv(
        n, m, mode="horizon", layout="multi_room", seed=seed, **env_flags(name)
    )
    rows = []
    for i in env.begin_epoch()[:agents]:
        obs = env.get_agent_obs(i)
        for label, limit, rank in (
            ("Full", None, "eta"),
            ("Top-K (eta)", k, "eta"),
            ("Top-K (cosy_rate)", k, "cosy_rate"),
        ):
            rows.extend(
                dict(interface=label, agent=i, scale=[n, m], mission=seed, **r)
                for r in probe(model, obs, limit, rank)
            )
    return rows


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--k", type=int, default=32)
    a = p.parse_args()
    if a.plan:
        print(SCALES, a.seeds)
    else:
        for name in a.models or ["tgsr_mixed"]:
            for s in a.seeds:
                model = SyncRevPolicy.load_checkpoint(checkpoint(a.out, name, s, "pt"))
                rows = [
                    r
                    for n, m in SCALES
                    for r in mission_probe(model, name, n, m, 200201, a.k)
                ]
                atomic(a.out / "probe" / f"{name}-{s}.json", rows)
