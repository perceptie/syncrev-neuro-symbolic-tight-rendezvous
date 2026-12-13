"""Size-independent decentralized policy and a training-only state value function."""
from dataclasses import asdict, dataclass
import json
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
import torch.nn.functional as F


# Unspecified switches inherit the full method. Environment switches are passed
# to the frozen simulator when constructing an instance.
VARIANTS = {
    "syncrev": {},
    "cosy": dict(cosy=True),
    "vsr": dict(cosy=True,reserve_graph=True,allow_voluntary_idle=True),
    "heteromrta_norev": dict(allow_revision=False, use_query_head=False, use_edge_bias=False),
    "mappo_rev_allcomm": dict(allow_revision=True, use_hgcm_hysteresis=False,
                              use_bayesian_belief=False, use_edge_bias=False,
                              use_query_head=False, view_radius=8.),
    "oracle_info_rl": dict(oracle_full_info=True, use_query_head=False),
    "ablation_no_rev": dict(allow_revision=False),
    "ablation_no_pcqa": dict(pcqa_weight=0.),
    "ablation_no_query": dict(use_query_head=False),
    "ablation_no_bayes": dict(use_bayesian_belief=False),
    "ablation_no_edge": dict(use_edge_bias=False),
    "ablation_no_hgcm": dict(use_hgcm_hysteresis=False, use_open_cap=False),
    "ablation_no_priv_critic": dict(use_privileged_critic=False),
}


@dataclass(frozen=True)
class ModelConfig:
    cosy: bool = False
    reserve_graph: bool = False
    d_model: int = 128
    num_heads: int = 8
    num_layers: int = 2
    use_bidir_attn: bool = True
    use_swiglu: bool = True
    use_edge_bias: bool = True
    use_query_head: bool = True
    use_privileged_critic: bool = True


def variant_env_kwargs(variant):
    return {k: v for k, v in VARIANTS[variant].items() if (k not in ModelConfig.__dataclass_fields__ or k in ("cosy","reserve_graph")) and k != "pcqa_weight"}


OBS_KEYS = ("agent_feats", "task_feats", "agent_agent_edge", "agent_task_edge", "task_mask", "query_mask")


def batch_obs(obs, device):
    """Stack equal-sized local graphs. No attention padding or action-mask padding."""
    if isinstance(obs, (list, tuple)):
        obs = {k: np.stack([g[k] for g in obs]) for k in OBS_KEYS}
    single = obs["task_feats"].ndim == 2
    result = []
    for k in OBS_KEYS:
        x = torch.as_tensor(obs[k], device=device, dtype=torch.bool if k.endswith("mask") else torch.float32)
        result.append(x.unsqueeze(0) if single else x)
    return result


def _log_scale(x):
    return x.sign() * x.abs().clamp(max=1e6).log1p() / 4.


def normalize(a, t, aa, at, coordinate_scale=None):
    # The scale is estimated from public observed coordinates only. Exclude the
    # zero-coordinate STAY sentinel; its physical position is the observer.
    i = a[..., 11].argmax(-1)
    row = torch.arange(a.size(0), device=a.device)
    origin = a[row, i, :2][:, None]
    ap = a[..., :2] - origin
    tp = (t[..., 1:3] - origin) * (1. - t[..., :1])
    if coordinate_scale is None:
        coordinate_scale = torch.maximum(ap.abs().amax((1, 2)), tp.abs().amax((1, 2))).clamp(min=16.)
    scale = coordinate_scale[:, None, None]
    a = torch.cat((ap/scale, a[..., 2:3], _log_scale(a[..., 3:5]), a[..., 5:6],
                   _log_scale(a[..., 6:9]), a[..., 9:13], _log_scale(a[..., 13:18]), a[...,18:]), -1)
    t = torch.cat((t[..., :1], tp/scale, _log_scale(t[..., 3:6]), t[..., 6:7], _log_scale(t[..., 7:])), -1)
    aa = torch.cat((aa[..., :1], _log_scale(aa[..., 1:2]), aa[..., 2:]), -1)
    at = torch.cat((_log_scale(at[..., :1]), at[..., 1:2], _log_scale(at[..., 2:3]), at[..., 3:5], _log_scale(at[..., 5:7]), at[..., 7:8], _log_scale(at[..., 8:11]), at[..., 11:12], _log_scale(at[...,12:13]), at[...,13:]), -1)
    return a, t, aa, at, row, i


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.out = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, query, memory, bias=None):
        def split(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        x = F.scaled_dot_product_attention(split(self.q(query)), split(self.k(memory)),
                                           split(self.v(memory)), attn_mask=bias)
        return self.out(x.transpose(1, 2).flatten(2))


class SwiGLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Linear(dim, 4*dim)
        self.down = nn.Linear(2*dim, dim)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


class GELUFeedForward(nn.Module):
    """Input scaling folds into the first dense weight, matching SwiGLU's bias budget."""
    def __init__(self, dim):
        super().__init__()
        self.input_scale = nn.Parameter(torch.ones(dim))
        self.up = nn.Linear(dim, 3 * dim)
        self.down = nn.Linear(3 * dim, dim)

    def forward(self, x):
        return self.down(F.gelu(self.up(x * self.input_scale)))


class HeteroLayer(nn.Module):
    def __init__(self, dim, heads, at_channels=6, bidir=True, swiglu=True):
        super().__init__()
        self.bidir = bidir
        for k in (("aa", "tt", "at", "ta") if bidir else ("aa", "tt", "at")):
            setattr(self, k, Attention(dim, heads))
        for k in (("aa", "at", "ta") if bidir else ("aa", "at")):
            setattr(self, "bias_"+k, nn.Linear(4 if k == "aa" else at_channels, heads, bias=False))
        self.norm_a = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.norm_t = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        ff = SwiGLU if swiglu else GELUFeedForward
        self.ff_a, self.ff_t = ff(dim), ff(dim)

    def forward(self, a, t, aa, at, edges, a_mask=None, t_mask=None):
        baa, bat, bta = a_mask, t_mask, a_mask
        if edges:
            baa = self.bias_aa(aa).permute(0, 3, 1, 2).contiguous()
            bat = self.bias_at(at).permute(0, 3, 1, 2).contiguous()
            if self.bidir:
                bta = self.bias_ta(at).permute(0, 3, 2, 1).contiguous()
            if a_mask is not None:
                baa, bat = baa + a_mask, bat + t_mask
                if self.bidir:
                    bta = bta + a_mask
        u, v = self.norm_a[0](a), self.norm_t[0](t)
        a, t = a+self.aa(u, u, baa), t+self.tt(v, v, t_mask)
        u, v = self.norm_a[1](a), self.norm_t[1](t)
        a = a+self.at(u, v, bat)
        if self.bidir:
            t = t+self.ta(v, u, bta)
        return a+self.ff_a(self.norm_a[2](a)), t+self.ff_t(self.norm_t[2](t))


class Actor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.d_model
        self.agent, self.task = nn.Linear(20 if config.cosy else 18,d), nn.Linear(18,d)
        self.layers = nn.ModuleList(HeteroLayer(d, config.num_heads,(13+int(config.reserve_graph)) if config.cosy else 6, config.use_bidir_attn, config.use_swiglu) for _ in range(config.num_layers))
        self.norm_agent, self.norm_task = nn.LayerNorm(d), nn.LayerNorm(d)
        self.context = nn.Sequential(nn.Linear(3*d, d), nn.SiLU(), nn.Linear(d, d))
        self.query_context = nn.Sequential(nn.Linear(d+1, d), nn.SiLU(), nn.Linear(d, d))
        self.task_key, self.query_key = nn.Linear(d, d), nn.Linear(d, d)
        self.stay_bias = nn.Parameter(torch.tensor(0.))
        self.query_belief = nn.Sequential(nn.Linear(10, max(1, d//2)), nn.SiLU(), nn.Linear(max(1, d//2), 1))
        self.no_query = nn.Parameter(torch.zeros(d))
        self.task_edge, self.query_edge = nn.Linear((13+int(config.reserve_graph)) if config.cosy else 6, 1, bias=False), nn.Linear(4, 1, bias=False)

        # Keep backward-compatible state_dict keys and count only trained weights.
        if not config.use_edge_bias:
            self.task_edge.requires_grad_(False)
            self.query_edge.requires_grad_(False)
            for layer in self.layers:
                for name in ("bias_aa","bias_at","bias_ta"):
                    if hasattr(layer,name): getattr(layer,name).requires_grad_(False)
        if not config.use_query_head:
            self.no_query.requires_grad_(False)
            for block in (self.query_context,self.query_key,self.query_edge,self.query_belief):
                block.requires_grad_(False)

    def forward(self, observation, keep_a=None, keep_t=None, public_context=None):
        a, t, aa, at, tm, qm = observation
        scale = None if public_context is None else public_context[:, 0]
        a, t, aa, at, row, i = normalize(a, t, aa, at, scale)
        budget = a[row, i, 12:13]
        committed = at[row, i, :, 3].any(-1)
        confirmed = ((a[...,10] > .5) & (a[...,5] == 1)).unsqueeze(-1)
        severe_task = (confirmed & (at[...,3] > .5)).any(1)
        severe_stay = (severe_task & (at[row,i,:,3] > .5)).any(-1,keepdim=True)
        if public_context is not None:
            committed = public_context[:, 1].bool()
            severe_stay = public_context[:, 2:3].bool()
        t = torch.cat((t,torch.cat((severe_stay,severe_task[:,1:]),-1).unsqueeze(-1)), -1)
        if self.config.use_query_head:
            belief = torch.cat((aa[row,i],a[...,3:4],a[...,5:9],a[...,10:11]),-1)
        a, t = self.agent(a), self.task(t)
        a_mask = t_mask = None
        if keep_a is not None:
            def key_bias(keep):
                return torch.zeros_like(keep, dtype=a.dtype).masked_fill(~keep, -torch.inf)[:, None, None, :]
            a_mask, t_mask = key_bias(keep_a), key_bias(keep_t)
        for layer in self.layers:
            a, t = layer(a, t, aa, at, self.config.use_edge_bias, a_mask, t_mask)
        a, t = self.norm_agent(a), self.norm_task(t)
        def pool(x, keep):
            if keep is None:
                return x.mean(1)
            return (x * keep.unsqueeze(-1)).sum(1) / keep.sum(1, keepdim=True)
        local = torch.cat((a[row, i], pool(a, keep_a), pool(t, keep_t)), -1)
        c = self.context(local)
        task = (self.task_key(t) * c[:, None]).sum(-1) / math.sqrt(c.size(-1))
        task = task + F.pad((self.stay_bias * committed)[:, None], (0, t.size(1)-1))
        if self.config.use_edge_bias:
            task = task + self.task_edge(at[row, i]).squeeze(-1)
        if self.config.use_query_head:
            qc = self.query_context(torch.cat((c, budget), -1))
            tokens = torch.cat((self.no_query.expand(a.size(0), 1, -1), a), 1)
            query = (self.query_key(tokens) * qc[:, None]).sum(-1) / math.sqrt(c.size(-1))
            peer_score = self.query_belief(belief).squeeze(-1)
            if self.config.use_edge_bias:
                peer_score = peer_score + self.query_edge(aa[row, i]).squeeze(-1)
            query = query + F.pad(peer_score, (1, 0))
        else:
            query = torch.zeros_like(qm, dtype=a.dtype)
            qm = torch.zeros_like(qm)
            qm[:, 0] = True
        return task.masked_fill(~tm, -1e9), query.masked_fill(~qm, -1e9), local


def pack_state(state, budget_capacity):
    """Build true agent/task tokens, including coalition reservations from the ledger."""
    skills, req = state["skills"], state["requirements"]
    commitment = state["commitment"]
    assigned = commitment >= 0
    reservations = np.zeros_like(req)
    np.add.at(reservations, commitment[assigned], skills[assigned])
    pos, target = state["positions"], state["task_positions"]
    lo = np.minimum(pos.min(0), target.min(0))
    scale = max(16., np.max(pos-lo), np.max(target-lo))
    log = lambda x: np.log1p(np.clip(x, 0, 1e6)) / 4.
    status = np.asarray(state["status"])[:, None] == np.array(
        ["idle", "travel", "waiting", "executing", "returning", "home"])
    destination = (target[commitment.clip(min=0)] - pos) * assigned[:, None] / scale
    a = np.column_stack(((pos-lo)/scale, np.eye(3)[state["regimes"]+1], log(state["remaining_travel"]),
                         log(state["remaining_execution"]), log(skills), status, destination))
    t = np.column_stack(((target-lo)/scale, log(req), log(reservations), state["released"],
                         reservations.any(-1), state["finished"]))
    g = [log(state["time"]), state["remaining_budget"]/max(1, budget_capacity)]
    return tuple(np.asarray(x, dtype=np.float32) for x in (a, t, g))


class PrivilegedCritic(nn.Module):
    def __init__(self, dim=128, heads=8):
        super().__init__()
        self.agent, self.task = nn.Linear(20, dim), nn.Linear(15, dim)
        self.norm = nn.LayerNorm(dim)
        self.graph, self.pool = Attention(dim, heads), Attention(dim, heads)
        self.seed = nn.Parameter(torch.zeros(1, 1, dim))
        self.value = nn.Sequential(nn.Linear(dim+2, dim), nn.SiLU(), nn.Linear(dim, 1))

    def forward(self, packed, keep=None):
        a, t, g = packed
        x = torch.cat((self.agent(a), self.task(t)), 1)
        n = self.norm(x)
        bias = None if keep is None else keep[:, None, None, :]
        x = x + self.graph(n, n, bias)
        pooled = self.pool(self.seed.expand(x.size(0), -1, -1), x, bias).squeeze(1)
        return self.value(torch.cat((pooled, g), -1)).squeeze(-1)


def chunks_for(n, m, limit=64, *, attention_cells=600_000):
    # Bound simultaneous edge biases and attention workspaces for 150 x 501 graphs.
    return max(1, min(limit, attention_cells // max(1, n*n + 2*n*m + m*m)))


class SyncRevPolicy(nn.Module):
    def __init__(self, variant="syncrev", **overrides):
        super().__init__()
        flags = {k: v for k, v in VARIANTS[variant].items() if k in ModelConfig.__dataclass_fields__}
        self.variant = variant
        self.config = ModelConfig(**(flags | overrides))
        d, h = self.config.d_model, self.config.num_heads
        if d < 1 or h < 1 or d % h or self.config.num_layers < 1:
            raise ValueError("positive depth and head count dividing the embedding dimension required")
        self.actor = Actor(self.config)
        if self.config.use_privileged_critic:
            self.critic = PrivilegedCritic(d, h)
        else:
            self.critic = nn.Sequential(nn.Linear(3*d, d), nn.SiLU(), nn.Linear(d, 1))

    @property
    def device(self):
        return next(self.parameters()).device

    def encode(self, obs):
        return self.actor(batch_obs(obs, self.device))

    def encode_ragged(self, observations):
        """Use a single policy batch even when fleet and active-task counts differ.

        Padding is excluded from every attention key set, both mean pools and both
        output distributions. Use the ordinary actor directly for uniform shapes.
        """
        shapes = [(len(o["agent_feats"]),len(o["task_feats"])) for o in observations]
        if len(set(shapes)) == 1:
            return self.encode(observations)
        sizes = np.array(shapes)
        n,m = sizes.max(axis=0)
        b = len(observations)
        valid_a = np.arange(n) < sizes[:,0,None]
        valid_t = np.arange(m) < sizes[:,1,None]
        buffers = [np.zeros(shape,dtype=dtype) for shape,dtype in (
            ((b,n,self.actor.agent.in_features),np.float32),((b,m,17),np.float32),((b,n,n,4),np.float32),
            ((b,n,m,self.actor.task_edge.in_features),np.float32),((b,m),bool),((b,n+1),bool))]
        for k,(o,(na,nt)) in enumerate(zip(observations,shapes)):
            a,t,aa,at,tm,qm = (o[key] for key in OBS_KEYS)
            buffers[0][k,:na] = a
            buffers[0][k,na:,:2] = a[a[:,11].argmax(),:2]
            buffers[1][k,:nt] = t
            buffers[1][k,nt:,0] = 1
            buffers[2][k,:na,:na] = aa
            buffers[3][k,:na,:nt] = at
            buffers[4][k,:nt] = tm
            buffers[5][k,:na+1] = qm
        tensors = batch_obs(dict(zip(OBS_KEYS,buffers)),self.device)
        keep_a = torch.as_tensor(valid_a,device=self.device)
        keep_t = torch.as_tensor(valid_t,device=self.device)
        return self.actor(tensors, keep_a, keep_t)

    def actor_logits(self, obs):
        return self.encode(obs)[:2]

    def state_values(self, states):
        sizes = np.asarray([(len(a), len(t)) for a, t, _ in states])
        na, nt = sizes.max(axis=0)
        if (sizes == (na, nt)).all():
            batch = tuple(torch.as_tensor(np.stack(x), device=self.device) for x in zip(*states))
            return self.critic(batch)
        a = np.zeros((len(states), na, 20), np.float32)
        t = np.zeros((len(states), nt, 15), np.float32)
        for i, (agents, tasks, _) in enumerate(states):
            a[i, :len(agents)] = agents
            t[i, :len(tasks)] = tasks
        keep = np.concatenate((np.arange(na) < sizes[:, :1], np.arange(nt) < sizes[:, 1:]), axis=1)
        batch = tuple(torch.as_tensor(x, device=self.device) for x in (a, t, np.stack([s[2] for s in states])))
        return self.critic(batch, torch.as_tensor(keep, device=self.device))

    def forward(self, obs, privileged_state=None, *, budget_capacity=8):
        t, q, local = self.encode(obs)
        if self.config.use_privileged_critic:
            if isinstance(privileged_state, dict):
                privileged_state = [pack_state(privileged_state, budget_capacity)]
            value = self.state_values(privileged_state) if privileged_state is not None else None
        else:
            value = self.critic(local).squeeze(-1)
        return Categorical(logits=t), Categorical(logits=q), value

    @torch.inference_mode()
    def act_env(self, env, deterministic=True):
        tasks, queries = np.zeros((2, env.n_agents), dtype=np.int64)
        agents = env.decision_agents()
        # Inference frees each layer's intermediates. On CUDA, a twelve-graph
        # batch at N=150, M=500 amortizes transfer and kernel launch overhead.
        cells = 5_400_000 if self.device.type == "cuda" else 600_000
        chunk = chunks_for(env.n_agents, len(env.task_ids)+1, attention_cells=cells)
        for start in range(0, len(agents), chunk):
            ids = agents[start:start+chunk]
            t, q = self.actor_logits([env.get_agent_obs(i) for i in ids])
            if deterministic:
                actions = t.argmax(-1), q.argmax(-1)
            else:
                actions = Categorical(logits=t).sample(), Categorical(logits=q).sample()
            tasks[ids], queries[ids] = torch.stack(actions).cpu().numpy()
        return tasks, queries

    @torch.inference_mode()
    def act_agent(self,env,agent_id,deterministic=True):
        logits = self.actor_logits(env.get_agent_obs(agent_id))
        return tuple(int((x.argmax(-1) if deterministic else Categorical(logits=x).sample()).item()) for x in logits)

    @torch.inference_mode()
    def act_envs_sequential(self,envs,deterministic=True,rng=None):
        from .env import sequential_policy_epoch
        def evaluate(obs):
            return tuple(x.cpu().numpy() for x in self.encode_ragged(obs)[:2])
        return sequential_policy_epoch(envs,evaluate,deterministic,rng)

    def act_env_sequential(self,env,deterministic=True):
        return self.act_envs_sequential([env],deterministic)[0]

    def export_numpy_weights(self, path):
        weights = {k: v.detach().cpu().numpy() for k, v in self.actor.state_dict().items()}
        metadata = dict(format_version=6 if self.config.reserve_graph else 5 if self.config.cosy else 4, variant=self.variant, **asdict(self.config))
        with open(path, "wb") as stream:
            np.savez_compressed(stream, config=json.dumps(metadata), **weights)

    @classmethod
    def load_checkpoint(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model = cls(checkpoint["variant"], **checkpoint["config"]).to(device)
        weights = checkpoint["model"]
        if "actor.stay_bias" not in weights:
            # Earlier checkpoints had neither residual. Recover their exact logits.
            for key, param in model.state_dict().items():
                if key == "actor.stay_bias" or key.startswith("actor.query_belief."):
                    weights[key] = torch.zeros_like(param)
        for key in ("actor.task.weight","actor.query_belief.0.weight"):
            if weights[key].shape[1]+1 == model.state_dict()[key].shape[1]:
                weights[key] = F.pad(weights[key], (0,1))
        for key, weight in list(weights.items()):
            if key.endswith(("bias_at.weight","bias_ta.weight","task_edge.weight")) and weight.shape[1] == 4:
                weights[key] = F.pad(weight,(0,2))
        model.load_state_dict(weights)
        return model.eval()



def model_complexity(config, n_agents, n_tasks):
    """One focal decision. MAC counts include dense, QK, AV and pointer dots.
    
    M denotes real tasks. The actor also processes STAY. FLOPs use 2 per MAC,
    excluding biases, nonlinearities, normalization, masking and reductions.
    The local critic consumes the actor's already-computed pooled embedding.
    """
    if n_agents < 1 or n_tasks < 0:
        raise ValueError("expected a positive fleet and nonnegative task count")
    with torch.device("meta"):
        policy = SyncRevPolicy(**asdict(config))
    d, h = config.d_model, config.num_heads
    n, m = n_agents, n_tasks + 1
    edges = policy.actor.task_edge.in_features
    def attention(q, k):
        return 2*(q+k)*d*d + 2*q*k*d
    layer = attention(n,n) + attention(m,m) + attention(n,m) + 6*(n+m)*d*d
    layer += config.use_bidir_attn * attention(m,n)
    if config.use_edge_bias:
        layer += h*(4*n*n + edges*n*m*(1+int(config.use_bidir_attn)))
    actor = n*policy.actor.agent.in_features*d + m*18*d + config.num_layers*layer
    actor += 4*d*d + m*(d*d+d) + config.use_edge_bias*m*edges
    if config.use_query_head:
        actor += (d+1)*d + d*d + (n+1)*(d*d+d) + n*11*max(1,d//2)
        actor += config.use_edge_bias*4*n
    if config.use_privileged_critic:
        tokens = n+n_tasks
        critic = (20*n+15*n_tasks)*d + attention(tokens,tokens) + attention(1,tokens) + (d+2)*d + d
    else:
        critic = 3*d*d+d
    return dict(actor_parameters=sum(p.numel() for p in policy.actor.parameters() if p.requires_grad),
                critic_parameters=sum(p.numel() for p in policy.critic.parameters() if p.requires_grad),
                actor_macs=actor, actor_flops=2*actor, critic_macs=critic, critic_flops=2*critic)
