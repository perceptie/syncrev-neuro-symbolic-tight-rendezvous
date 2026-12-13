"""Standalone NumPy inference for SyncRev actor formats 1 through 4 (batch or single graph)."""
import json
import math
import numpy as np


def _silu(x):
    return x / (1. + np.exp(-np.clip(x, -80., 80.)))


def _log_scale(x):
    return np.sign(x) * np.log1p(np.minimum(np.abs(x), 1e6)) / 4.


class NumpySyncRevActor:
    def __init__(self, path, *, dtype=np.float32):
        self.dtype = dtype
        with np.load(path, allow_pickle=False) as archive:
            self.config = json.loads(archive["config"].item())
            if self.config["format_version"] not in (1, 2, 3, 4, 5, 6):
                raise ValueError("unsupported SyncRev actor export")
            self.weights = {k: archive[k].astype(dtype, copy=False) for k in archive.files if k != "config"}

    def _linear(self, x, name):
        y = x @ self.weights[name+".weight"].T
        bias = self.weights.get(name+".bias")
        return y if bias is None else y + bias

    def _norm(self, x, name):
        centered = x - np.mean(x, axis=-1, keepdims=True)
        return (centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True)+1e-5)
                * self.weights[name+".weight"] + self.weights[name+".bias"])

    def _attention(self, q, kv, name, bias=None):
        heads = self.config["num_heads"]
        def split(x):
            return x.reshape(*x.shape[:2], heads, -1).transpose(0, 2, 1, 3)
        q = split(self._linear(q, name+".q"))
        k = split(self._linear(kv, name+".k"))
        v = split(self._linear(kv, name+".v"))
        scores = (q @ k.swapaxes(-1, -2)) / math.sqrt(q.shape[-1])
        if bias is not None:
            scores += bias
        scores -= scores.max(-1, keepdims=True)
        prob = np.exp(scores)
        x = (prob / prob.sum(-1, keepdims=True)) @ v
        return self._linear(x.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1), name+".out")

    def _ff(self, x, name):
        if not self.config.get("use_swiglu", True):
            try:
                from scipy.special import ndtr
            except ImportError:
                def ndtr(x):
                    erf = np.vectorize(math.erf,otypes=[self.dtype])
                    return .5*(1.+erf(x/math.sqrt(2.)))
            hidden = self._linear(x * self.weights[name+".input_scale"], name+".up")
            return self._linear(hidden * ndtr(hidden), name+".down")
        gate, val = np.split(self._linear(x, name+".up"), 2, axis=-1)
        return self._linear(_silu(gate)*val, name+".down")

    def _mlp(self, x, name):
        return self._linear(_silu(self._linear(x, name+".0")), name+".2")

    def logits(self, obs, public_context=None):
        """Return one vector per head for one graph, or two matrices for a batch."""
        keys = ("agent_feats", "task_feats", "agent_agent_edge", "agent_task_edge", "task_mask", "query_mask")
        if isinstance(obs, (list, tuple)):
            obs = {k: np.stack([o[k] for o in obs]) for k in keys}
        single = obs["task_feats"].ndim == 2
        a, t, aa, at, tm, qm = [np.array(obs[k], dtype=bool if k.endswith("mask") else self.dtype,
                                         copy=True) for k in keys]
        if single:
            a, t, aa, at, tm, qm = (x[None] for x in (a, t, aa, at, tm, qm))
        row, i = np.arange(len(a)), a[:, :, 11].argmax(-1)
        origin = a[row, i, :2][:, None].copy()
        a[..., :2] -= origin
        t[..., 1:3] = (t[..., 1:3]-origin) * (1.-t[..., :1])
        scale = np.maximum(16., np.maximum(np.abs(a[..., :2]).max((1, 2)),
                                           np.abs(t[..., 1:3]).max((1, 2))))[:, None, None]
        if public_context is not None:
            public_context = np.asarray(public_context, dtype=self.dtype).reshape(len(a), 3)
            scale = public_context[:, 0, None, None]
        a[..., :2] /= scale
        t[..., 1:3] /= scale
        for data, cols in ((a, slice(3, 5)), (a, slice(6, 9)), (a, slice(13,18)),
                           (t, slice(3, 6)), (t, slice(7, None)), (aa, 1), (at, 0), (at, 2)):
            data[..., cols] = _log_scale(data[..., cols])
        if self.config["format_version"] >= 4:
            at[..., 5] = _log_scale(at[..., 5])
            if self.config["format_version"] >= 5:
                for cols in (6,slice(8,11),12):
                    at[...,cols] = _log_scale(at[...,cols])
        else:
            at = at[..., :4]
        budget = a[row, i, 12:13]
        committed = at[row, i, :, 3].any(-1)
        if self.config["use_query_head"] and self.config["format_version"] >= 2:
            belief = np.concatenate((aa[row, i], a[..., 3:4], a[..., 5:9]), -1)
        if self.config["format_version"] >= 3:
            confirmed = ((a[...,10] > .5) & (a[...,5] == 1))[...,None]
            severe_task = (confirmed & (at[...,3] > .5)).any(1)
            severe_task[:,0] = (severe_task & (at[row,i,:,3] > .5)).any(-1)
            if public_context is not None:
                committed = public_context[:, 1].astype(bool)
                severe_task[:, 0] = public_context[:, 2].astype(bool)
            t = np.concatenate((t,severe_task[...,None]),axis=-1)
            if self.config["use_query_head"]:
                belief = np.concatenate((belief,a[...,10:11]),axis=-1)
        a, t = self._linear(a, "agent"), self._linear(t, "task")
        edges = self.config["use_edge_bias"]
        for k in range(self.config["num_layers"]):
            prefix = f"layers.{k}."
            baa = bat = bta = None
            if edges:
                baa = self._linear(aa, prefix+"bias_aa").transpose(0, 3, 1, 2)
                bat = self._linear(at, prefix+"bias_at").transpose(0, 3, 1, 2)
                if self.config.get("use_bidir_attn", True):
                    bta = self._linear(at, prefix+"bias_ta").transpose(0, 3, 2, 1)
            u, v = self._norm(a, prefix+"norm_a.0"), self._norm(t, prefix+"norm_t.0")
            a, t = a+self._attention(u, u, prefix+"aa", baa), t+self._attention(v, v, prefix+"tt")
            u, v = self._norm(a, prefix+"norm_a.1"), self._norm(t, prefix+"norm_t.1")
            a = a+self._attention(u, v, prefix+"at", bat)
            if self.config.get("use_bidir_attn", True):
                t = t+self._attention(v, u, prefix+"ta", bta)
            a += self._ff(self._norm(a, prefix+"norm_a.2"), prefix+"ff_a")
            t += self._ff(self._norm(t, prefix+"norm_t.2"), prefix+"ff_t")
        a, t = self._norm(a, "norm_agent"), self._norm(t, "norm_task")
        local = np.concatenate((a[row, i], a.mean(1), t.mean(1)), -1)
        c = self._mlp(local, "context")
        task = (self._linear(t, "task_key") * c[:, None]).sum(-1)/math.sqrt(c.shape[-1])
        if self.config["format_version"] >= 2:
            task[:, 0] += self.weights["stay_bias"] * committed
        if edges:
            task += self._linear(at[row, i], "task_edge")[..., 0]
        if self.config["use_query_head"]:
            qc = self._mlp(np.concatenate((c, budget), -1), "query_context")
            no_query = np.broadcast_to(self.weights["no_query"], (len(a), 1, c.shape[-1]))
            tokens = np.concatenate((no_query, a), 1)
            query = (self._linear(tokens, "query_key") * qc[:, None]).sum(-1)/math.sqrt(c.shape[-1])
            if self.config["format_version"] >= 2:
                query[:, 1:] += self._mlp(belief, "query_belief")[..., 0]
            if edges:
                query[:, 1:] += self._linear(aa[row, i], "query_edge")[..., 0]
        else:
            query = np.zeros(qm.shape, dtype=self.dtype)
            qm[:, 1:] = False
            qm[:, 0] = True
        task, query = np.where(tm, task, self.dtype(-1e9)), np.where(qm, query, self.dtype(-1e9))
        return (task[0], query[0]) if single else (task, query)

    def actor_logits(self, obs):
        """Match SyncRevPolicy.actor_logits, including its leading batch dimension."""
        if isinstance(obs, dict) and obs["task_feats"].ndim == 2:
            obs = [obs]
        return self.logits(obs)

    def act_agent(self,env,agent_id,deterministic=True,rng=None):
        rng = np.random.default_rng() if rng is None and not deterministic else rng
        return tuple(int(np.argmax(x if deterministic else x+rng.gumbel(size=x.shape)))
                     for x in self.logits(env.get_agent_obs(agent_id)))

    def act_envs_sequential(self,envs,deterministic=True,rng=None):
        from .env import sequential_policy_epoch
        def evaluate(obs):
            groups = {}
            for j,o in enumerate(obs):
                groups.setdefault((len(o["agent_feats"]),len(o["task_feats"])),[]).append(j)
            tasks,queries = [None]*len(obs),[None]*len(obs)
            for indices in groups.values():
                t,q = self.logits([obs[j] for j in indices])
                for j,ta,qa in zip(indices,t,q):
                    tasks[j],queries[j] = ta,qa
            return tasks,queries
        return sequential_policy_epoch(envs,evaluate,deterministic,rng)

    def act_env_sequential(self,env,deterministic=True,rng=None):
        return self.act_envs_sequential([env],deterministic,rng)[0]

    def act_env(self, env, deterministic=True, rng=None):
        rng = np.random.default_rng() if not deterministic and rng is None else rng
        tasks, queries = np.zeros((2, env.n_agents), dtype=np.int64)
        active = env.decision_agents()
        n, m = env.n_agents, len(env.task_ids)+1
        chunk = max(1, min(32, 600_000 // (n*n+2*n*m+m*m)))
        for start in range(0, len(active), chunk):
            ids = active[start:start+chunk]
            logits = self.logits([env.get_agent_obs(i) for i in ids])
            for target, scores in zip((tasks, queries), logits):
                if deterministic:
                    target[ids] = scores.argmax(-1)
                else:
                    prob = np.exp(scores-scores.max(-1, keepdims=True))
                    target[ids] = [rng.choice(len(p), p=p/p.sum()) for p in prob]
        return tasks, queries

