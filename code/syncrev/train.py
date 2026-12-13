"""On-policy MAPPO for the event simulator. Run python -m syncrev.train --help.

Each group shares an instance seed and entity-keyed disruption stream; stochastic
actions vary independently. Full episodes supply group-relative returns and GAE.
"""
import argparse
from dataclasses import asdict
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback

# Spawned numerical runtimes inherit these limits before importing NumPy/Torch.
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for _thread_env in THREAD_ENV:
    os.environ[_thread_env] = "1"

import numpy as np

from .env import SyncRevEnv


VALIDATION_SEEDS = tuple(range(100001, 100021))
TRAIN_INSTANCE_SEEDS = range(1000, 100000)
PREMATURE_CREDIT = -.65
METRICS = ("mean_return", "success_rate", "makespan", "completed_tasks", "weighted_throughput",
           "idle_pct", "awt", "awar", "queries_used", "revisions_count", "revision_rate_per_agent",
           "decision_flips", "flip_precision")


def limit_torch_threads():
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def curriculum(step, updates, p_disrupt=.45, rho_sev=.35):
    last_ramp_step = max(2, math.ceil(.25*updates))
    fraction = min(1., (step-1)/(last_ramp_step-1))
    return .10+(p_disrupt-.10)*fraction, .2+(rho_sev-.2)*fraction


def sample_training_seeds(rng, count):
    return TRAIN_INSTANCE_SEEDS.start + rng.choice(len(TRAIN_INSTANCE_SEEDS), count, replace=False)


def gumbel_noise(logits):
    import torch
    # An exponential draw rounded to zero in float32 would give +inf on a -1e9 masked slot.
    return -torch.empty_like(logits).exponential_().clamp_min(1e-20).log()


def make_env(args, seed, difficulty, validation=False, forced_mode=None):
    if validation and args.validation_profile in ("rooms12","rooms15"):
        mode = ("horizon" if seed % 2 else "makespan") if args.mode=="mixed" else args.mode
        return SyncRevEnv(12 if args.validation_profile == "rooms12" else 15,30,"MA-AT",mode,"rooms",seed, p_disrupt=difficulty[0],rho_sev=difficulty[1],
                          dt=args.dt,horizon=args.horizon,t_cap=args.t_cap,query_budget=args.budget,
                          **args.env_kwargs)
    rng = np.random.default_rng(seed)
    n, m = (int(rng.integers(lo, hi+1)) for lo, hi in (args.agents, args.tasks))
    family = str(rng.choice(("MA-AT", "SA-AT", "SA-BT"), p=(.6, .2, .2)))
    layout = str(rng.choice(("open", "rooms", "aisles")))
    if args.train_layout != "mixed":
        layout = args.train_layout
    if args.train_family != "mixed":
        family = args.train_family
    if validation and args.validation_profile == "mixed20":
        layout = ("rooms", "aisles")[((seed-100001)//2) % 2]
        forced_mode = ("horizon" if seed % 2 else "makespan") if args.mode == "mixed" else args.mode
    mode = forced_mode or (str(rng.choice(("horizon", "makespan"))) if args.mode == "mixed" else args.mode)
    return SyncRevEnv(n, m, family, mode, layout, seed, p_disrupt=difficulty[0], rho_sev=difficulty[1],
                      dt=args.dt, horizon=args.horizon, t_cap=args.t_cap, query_budget=args.budget,
                      **args.env_kwargs)


def reward_snapshot(env):
    wait = env.wait_total + np.sum(env.t-env.wait_start[env.status=="waiting"])
    return env.finished.copy(), env.budget, wait, env.t, len(env._idle)


def mission_reward(env, snapshot, base, done, info, cost):
    before, old_budget, wait, old_time, old_idle = snapshot
    new = env.finished & ~before
    waste = float(env.task_waste[new].sum())
    if env.mode == "makespan":
        reward = base/20. + .5*int(new.sum()) - .04*waste
        if done:
            reward += -info["makespan"]/20. + 5.*info["success"]
    else:
        delta_wait = info["awt"]*env.n_agents-wait
        reward = 2.*base - (.012 if env.aligned_reward else .001)*delta_wait - (0. if env.aligned_reward else .02*waste)
        if env.aligned_reward:
            reward += .5*float(env.weights[new].sum())*(1.-old_time/env.horizon)
        if done:
            reward += 3.*info["completed_tasks"]/env.n_tasks
    if env.mode!="horizon" or not env.aligned_reward:
        reward -= cost*(old_budget-env.budget)
    return float(reward - env.soft_stay_penalty * env.complete_stay_count)


def shaped_step(env, tasks, queries, cost, args):
    snapshot = reward_snapshot(env)
    base, done, info = env.step(tasks, queries)
    return mission_reward(env,snapshot,base,done,info,cost), done, info


def episode_metrics(info, total, env):
    # Flip precision is query yield: attributed post-reply decision flips per
    # message actually sent. Zero issued messages have undefined precision.
    return dict(reserve_choices=env.reserve_choices.copy(),mean_return=total, success_rate=float(info["success"]),
                revision_rate_per_agent=info["revisions_count"]/env.n_agents,
                flip_precision=info["decision_flips"]/info["queries_used"] if info["queries_used"] else None,
                **{k: info[k] for k in METRICS if k in info})


def summarize(records):
    result = {}
    for k in METRICS:
        values = [r[k] for r in records if r[k] is not None]
        result[k] = float(np.mean(values)) if values else None
    opportunities = sum(r["reserve_choices"]["available_turns"] for r in records)
    stays = sum(r["reserve_choices"]["available_stay"] for r in records)
    result["complete_ready_stay_rate"] = stays / opportunities if opportunities else None
    if records:
        result["reserve_choices"] = {k:sum(r["reserve_choices"][k] for r in records) for k in records[0]["reserve_choices"]}
        sent = sum(r["queries_used"] for r in records)
        result["flip_precision"] = sum(r["decision_flips"] for r in records)/sent if sent else None
    return result


def query_opportunity(env,peer):
    """CTDE label at issue time. All physical information stays in the simulator."""
    j = int(peer)
    m = env.commitment[j]
    residual = env.arrival[j]-env.t
    if env.status[j] == "travel" and residual < 4.:
        return "premature"
    if env.status[j] != "travel" or residual <= env.comm_latency:
        return "late"
    if m < 0 or env.finished[m] or np.isfinite(env.started[m]):
        return "irrelevant"
    members = list(env._members[m]-{j})
    earlier = [a for a in members if env.arrival[a] < env.arrival[j]]
    deficit = env.requirements[m]-env.skills[earlier].sum(axis=0)
    if not np.any((deficit>0) & (env.skills[j]>0)):
        return "irrelevant"
    substitute = any(np.any((deficit>0) & (env.skills[j]>0) & (env.skills[k]>0))
                     for k in env._idle)
    if not members and not substitute:
        return "irrelevant"
    if env.regime[j] == 1 and residual > 15.:
        return "severe"
    if env.regime[j] == 0 and residual > env.comm_latency:
        return "transient"
    return "irrelevant"


def pcqa_at_issue(env,obs,q):
    peers = np.flatnonzero(obs["query_mask"][1:])
    if not len(peers):
        return 0.
    if not q:
        return -.35 if any(query_opportunity(env,j)=="severe" for j in peers) else .15
    case = query_opportunity(env,q-1)
    if case == "transient":
        return .2 if obs["agent_feats"][q-1,8]>0 else -.4
    return {"premature":PREMATURE_CREDIT,"late":-.5,"severe":1.5,"irrelevant":-.4}[case]


def start_time_gain(env,i,factual,alternative):
    """Seconds saved with true leg arrivals, holding the other reservations fixed.

    Missing skill coverage is censored at the mission deadline. Both candidate
    legs use the same entity-keyed disturbance and the same current position.
    """
    from copy import deepcopy
    affected = {env.commitment[i],env.commitment_for(i,factual),env.commitment_for(i,alternative)}-{-1}
    def total(token):
        dest = env.commitment_for(i,token)
        branch = env
        if dest != env.commitment[i]:
            branch = deepcopy(env,{id(env.world):env.world})
            branch._travel(i,dest)
        return sum(min(branch.limit,branch._ledger_eta(m)) for m in affected)
    return float(total(alternative)-total(factual))


class Lane:
    """One CPU simulation lane. Only the parent owns actor/critic parameters."""
    def __init__(self,args,index):
        self.args,self.index,self.env = args,index,None

    def begin(self,difficulty,cost,seeds,validation=False,forced_mode=None):
        self.forced_mode=forced_mode
        self.difficulty,self.validation,self.seeds = difficulty,validation,list(seeds)
        self.cost = cost
        self.env = None

    def packet(self):
        if self.env is None:
            if not self.seeds:
                return None
            self.seed = self.seeds.pop(0)
            self.env = make_env(self.args,self.seed,self.difficulty,self.validation,self.forced_mode)
            self.order_rng = np.random.default_rng([self.seed,self.index,1949])
            self.total,self.credits = 0.,{}
        env = self.env
        self.snapshot = reward_snapshot(env)
        self.order = iter(env.begin_epoch(training=not self.validation,rng=self.order_rng))
        raw,local = None,None
        if not self.validation:
            if self.args.privileged:
                raw = env.get_privileged_state()
            else:
                local = [env.get_agent_obs(i) for i in range(env.n_agents)]
        return env.n_agents,env.t,raw,local,self.next_turn()

    def next_turn(self):
        env = self.env
        for i in self.order:
            o = env.get_agent_obs(i)
            slots = np.flatnonzero(o["task_mask"])
            old = env.commitment[i]
            eligible = self.args.query_head and o["query_mask"][1:].any()
            if not eligible and (len(slots)==1 or
                    (len(slots)==2 and slots[0]==0 and env.commitment_for(i,slots[1])==old)):
                env.apply_single_agent(i,int(slots[0]),0)
                continue
            self.i,self.obs = i,o
            keys = list(env.reply_candidates(i))
            alternatives = []
            for key in keys:
                with env.without_reply(i,key):
                    alternatives.append(env.get_agent_obs(i))
            self.keys = keys
            return i,o,alternatives,bool(eligible)
        return None

    def act(self,ta,qa,alternatives):
        env,i = self.env,self.i
        for key,alt in zip(self.keys,alternatives,strict=True):
            if env.audit_choice(i,key,ta,alt) and not self.validation and self.args.pcqa_weight:
                env.reply_audit[key]["flips"][-1]["fixed_crew_seconds_saved"] = start_time_gain(env,i,ta,alt)
        if not self.validation and self.args.pcqa_weight and self.obs["query_mask"][1:].any():
            credit = pcqa_at_issue(env,self.obs,qa)
            issued = env.apply_single_agent(i,ta,qa)
            self.credits[env.t,i] = credit,issued
        else:
            env.apply_single_agent(i,ta,qa)
        return self.next_turn()

    def finish(self):
        env = self.env
        base,done,info = env.finish_epoch()
        reward = mission_reward(env,self.snapshot,base,done,info,self.cost)
        # Group-relative scores and the critic target use exactly the mission return.
        self.total += reward
        row,credit = None,None
        if done:
            row = episode_metrics(info,self.total,env)
            if self.validation:
                score = info["weighted_throughput"] if env.mode=="horizon" else -info["makespan"]
                if self.args.mode=="mixed":
                    score /= max(env.weights.sum(),1e-8) if env.mode=="horizon" else env.t_cap
                row.update(seed=self.seed,layout=env.world.layout,mode=env.mode,score=float(score))
            else:
                credit = {}
                for key,(base,issued) in self.credits.items():
                    if issued is not None:
                        record = env.reply_audit[issued]
                        if record["delivered"] is None and base>0:
                            base = -.4
                        if record["flips"] and base != PREMATURE_CREDIT:
                            gains = [f["fixed_crew_seconds_saved"] for f in record["flips"]]
                            # One bounded timing correction per issued query.
                            base += float(np.clip(max(gains)/10.,-1.,1.))
                    credit[key] = base
            self.env = None
        return reward,done,row,credit


def _worker(conn, args, indices):
    # No policy, torch import, CUDA API or device tensors in a simulator process.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        lanes = {key: {i: Lane(args,i) for i in indices} for key in ("train","val")}
        while True:
            message = conn.recv()
            if message is None:
                break
            key, op, payload = message
            conn.send((True, {i: getattr(lanes[key][i], op)(*arg) for i,arg in payload.items()}))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send((False, traceback.format_exc()))
    finally:
        conn.close()


class Workers:
    def __init__(self, args):
        self.links, self.processes, self.local = [], [], {}
        self.count = args.num_envs
        if not args.num_workers:
            self.local = {k: [Lane(args,i) for i in range(self.count)] for k in ("train","val")}
            return
        ctx = mp.get_context(args.mp_start)
        try:
            for w in range(min(args.num_workers, self.count)):
                parent, child = ctx.Pipe()
                indices = range(w, self.count, min(args.num_workers,self.count))
                proc = ctx.Process(target=_worker, args=(child,args,indices), daemon=True)
                proc.start()
                child.close()
                self.links.append(parent)
                self.processes.append(proc)
        except BaseException:
            self.close()
            raise

    def call(self, key, op, payload):
        if self.local:
            return {i:getattr(self.local[key][i],op)(*arg) for i,arg in payload.items()}
        pending = []
        for w, link in enumerate(self.links):
            group = {i:arg for i,arg in payload.items() if i % len(self.links) == w}
            if group:
                link.send((key,op,group))
                pending.append(link)
        results = {}
        for link in pending:
            ok, result = link.recv()
            if not ok:
                raise RuntimeError(result)
            results.update(result)
        return results

    def close(self):
        for link in self.links:
            try:
                link.send(None)
            except (OSError, EOFError):
                pass
            link.close()
        for proc in self.processes:
            proc.join(timeout=3)
            if proc.is_alive():
                proc.terminate()
                proc.join()


def rollout_encode(model, observations):
    """Shared ragged actor batch; CPU simulator processes never import Torch."""
    return model.encode_ragged(observations)


def sequential_epoch(model,workers,key,packets,args):
    """One ragged GPU actor batch per decision round, including receipt-removal views."""
    import torch
    from torch.distributions import Categorical
    from .model import pack_state
    validation = key=="val"
    outputs,turns,states = {},{},[]
    with torch.inference_mode():
        for lane,(n,t,raw,local,turn) in packets.items():
            state = pack_state(raw,args.budget) if raw is not None else local
            values = np.zeros(n,np.float32)
            outputs[lane] = (values,[],state,t)
            if raw is not None:
                states.append((lane,state))
            if local is not None:
                values[:] = model.critic(rollout_encode(model,local)[2]).flatten().cpu().numpy()
            if turn is not None:
                turns[lane] = turn
        if states:
            for (lane,_),v in zip(states,model.state_values([s for _,s in states]).cpu().tolist()):
                outputs[lane][0].fill(v)
        while turns:
            observations,offsets = [],[]
            for lane,(i,o,alts,eligible) in turns.items():
                offsets.append(len(observations))
                observations.extend((o,*alts))
            lt,lq,_ = rollout_encode(model,observations)
            row = torch.as_tensor(offsets,device=model.device)
            if validation:
                ta,qa = lt.argmax(-1),lq[row].argmax(-1)
            else:
                # Matched Gumbels guarantee the same action when removing a reply
                # leaves logits unchanged, including for stochastic training turns.
                counts = np.diff(offsets+[len(observations)])
                indices = torch.as_tensor(np.repeat(np.arange(len(row)),counts),device=model.device)
                noise = gumbel_noise(lt[row])
                ta = (lt+noise[indices]).argmax(-1)
                qa = (lq[row]+gumbel_noise(lq[row])).argmax(-1)
                probs = torch.stack((Categorical(logits=lt[row]).log_prob(ta[row]),
                                     Categorical(logits=lq[row]).log_prob(qa)),1).cpu().tolist()
            actions,queries = ta.cpu().tolist(),qa.cpu().tolist()
            payload = {}
            for j,(lane,(i,o,alts,eligible)) in enumerate(turns.items()):
                pos=offsets[j]
                task,q = actions[pos],queries[j]
                payload[lane] = task,q,actions[pos+1:pos+1+len(alts)]
                if not validation:
                    outputs[lane][1].append((i,o,task,q,eligible,*probs[j]))
            turns = {i:t for i,t in workers.call(key,"act",payload).items() if t is not None}
    steps = workers.call(key,"finish",{i:() for i in packets})
    return outputs,steps


def group_advantages(returns, group_size):
    groups = np.asarray(returns, dtype=np.float64).reshape(-1, group_size)
    return ((groups-groups.mean(1, keepdims=True))/np.maximum(groups.std(1, keepdims=True), 1e-3)).ravel()


def collect(model, workers, args, difficulty, cost, rng, step=1):
    lanes = range(workers.count)
    group_seeds = sample_training_seeds(rng, workers.count//args.group_size)
    seeds = np.repeat(group_seeds, args.group_size).tolist()
    mode = ("horizon" if step%2 else "makespan") if args.mode=="mixed" else None
    workers.call("train", "begin", {i:(difficulty,cost,[seeds[i]],False,mode) for i in lanes})
    frames, finished = [[] for _ in lanes], [None]*workers.count
    live = list(lanes)
    credit = {}
    while live:
        packets = workers.call("train", "packet", {i:() for i in live})
        outputs,steps = sequential_epoch(model,workers,"train",packets,args)
        for i in live:
            values,actions,state,t = outputs[i]
            reward,done,row,credits = steps[i]
            frames[i].append((values,actions,state,reward,t))
            if done:
                finished[i],credit[i] = row,credits
        live = [i for i in live if finished[i] is None]
    scores = group_advantages([row["mean_return"] for row in finished], args.group_size)
    actors, critics = [], []
    for i in lanes:
        next_value = advantage = 0.
        for values,actions,state,reward,t in reversed(frames[i]):
            advantage = reward + args.gamma*next_value-values + args.gamma*args.gae_lambda*advantage
            returns = advantage+values
            for j,*record in actions:
                actors.append((*record,credit[i].get((t,j),0.),float(advantage[j]),float(scores[i])))
            if args.privileged:
                critics.append((state, float(returns[0])))
            else:
                critics.extend(zip(state, returns.tolist()))
            next_value = values
    return actors, critics, finished, seeds, sum(map(len, frames))


def evaluate(model, workers, args):
    lanes = range(workers.count)
    workers.call("val","begin",{i:((args.p_disrupt,args.rho_sev),args.query_cost,VALIDATION_SEEDS[i::workers.count],True) for i in lanes})
    live, rows = list(lanes), []
    while live:
        packets = workers.call("val","packet",{i:() for i in live})
        packets = {i:p for i,p in packets.items() if p is not None}
        live = list(packets)
        _,steps = sequential_epoch(model,workers,"val",packets,args)
        rows.extend(row for _,_,row,_ in steps.values() if row)
    rows.sort(key=lambda row:row["seed"])
    if tuple(r["seed"] for r in rows) != VALIDATION_SEEDS:
        raise RuntimeError("incomplete validation")
    return float(np.mean([r["score"] for r in rows])), rows


def minibatches(samples, size, rng):
    order = rng.permutation(len(samples))
    for start in range(0, len(order), size):
        yield [samples[i] for i in order[start:start+size]]


def policy_loss_sum(model, batch, args, mu, sigma, count, query_count, query_mu, query_sigma):
    import torch
    from torch.distributions import Categorical
    obs,t,q,eligible,old_t,old_q,credit,gae,group = zip(*batch)
    device = model.device
    lt,lq,_ = rollout_encode(model,obs)
    td = Categorical(logits=lt)
    def tensor(x):
        return torch.as_tensor(x,device=device,dtype=lt.dtype)
    def objective(delta,advantage):
        ratio = delta.exp()
        obj = torch.minimum(ratio*advantage,ratio.clamp(1.-args.clip,1.+args.clip)*advantage)
        return obj.sum(),(ratio.detach()-1.-delta.detach()).sum()
    hybrid = (1.-args.grp_weight)*(np.asarray(gae)-mu)/sigma+args.grp_weight*np.asarray(group)
    adv_task = tensor(hybrid)
    delta = td.log_prob(torch.as_tensor(t,device=device))-tensor(old_t)
    obj,kl = objective(delta,adv_task)
    loss = (-obj-args.task_entropy*td.entropy().sum())/count
    if query_count:
        ids = torch.as_tensor(np.flatnonzero(eligible),device=device)
        qd = Categorical(logits=lq[ids])
        delta_q = qd.log_prob(torch.as_tensor(q,device=device)[ids])-tensor(old_q)[ids]
        adv_query = adv_task[ids]+args.pcqa_weight*tensor(credit)[ids]
        q_obj,q_kl = objective(delta_q,(adv_query-query_mu)/query_sigma)
        loss -= args.query_loss_coef*(q_obj+args.query_entropy*qd.entropy().sum())/query_count
        kl += q_kl
    return loss, kl


def optimize(model, optimizer, actors, critics, args, rng):
    import torch
    import torch.nn.functional as F
    def take_step(loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        optimizer.step()
    if actors:
        gae = np.array([x[-2] for x in actors])
        mu, sigma = float(gae.mean()), max(float(gae.std()), 1e-6)
        query_adv = np.array([(1-args.grp_weight)*(r[-2]-mu)/sigma + args.grp_weight*r[-1]
                              + args.pcqa_weight*r[-3] for r in actors if r[3]])
        query_mu = float(query_adv.mean()) if query_adv.size else 0.
        query_sigma = max(float(query_adv.std()),1e-6) if query_adv.size else 1.
    policy_loss, value_loss, kl_sum, measured = [], [], 0., 0
    stopped = False
    for epoch in range(args.epochs):
        for batch in minibatches(actors, args.batch_size, rng):
            loss, kl = policy_loss_sum(model, batch, args, mu, sigma, len(batch), sum(x[3] for x in batch),
                                       query_mu,query_sigma)
            value_kl = float(kl)
            kl_sum += value_kl
            measured += len(batch)
            if value_kl / len(batch) > 1.5*args.target_kl:
                stopped = True
                del loss
                break
            take_step(loss)
            policy_loss.append(float(loss.detach()))
        for batch in minibatches(critics, args.batch_size, rng):
            states, targets = zip(*batch)
            if model.config.use_privileged_critic:
                prediction = model.state_values(states)
            else:
                with torch.no_grad():
                    local = rollout_encode(model, states)[2]
                prediction = model.critic(local).squeeze(-1)
            target = torch.as_tensor(targets, device=model.device, dtype=prediction.dtype)
            loss = F.smooth_l1_loss(prediction, target)
            take_step(.5*loss)
            value_loss.append(float(loss.detach()))
        if stopped:
            break
    return dict(policy_loss=float(np.mean(policy_loss)) if policy_loss else None,
                approx_joint_kl=kl_sum/measured if measured else None,
                kl_early_stop=stopped, ppo_epochs=epoch+1, policy_steps=len(policy_loss),
                value_loss=float(np.mean(value_loss)), decision_samples=len(actors),
                eligible_query_samples=sum(int(x[3]) for x in actors))


def initialize_cosy(model,path,mode):
    import torch
    donor = torch.load(path,map_location="cpu",weights_only=True)
    if model.variant not in ("cosy","vsr","syncrev") or donor["variant"] != "syncrev":
        raise ValueError("expected CoSy recipient and frozen SyncRev donor")
    with torch.no_grad():
        for key,dest in model.state_dict().items():
            src = donor["model"][key]
            if dest.shape == src.shape:
                dest.copy_(src)
            else:
                if src.ndim!=2 or dest.shape[0]!=src.shape[0] or src.shape[1]>=dest.shape[1]:
                    raise ValueError(key)
                dest.zero_()
                dest[:,:src.shape[1]].copy_(src)


def initialize_edge_prior(model):
    import torch
    if not model.config.cosy or not model.config.use_edge_bias:
        raise ValueError("CoSy prior requires CoSy and edge bias")
    with torch.no_grad():
        edge = model.actor.task_edge.weight[0]
        edge[8],edge[10],edge[11],edge[12] = -1.,.15,12.,-.65

def save_pair(model, out, name, step, val_metric):
    import torch
    data = dict(model=model.state_dict(), config=asdict(model.config), variant=model.variant,
                step=step, val_metric=val_metric, validation_seeds=list(VALIDATION_SEEDS))
    pt, npz = out/(name+"_actor.pt"), out/(name+"_actor.npz")
    torch.save(data, pt.with_suffix(".pt.tmp"))
    model.export_numpy_weights(npz.with_suffix(".npz.tmp"))
    pt.with_suffix(".pt.tmp").replace(pt)
    npz.with_suffix(".npz.tmp").replace(npz)


def parser():
    from .model import VARIANTS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, default="syncrev")
    p.add_argument("--mode", choices=("makespan", "horizon", "mixed"), default="horizon")
    p.add_argument("--device", default="cpu")
    p.add_argument("--warm-start", type=lambda s: None if s.lower() == "none" else s, default=None)
    p.add_argument("--deadline", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--cosy-init-prior", action="store_true")
    p.add_argument("--soft-stay-penalty", type=float, default=0.)
    p.add_argument("--min-best-step", type=int, default=0)
    p.add_argument("--gpu-id", type=int)
    p.add_argument("--no-gpu-lock", action="store_true")
    p.add_argument("--vram-mib", type=int, default=4096)
    for flag in ("edge-bias", "bidir-attn", "swiglu", "priv-critic"):
        p.add_argument("--no-" + flag, action="store_true")
    p.add_argument("--reward-type",choices=("base","aligned"),default="base")
    p.add_argument("--team-gate",choices=("soft","strict"),default=None)
    p.add_argument("--hide-complete",action="store_true")
    p.add_argument("--open-divisor", type=float, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--num-workers", type=int, choices=range(17), default=3,
                   help="0 uses one in-process lane, 1..16 use separate simulator worker processes")
    p.add_argument("--num-envs", type=int, default=6, help="parallel episodes, a multiple of group-size")
    p.add_argument("--validation-profile", choices=("mixed20","mixed-instances","rooms15","rooms12"), default="mixed20")
    p.add_argument("--mp-start", choices=mp.get_all_start_methods(), default="spawn",
                   help="process start method for CPU simulators")
    p.add_argument("--group-size", type=int, default=3)
    p.add_argument("--grp-weight", type=float, default=.5)
    p.add_argument("--target-kl", type=float, default=.025)
    p.add_argument("--train-layout", choices=("mixed","open","rooms","aisles"), default="mixed")
    p.add_argument("--train-family", choices=("mixed","MA-AT","SA-AT","SA-BT"), default="mixed")
    p.add_argument("--train-scale", nargs=4, type=int, metavar=("N_MIN","N_MAX","M_MIN","M_MAX"))
    p.add_argument("--agents", nargs=2, type=int, default=(9, 25), metavar=("MIN", "MAX"))
    p.add_argument("--tasks", nargs=2, type=int, default=(15, 45), metavar=("MIN", "MAX"))
    p.add_argument("--dt", type=float, default=2.)
    p.add_argument("--horizon", type=float, default=120.)
    p.add_argument("--t-cap", type=float, default=400.)
    p.add_argument("--p-disrupt", type=float, default=.45)
    p.add_argument("--rho-sev", type=float, default=.35)
    p.add_argument("--mu-s", type=float, default=1/2.5)
    p.add_argument("--mu-l", type=float, default=1/20.)
    p.add_argument("--delta-min", type=float, default=25.)
    p.add_argument("--comm-latency", type=float, default=1.)
    p.add_argument("--query-loss-coef", type=float, default=.5)
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--pcqa-weight", type=float, default=1.)
    p.add_argument("--query-cost", type=float, default=.01)
    p.add_argument("--dual-lr", type=float, default=0.)
    p.add_argument("--target-budget-fraction", type=float, default=.85)
    p.add_argument("--gamma", type=float, default=.99)
    p.add_argument("--gae-lambda", type=float, default=.95)
    p.add_argument("--clip", type=float, default=.2)
    p.add_argument("--task-entropy", type=float, default=.01)
    p.add_argument("--query-entropy", type=float, default=.02)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--validate-every", type=int, default=20)
    p.add_argument("--validate-initial", action="store_true", help="evaluate the untrained policy on the same 20 seeds")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--layers", type=int, default=2)
    return p


def train(args):
    if not 0 <= args.min_best_step <= args.updates or args.vram_mib < 1:
        raise ValueError("invalid min-best-step or VRAM cap")
    if args.gpu_id is not None:
        if args.gpu_id < 0 or args.device not in ("cpu", "cuda", f"cuda:{args.gpu_id}"):
            raise ValueError("conflicting GPU selection")
        args.device = f"cuda:{args.gpu_id}"
    from contextlib import ExitStack
    with ExitStack() as resources:
        if args.device.startswith("cuda") and not args.no_gpu_lock:
            from .gpu_guard import acquire
            resources.enter_context(acquire(args.device))
        if hasattr(os,"sched_getaffinity") and args.team_gate is None:
            allowed=os.sched_getaffinity(0)
            resources.callback(os.sched_setaffinity,0,allowed)
            os.sched_setaffinity(0,sorted(allowed)[:max(1,min(16,args.num_workers+1))])
        return _train(args)


def _train(args):
    import torch
    from .model import SyncRevPolicy, VARIANTS, variant_env_kwargs
    args.pcqa_weight = VARIANTS[args.variant].get("pcqa_weight",args.pcqa_weight)
    if args.train_scale is not None:
        args.agents, args.tasks = args.train_scale[:2], args.train_scale[2:]
    if (min(args.updates, args.epochs, args.batch_size, args.group_size, args.validate_every, args.num_envs) < 1
            or args.num_envs % args.group_size or not 0 <= args.grp_weight <= 1 or args.target_kl <= 0
            or not 0 <= args.num_workers <= 16 or not 0 <= args.seed < 100000
            or any(not 1 <= lo <= hi for lo, hi in (args.agents, args.tasks))
            or min(args.dt, args.horizon, args.t_cap, args.lr) <= 0 or args.budget < 0
            or min(args.dual_lr, args.query_cost, args.pcqa_weight, args.query_loss_coef) < 0 or not 0 <= args.target_budget_fraction <= 1):
        raise ValueError("invalid training configuration")
    limit_torch_threads()
    torch.manual_seed(args.seed)
    instance_seq, optimizer_seq = np.random.SeedSequence(args.seed).spawn(2)
    instance_rng, rng = np.random.default_rng(instance_seq), np.random.default_rng(optimizer_seq)
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out/name).exists() for name in ("train_log.jsonl", "best_actor.pt", "final_actor.pt",
                                                 "best_actor.npz", "final_actor.npz")):
        raise FileExistsError(f"choose a new output directory: {args.out}")
    flags = {key: False for key, disabled in (("use_edge_bias",args.no_edge_bias), ("use_bidir_attn",args.no_bidir_attn),
            ("use_swiglu",args.no_swiglu), ("use_privileged_critic",args.no_priv_critic)) if disabled}
    model = SyncRevPolicy(args.variant, **flags, d_model=args.d_model, num_heads=args.heads, num_layers=args.layers)
    args.env_kwargs = dict(variant_env_kwargs(args.variant),delta_min=args.delta_min,
                           mu_s=args.mu_s,mu_l=args.mu_l,comm_latency=args.comm_latency)
    args.env_kwargs.update(team_gate=args.team_gate,deadline=model.config.cosy or bool(args.deadline),soft_stay_penalty=args.soft_stay_penalty,aligned_reward=args.reward_type=="aligned",complete_feature=not args.hide_complete)
    if args.open_divisor is not None:
        args.env_kwargs["open_divisor"] = args.open_divisor
    if args.warm_start:
        initialize_cosy(model,args.warm_start,args.mode)
    if args.cosy_init_prior:
        initialize_edge_prior(model)
    args.privileged, args.query_head = model.config.use_privileged_critic, model.config.use_query_head
    workers = Workers(args)
    try:
        if torch.device(args.device).type == "cuda":
            # Leave room for the CUDA context, cuBLAS and driver allocations.
            device = torch.device(args.device)
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            capacity = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., args.vram_mib*2**20/capacity), device)
        model = model.to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=.1*args.lr)
        def validate():
            return evaluate(model,workers,args)
        started = time.monotonic()
        episodes, env_steps, best, cost = 0, 0, -math.inf, args.query_cost
        metric, val_step = None, None
        with (args.out/"train_log.jsonl").open("x") as stream:
            def record(data):
                stream.write(json.dumps(data, allow_nan=False)+"\n")
                stream.flush()
            config = vars(args) | {"out": str(args.out), "torch": str(torch.__version__),
                                   "cpu_threads": torch.get_num_threads(),
                                   "cpu_interop_threads": torch.get_num_interop_threads(),
                                   "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                                   "numpy": np.__version__, "validation_seeds": VALIDATION_SEEDS,
                                   "training_instance_seed_range": [TRAIN_INSTANCE_SEEDS.start, TRAIN_INSTANCE_SEEDS.stop-1]}
            if args.validate_initial:
                initial, rows = validate()
                record(dict(step=0, episodes=0, complete_ready_stay_rate=None, wall_sec=time.monotonic()-started, val_metric=initial,
                            validation=rows, config=config))
                best = initial if args.min_best_step == 0 else -math.inf
                metric, val_step = initial, 0
                if args.min_best_step == 0:
                    save_pair(model, args.out, "best", 0, initial)
            for step in range(1, args.updates+1):
                difficulty = curriculum(step, args.updates,args.p_disrupt,args.rho_sev)
                collect_start = time.monotonic()
                actors, critics, finished, seeds, steps = collect(model, workers, args, difficulty, cost, instance_rng,step)
                env_steps += steps
                collect_sec = time.monotonic()-collect_start
                episodes += len(finished)
                lr = optimizer.param_groups[0]["lr"]
                stats = optimize(model, optimizer, actors, critics, args, rng)
                optimize_sec = time.monotonic()-collect_start-collect_sec
                scheduler.step()
                validation = None
                if step % args.validate_every == 0 or step == args.updates:
                    metric, validation = validate()
                    val_step = step
                    if step >= args.min_best_step and metric > best:
                        best = metric
                        save_pair(model, args.out, "best", step, metric)
                training_mode = ("horizon" if step%2 else "makespan") if args.mode=="mixed" else args.mode
                row = dict(step=step, training_mode=training_mode, episodes=episodes, completed_episodes_this_update=len(finished),
                           wall_sec=time.monotonic()-started, **summarize(finished), **stats,
                           metric_scope="completed_episodes", collect_sec=collect_sec, optimize_sec=optimize_sec,
                           env_steps=env_steps, new_instance_seeds=[[s] for s in seeds],
                           episode_returns=[r["mean_return"] for r in finished],
                           val_metric=metric, val_step=val_step, validation=validation, learning_rate=lr, query_cost=cost,
                           p_disrupt=difficulty[0], rho_sev=difficulty[1])
                if step == 1:
                    row["config"] = config
                if model.device.type == "cuda":
                    row["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved(model.device)/2**20
                record(row)
                if finished:
                    used = np.mean([r["queries_used"] for r in finished])
                    cost = max(0., cost+args.dual_lr*(used/max(1,args.budget)-args.target_budget_fraction))
            save_pair(model, args.out, "final", step, metric)
        return row
    finally:
        workers.close()


if __name__ == "__main__":
    final = train(parser().parse_args())
    print(json.dumps({k: final[k] for k in ("step", "episodes", "wall_sec", "val_metric")}))

