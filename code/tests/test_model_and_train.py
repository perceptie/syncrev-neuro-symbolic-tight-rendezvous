"""Run with python -B code/tests/test_model_and_train.py -v; set SYNCREV_TEST_DEVICE for CUDA."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from syncrev.env import SyncRevEnv
from syncrev.model import SyncRevPolicy, VARIANTS, pack_state, variant_env_kwargs
from syncrev.numpy_policy import NumpySyncRevActor
from syncrev.train import Lane, VALIDATION_SEEDS, curriculum, group_advantages, minibatches, optimize, parser, rollout_encode, shaped_step, train
from syncrev.train import gumbel_noise, sample_training_seeds
from syncrev.baselines import QueryRuleWrapper, VoIGreedyBaseline

DEVICE = os.environ.get("SYNCREV_TEST_DEVICE", "cpu")
torch.set_num_threads(1)


def graph(seed, n=9, m=15, cosy=False,reserve_graph=False):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, 20 if cosy else 18)).astype(np.float32)
    t = rng.normal(size=(m+1, 17)).astype(np.float32)
    a[:, 11], t[:, 0] = 0, 0
    a[seed % n, 11], t[0, 0] = 1, 1
    a[:, :2] *= 60
    a[:, 7] *= 9000
    t[:, 1:3] *= 60
    aa = rng.normal(size=(n, n, 4)).astype(np.float32)
    at = rng.normal(size=(n, m+1, (13+int(reserve_graph)) if cosy else 6)).astype(np.float32)
    at[..., 2] *= 100
    return dict(agent_feats=a, task_feats=t, agent_agent_edge=aa, agent_task_edge=at,
                task_mask=np.r_[True, rng.random(m)>.25], query_mask=np.r_[True, rng.random(n)>.3])


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def test_all_variants_backward_masks_and_actor_isolation(self):
        self.assertIn("ablation_no_pcqa", VARIANTS)
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = SyncRevPolicy(variant, d_model=32, num_heads=4).to(DEVICE)
                env = SyncRevEnv(9, 15, **variant_env_kwargs(variant))
                obs = graph(15,cosy=model.config.cosy,reserve_graph=model.config.reserve_graph)
                state = env.get_privileged_state()
                t, q, v = model(obs, state)
                self.assertEqual(v.shape, (1,))
                for distribution, key in ((t, "task_mask"), (q, "query_mask")):
                    probs = distribution.probs[0].detach().cpu().numpy()
                    self.assertTrue((probs[~obs[key]] == 0).all())
                    self.assertAlmostEqual(float(probs.sum()), 1., places=6)
                if not model.config.use_query_head:
                    self.assertEqual(q.probs[0, 0].item(), 1.)
                loss = -t.log_prob(t.sample())-q.log_prob(q.sample())+v.square()
                loss.sum().backward()
                for p in model.parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(model.actor.task_key.weight.grad.abs().sum().item(), 0.)
                self.assertTrue(any(p.grad is not None and p.grad.abs().any() for p in model.critic.parameters()))
                if model.config.use_query_head:
                    self.assertGreater(model.actor.query_key.weight.grad.abs().sum().item(), 0.)
                if not model.config.use_edge_bias:
                    # Commitment and peer beliefs still feed the dedicated action heads.
                    at = obs["agent_task_edge"].copy()
                    at[..., :3] *= -1
                    other = dict(obs, agent_task_edge=at)
                    for x, y in zip(model.actor_logits(obs), model.actor_logits(other)):
                        torch.testing.assert_close(x, y, rtol=0, atol=0)
                changed = dict(state, remaining_travel=99+state["remaining_travel"])
                t2, q2, v2 = model(obs, changed)
                torch.testing.assert_close(t.logits, t2.logits)
                torch.testing.assert_close(q.logits, q2.logits)
                if model.config.use_privileged_critic:
                    self.assertGreater((v-v2).abs().item(), 1e-8)
                else:
                    torch.testing.assert_close(v, v2)

    def test_permutation_equivariance_both_heads_and_critic(self):
        model = SyncRevPolicy().to(DEVICE).eval()
        o = graph(22)
        rng = np.random.default_rng(33)
        a, t = rng.permutation(9), np.r_[0, 1+rng.permutation(15)]
        q = np.r_[0, 1+a]
        permuted = dict(agent_feats=o["agent_feats"][a], task_feats=o["task_feats"][t],
                        agent_agent_edge=o["agent_agent_edge"][a][:, a], agent_task_edge=o["agent_task_edge"][a][:, t],
                        task_mask=o["task_mask"][t], query_mask=o["query_mask"][q])
        with torch.inference_mode():
            old, new = model.actor_logits(o), model.actor_logits(permuted)
            for i, perm in enumerate((t, q)):
                np.testing.assert_allclose(old[i].cpu().numpy()[:, perm], new[i].cpu().numpy(), atol=1e-5)
            packed = pack_state(SyncRevEnv(9, 15).get_privileged_state(), 8)
            changed = (packed[0][a], packed[1][t[1:]-1], packed[2])
            torch.testing.assert_close(model.state_values([packed]), model.state_values([changed]), atol=1e-5, rtol=1e-5)

    def test_numpy_parity_random_real_and_exports(self):
        max_diff = 0.
        with tempfile.TemporaryDirectory() as tmp:
            for variant in VARIANTS:
                model = SyncRevPolicy(variant).to(DEVICE).eval()
                file = Path(tmp)/"actor.npz"
                model.export_numpy_weights(file)
                actor = NumpySyncRevActor(file)
                def local_graph(*args,**kwargs):
                    return graph(*args,**kwargs,cosy=model.config.cosy,reserve_graph=model.config.reserve_graph)
                observations = [local_graph(15), local_graph(53,n=4,m=0), [local_graph(32),local_graph(46)]]
                env = SyncRevEnv(9, 15, mode="horizon", seed=42, **variant_env_kwargs(variant))
                for _ in range(12):
                    env.step(None)
                confirmed=local_graph(6)
                confirmed["agent_feats"][1,[5,10]] = 1.
                confirmed["agent_task_edge"][[1,6],2,3] = 1.
                observations.extend([confirmed,env.get_agent_obs(2), env.get_agent_obs(5)])
                for o in observations:
                    with torch.inference_mode():
                        expected = model.actor_logits(o)
                    for x, y in zip(expected, actor.actor_logits(o)):
                        self.assertEqual(tuple(x.shape), y.shape)
                        diff = float(np.abs(x.cpu().numpy()-y).max())
                        self.assertLess(diff, 1e-5)
                        max_diff = max(diff, max_diff)
                mixed = [observations[0], observations[1], observations[-1]]
                with torch.inference_mode():
                    padded = rollout_encode(model,mixed)[:2]
                    for index, obs in enumerate(mixed):
                        for scores, single, numpy in zip(padded, model.actor_logits(obs), actor.actor_logits(obs)):
                            logit = scores[index,:single.size(1)].cpu().numpy()
                            for ref in (single[0].cpu().numpy(), numpy[0]):
                                diff = float(np.abs(logit-ref).max())
                                self.assertLess(diff, 1e-5)
                                max_diff = max(max_diff,diff)
                for x, y in zip(model.act_env(env), actor.act_env(env)):
                    np.testing.assert_array_equal(x, y)
            code = ("import sys;sys.path.insert(0,sys.argv[1]);from syncrev.numpy_policy import NumpySyncRevActor;"
                    "NumpySyncRevActor(sys.argv[2]);assert 'torch' not in sys.modules")
            subprocess.run([sys.executable, "-B", "-c", code, str(CODE), str(file)], check=True)
        print(f"parity_max_abs={max_diff:.9g} device={DEVICE}", flush=True)

    def test_sequential_numpy_torch_ragged_protocol_and_no_critic(self):
        model = SyncRevPolicy(d_model=16,num_heads=2,num_layers=1).eval().to(DEVICE)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"actor.npz"
            model.export_numpy_weights(path)
            numpy_actor=NumpySyncRevActor(path)
            def fleet():
                return [SyncRevEnv(n,m,mode="horizon",horizon=12.,dt=2.,seed=n) for n,m in ((3,5),(6,7))]
            a,b=fleet(),fleet()
            with patch.object(SyncRevEnv,"get_privileged_state",side_effect=AssertionError("test-time leak")):
                while not a[0].done:
                    x=model.act_envs_sequential(a)
                    y=numpy_actor.act_envs_sequential(b)
                    self.assertEqual(x,y)
                    for left,right in zip(a,b):
                        np.testing.assert_array_equal(left.commitment,right.commitment)

    def test_active_subset_and_large_graph(self):
        model = SyncRevPolicy().to(DEVICE).eval()
        env = SyncRevEnv(150, 500, size=60, seed=37)
        with patch.object(env, "decision_agents", return_value=[13, 89]), patch.object(
                env, "get_agent_obs", wraps=env.get_agent_obs) as read:
            tasks, queries = model.act_env(env)
            self.assertEqual([c.args[0] for c in read.call_args_list], [13, 89])
        self.assertEqual(tasks.shape, (150,))
        for i in range(150):
            if i in (13, 89):
                o = env.get_agent_obs(i)
                self.assertTrue(o["task_mask"][tasks[i]] and o["query_mask"][queries[i]])
            else:
                self.assertEqual((tasks[i], queries[i]), (0, 0))


class TrainingTests(unittest.TestCase):
    def test_training_seed_population(self):
        draws = sample_training_seeds(np.random.default_rng(11), 99000)
        np.testing.assert_array_equal(np.sort(draws), np.arange(1000, 100000))

    def test_zero_exponential_draw_preserves_action_mask(self):
        logits = torch.tensor([[-1e9, 0.]], dtype=torch.float32, device=DEVICE)
        with patch.object(torch.Tensor, "exponential_", lambda tensor: tensor.zero_()):
            perturbed = logits + gumbel_noise(logits)
        self.assertTrue(torch.isfinite(perturbed).all().item())
        self.assertEqual(perturbed.argmax(-1).item(), 1)

    def test_new_completion_waste_and_terminal_reward_scale(self):
        args = parser().parse_args(["--out","unused"])
        for mode, m in (("horizon",2),("makespan",1)):
            instance = dict(depots=[[2,2]],tasks=[[2,2]]*m,skills=[[1,1,0,0,0]],
                            requirements=[[1,0,0,0,0]]*m,durations=[.5]*m,weights=[3]*m)
            if mode == "horizon":
                instance["releases"] = [0,2]
            env = SyncRevEnv(1,m,mode=mode,dt=1.,horizon=1.,p_disrupt=0.,instance=instance)
            reward,done,info = shaped_step(env,[1],[0],.03,args)
            self.assertTrue(done)
            self.assertEqual(info["completed_tasks"],1)
            expected = 2.*3.-.02+3./2 if mode=="horizon" else -.5/20.+.5-.04-.5/20.+5.
            self.assertAlmostEqual(reward,expected)
            from syncrev.train import reward_snapshot
            env.reset(0)
            lane=Lane(args,0)
            lane.begin((0.,.35),.03,[])
            lane.env,lane.total,lane.credits=env,0.,{}
            lane.snapshot=reward_snapshot(env)
            for i in env.begin_epoch():
                env.apply_single_agent(i,1,0)
            actual,done,row,_=lane.finish()
            self.assertTrue(done)
            self.assertAlmostEqual(actual,expected)
            self.assertAlmostEqual(row["mean_return"],expected)

    def test_ragged_rollout_batch_matches_unpadded_actor(self):
        for variant in VARIANTS:
            obs = [graph(k,n,m,cosy=variant in ("cosy","vsr"),reserve_graph=variant=="vsr") for k,n,m in ((11,3,0),(12,9,15),(14,7,4))]
            model = SyncRevPolicy(variant,d_model=16,num_heads=2,num_layers=1).eval().to(DEVICE)
            with torch.inference_mode():
                t,q,c = rollout_encode(model,obs)
                for i,o in enumerate(obs):
                    rt,rq,rc = model.encode(o)
                    nt,nq = rt.size(1),rq.size(1)
                    torch.testing.assert_close(t[i,:nt],rt[0],atol=1e-5,rtol=1e-5)
                    torch.testing.assert_close(q[i,:nq],rq[0],atol=1e-5,rtol=1e-5)
                    torch.testing.assert_close(c[i],rc[0],atol=1e-5,rtol=1e-5)
                    self.assertTrue((t[i,nt:]==-1e9).all() and (q[i,nq:]==-1e9).all())

    def test_padded_batches_and_group_advantages(self):
        samples = list(range(25))
        batches = list(minibatches(samples, 8, np.random.default_rng(1)))
        self.assertEqual([len(b) for b in batches], [8,8,8,1])
        self.assertEqual(sorted(x for b in batches for x in b), samples)
        scores = group_advantages([1.,2.,3.,7.,7.,7.],3)
        np.testing.assert_allclose(scores, [-np.sqrt(1.5),0,np.sqrt(1.5),0,0,0], atol=1e-12)
        states = [pack_state(SyncRevEnv(n,m).get_privileged_state(), 8) for n,m in ((3,4),(7,3),(5,7))]
        model = SyncRevPolicy(d_model=16,num_heads=2,num_layers=1).to(DEVICE)
        with torch.no_grad():
            torch.testing.assert_close(model.state_values(states),torch.cat([model.state_values([s]) for s in states]),
                                       atol=1e-6,rtol=0)

    def test_query_credit_only_on_eligible_steps(self):
        model = SyncRevPolicy(d_model=16, num_heads=2, num_layers=1).to(DEVICE)
        args = parser().parse_args(["--out", "unused", "--epochs", "1"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        o = graph(5)
        critic = [(pack_state(SyncRevEnv(9, 15).get_privileged_state(), 8), 1.)]
        rng = np.random.default_rng(22)
        for active in (False, True):
            o["query_mask"][1:] = active
            with torch.no_grad():
                t, q = (torch.distributions.Categorical(logits=x) for x in model.actor_logits(o))
                rows = []
                for k in range(4):
                    query = k if active else 0
                    rows.append((o,0,query,active,float(t.logits[0,0]),float(q.logits[0,query]),
                                 float(k if active else 0),float(k),0.))
                before = model.actor.query_key.weight.clone()
            stats = optimize(model, optimizer, rows, critic, args, rng)
            self.assertEqual(stats["eligible_query_samples"], 4*int(active))
            self.assertEqual(torch.equal(before, model.actor.query_key.weight), not active)

    def test_pcqa_delay_relevance_and_separate_head_gradients(self):
        from syncrev.train import pcqa_at_issue, policy_loss_sum
        data=dict(depots=[[2,2],[8,8],[6,6]],tasks=[[8.4,8.],[2.,4.]],
                  skills=[[1,0,0,0,0],[0,1,0,0,0],[0,1,0,0,0]],
                  requirements=[[1,1,0,0,0],[1,0,0,0,0]],durations=[1.,1.])
        env=SyncRevEnv(3,2,instance=data,p_disrupt=1.,view_radius=.1)
        env.step([0,1,0])
        env.arrival[1],env.regime[1]=env.t+30.,1
        o=env.get_agent_obs(0)
        self.assertTrue(o["query_mask"][2])
        self.assertEqual(pcqa_at_issue(env,o,2),1.5)
        self.assertEqual(pcqa_at_issue(env,o,0),-.35)
        env.arrival[1]=env.t+.2
        self.assertEqual(pcqa_at_issue(env,o,2),-.65)
        self.assertEqual(pcqa_at_issue(env,o,0),.15)
        for regime in (0,1):
            env.regime[1] = regime
            env.arrival[1] = env.t+3.99
            self.assertEqual(pcqa_at_issue(env,o,2),-.65)
            env.arrival[1] = env.t+4.
            self.assertNotEqual(pcqa_at_issue(env,o,2),-.65)
        env.arrival[1] = env.t+15.
        self.assertNotEqual(pcqa_at_issue(env,o,2),1.5)
        env.arrival[1] = env.t+15.01
        self.assertEqual(pcqa_at_issue(env,o,2),1.5)
        model=SyncRevPolicy(d_model=16,num_heads=2,num_layers=1).to(DEVICE)
        args=parser().parse_args(["--out","unused"])
        args.task_entropy=args.query_entropy=0.
        with torch.no_grad():
            t,q=(torch.distributions.Categorical(logits=x) for x in model.actor_logits(o))
            ta=int(t.logits.argmax())
            record=(o,ta,2,True,t.logits[0,ta].item(),q.logits[0,2].item(),1.,0.,0.)
        loss,_=policy_loss_sum(model,[record],args,0.,1.,1,1,0.,1.)
        loss.backward()
        self.assertEqual(model.actor.task_key.weight.grad.abs().sum().item(),0.)
        self.assertGreater(model.actor.query_key.weight.grad.abs().sum().item(),0.)
        self.assertEqual(VARIANTS["ablation_no_pcqa"]["pcqa_weight"],0.)

    def test_delayed_rescue_bonus_returns_to_original_requester(self):
        from syncrev.train import pcqa_at_issue
        data=dict(depots=[[2,2],[2.4,2],[2,2],[10,10]],tasks=[[2,2],[10,4]],
                  skills=[[1,0,0,0,0],[0,1,0,0,0],[0,1,0,0,0],[0,0,1,0,0]],
                  requirements=[[1,1,0,0,0],[0,1,1,0,0]],durations=[1.,1.],releases=[0.,0.])
        env=SyncRevEnv(4,2,mode="horizon",horizon=3.,dt=1.,instance=data,view_radius=.1,
                       p_disrupt=.45,query_budget=1,comm_latency=1.,recovery_after=100.)
        class Noise:
            def __init__(self):
                self.draws=iter([.99,0.,0.])
            def random(self):
                return next(self.draws,.99)
            def exponential(self,scale):
                return 35.
        env.rng=Noise()
        env.step([1,1,0,0])
        issue=(env.t,3)
        base=pcqa_at_issue(env,env.get_agent_obs(3),2)
        self.assertEqual(base,1.5)
        env.request_queries([0,0,0,2])
        env._advance(2.)
        env._sense_epoch()
        args=parser().parse_args(["--out","unused"])
        args.query_head=True
        lane=Lane(args,0)
        lane.env,lane.validation,lane.total=env,False,0.
        from syncrev.train import reward_snapshot
        lane.snapshot,lane.cost=reward_snapshot(env),0.01
        lane.credits={issue:(base,1)}
        lane.order=iter(env.begin_epoch())
        # Substitute 2 can rescue immediately and is first among idle actors.
        i=next(lane.order)
        self.assertEqual(i,2)
        lane.i,lane.obs,lane.keys=i,env.get_agent_obs(i),[1]
        with env.without_reply(i,1):
            self.assertTrue(env.get_agent_obs(i)["task_mask"][2])
        next_turn=lane.act(1,0,[2])
        while next_turn:
            i,obs,alts,_=next_turn
            ta=int(np.flatnonzero(obs["task_mask"])[0])
            next_turn=lane.act(ta,0,[ta]*len(alts))
        _,done,_,credit=lane.finish()
        self.assertTrue(done)
        self.assertEqual(env.reply_audit[1]["flips"][0]["agent"],2)
        self.assertEqual(env.reply_audit[1]["flips"][0]["fixed_crew_seconds_saved"],1.)
        self.assertAlmostEqual(credit[issue],1.6)

    def test_curriculum_and_terminal_rewards(self):
        self.assertEqual(curriculum(1, 100), (.10, .2))
        np.testing.assert_allclose(curriculum(25, 100), (.45, .35))
        np.testing.assert_allclose(curriculum(100, 100), (.45, .35))
        args = parser().parse_args(["--out", "unused"])
        args.privileged, args.query_head, args.env_kwargs = True, True, {}
        lane = Lane(args, 0)
        lane.begin((.1,.2), .05, [17])
        lane.packet()
        first = lane.env
        lane.begin((.45,.4), .05, [17])
        lane.packet()
        np.testing.assert_array_equal(first.tasks,lane.env.tasks)
        self.assertIsNot(first,lane.env)
        self.assertEqual((lane.env.p_disrupt,lane.env.rho_sev),(.45,.4))
        for mode in ("horizon", "makespan"):
            env = SyncRevEnv(3, 2, mode=mode, dt=1., t_cap=1., horizon=1.)
            reward, done, info = shaped_step(env, [0]*3, [0]*3, .05, args)
            self.assertTrue(done)
            self.assertEqual(reward, -.1 if mode=="makespan" else 0.)
            self.assertEqual(info["queries_used"], 0)

    def test_mini_training_step(self):
        for variant in ("syncrev", "ablation_no_priv_critic", "ablation_no_pcqa"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                args = parser().parse_args(["--out", tmp, "--device", DEVICE, "--seed", "33",
                    "--variant", variant, "--updates", "2", "--epochs", "1", "--num-workers", "0",
                    "--num-envs", "3", "--batch-size", "16", "--mode", "horizon", "--dt", "2",
                    "--horizon", "4", "--agents", "3", "4", "--tasks", "3", "4",
                    "--d-model", "16", "--heads", "2", "--layers", "1"])
                if variant == "syncrev":
                    args.num_workers, args.num_envs = 2, 3
                final = train(args)
                self.assertEqual(final["episodes"], 2 * args.num_envs)
                self.assertEqual(final["env_steps"], 4 * args.num_envs)
                self.assertTrue(np.isfinite(final["value_loss"]))
                log = [json.loads(line) for line in (Path(tmp)/"train_log.jsonl").read_text().splitlines()]
                self.assertEqual([r["step"] for r in log], [1, 2])
                self.assertEqual(log[0]["config"]["pcqa_weight"],0. if variant=="ablation_no_pcqa" else 1.)
                self.assertTrue(all(len(set(s[0] for s in r["new_instance_seeds"])) == 1 for r in log))
                self.assertEqual((log[0]["config"]["cpu_threads"], log[0]["config"]["cpu_interop_threads"]), (1, 1))
                self.assertLessEqual(parser().get_default("num_workers"), 3)
                self.assertEqual(tuple(r["seed"] for r in log[-1]["validation"]), VALIDATION_SEEDS)
                self.assertTrue(all(1000 <= s < 100000 for row in log for part in row["new_instance_seeds"] for s in part))
                learned = SyncRevPolicy.load_checkpoint(Path(tmp)/"final_actor.pt", device=DEVICE)
                instance = dict(depots=[[2,2],[8.4,2],[2,8.4]],tasks=[[8,2],[2,8]],
                                skills=np.eye(5,dtype=int)[:3],requirements=[[1,1,0,0,0],[1,0,1,0,0]],
                                durations=[2.,2.],speeds=[1.,1.,1.])
                env = SyncRevEnv(3,2,instance=instance,p_disrupt=1.,query_budget=3,dt=1.,
                                 view_radius=.5,seed=113)
                env.step([0,1,2])
                env.step([0,0,0])
                self.assertTrue(env.get_agent_obs(0)["query_mask"][1:].any())
                for policy in (learned, VoIGreedyBaseline()):
                    native = getattr(policy, "act_env", policy)(env)[0]
                    for mode in QueryRuleWrapper.MODES:
                        t,q = QueryRuleWrapper(policy,mode,interval=2.,tau_th=.1)(env)
                        np.testing.assert_array_equal(t,native)
                        self.assertEqual(q[0] == 0, mode == "never")
                        for i,token in enumerate(q):
                            self.assertTrue(env.get_agent_obs(i)["query_mask"][token])
                torch.manual_seed(args.seed)
                initial = SyncRevPolicy(variant, d_model=16, num_heads=2, num_layers=1).to(DEVICE)
                self.assertGreater((learned.actor.task_key.weight-initial.actor.task_key.weight).abs().sum().item(), 0.)
                self.assertTrue((Path(tmp)/"best_actor.pt").is_file())
                for name in ("best", "final"):
                    NumpySyncRevActor(Path(tmp)/(name+"_actor.npz"))


if __name__ == "__main__":
    unittest.main()

