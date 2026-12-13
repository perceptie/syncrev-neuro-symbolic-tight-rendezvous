"""Run directly with either research interpreter; unittest needs no pytest install."""
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from syncrev import SyncRevEnv, AGENT_FEATURES
from syncrev.baselines import (OracleMILPBaseline, PCFAScreenBaseline, QueryRuleWrapper,
                               SyncGreedyBaseline, VoIGreedyBaseline)
from syncrev.pybullet_eval import ASSEMBLY, GATES, PhysicsEnv, _seeds, main, mission_instance


def fixed(**params):
    # Robot 0 can complete either waiting coalition. Robots 1 and 2 have unique
    # complementary skills, nearly symmetric overdue intentions, and are remote.
    data = dict(depots=[[2,2],[8.4,2],[2,8.4]],tasks=[[8,2],[2,8]],
                skills=np.eye(5,dtype=int)[:3],requirements=[[1,1,0,0,0],[1,0,1,0,0]],
                durations=[2.,2.],speeds=[1.,1.,1.])
    return SyncRevEnv(3,2,instance=data,p_disrupt=1.,query_budget=3,view_radius=.5,
                      trace=True,seed=113,**({"dt":1.}|params))


def overdue():
    env = fixed(comm_latency=1.)
    env.step(np.array([0,1,2]),np.zeros(3,int))
    env.step(np.zeros(3,int),np.zeros(3,int))
    return env


def digest(env):
    h = hashlib.sha256()
    for key in ("depots","speeds","skills","tasks","requirements","durations","releases","weights"):
        h.update(getattr(env,key).tobytes())
    return h.hexdigest()


class Baselines(unittest.TestCase):
    def test_matched_closed_loops(self):
        policies = [SyncGreedyBaseline(),PCFAScreenBaseline(),VoIGreedyBaseline(),
                    OracleMILPBaseline(time_limit_s=.12,rolling_time_limit_s=.08)]
        policies += [QueryRuleWrapper(VoIGreedyBaseline(), rule) for rule in QueryRuleWrapper.MODES]
        instance, crn = None, {}
        optimizations = []
        for policy in policies:
            name = getattr(policy,"mode",type(policy).__name__)
            with self.subTest(policy=name):
                env = SyncRevEnv(5,5,seed=176,mode="horizon",horizon=24.,dt=1.,query_budget=3,
                                 comm_latency=1.,p_disrupt=.8,trace=True)
                if instance is None:
                    instance = digest(env)
                self.assertEqual(instance,digest(env))
                # One identical legal prefix, then each policy runs its own closed loop.
                prefix = np.zeros(env.n_agents,int)
                i = next(i for i in range(env.n_agents) if env.get_agent_obs(i)["task_mask"][1:].any())
                prefix[i] = np.flatnonzero(env.get_agent_obs(i)["task_mask"][1:])[0]+1
                env.step(prefix,np.zeros_like(prefix))
                budget = env.budget
                while not env.done:
                    tasks, queries = policy(env)
                    self.assertEqual((env.n_agents,), tasks.shape)
                    self.assertEqual((env.n_agents,), queries.shape)
                    self.assertLessEqual(np.count_nonzero(queries),env.budget)
                    for robot,(t,q) in enumerate(zip(tasks,queries)):
                        obs = env.get_agent_obs(robot)
                        mask = obs["task_mask"]
                        self.assertIn(t, range(len(mask)))
                        if t == 0 and not mask[0]:
                            # Frozen auctions may decline an award. The raw executor
                            # retains that idle robot unless recovery forces a transfer.
                            self.assertIsInstance(policy, (PCFAScreenBaseline, OracleMILPBaseline))
                            self.assertEqual(env.status[robot], "idle")
                            self.assertTrue(mask[1:].any())
                            if isinstance(policy, OracleMILPBaseline):
                                if policy.last_solver["solver_fallback"]:
                                    self.assertEqual(PCFAScreenBaseline()(env)[0][robot], 0)
                                else:
                                    eligible_ids = env.task_ids[mask[1:]]
                                    self.assertNotIn(policy.plan.get(robot), eligible_ids.tolist())
                            if env.focus < 0:
                                from copy import deepcopy
                                branch = deepcopy(env)
                                branch._dispatch(tasks, queries)
                                self.assertEqual(branch.commitment[robot], -1)
                        else:
                            self.assertTrue(mask[t])
                        self.assertTrue(obs["query_mask"][q])
                        if name == "SyncGreedyBaseline" and env.commitment[robot]>=0:
                            self.assertEqual(t,0)
                    env.step(tasks,queries)
                    self.assertLessEqual(env.budget,budget)
                    self.assertGreaterEqual(env.budget,0)
                    budget = env.budget
                self.assertEqual(len(policy.timings),23)
                self.assertTrue(all(x["decision_time"]>=0 for x in policy.timings))
                # Entity/leg delays agree across branching policies, even when
                # the target differs and hence the nominal travel time changes.
                legs, sent, channels = {}, {}, {}
                for ev in env.events:
                    if ev["kind"] == "commit":
                        agent = ev["agent"]
                        legs[agent] = 1+legs.get(agent,0)
                        # Environment leg IDs also advance on completion. The trace
                        # does not store these IDs; replay CRN from its real lifecycle.
                        key = (agent,legs[agent])
                        value = (ev["regime"],round(ev["eta"]-ev["nominal"],9))
                        self.assertEqual(crn.setdefault(key,value),value)
                    elif ev["kind"] == "complete":
                        # Determine which robots were reserved at this instant,
                        # including late members that never executed service.
                        for agent in list(channels):
                            if channels[agent] == ev["task"]:
                                legs[agent] += 1
                                channels.pop(agent)
                    if ev["kind"] == "commit":
                        channels[ev["agent"]] = ev["task"]
                    if ev["kind"] == "query":
                        sent[ev["agent"],ev["peer"]] = ev["time"]
                    if ev["kind"] == "reply":
                        self.assertAlmostEqual(ev["time"]-sent[ev["agent"],ev["peer"]],env.comm_latency)
                self.assertEqual(env.query_budget-env.budget,sum(e["kind"]=="query" for e in env.events))
                if isinstance(policy,OracleMILPBaseline):
                    optimizations = [r for r in policy.timings if r["replanned"]]
                policy.reset()
                self.assertFalse(policy.timings)
        print("matched instance",instance,"entity-leg keys",len(crn),"rolling CBC",
              json.dumps(dict(statuses=Counter(r["solver_status"] for r in optimizations),
                              timeouts=sum(r["timed_out"] for r in optimizations),
                              fallback=sum(r["solver_fallback"] for r in optimizations),
                              solve_s=[r["solver_time"] for r in optimizations if r["solver_time"]])),flush=True)

    def test_common_sequential_epoch_for_all_comparators(self):
        rules=[QueryRuleWrapper(VoIGreedyBaseline(),r) for r in (*QueryRuleWrapper.MODES,"native","oracle")]
        for policy in [SyncGreedyBaseline(),PCFAScreenBaseline(),VoIGreedyBaseline(),
                       OracleMILPBaseline(time_limit_s=.05,rolling_time_limit_s=.05),*rules]:
            env=SyncRevEnv(4,5,mode="horizon",horizon=10.,dt=2.,seed=19)
            info=env.rollout_sequential(policy)
            self.assertEqual(env.t,10.)
            self.assertLessEqual(info["queries_used"],env.query_budget)
            self.assertLessEqual(info["decision_flips"],info["queries_used"])

    def test_analytic_voi_and_budget_pacing(self):
        env = overdue()
        obs = env.get_agent_obs(0)
        values = obs["agent_feats"][:,AGENT_FEATURES.index("voi")]
        peers = np.flatnonzero(obs["query_mask"][1:])
        best = int(peers[np.argmax(values[peers])])
        self.assertGreater(values[best],0.)
        self.assertEqual(VoIGreedyBaseline()(env)[1][0],best+1)
        self.assertEqual(VoIGreedyBaseline(tau_voi=float(values[best]))(env)[1][0],0)
        env.mode, env.horizon = "horizon",120.
        env.budget = 2
        self.assertFalse(VoIGreedyBaseline()(env)[1].any())
        env.budget = 0
        for mode in QueryRuleWrapper.MODES:
            self.assertFalse(QueryRuleWrapper(VoIGreedyBaseline(),mode)(env)[1].any())

    def test_query_head_isolation_and_certificates(self):
        env = overdue()
        original = VoIGreedyBaseline()
        expected = original(env)[0]
        queries = {}
        for mode in QueryRuleWrapper.MODES:
            class Actor:
                def reset(self):
                    raise AssertionError("attaching a query rule reset the running task policy")

                def act_env(self, real_env):
                    self.called = real_env
                    return expected.copy(),np.zeros_like(expected)
            actor = Actor()
            task, q = QueryRuleWrapper(actor,mode,interval=2.,tau_th=.1)(env)
            self.assertIs(actor.called,env)
            np.testing.assert_array_equal(task,expected)
            queries[mode] = q[0]
        self.assertEqual(QueryRuleWrapper(Actor(),"never").decide_agent(env,0),(expected[0],0))
        self.assertEqual(queries["never"],0)
        for mode in ("periodic","threshold","best_voi","acdmta_cert"):
            self.assertIn(queries[mode],(2,3),mode)
        self.assertEqual(QueryRuleWrapper(original,"periodic",interval=5.)(env)[1][0],0)
        self.assertEqual(QueryRuleWrapper(original,"threshold",tau_th=10.)(env)[1][0],0)
        env.weights[0] = 1000.  # Disjoint R0/R1 intervals certify the allocation.
        self.assertEqual(QueryRuleWrapper(original,"acdmta_cert")(env)[1][0],0)

    def test_bilateral_switch_accounts_for_donor(self):
        env = fixed(use_hgcm_hysteresis=False)
        env.step(np.array([1,1,2]),np.zeros(3,int))
        self.assertTrue(env.get_agent_obs(0)["task_mask"][2])
        env.weights[:] = [1,100.]
        self.assertEqual(VoIGreedyBaseline()(env)[0][0],2)
        self.assertEqual(VoIGreedyBaseline(revision_margin=1e6)(env)[0][0],0)
        env.weights[0] = 1e4
        self.assertEqual(VoIGreedyBaseline()(env)[0][0],0)

    def test_pcfa_horizon_screen_and_complete_skill_teams(self):
        env = fixed(mode="horizon",horizon=1.)
        self.assertFalse(PCFAScreenBaseline()(env)[0].any())
        env = fixed()
        tasks,_ = PCFAScreenBaseline()(env)
        self.assertTrue(tasks.any())
        for slot in set(tasks)-{0}:
            self.assertTrue(np.all(env.skills[tasks==slot].sum(axis=0) >= env.requirements[slot-1]))

    def test_oracle_backend_failure_retains_legal_actions(self):
        policy = OracleMILPBaseline(time_limit_s=.1)
        env = overdue()
        with patch.object(policy,"_solve",side_effect=RuntimeError("CBC unavailable")):
            t,q = policy(env)
        self.assertTrue(policy.last_timing["solver_fallback"])
        self.assertIn("CBC unavailable",policy.last_timing["solver_status"])
        np.testing.assert_array_equal(t[env.commitment>=0],0)
        self.assertFalse(q.any())

    @unittest.skipUnless(importlib.util.find_spec("pulp"),"PuLP/CBC is in the optimization interpreter")
    def test_exact_cbc_static_route_and_timeout(self):
        import pulp
        self.assertTrue(pulp.PULP_CBC_CMD(msg=False).available())
        data = dict(depots=[[.8,.8],[.8,2.4]],tasks=[[2.4,2.4],[4.,2.4]],
                    skills=np.eye(5,dtype=int)[:2],requirements=[[1,1,0,0,0]]*2,durations=[2.,3.])
        env = SyncRevEnv(2,2,instance=data,p_disrupt=0.)
        optimum = min(max(env.world.distance(x,env.tasks[a]) for x in env.depots)
                      + env.durations.sum() + env.world.distance(env.tasks[a],env.tasks[b])
                      + max(env.world.distance(env.tasks[b],x) for x in env.depots)
                      for a,b in itertools.permutations(range(2)))
        policy = OracleMILPBaseline(time_limit_s=3.)
        t,_ = policy(env)
        self.assertTrue(np.all(t==t[0]) and t[0]>0)
        self.assertAlmostEqual(policy.last_timing["makespan_plan"],optimum,places=5)
        self.assertFalse(policy.last_timing["timed_out"])
        self.assertFalse(policy.last_timing["solver_fallback"])
        print("enumerated static optimum",optimum,"CBC",json.dumps(policy.last_timing),flush=True)
        hard = SyncRevEnv(8,9,seed=129,p_disrupt=.9)
        capped = OracleMILPBaseline(time_limit_s=.001)
        t,q = capped(hard)
        self.assertTrue(capped.last_timing["timed_out"])
        for i in range(hard.n_agents):
            mask = hard.get_agent_obs(i)["task_mask"]
            self.assertIn(t[i], range(len(mask)))
            if t[i] == 0 and not mask[0]:
                self.assertEqual(hard.status[i], "idle")
                self.assertTrue(mask[1:].any())
                if capped.last_solver["solver_fallback"]:
                    # No validated incumbent: the fallback auction gave this robot no job.
                    self.assertEqual(PCFAScreenBaseline()(hard)[0][i], 0)
                else:
                    # CBC may return an integer incumbent despite timing out.
                    self.assertNotIn(capped.plan.get(i), hard.task_ids[mask[1:]].tolist())
            else:
                self.assertTrue(mask[t[i]])
        print("capped CBC",json.dumps(capped.last_timing),flush=True)


class MissionDesign(unittest.TestCase):
    def test_fixtures_and_seed_split(self):
        seeds = _seeds("301..320")
        self.assertEqual(len(seeds),20)
        self.assertEqual(len(seeds[1::2]),10)
        for layout in GATES:
            a,h = mission_instance(771,layout,10,16,120)
            b,g = mission_instance(771,layout,10,16,120)
            for k in a:
                np.testing.assert_array_equal(a[k],b[k])
            self.assertEqual(h,g)
            self.assertTrue(np.all((a["durations"]>=2.5) & (a["durations"]<=5.)))
            self.assertTrue(np.all(a["requirements"].sum(axis=1)>=2))
            self.assertEqual(np.count_nonzero(a["releases"]==0),5)
            self.assertGreater(a["releases"].max(),0)


@unittest.skipUnless(importlib.util.find_spec("pybullet"),"PyBullet is in navigation_python311")
class Physics(unittest.TestCase):
    def test_reset_replay_and_graph_privacy(self):
        env = PhysicsEnv(seed=112,layout="rooms",horizon=12)
        try:
            self.assertIs(type(env).get_agent_obs,SyncRevEnv.get_agent_obs)
            policy = SyncGreedyBaseline()
            for _ in range(4):
                env.step(*policy(env))
            first = env.xyz.copy()
            env.reset(112)
            policy.reset()
            for _ in range(4):
                env.step(*policy(env))
            np.testing.assert_array_equal(first,env.xyz)
            obs = env.get_agent_obs(0)
            remote = int(np.flatnonzero(obs["agent_feats"][:,AGENT_FEATURES.index("seen")]==0)[0])
            before = env.position[remote].copy()
            candidates = [x for x in env.depots if math.dist(x,env.position[0])>env.view_radius+.5
                          and math.dist(x,before)>.8]
            env.position[remote] = candidates[0]
            env.regime[remote] = 1
            env.arrival[remote] += 100.
            env._graph_geometry = None
            other = env.get_agent_obs(0)
            for key in obs:
                np.testing.assert_array_equal(obs[key],other[key],key)
        finally:
            env.close()

    def test_two_full_missions_cli_and_logs(self):
        # Use validation seeds outside the threshold-tuning subset; locked E5
        # seeds 301..320 remain available for the separately run paired study.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(os.environ.get("SYNCREV_SMOKE_OUT",tmp))
            argv = ["pybullet_eval","--seeds","100021..100022","--layouts","rooms,aisles",
                    "--policy","voi","--out",str(out)]
            with patch.object(sys,"argv",argv):
                main()
            for seed,layout in ((100021,"rooms"),(100022,"aisles")):
                data = json.loads((out/f"voi_{layout}_{seed}.json").read_text())
                cfg,metrics,events = data["config"],data["metrics"],data["events"]
                expected_walls = {"rooms":[[5.6,4.8,.35,3.2],[5.6,13.6,.35,1.2],
                                           [10.4,2.4,.35,1.2],[10.4,10.4,.35,3.2]],
                                  "aisles":[[4.8,6.4,.4,4.4],[8.,10.,.4,4.],[11.2,5.6,.4,3.6]]}
                self.assertEqual(data["walls"],expected_walls[layout])
                self.assertEqual(cfg["pybullet"],"3.2.7")
                self.assertEqual(cfg["hz"],60)
                self.assertEqual(cfg["comm_latency"],1.)
                self.assertEqual(metrics["makespan"],120.)
                self.assertGreater(metrics["completed_tasks"],0)
                self.assertEqual(len(data["decision_seconds"]),60)
                samples = data["trajectories"]
                self.assertEqual([s["time"] for s in samples],list(range(121)))
                xyz = np.array([s["xyz"] for s in samples])
                self.assertEqual(xyz.shape,(121,10,3))
                self.assertTrue(np.isfinite(xyz).all())
                self.assertLess(np.abs(xyz[:,:,2]-.125).max(),.03)
                self.assertGreater(metrics["total_travel_m"],20.)
                self.assertGreater(metrics["contact_point_steps"],0)
                self.assertGreater(metrics["yield_events"],0)
                self.assertGreater(metrics["detour_events"],0)
                self.assertGreater(metrics["drag_events"],0)
                self.assertTrue(any(s["block_index"]>=0 for s in samples))
                self.assertTrue(any(s["drag"] for s in samples))
                reset = next(e for e in events if e["kind"]=="reset")
                skills,requirements,tasks = (np.array(reset[k]) for k in ("skills","requirements","tasks"))
                starts, sent = {}, {}
                service, flips = 0, 0
                for e in events:
                    kind = e["kind"]
                    if kind=="query":
                        sent[e["agent"],e["peer"]] = e["time"]
                    elif kind=="reply":
                        self.assertAlmostEqual(e["time"]-sent[e["agent"],e["peer"]],cfg["comm_latency"])
                    elif kind=="decision_flip":
                        flips += 1
                    elif kind=="arrive":
                        self.assertLessEqual(math.dist(e["xyz"][:2],tasks[e["task"]]),ASSEMBLY+1e-9)
                    elif kind=="start":
                        starts[e["task"]] = e
                        self.assertTrue(np.all(skills[e["crew"]].sum(axis=0)>=requirements[e["task"]]))
                    elif kind=="presence_interruption":
                        del starts[e["task"]]
                    elif kind=="physical_service":
                        start = starts[e["task"]]
                        self.assertEqual(start["crew"],e["crew"])
                        self.assertAlmostEqual(e["time"]-start["time"],e["sustained_s"])
                        self.assertGreaterEqual(e["sustained_s"]+1e-9,e["needed_s"])
                        for second in range(math.ceil(start["time"]),math.ceil(e["time"])):
                            self.assertTrue(np.all(np.linalg.norm(xyz[second,e["crew"],:2]-tasks[e["task"]],
                                                                 axis=1)<=ASSEMBLY+1e-9))
                        service += 1
                self.assertEqual(service,metrics["completed_tasks"])
                self.assertEqual(flips,metrics["decision_flips"])
                self.assertEqual(sum(e["kind"]=="query" for e in events),metrics["queries_used"])
                self.assertLessEqual(metrics["queries_used"],cfg["query_budget"])
                self.assertEqual(sum(e["kind"]=="revise" for e in events),metrics["revisions_count"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

