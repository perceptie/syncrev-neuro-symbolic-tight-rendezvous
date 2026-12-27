"""Run with python -B -m unittest discover -s code/tests -v (or pytest)."""
from pathlib import Path
import heapq
import math
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from syncrev import (SyncRevEnv, GridMap, HGCM, AGENT_FEATURES, survival_posterior,
                     decision_flipping_voi)
from syncrev.hgcm import recovery_target, release_order
from syncrev.belief import passive_adjusted_voi


def fixture(depots,tasks,skills,requirements,durations=None,releases=None,weights=None):
    def pad(row):
        return list(row)+[0]*(5-len(row))
    data = dict(depots=depots,tasks=tasks,skills=[pad(r) for r in skills],
                requirements=[pad(r) for r in requirements],
                durations=durations or [1.]*len(tasks))
    if releases is not None:
        data["releases"] = releases
    if weights is not None:
        data["weights"] = weights
    return data


def make(data,**kw):
    return SyncRevEnv(len(data["skills"]),len(data["tasks"]),instance=data,**({"dt":1.}|kw))


class Maps(unittest.TestCase):
    def test_layout_and_collision_geometry(self):
        world = GridMap("rooms")
        self.assertEqual(world.grid,.4)
        self.assertFalse(world.clear((5.6,5.)))
        self.assertTrue(world.clear((5.6,10.)))
        self.assertEqual(len(GridMap("aisles").obstacles),3)
        for p in ((5.6,4.8),(16,7)):
            with self.assertRaises(ValueError):
                world.route(p,(1.2,1.2))

    def test_independent_dijkstra_all_layouts(self):
        for layout in ("open","rooms","aisles","multi_room"):
            world = GridMap(layout)
            rng = np.random.default_rng(115)
            xy = world.sample(rng,13)
            d = world.distance_matrix(xy)
            for k in range(2):
                src = tuple(np.rint(xy[k]/world.grid).astype(int))
                queue,dist = [(0.,src)],{src:0.}
                while queue:
                    g,u = heapq.heappop(queue)
                    if g!=dist[u]:
                        continue
                    for dx,dy in ((1,0),(0,1),(-1,0),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                        v = u[0]+dx,u[1]+dy
                        if world.index[v]<0 or world.index[v[0],u[1]]<0 or world.index[u[0],v[1]]<0:
                            continue
                        new = g+world.grid*math.hypot(dx,dy)
                        if new < dist.get(v,np.inf)-1e-12:
                            dist[v] = new
                            heapq.heappush(queue,(new,v))
                ref = [dist[tuple(np.rint(p/world.grid).astype(int))] for p in xy]
                np.testing.assert_allclose(d[k],ref,atol=1e-10)
                for p,ans in zip(xy,ref):
                    self.assertAlmostEqual(world.distance(xy[k],p),ans)
            if layout=="multi_room":
                with patch.dict(sys.modules,{"scipy.sparse":None}):
                    np.testing.assert_allclose(world.distance_matrix(xy),d,atol=1e-10)

    def test_continuous_endpoint_connectors_and_cache(self):
        world = GridMap("rooms")
        a,b = [2.13,2.14],[12.51,13.55]
        r = world.route(a,b)
        np.testing.assert_allclose(r[[0,-1]],[a,b])
        self.assertTrue(all(world._visible(x,y) for x,y in zip(r,r[1:])))
        np.testing.assert_allclose(world.route(b,a),r[::-1])
        self.assertEqual(world._grid_route.cache_info().hits,1)
        self.assertAlmostEqual(world.distance_matrix([a,b])[0,1],world.distance(a,b))
        self.assertEqual(world.distance_matrix([a],[a])[0,0],0)


class Belief(unittest.TestCase):
    def test_passive_wait_zero_and_survivor_only_revision(self):
        rates = .4, .05
        age = np.array([0., 2., 25., 30.])
        p, _, _ = survival_posterior(age)
        direct = decision_flipping_voi(p, age=age)
        args = p, None, None, 8., 1., *rates
        np.testing.assert_allclose(passive_adjusted_voi(*args, age=age, passive_wait=0.), direct)
        net = passive_adjusted_voi(*args, age=age)
        self.assertTrue(np.all((net >= 0) & (net <= direct+1e-12)))
        self.assertLess(net[0],direct[0])
        with self.assertRaises(ValueError):
            passive_adjusted_voi(*args, passive_wait=-.2)

    def test_moments_and_large_age(self):
        p,m,v = survival_posterior([0,3,10,1e6])
        self.assertAlmostEqual(p[0],.35)
        self.assertTrue(np.all(np.diff(p)>0))
        self.assertAlmostEqual(m[-1],20.)
        self.assertAlmostEqual(v[0],.65*2.5**2+.35*20**2+.35*.65*(45-2.5)**2)
        self.assertAlmostEqual(v[-1],20**2)
        with self.assertRaises(ValueError):
            survival_posterior(-.1)

    def test_value_zero_boundaries_and_clipped_cost(self):
        def legacy(p,**kw):
            return decision_flipping_voi(p,mu_s=1/3,mu_l=1/24,delta_min=0.,**kw)
        for cr in (2.,3.,24.,25.):
            self.assertAlmostEqual(legacy(.4,cr=cr,latency=3.),0.)
        p,cr = .4,8.
        zero = min(p*(24-cr),(1-p)*(cr-3))
        self.assertAlmostEqual(legacy(p,cr=cr,latency=0.),zero)
        self.assertAlmostEqual(legacy(p,cr=cr,latency=1.),
                               zero-p*(24-cr)*(-math.expm1(-1/24)))
        self.assertEqual(legacy(p,cr=cr,latency=10000.),0.)
        self.assertGreater(decision_flipping_voi(.4,cr=2,latency=0,exact_eta=True),0.)


class Masks(unittest.TestCase):
    def test_explicit_stay_rearms_only_check_clock_and_feedback_wakes(self):
        data = fixture([(2.,2.),(12.,12.)],[(2.,2.),(3.6,2.)],[[1],[0,1]],[[1,1],[1]])
        e = make(data,p_disrupt=0.,tau_dwell=4.,recovery_after=100.)
        e.step([1,0])
        e._advance(4.)
        self.assertIn(0,e.decision_agents())
        e.step_sequential(lambda env,i: (0,0))
        self.assertEqual((e.last_check[0],e.revision_at[0]),(4.,0.))
        self.assertNotIn(0,e.decision_agents())
        e._new_feedback([0])
        self.assertIn(0,e.decision_agents())
        e.step_sequential(lambda env,i: (2 if i==0 else 0,0))
        self.assertEqual((e.revisions[0],e.last_check[0],e.revision_at[0]),(1,5.,5.))

    def test_execution_dwell_feedback_and_imminent_lock(self):
        g = HGCM(tau_dwell=4,tau_lock=1)
        self.assertFalse(g.can_leave("executing",0.,20.,True))
        self.assertFalse(g.can_leave("travel",.7,20.,True))
        self.assertFalse(g.can_leave("waiting",0.,2.,False))
        self.assertTrue(g.can_leave("waiting",0.,2.,True))
        self.assertTrue(g.can_leave("travel",2.,4.,False))
        self.assertFalse(HGCM(allow_revision=False).can_leave("waiting",0.,20.,True))
        self.assertTrue(HGCM(use_hgcm_hysteresis=False).can_leave("travel",.1,0.,False))

    def test_residual_contribution_cap_and_fallback_order(self):
        req = np.array([[1,1],[1,0],[0,1]])
        reserved,count = np.array([[1,0],[0,0],[0,0]]),np.array([1,0,0])
        mask = HGCM(k_open=1).task_mask(np.array([1,0]),req,reserved,count,-1,True)
        self.assertEqual(mask.tolist(),[True,False,False,False])
        idle = HGCM(use_open_cap=False).task_mask(np.array([1,0]),req,reserved,count,-1,True)
        self.assertEqual(idle.tolist(),[False,False,True,False])
        committed = HGCM().task_mask(np.array([1,0]),req,reserved,count,0,True)
        self.assertTrue(committed[0] and committed[1] and committed[2])
        self.assertEqual(recovery_target(np.arange(3),req,reserved,count),0)
        self.assertEqual(release_order(np.arange(4),np.array([1,-1,0,2]),np.array([.9,.1,.2])).tolist(),[1,0,3,2])


class Simulator(unittest.TestCase):
    def test_overdue_replacement_closes_slot_and_releases_only_travelers(self):
        for n, cap in [(9,4),(15,6),(25,10),(150,60)]:
            self.assertEqual(HGCM(n_agents=n).k_open, cap)
        data = fixture([(2.,2.),(8.,2.),(4.,2.),(4.,2.)], [(4.,2.)],
                       [[1],[0,1],[0,1],[0,1]], [[1,1]], [4.])
        for enabled, delay in ((True,35.),(True,3.2),(False,35.)):
            e = make(data, allow_substitution=enabled, recovery_after=100, p_disrupt=1.,
                     k_open=1, trace=True)
            class Noise:
                draws = iter([1.,0.,.9 if delay==3.2 else 0.,1.,1.])
                def random(self):
                    return next(self.draws, 1.)
                def exponential(self, scale):
                    return delay
            e.rng = Noise()
            e.step([1,1,0,0])
            while e.t <= e.nominal[1]:
                self.assertFalse(e.get_agent_obs(2)["task_mask"][1])
                e.step([0]*4)
            obs = e.get_agent_obs(2)
            self.assertEqual(bool(obs["task_mask"][1]), enabled)
            self.assertEqual(obs["agent_task_edge"][2,1,1] > 0, enabled)
            edge = obs["agent_task_edge"][2,1]
            self.assertEqual(edge[4],float(enabled))
            self.assertAlmostEqual(edge[5],max(edge[0],0. if enabled else obs["agent_feats"][1,6])+4.,places=5)
            physical, public = e._position(1).copy(), e._estimated_public(1)
            e.step([0,0,1,1])
            if enabled:
                self.assertEqual(e.status.tolist(), ["executing","idle","executing","idle"])
                self.assertEqual(e.commitment.tolist(), [0,-1,0,-1])
                np.testing.assert_array_equal(e.reserved, e.arrived_traits)
                self.assertEqual(e.leg[1],2)
                self.assertGreater(e.feedback[1],0)
                np.testing.assert_allclose(e.position[1],physical)
                np.testing.assert_allclose(e._broadcast_pos[1],public)
                self.assertFalse(np.allclose(physical,public))
                if delay == 3.2:
                    self.assertFalse(np.allclose(physical,e.depots[1]))
                self.assertFalse(e.get_agent_obs(3)["task_mask"][1])
                self.assertTrue(e.rollout()["success"])
            else:
                self.assertEqual(e.commitment.tolist(), [0,0,-1,-1])

    def test_interpolated_coalition_execution_return_and_wait(self):
        data = fixture([(2.,2.),(2.8,2.)],[(2.,2.)],[[1],[0,1]],[[1,1]],[1.45])
        e = make(data,p_disrupt=0.,trace=True)
        e.step([1,1])
        self.assertEqual(e.status.tolist(),["executing","executing"])
        self.assertAlmostEqual(e.get_privileged_state()["remaining_execution"][0],1.25)
        self.assertEqual(e.get_agent_obs(0)["task_mask"].tolist(),[True,True])
        r = e.rollout()
        self.assertTrue(r["success"])
        self.assertAlmostEqual(r["makespan"],3.05)
        self.assertAlmostEqual(r["awt"],.4)
        self.assertAlmostEqual(r["awar"],0.)
        self.assertAlmostEqual(r["mean_task_latency"],2.25)
        self.assertTrue({"commit","arrive","start","complete","return","epoch"} <= {x["kind"] for x in e.events})

    def test_horizon_release_weight_and_timeout(self):
        data = fixture([(2.,2.)],[(2.,2.),(2.,2.)],[[1]],[[1],[1]],
                       [.3,.3],[0.,2.1],[2.,4.])
        e = make(data,mode="horizon",p_disrupt=0.,horizon=4.)
        self.assertEqual(e.task_ids.tolist(),[0])
        r = e.rollout()
        self.assertEqual((r["makespan"],r["weighted_throughput"]),(4.,6.))
        self.assertAlmostEqual(r["mean_task_latency"],.75)
        e = make(fixture([(2.,2.)],[(14.,14.)],[[1]],[[1]]),t_cap=.5,p_disrupt=0.)
        r = e.rollout()
        self.assertFalse(r["success"])
        self.assertTrue(r["timeout"])
        self.assertFalse(r["deadlock"])
        self.assertGreater(e.get_privileged_state()["positions"][0,0],2.)

    def test_awar_additive_surplus_and_unmet_penalty(self):
        data = fixture([(2.,2.)],[(2.,2.),(2.,2.)],[[1,1,1]],[[1],[1]],[1.,8.])
        e = make(data,mode="horizon",horizon=1.,p_disrupt=0.)
        r = e.rollout()
        self.assertEqual(r["awar"],(2.+10.)/2)

    def test_cap_arbitration_and_stay_forever_recovery(self):
        data = fixture([(2.,2.),(2.,2.)],[(5.2,2.),(2.,6.)],[[1],[0,1]],[[1,1],[1,1]])
        e = make(data,p_disrupt=0.,k_open=1,recovery_after=3.,t_cap=80.)
        e.step([1,2])
        self.assertLessEqual(np.count_nonzero(e.count),1)
        while not e.done:
            e.step([0,0])
        self.assertTrue(e.metrics()["success"])

    def test_split_coalition_forced_transfer_respects_churn_bound(self):
        data = fixture([(2.,2.),(6.,2.)],[(2.,2.),(6.,2.)],[[1],[0,1]],[[1,1],[1,1]])
        e = make(data,p_disrupt=0.,k_open=2,tau_dwell=3.,recovery_after=20.,trace=True)
        e.step([1,2])
        for _ in range(2):
            e.step([0,0])
        self.assertEqual(e.revisions.sum(),0)
        while not e.done:
            e.step([0,0])
        self.assertTrue(e.metrics()["success"])
        self.assertEqual(e.revisions.tolist(),[0,1])
        self.assertTrue(any(ev["kind"]=="recovery" and ev["cause"]=="cap" for ev in e.events))

    def _hidden_world(self,z,**kwargs):
        data = fixture([(2.,2.),(12.,12.)],[(12.4,12.),(2.,4.)],[[1],[0,1]],[[1,1],[1]])
        e = make(data,p_disrupt=1.,comm_latency=2.,query_budget=1,view_radius=.1,
                 recovery_after=90.,**kwargs)
        class Noise:
            def __init__(self):
                self.draws = iter([0.,.1 if z else .9])
            def random(self):
                return next(self.draws)
            def exponential(self,scale):
                return 35. if z else 18.
        e.rng = Noise()
        e.step([0,1])
        return e

    def test_query_at_sensor_boundary_agrees_with_execution(self):
        env = self._hidden_world(1)
        env.rng = np.random.default_rng(17)
        env.position[:] = [[2.,2.],[3.2,3.6]]
        env.view_radius = 2.
        env._sense_epoch()
        self.assertEqual(env.begin_epoch(),[0])
        obs = env.get_agent_obs(0)
        # Squared distance is one ULP above the squared radius on this grid.
        self.assertFalse(obs["agent_feats"][1,AGENT_FEATURES.index("seen")])
        self.assertTrue(obs["query_mask"][2])
        self.assertTrue(env._query_ok(0,1))
        task = int(np.flatnonzero(obs["task_mask"])[0])
        self.assertIsNotNone(env.apply_single_agent(0,task,2))

    def test_full_graph_blind_until_delayed_reply_privileged_distinguishes(self):
        a,b = self._hidden_world(0),self._hidden_world(1)
        def equal():
            for k,v in a.get_agent_obs(0).items():
                np.testing.assert_array_equal(v,b.get_agent_obs(0)[k],err_msg=k)
        equal()
        # A missing public arrival acknowledgement supplies identical survival
        # evidence in the two worlds, independent of the private ETA or regime.
        expected = survival_posterior(a.t-a.nominal[1], a.rho_sev)[0]
        self.assertAlmostEqual(a.get_agent_obs(0)["agent_feats"][1,AGENT_FEATURES.index("severe")],expected)
        self.assertNotEqual(a.get_privileged_state()["regimes"][1],b.get_privileged_state()["regimes"][1])
        self.assertNotEqual(a.get_privileged_state()["remaining_travel"][1],b.get_privileged_state()["remaining_travel"][1])
        self.assertEqual(a.get_agent_obs(0)["query_mask"].tolist(),[True,False,True])
        for e in (a,b):
            e.step([0,0],[2,0])
            self.assertEqual(e.budget,0)
        equal()
        for e in (a,b):
            e.step([0,0])
        p = AGENT_FEATURES.index("severe")
        self.assertEqual((a.get_agent_obs(0)["agent_feats"][1,p],b.get_agent_obs(0)["agent_feats"][1,p]),(0.,1.))
        self.assertFalse(a.get_agent_obs(0)["query_mask"][2])

    def test_paid_reply_shared_only_on_delivery_and_leg_specific(self):
        # Agents 0 and 2 have no line of sight to either traveler. Each robot
        # retains its own sensor, including the delayed robot's own odometry.
        data = fixture([(2.,2.),(10.,10.),(3.2,2.),(8.,6.)],[(10.4,10.),(8.4,6.)],
                       [[1],[0,1],[0,1],[0,0,1]],[[1,1],[0,0,1]])
        def world(z,share=True):
            env = make(data,comm_latency=2.,query_budget=2,view_radius=.1,
                       share_query_replies=share,p_disrupt=1.,recovery_after=100.)
            env.step([0,1,0,2])
            # Keep both legs outstanding and stalled throughout the observations.
            env.arrival[[1,3]] = [13.+20*z,50.]
            env.regime[[1,3]] = [z,1]
            env._queue = [event for event in env._queue if event[2]!="arrive"]
            heapq.heapify(env._queue)
            env._graph_geometry = None
            return env
        a,b = world(0),world(1)
        def blind():
            for i in (0,2,3):
                before,after = a.get_agent_obs(i),b.get_agent_obs(i)
                for key in before:
                    np.testing.assert_array_equal(before[key],after[key],err_msg=f"{i} {key}")
        blind()
        for e in (a,b):
            e.request_queries([2,0,0,0])
            self.assertEqual(e.budget,1)
            self.assertFalse(e.get_agent_obs(2)["query_mask"][2])
            e._advance(e.t+1.999)
        blind()
        for e in (a,b):
            e._advance(3.)
        for i in (0,2,3):
            ag,bg = a.get_agent_obs(i),b.get_agent_obs(i)
            self.assertEqual((ag["agent_feats"][1,5],bg["agent_feats"][1,5]),(0.,1.))
            self.assertEqual(bg["agent_feats"][1,10],1.)
            gap = bg["agent_task_edge"][i,1,2]-ag["agent_task_edge"][i,1,2]
            self.assertAlmostEqual(gap,20.,places=4)
        severe = b.get_agent_obs(2)
        self.assertEqual(severe["agent_feats"][1,6],30.)
        with b.without_reply(2,1):
            unknown = b.get_agent_obs(2)
        shift = severe["agent_feats"][1,6]-unknown["agent_feats"][1,6]
        self.assertGreater(shift,0.)
        self.assertAlmostEqual(severe["agent_task_edge"][2,1,2]-unknown["agent_task_edge"][2,1,2],shift,places=5)
        self.assertEqual(b.get_agent_obs(2)["agent_feats"][3,10],0.)
        self.assertNotEqual(b.get_agent_obs(2)["agent_feats"][3,5],1.)
        private = world(1,False)
        private.request_queries([2,0,0,0])
        private._advance(3.)
        self.assertEqual(private.get_agent_obs(0)["agent_feats"][1,10],1.)
        self.assertEqual(private.get_agent_obs(2)["agent_feats"][1,10],0.)
        # The requester stays, but the idle substitute acts on the released fact.
        def rescue(e,i):
            o = e.get_agent_obs(i)
            return (1 if i==2 and o["agent_feats"][1,10] and o["task_mask"][1] else 0),0
        b.step_sequential(rescue)
        self.assertEqual(b.flips,1)
        self.assertEqual(b.reply_audit[1]["flips"][0]["agent"],2)
        self.assertEqual(b.commitment[2],0)

    def test_waiting_teammate_pivots_on_other_agents_paid_reply(self):
        data=fixture([(2.,2.),(2.4,2.),(10.,10.)],[(2.,2.),(4.,2.)],
                     [[1],[0,1],[1]],[[1,1],[1]])
        env=make(data,p_disrupt=.45,view_radius=.1,comm_latency=1.,tau_dwell=8.,recovery_after=100.)
        class Noise:
            values=iter([.99,0.,0.])
            def random(self):
                return next(self.values,.99)
            def exponential(self,scale):
                return 35.
        env.rng=Noise()
        env.step([1,1,0])
        env.step([0,0,0],[0,0,2])
        self.assertEqual(env.status[0],"waiting")
        def pivot(e,i):
            o=e.get_agent_obs(i)
            return (2 if i==0 and o["task_mask"][2] and o["agent_feats"][1,10] else 0),0
        env.step_sequential(pivot)
        self.assertEqual(env.reply_audit[1]["requester"],2)
        self.assertEqual(env.reply_audit[1]["flips"],[dict(agent=0,factual=1,without=0,time=2.)])
        self.assertEqual(env.flips,1)
        env.step_sequential(pivot)
        self.assertEqual(env.flips,1)

    def test_zero_latency_requester_gets_its_first_following_turn(self):
        env = self._hidden_world(1)
        env.comm_latency = 0.
        for i in env.begin_epoch():
            env.apply_single_agent(i,0,2 if i==0 else 0)
        self.assertEqual(env.reply_audit[1]["delivered"],1.)
        env.finish_epoch()
        for i in env.begin_epoch():
            if i==0:
                self.assertEqual(list(env.reply_candidates(i)),[1])
            env.apply_single_agent(i,0,0)
        env.finish_epoch()
        self.assertFalse(list(env.reply_candidates(0)))

    def test_turns_commit_immediately_and_reuse_distances(self):
        data = fixture([(2.,2.)]*3,[(4.,2.),(5.,2.),(6.,2.)],[[1]]*3,[[1]]*3)
        e = make(data,p_disrupt=0.)
        self.assertEqual(e.begin_epoch(),[0,1,2])
        assigned = []
        with patch.object(e.world,"distance_matrix",wraps=e.world.distance_matrix) as read:
            for i in range(3):
                o = e.get_agent_obs(i)
                token = int(np.flatnonzero(o["task_mask"])[0])
                assigned.append(token)
                e.apply_single_agent(i,token,0)
                self.assertEqual(e.reserved[token-1,0],1)
            self.assertEqual(read.call_count,1)
        self.assertEqual(assigned,[1,2,3])
        e.finish_epoch()
        r = make(data,p_disrupt=0.)
        self.assertEqual(r.begin_epoch(training=True,rng=np.random.default_rng(5)),[1,2,0])

    def test_oracle_and_no_bayesian_ablation(self):
        e = self._hidden_world(1,oracle_full_info=True)
        self.assertEqual(e.get_agent_obs(0)["agent_feats"][1,AGENT_FEATURES.index("severe")],1.)
        self.assertFalse(e.get_agent_obs(0)["query_mask"][2])
        e = self._hidden_world(1,use_bayesian_belief=False)
        self.assertAlmostEqual(e.get_agent_obs(0)["agent_feats"][1,AGENT_FEATURES.index("severe")],e.prior_rho_belief)

    def test_reply_changes_commitment_and_cascade_has_waiting_witness(self):
        data = fixture([(2.,2.),(2.4,2.)],[(2.,2.),(4.,2.)],[[1],[0,1]],[[1,1],[1]],
                       durations=[1.,16.])
        e = make(data,p_disrupt=.45,comm_latency=0.,view_radius=.1,query_budget=1,delta_min=0.,
                 tau_dwell=8.,recovery_after=100.,trace=True)
        class Noise:
            values = iter([.99,0.,0.])
            def random(self):
                return next(self.values,.99)
            def exponential(self,scale):
                return 10.
        e.rng = Noise()
        e.step([1,1])
        row = e.get_agent_obs(0)["agent_feats"][1]
        expected = survival_posterior(e.t-e.nominal[1],delta_min=e.delta_min)
        for name,value in zip(("severe","remaining","variance"),expected):
            self.assertAlmostEqual(row[AGENT_FEATURES.index(name)],value,delta=abs(value)*1e-6)
        self.assertTrue(e.get_agent_obs(0)["query_mask"][2])
        value = passive_adjusted_voi(expected[0],None,None,e.cr,e.comm_latency,e.mu_s,e.mu_l,
                                     delta_min=e.delta_min,age=e.t-e.nominal[1])
        self.assertAlmostEqual(row[AGENT_FEATURES.index("voi")],value,places=6)
        e.request_queries([2,0])
        self.assertEqual(e.t,1.)
        self.assertEqual(e.get_agent_obs(0)["agent_feats"][1,AGENT_FEATURES.index("queried")],1.)
        e.step([2,0])
        self.assertEqual((e.flips,e.revisions.sum()),(1,1))
        for _ in range(12):
            e.step([0,0])
        self.assertEqual(e.metrics()["cascade_disruptions"],1)
        result = e.rollout()
        self.assertTrue(result["success"])
        self.assertEqual(result["cascade_disruptions"],1)
        self.assertAlmostEqual(result["futile_wait_time"],1.)

    def test_stale_reply_does_not_disclose_new_leg(self):
        e = self._hidden_world(1)
        e.request_queries([2,0])
        # Supersession occurs before the round-trip ends.
        e.leg[1] += 1
        e._advance(e.t+2.)
        self.assertNotIn((0,1),e._knowledge)
        self.assertFalse(e._pending)

    def test_stalled_ledger_checked_at_next_epoch_in_fast_rollout(self):
        for seed in (60058,60064):
            a = SyncRevEnv(5,8,seed=seed,k_open=2)
            b = SyncRevEnv(5,8,seed=seed,k_open=2,trace=True)
            self.assertEqual(a.rollout(),b.rollout())

    def test_observation_shapes_and_no_side_effects(self):
        e = SyncRevEnv(7,12,"SA-AT",seed=53,mode="horizon")
        obs = e.get_agent_obs(1)
        for key,shape in (("task_feats",(5,17)),("agent_feats",(7,18)),("agent_task_edge",(7,5,6)),
                          ("agent_agent_edge",(7,7,4)),("task_mask",(5,)),("query_mask",(8,))):
            self.assertEqual(obs[key].shape,shape)
            self.assertTrue(np.isfinite(obs[key]).all())
        old = e._seen_leg.copy()
        e.get_agent_obs(3)
        np.testing.assert_array_equal(e._seen_leg,old)

    def test_seeded_rollout_fast_matches_periodic_and_repeats(self):
        for family in ("SA-BT","SA-AT","MA-AT"):
            for mode in ("makespan","horizon"):
                a = SyncRevEnv(5,8,family,mode,seed=14)
                b = SyncRevEnv(5,8,family,mode,seed=14,trace=True)
                ar,br = a.rollout(),b.rollout()
                for key in ar:
                    self.assertAlmostEqual(ar[key],br[key],msg=(family,mode,key))
                a.reset(14)
                self.assertEqual(a.rollout(),ar)

    def test_invalid_actions_and_instance(self):
        e = SyncRevEnv(2,2)
        for act in ([1.5,1],[3,0],[-1,0],[0]):
            with self.assertRaises(ValueError):
                e.step(act)
        with self.assertRaises(ValueError):
            make(fixture([(2.,2.)],[(2.,2.)],[[1]],[[0,1]]))


if __name__=="__main__":
    unittest.main()

