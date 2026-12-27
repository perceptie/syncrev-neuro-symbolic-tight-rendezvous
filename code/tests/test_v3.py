"""V3 actor, public channel, liveness and paired experiment contracts."""

import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "experiments")]
from syncrev.c2_physics import SharedGate
from syncrev.corridor_env import CorridorEnv
from syncrev.env import SyncRevEnv
from syncrev.learned_push import LearnedPushGate, keyed_event, prior_expected_stall
from syncrev.maps import get_map
from syncrev.model import SyncRevPolicy, batch_obs, model_complexity
from syncrev.numpy_policy import NumpySyncRevActor
from syncrev.sparse import crop_tasks
from syncrev.train import mission_reward, reward_snapshot, parser, train
from attention_probe_v3 import probe
from common_v3 import MODELS, env_flags
from run_v3_train import audit_pair
from run_v3_analysis import signed_rank
from stress_v3 import run_case
from train_learned_push import train as train_push

torch.set_num_threads(1)


class ActorV3(unittest.TestCase):
    def test_architecture_fp64_export(self):
        # Cover every interaction of the five switches on a real reserve graph.
        max_error = 0.0
        flips = 0
        env = SyncRevEnv(
            6, 14, seed=100002, cosy=True, reserve_graph=True, allow_voluntary_idle=True
        )
        obs = env.get_agent_obs(0)
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            for edges, bidir, swiglu, query, priv in itertools.product(
                (False, True), repeat=5
            ):
                torch.manual_seed(133)
                model = SyncRevPolicy(
                    "vsr",
                    d_model=16,
                    num_heads=2,
                    num_layers=2,
                    use_edge_bias=edges,
                    use_bidir_attn=bidir,
                    use_swiglu=swiglu,
                    use_query_head=query,
                    use_privileged_critic=priv,
                ).double()
                model.export_numpy_weights(Path(tmp) / "actor.npz")
                mirror = NumpySyncRevActor(Path(tmp) / "actor.npz", dtype=np.float64)
                self.assertEqual(hasattr(model.actor.layers[0], "ta"), bidir)
                for k in (None, 2):
                    graph, slots, ctx = crop_tasks(obs, k)
                    batch = [
                        t.double() if t.is_floating_point() else t
                        for t in batch_obs(graph, "cpu")
                    ]
                    context = torch.tensor([ctx], dtype=torch.double) if ctx else None
                    native = model.actor(batch, public_context=context)[:2]
                    for actual, expected in zip(mirror.logits(graph, ctx), native):
                        err = float(np.abs(actual - expected.numpy()[0]).max())
                        max_error = max(max_error, err)
                        flips += int(actual.argmax() != expected.argmax().item())
                count = model_complexity(model.config, 6, 14)
                self.assertEqual(
                    count["actor_parameters"],
                    sum(p.numel() for p in model.actor.parameters() if p.requires_grad),
                )
        self.assertLess(max_error, 1e-12)
        self.assertEqual(flips, 0)
        print(f"V3 FP64 ablations maximum={max_error:.17g} flips={flips}", flush=True)

    def test_parameter_matching_and_macs(self):
        costs = []
        for swiglu, bidir in ((True, True), (False, True), (True, False)):
            model = SyncRevPolicy(
                d_model=32, num_heads=4, use_swiglu=swiglu, use_bidir_attn=bidir
            )
            costs.append(model_complexity(model.config, 10, 20))
        self.assertEqual(costs[0], costs[1])
        self.assertLess(costs[2]["actor_macs"], costs[0]["actor_macs"])
        self.assertLess(costs[2]["actor_parameters"], costs[0]["actor_parameters"])

    def test_sparse_ranks_and_context(self):
        env = SyncRevEnv(
            6, 20, seed=100003, cosy=True, reserve_graph=True, allow_voluntary_idle=True
        )
        obs = env.get_agent_obs(0)
        e = obs["agent_task_edge"]
        f = 0
        obs["task_mask"][:] = True
        slots = np.arange(1, len(obs["task_ids"]) + 1)
        e[f, slots, 3] = 0
        e[f, slots, 0] = slots
        e[f, slots, 13] = slots % 2
        e[f, slots, 11] = slots
        e[f, slots, 10] = -slots
        for rank, col in (("eta", None), ("cosy_rate", 11), ("cosy_gain", 10)):
            keys = [obs["task_ids"], e[f, slots, 0]]
            if col:
                keys.append(-e[f, slots, col])
            keys.append(-e[f, slots, 13])
            g, kept, ctx = crop_tasks(obs, 3, rank)
            np.testing.assert_array_equal(
                kept, np.r_[0, np.sort(slots[np.lexsort(keys)[:3]])]
            )
            np.testing.assert_array_equal(g["task_ids"], obs["task_ids"][kept[1:] - 1])
            np.testing.assert_array_equal(g["agent_task_edge"], e[:, kept])
            self.assertEqual(ctx, crop_tasks(obs, 3, "eta")[2])
        non = SyncRevEnv(6, 20, seed=100003).get_agent_obs(0)
        np.testing.assert_array_equal(
            crop_tasks(non, 2, "cosy_rate")[1], crop_tasks(non, 2, "eta")[1]
        )
        model = SyncRevPolicy("vsr", d_model=16, num_heads=2)
        row = probe(model, obs, 3, "cosy_rate")[0]
        self.assertAlmostEqual(row["legal_mass"], 1.0)
        self.assertAlmostEqual(row["top5_legal_mass"], 1.0)
        self.assertGreaterEqual(row["selected_action_rank_in_attn"], 1)

    def test_soft_stay_reward_and_rate(self):
        args = {
            "cosy": True,
            "reserve_graph": True,
            "allow_voluntary_idle": True,
            "soft_stay_penalty": 0.75,
        }
        env = SyncRevEnv(6, 8, seed=5322, **args)
        snapshot = reward_snapshot(env)
        for i in env.begin_epoch():
            env.get_agent_obs(i)
            env.apply_single_agent(i, 0, 0)
        base, done, info = env.finish_epoch()
        self.assertGreater(env.complete_stay_count, 0)
        self.assertEqual(env.complete_stay_count, env.reserve_choices["available_stay"])
        shaped = mission_reward(env, snapshot, base, done, info, 0.0)
        env.soft_stay_penalty = 0.0
        self.assertAlmostEqual(
            mission_reward(env, snapshot, base, done, info, 0.0) - shaped,
            0.75 * env.complete_stay_count,
        )
        env.begin_epoch()
        self.assertEqual(env.complete_stay_count, 0)

    def test_every_design_from_scratch(self):
        from syncrev.model import VARIANTS

        tested = set()
        with tempfile.TemporaryDirectory() as tmp:
            designs = dict(MODELS)
            for variant in set(VARIANTS) - {entry[0] for entry in designs.values()}:
                designs[variant] = (variant, "horizon", (11,), [])
            for name, (variant, mode, _, flags) in designs.items():
                folder = Path(tmp) / name
                args = parser().parse_args(
                    [
                        "--out",
                        str(folder),
                        "--warm-start",
                        "None",
                        "--variant",
                        variant,
                        "--updates",
                        "1",
                        "--epochs",
                        "1",
                        "--num-workers",
                        "0",
                        "--num-envs",
                        "3",
                        "--train-scale",
                        "4",
                        "4",
                        "5",
                        "5",
                        "--mode",
                        mode,
                        "--t-cap",
                        "8",
                        "--horizon",
                        "4",
                        "--d-model",
                        "16",
                        "--heads",
                        "2",
                        "--layers",
                        "1",
                        *flags,
                    ]
                )
                row = train(args)
                tested.add(variant)
                self.assertTrue(np.isfinite(row["value_loss"]))
                self.assertIn("complete_ready_stay_rate", row)
                self.assertFalse(row["config"]["cosy_init_prior"])
                self.assertEqual(len(row["validation"]), 20)
                audit_pair(
                    folder / "best_actor.pt", folder / "best_actor.npz", env_flags(name)
                )
        self.assertEqual(tested, set(VARIANTS))

    def test_five_updates_no_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parser().parse_args(
                [
                    "--out",
                    tmp,
                    "--variant",
                    "vsr",
                    "--warm-start",
                    "None",
                    "--mode",
                    "mixed",
                    "--updates",
                    "5",
                    "--min-best-step",
                    "5",
                    "--epochs",
                    "1",
                    "--num-workers",
                    "0",
                    "--num-envs",
                    "3",
                    "--train-scale",
                    "4",
                    "4",
                    "5",
                    "5",
                    "--horizon",
                    "14",
                    "--t-cap",
                    "40",
                    "--d-model",
                    "16",
                    "--heads",
                    "2",
                    "--layers",
                    "1",
                ]
            )
            row = train(args)
            log = [
                json.loads(line)
                for line in (Path(tmp) / "train_log.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["step"] for r in log], list(range(1, 6)))
            for r in log:
                d = r["reserve_choices"]
                self.assertEqual(
                    r["complete_ready_stay_rate"],
                    d["available_stay"] / d["available_turns"]
                    if d["available_turns"]
                    else None,
                )
            self.assertEqual(
                {(r["mode"], r["layout"]) for r in row["validation"]},
                set(itertools.product(("horizon", "makespan"), ("rooms", "aisles"))),
            )
            self.assertEqual(
                torch.load(Path(tmp) / "best_actor.pt", weights_only=True)["step"], 5
            )


class ChannelV3(unittest.TestCase):
    def corridor_contact(self, perturb=False, noise=0.0, loss=0.0):
        features = []

        def push(x):
            features.append(x.tolist())
            return True

        env = CorridorEnv(
            300007,
            "learned_soft",
            p_silent=0.0,
            push_policy=push,
            severity_noise=noise,
            packet_loss=loss,
        )
        for i in (0, 1):
            env._travel(i, i)
        i = 0
        leg = int(env.leg[i])
        g = 0
        serial = 83
        env.closed[g] = (g, serial, 0.0, 99999.0 if perturb else 15.0, 1)
        if perturb:
            env.inflight[1, g] = 991.0
            env._pending[1, 2] = 871.0
            env._pending_legs.add((2, int(env.leg[2])))
        env._handle("cross", (i, leg, env.version[i], g))
        self.assertEqual(len(features), 1)
        payload = env.payloads[1]
        if perturb:
            env.immobile[i] = env.until[i] = env.arrival[i] = 91000.0
        # Repeat the decision at the same observed contact after changing the local future.
        env.budget = 8
        env._contact(i, g, serial, payload[2], -99999.0 if perturb else 2.0, False)
        self.assertEqual(features[0], features[1])
        self.assertEqual(payload, env.payloads[1])
        self.assertAlmostEqual(
            payload[3],
            env.t
            + prior_expected_stall(payload[2])
            + env.cumulative[i][-1] / env.speeds[i],
        )
        env._receipt(1, "push", i, leg, payload[3], payload[2], g, env.local[i][g])
        return features, payload, env.path[1], env.physical.hexdigest(), env.lost

    def test_payload_decomposition_on_wire(self):
        from syncrev.h2_run import run

        for payload in ("gate", "eta", "full"):
            row = run(
                300001, "pcfa", "severe", 1.0, 0.3, 8, payload=payload, audit=True
            )
            self.assertTrue(row["payloads"])
            self.assertTrue(
                all(
                    len(x) == (4 if payload == "full" else 2)
                    for x in row["payloads"].values()
                )
            )
            if payload == "gate":
                self.assertEqual(row["eta_updates"], 0)
            if payload == "eta":
                self.assertEqual(row["map_updates"], 0)

    def test_zero_oracle_corridor_contact_and_receiver(self):
        a = self.corridor_contact()
        b = self.corridor_contact(True)
        self.assertEqual(a[:2], b[:2])
        np.testing.assert_array_equal(a[2], b[2])
        self.assertEqual(a[3:], b[3:])
        noisy = self.corridor_contact(noise=1.0)
        lost = self.corridor_contact(loss=1.0)
        self.assertNotEqual(a[1][2], noisy[1][2])
        self.assertEqual(a[3], noisy[3])
        self.assertEqual(a[4], [])
        self.assertEqual(lost[4], [1])

    def physics_contact(self, perturb, noise=0.0, loss=0.0):
        observed = []

        def gate(x):
            observed.append(x.tolist())
            return True

        env = SharedGate(
            401,
            "learned_soft",
            severity_noise=noise,
            packet_loss=loss,
            push_policy=gate,
        )
        try:
            for i in (0, 1):
                env._travel(i, i)
            env.block = 0
            env.physical_incident_key = 8
            env.incident_labels[0, 8] = 1
            env.silent = 0.0
            env.p_stall = 0.0
            if perturb:
                env.fault_until[0] = 99000.0
                env.fault_until[1] = 88000.0
                env.inflight[1, 0] = 90000.0
                for h in env.hazards:
                    h["end"] += 9000
            env.gate_contact(0)
            msg = env.ledger[-1]
            g, t, z, eta = msg["payload"]
            self.assertAlmostEqual(
                eta,
                t + prior_expected_stall(z) + env._remaining_length(0) / env.speeds[0],
            )
            env._handle(
                "shared_push",
                (1, 0, int(env.leg[0]), g, env.last_contact[0][1], eta, z),
            )
            env._route(1, env.believed_map(1))
            return observed, msg["payload"], env.routes[1].copy(), msg["lost"]
        finally:
            env.close()

    def test_zero_oracle_shared_gate_contact_and_receiver(self):
        a = self.physics_contact(False)
        b = self.physics_contact(True)
        self.assertEqual(a[:2], b[:2])
        np.testing.assert_array_equal(a[2], b[2])
        self.assertFalse(a[3])
        self.assertTrue(self.physics_contact(False, loss=1.0)[3])
        self.assertNotEqual(a[1][2], self.physics_contact(False, noise=1.0)[1][2])

    def test_keyed_channel_and_learned_gate(self):
        def draws(order):
            return {i: keyed_event(0.3, 300001, i, 1, 2, 3, 4711) for i in order}

        self.assertEqual(draws(range(100)), draws(reversed(range(100))))
        self.assertTrue(0.1 < np.mean(list(draws(range(100)).values())) < 0.5)
        for protocol in ("learned_soft", "learned_hard"):
            gate, history = train_push(11, protocol, generations=1, pairs=1, batch=1)
            self.assertEqual(len(history), 1)
            self.assertTrue(
                all(50001 <= s <= 50060 for s in history[0]["mission_seeds"])
            )
            self.assertTrue(0 <= gate.probability(np.ones(7)) <= 1)
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "gate.npz"
                gate.save(p)
                self.assertEqual(gate(np.ones(7)), LearnedPushGate.load(p)(np.ones(7)))

    def test_native_gate_paths(self):
        maximum = 0.0
        for layout in ("rooms", "aisles"):
            graph = get_map(layout).corridor_graph
            offsets, target, w, bits = graph.arrays
            src = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
            for mask in (0, 1, (1 << len(graph.segments)) - 1):
                keep = (bits & mask) == 0
                mat = csr_matrix(
                    (w[keep], (src[keep], target[keep])), shape=(len(offsets) - 1,) * 2
                )
                for dest in (0, 159, 370):
                    ds = dijkstra(mat, indices=dest)
                    native = graph.tree(mask, dest)[0]
                    maximum = max(maximum, float(abs(ds - native).max()))
                    route = graph.route(mask, 45, dest)
                    self.assertAlmostEqual(
                        sum(float(mat[a, b]) for a, b in zip(route, route[1:])), ds[45]
                    )
        self.assertLess(maximum, 1e-12)
        print("V3 gate_paths max_abs", maximum, flush=True)

    def test_stress_smoke(self):
        for f in (1, 2):
            r = run_case(("permanent_faults", 73300, f))
            self.assertEqual(len(r["evictions"]), f)
            self.assertLessEqual(r["makespan"], r["bound"])
        for layout in ("rooms", "aisles"):
            self.assertTrue(run_case(("dynamic_bridges", 73300, layout))["success"])

    def test_exact_large_tied_signed_ranks(self):
        self.assertEqual(signed_rank([1] * 100)["p"], 2 / 2**100)
        self.assertEqual(signed_rank([1, -1, 0])["p"], 1)
