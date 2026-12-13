"""Restart, integrity and paired analysis exercised on real short simulated missions."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "experiments")]
from common_v3 import cell
from run_v3_core_eval import evaluate
from run_v3_analysis import analyze
from run_v3_comm_eval import replay


class RunnerTests(unittest.TestCase):
    def test_oracle_gate_information(self):
        from syncrev.corridor_env import CorridorEnv
        for protocol in ("oracle", "passive"):
            env = CorridorEnv(500, protocol=protocol)
            window = (0, 1, 1.0, 21.0, 1)
            env._handle("gate_on", (window,))
            self.assertEqual(env.query_budget, 0)
            self.assertEqual(env.gates.oracle_full_info, protocol == "oracle")
            for ledger in env.local:
                self.assertEqual(ledger.get(0), 21.0 if protocol == "oracle" else None)

    def test_experimental_matrix(self):
        from common_v3 import MODELS, SEEDS, model_seeds
        from run_v3_comm_eval import design as communication
        from run_v3_core_eval import validation_design, design as core
        from run_v3_pybullet import design as bullet

        self.assertEqual(len(MODELS), 27)
        self.assertEqual(sum(len(model_seeds(name, SEEDS)) for name in MODELS), 107)
        val = list(validation_design(SEEDS))
        self.assertEqual(len(val), 300)
        self.assertEqual({x["model"] for x in val}, {"tgsr_mixed", "tgsr_strict_h"})
        for name, modes in (("syncrev_m", {"makespan"}), ("abl_no_swiglu", {"horizon","makespan"}),
                            ("tgsr_strict_h", {"horizon","makespan"})):
            self.assertEqual({x["settings"]["mode"] for x in core([name], SEEDS) if x["suite"]=="standard"}, modes)
        comm = list(communication(["tgsr_mixed","syncrev_m","h1_cosy_m","pcfa"], SEEDS))
        self.assertEqual(sum(x["protocol"]=="oracle" for x in comm), 16)
        learned = [x for x in comm if x["suite"]=="budget" and x["protocol"]=="learned_soft"]
        self.assertEqual(len(learned), 45)
        shared = [x for x in bullet(["tgsr_mixed","pcfa"], SEEDS) if x["suite"]=="shared"]
        self.assertEqual({x["mode"] for x in shared if x["loss"] > 0}, {"horizon","makespan"})
        self.assertEqual({x["protocol"] for x in shared if x["loss"] > 0}, {"severe","generic"})

    def test_cell_resume_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []

            def produce():
                calls.append(1)
                return {"values": [3, 4]}

            for _ in range(2):
                self.assertEqual(
                    cell(root, "sample", {"seed": 5}, produce), {"values": [3, 4]}
                )
            self.assertEqual(calls, [1])
            p = next((root / "sample").glob("*.json"))
            r = json.loads(p.read_text())
            r["result"]["values"] = [9]
            p.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                cell(root, "sample", {"seed": 5}, produce)

    def test_analysis_uses_paired_missions_and_cost_preserving_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("pcfa", "greedy"):
                spec = dict(
                    suite="standard",
                    model=name,
                    train_seed=None,
                    settings=dict(
                        n_agents=5,
                        n_tasks=6,
                        mode="horizon",
                        horizon=16.0,
                        layout="rooms",
                    ),
                    first=200001,
                    count=3,
                )
                evaluate(root, spec, "cpu")
            spec = dict(
                suite="deletion",
                model="pcfa",
                train_seed=None,
                protocol="severe",
                first=300001,
                count=1,
            )
            rows = cell(
                root,
                "comm",
                spec,
                lambda: [
                    replay(
                        300001,
                        "pcfa",
                        "severe",
                        dict(gamma=1.0, p_silent=0.3, budget=8),
                    )
                ],
            )
            self.assertTrue(rows[0]["noop_exact"])
            self.assertGreater(len(rows[0]["interventions"]), 0)
            analyze(root)
            stats = json.loads((root / "analysis/statistics.json").read_text())
            wt = next(
                x for x in stats["paired"] if x["metric"] == "weighted_throughput"
            )
            self.assertTrue(wt["lattice"])
            self.assertEqual(wt["missions"], 3)
            self.assertEqual(stats["resamples"], 100000)
            self.assertEqual({x["metric"] for x in stats["deletions"]}, {"delta_time", "delta_contacts", "delta_tasks"})
            for item in stats["deletions"]:
                self.assertEqual(len(item["cluster_ci95"]), 2)
