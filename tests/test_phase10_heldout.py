import contextlib
import hashlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import run_phase10_heldout_evaluation as runner
from Envs.edge_cloud_simulator import Dependency, Link, Node, Task
from rl.baselines import BASELINE_POLICIES
from rl.heldout_protocol import (
    ACQUISITION, HELDOUT, ROOT, SEEDS, audit_datasets, freeze_models, parameter_hash,
    read, reconstruct, verify_files,
)
from rl.phase10_validation import canonical_fingerprint, sha256_file
from rl.ppo_agent import PPOAgent


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [Task("parent", 2, 1, 1), Task("child", 3, 1, 1)]
        self.dependencies = [Dependency("parent", "child", 100)]
        self.nodes = [Node("edge", "edge", 2, 2, 1), Node("cloud", "cloud", 4, 4, 2)]
        self.links = {("edge", "cloud"): Link(0.1, 1000)}
        self.workload = {
            "family": "synthetic", "instance": "UNIT_TEST_NOT_HELDOUT",
            "workload_id": "test", "fingerprint": canonical_fingerprint(self.tasks, self.dependencies),
            "target_size": 2, "dag_depth": 2,
        }

    def evaluate(self, policy="fcfs", agent=None, model=None):
        return runner.evaluate_case(
            self.workload, self.tasks, self.dependencies, "test", self.nodes,
            self.links, 5, policy, agent, model)

    def test_complete_metric_collection_and_timing(self):
        row = self.evaluate()
        required = {
            "family", "source_instance", "source_dataset_sha256", "workload_id",
            "workflow_fingerprint", "task_count", "dag_depth", "resource_configuration",
            "observation_delay", "policy", "ppo_seed", "checkpoint_sha256", "makespan",
            "completed_tasks", "completion_rate", "terminated", "truncated", "failure_reason",
            "mean_active_cpu_utilization", "mean_active_memory_utilization",
            "edge_tasks", "cloud_tasks", "communication_delay", "transferred_bytes",
            "scheduling_decisions", "admission_attempts", "rejected_admissions",
            "observation_wait_time", "scheduling_computation_seconds",
            "simulation_wall_clock_seconds", "placements",
        }
        self.assertTrue(required <= row.keys())
        self.assertEqual(row["completed_tasks"], 2)
        self.assertTrue(row["terminated"])
        self.assertFalse(row["truncated"])
        self.assertIsNone(row["failure_reason"])
        self.assertEqual(row["admission_attempts"], 2)
        self.assertEqual(row["edge_tasks"] + row["cloud_tasks"], 2)
        self.assertEqual(row["scheduling_decisions"], 2)
        for key in ("mean_active_cpu_utilization", "mean_active_memory_utilization"):
            self.assertTrue(0 <= row[key] <= 1)
        self.assertGreaterEqual(row["simulation_wall_clock_seconds"], row["scheduling_computation_seconds"])
        self.assertNotEqual(row["makespan"], row["simulation_wall_clock_seconds"])

    def test_all_baselines_use_identical_inputs_and_independent_environments(self):
        rows = [self.evaluate(policy) for policy in (*BASELINE_POLICIES, "random_feasible")]
        self.assertEqual({row["workflow_fingerprint"] for row in rows}, {self.workload["fingerprint"]})
        self.assertEqual({row["resource_configuration"] for row in rows}, {"test"})
        self.assertEqual({row["observation_delay"] for row in rows}, {5})
        self.assertTrue(all(row["completed_tasks"] == 2 for row in rows))
        repeat = self.evaluate()
        for key in ("makespan", "placements", "admission_attempts", "communication_delay"):
            self.assertEqual(rows[0][key], repeat[key])

    def test_random_per_case_seed_deterministic_and_condition_specific(self):
        first, second = self.evaluate("random_feasible"), self.evaluate("random_feasible")
        for key in ("makespan", "placements", "random_policy_seed"):
            self.assertEqual(first[key], second[key])
        seeds = {runner.case_seed(self.workload["fingerprint"], config, delay)
                 for config in runner.CONFIGURATIONS for delay in runner.DELAYS}
        self.assertEqual(len(seeds), 9)

    def test_deterministic_ppo_and_frozen_parameters_without_optimizer_updates(self):
        agent = PPOAgent(22, 4, seed=1234)
        before = parameter_hash(agent)
        model = {"seed": 1234, "parameter_sha256": before, "checkpoint": {"sha256": "fixture"}}
        with patch.object(agent, "update", side_effect=AssertionError("Evaluation must not train")):
            with patch.object(agent.optimizer, "step", side_effect=AssertionError("No optimizer step")):
                first = self.evaluate("ppo_C_decay_seed_1234", agent, model)
                second = self.evaluate("ppo_C_decay_seed_1234", agent, model)
        for key in ("makespan", "placements", "parameter_sha256_before", "parameter_sha256_after"):
            self.assertEqual(first[key], second[key])
        self.assertEqual(before, parameter_hash(agent))
        self.assertTrue(all(parameter.grad is None for parameter in agent.network.parameters()))

    def test_modified_model_is_rejected_before_inference(self):
        agent = PPOAgent(22, 4, seed=1234)
        model = {"seed": 1234, "parameter_sha256": parameter_hash(agent),
                 "checkpoint": {"sha256": "fixture"}}
        with torch.no_grad():
            next(agent.network.parameters()).add_(1)
        with self.assertRaisesRegex(ValueError, "Frozen parameters"):
            self.evaluate("ppo_C_decay_seed_1234", agent, model)

    def test_ppo_without_checkpoint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires a frozen"):
            self.evaluate("ppo_C_decay_seed_1234")

    def test_workload_mutation_is_rejected(self):
        self.workload["fingerprint"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Workload identity"):
            self.evaluate()

    def test_truncation_is_retained_not_success_shaped(self):
        with patch.object(runner, "MAX_DECISIONS", 1):
            row = self.evaluate()
        self.assertTrue(row["truncated"])
        self.assertFalse(row["completed"])
        self.assertEqual(row["failure_reason"], "decision_budget")
        self.assertLess(row["completion_rate"], 1)

    def test_active_interval_union_and_resource_time(self):
        self.assertEqual(runner.union_duration([(0, 3), (2, 4), (6, 8), (1, 2)]), 6)
        self.assertEqual(runner.union_duration([]), 0)
        with self.assertRaisesRegex(ValueError, "Invalid active interval"):
            runner.union_duration([(3, 2)])
        self.nodes = [Node("edge", "edge", 2, 2, 1)]
        self.links = {}
        self.tasks = [Task("a", 4, 1, 1), Task("b", 2, 1, 1)]
        self.dependencies = []
        self.workload["fingerprint"] = canonical_fingerprint(self.tasks, [])
        row = self.evaluate()
        self.assertAlmostEqual(row["mean_active_cpu_utilization"], 0.75)
        self.assertAlmostEqual(row["mean_active_memory_utilization"], 0.75)

    def test_matrix_has_fair_identical_policies_and_no_duplicate_cases(self):
        matrix = runner.matrix_cases([self.workload])
        self.assertEqual(len(matrix), 9)
        self.assertTrue(all(row["policies"] == list(runner.POLICIES) for row in matrix))
        self.assertEqual(len(runner.POLICIES), 9)
        self.assertEqual(len({(row["fingerprint"], row["configuration"], row["observation_delay"])
                              for row in matrix}), 9)

    def test_final_execution_requires_explicit_approval_before_any_dataset_loading(self):
        with patch.object(runner, "load_protocol", side_effect=AssertionError("Not allowed")):
            with self.assertRaisesRegex(ValueError, "explicitly approved"):
                runner.run_evaluation(Path("unused"))

    def test_final_execution_rejects_dirty_tree_before_model_or_data_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            path.write_text("{}")
            with patch.object(runner, "snapshot", return_value={"working_tree_clean": False}):
                with patch.object(runner, "load_protocol", side_effect=AssertionError("Not allowed")):
                    with self.assertRaisesRegex(ValueError, "clean committed"):
                        runner.run_evaluation(path, approved_sha256=sha256_file(path))

    def test_smoke_never_calls_heldout_reconstruction(self):
        models = {"models": [{"seed": seed, "parameter_sha256": "test",
                              "checkpoint": {"path": "unused", "sha256": "test"}} for seed in SEEDS]}

        class FakeGuard:
            initial = {}
            output_root = Path("unused")

            def __init__(self):
                self.writes = {}

            def verify(self):
                return {}

            def write_json(self, path, value):
                self.writes[path.name] = value

            def record_state(self, completed, stage):
                self.stage = stage

        guard = FakeGuard()
        protocol = {"models": {}, "configuration_files": {"test": {"path": "unused"}}}
        fake_result = {"completed": True, "truncated": False, "failure_reason": None,
                       "scheduling_computation_seconds": 0.1, "simulation_wall_clock_seconds": 0.2}
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(runner, "load_protocol", return_value=(
                protocol, models, {seed: object() for seed in SEEDS})))
            stack.enter_context(patch.object(runner, "development_workloads", return_value=[
                (self.workload, self.tasks, self.dependencies)]))
            stack.enter_context(patch.object(runner, "new_guard", return_value=guard))
            stack.enter_context(patch.object(runner, "file_record", return_value={}))
            stack.enter_context(patch.object(runner, "load_config", return_value=(self.nodes, [], [], self.links)))
            stack.enter_context(patch.object(runner, "parameter_hash", return_value="test"))
            stack.enter_context(patch.object(runner, "verify_files"))
            stack.enter_context(patch.object(runner, "evaluate_case", return_value=fake_result))
            stack.enter_context(patch.object(runner, "reconstruct", side_effect=AssertionError("Held-out touched")))
            stack.enter_context(patch.object(runner, "audit_datasets", side_effect=AssertionError("Held-out touched")))
            with patch.object(runner, "CONFIGURATIONS", {"test": "unused"}):
                runner.run_evaluation(Path("unused"), smoke=True)
        self.assertEqual(guard.stage, "completed")
        self.assertEqual(guard.writes["summary.json"]["evaluations"], 27)
        self.assertTrue(guard.writes["summary.json"]["development_only"])

    def test_unexpected_error_is_persisted_and_reraised(self):
        models = {"models": []}
        guard = unittest.mock.Mock()
        guard.output_root = Path("unused")
        guard.initial = {}
        protocol = {"models": {}, "configuration_files": {"test": {"path": "unused"}}}
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(runner, "load_protocol", return_value=(protocol, models, {})))
            stack.enter_context(patch.object(runner, "development_workloads", return_value=[
                (self.workload, self.tasks, self.dependencies)]))
            stack.enter_context(patch.object(runner, "new_guard", return_value=guard))
            stack.enter_context(patch.object(runner, "file_record", return_value={}))
            stack.enter_context(patch.object(runner, "verify_files"))
            stack.enter_context(patch.object(runner, "snapshot", return_value={}))
            stack.enter_context(patch.object(runner, "load_config", return_value=(self.nodes, [], [], self.links)))
            stack.enter_context(patch.object(runner, "evaluate_case", side_effect=ValueError("test error")))
            with self.assertRaisesRegex(ValueError, "test error"):
                runner.run_evaluation(Path("unused"), smoke=True)
        self.assertEqual(guard.write_json.call_args.args[0].name, "campaign_failure.json")
        self.assertEqual(guard.write_json.call_args.args[1]["error"], "test error")

    def test_cli_has_no_implicit_execution(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                runner.main([])

    def test_hash_verification_rejects_changed_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "input"
            path.write_text("original")
            record = {"path": "input", "sha256": sha256_file(path)}
            verify_files([record], root)
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_files([record], root)

    def test_frozen_source_and_configuration_drift_rejected_before_model_loading(self):
        protocol = {
            "version": "phase10d-frozen-v1", "policies": list(runner.POLICIES),
            "observation_delays": list(runner.DELAYS),
            "observation_mode": "observed_only_admission", "max_decisions": 5000,
            "max_advance_steps": 100000, "deterministic_ppo": True,
            "training_or_parameter_updates": False, "last_checkpoint_sensitivity": False,
            "models": {}, "configuration_files": {},
            "preparation_snapshot": {"source_sha256": {"source.py": "original"},
                                     "configuration_sha256": {"config.json": "original"}},
        }
        for field in ("source_sha256", "configuration_sha256"):
            current = {key: dict(value) for key, value in protocol["preparation_snapshot"].items()}
            current[field]["unexpected"] = "changed"
            with self.subTest(field=field):
                with patch.object(runner, "read", return_value=protocol):
                    with patch.object(runner, "verify_files"):
                        with patch.object(runner, "snapshot", return_value=current):
                            with self.assertRaisesRegex(ValueError, "changed after protocol freeze"):
                                runner.load_protocol(Path("unused"))

    def test_campaign_creation_keeps_strictness_and_unique_output_roots(self):
        with patch.object(runner, "CampaignGuard") as factory:
            runner.new_guard("phase10_heldout", True, {"test": True})
            first = factory.call_args.args
            runner.new_guard("phase10_heldout", True, {"test": True})
            second = factory.call_args.args
        self.assertTrue(first[2])
        self.assertNotEqual(first[1], second[1])
        self.assertEqual(first[1].parent.name, "phase10_heldout")


class FrozenSelectionTests(unittest.TestCase):
    def test_completion_first_then_mean_then_earliest_tie(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "rl").mkdir()
            (root / "rl" / "features.py").write_bytes((ROOT / "rl" / "features.py").read_bytes())
            for seed in SEEDS:
                directory = root / "fixture" / "C_decay" / f"seed_{seed}_fixture"
                directory.mkdir(parents=True)
                rows = []
                for episode in range(25, 1001, 25):
                    # Explicitly synthetic fixture scores; not experimental results.
                    complete = episode != 25
                    score = 1 if not complete else 10 if episode in (50, 75) else 20
                    rows.append({"after_episode": episode, "per_case": [
                        {"completed": complete, "makespan": score, "truncated": False}],
                        "summary": {"completed": int(complete), "mean_makespan_completed": score}})
                payloads = {
                    "validation_log.json": rows,
                    "run_summary.json": {"experiment": "C_decay", "seed": seed,
                                         "best_checkpoint_episode": 50},
                    "pre_execution_metadata.json": {"git_commit": "fixture",
                                                   "source_sha256": {}, "configuration_sha256": {}},
                    "effective_configuration.json": {}, "training_workloads.json": [],
                }
                for name, value in payloads.items():
                    (directory / name).write_text(json.dumps(value))
                PPOAgent(22, 4, seed=seed).save(str(directory / "best.pt"))
            result = freeze_models(root, Path("fixture"))
            self.assertEqual([row["selected_episode"] for row in result["models"]], [50, 50, 50])
            self.assertEqual(result["all_training_seeds"], list(SEEDS))
            self.assertFalse(result["last_checkpoint_sensitivity"])
            self.assertFalse(result["feature_normalization"]["fit_on_held_out"])

    def test_actual_three_checkpoint_identities_and_fixed_development_ranking(self):
        frozen = freeze_models()
        self.assertEqual([row["seed"] for row in frozen["models"]], list(SEEDS))
        self.assertEqual([row["selected_episode"] for row in frozen["models"]], [575, 225, 550])
        self.assertEqual(len({row["checkpoint"]["sha256"] for row in frozen["models"]}), 3)
        self.assertTrue(all(row["development_validation"]["completed"] == 96
                            for row in frozen["models"]))

    def test_reconstruct_rejects_hash_drift_without_importing_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "source").write_text("{}")
            (root / "manifest").write_text(json.dumps({
                "provenance": {"source_dataset_sha256": "incorrect"}}))
            with self.assertRaisesRegex(ValueError, "Source dataset hash"):
                reconstruct({"manifest_path": "manifest", "source_dataset_sha256": "incorrect"},
                            {"local_path": "source", "sha256": "incorrect"}, root)


class HeldoutAuditOnlyTests(unittest.TestCase):
    def test_actual_unique_matrix_provenance_overlap_and_feasibility_without_scheduling(self):
        freeze_models()
        with patch("Envs.edge_cloud_rl_env.EdgeCloudSchedulingEnv.reset",
                   side_effect=AssertionError("Audit must not schedule held-out tasks")):
            audit = audit_datasets()
        self.assertEqual(audit["index_entry_count"], 45)
        self.assertEqual(audit["valid_extracted_entries"], 44)
        self.assertEqual(audit["unique_workload_count"], 38)
        self.assertEqual(len(audit["skipped"]), 1)
        self.assertEqual(len(audit["duplicate_aliases"]), 6)
        self.assertEqual(len(audit["overlap_within_instance"]), 86)
        self.assertEqual(len(audit["static_feasibility"]), 44 * 3)
        self.assertTrue(all(row["statically_feasible"] for row in audit["static_feasibility"]))
        self.assertEqual(audit["actual_size_distribution"], {
            "10": 9, "20": 9, "26": 3, "30": 6, "40": 6, "50": 5})
        self.assertEqual(audit["training_development_overlap"], 0)
        self.assertEqual(len(runner.matrix_cases(audit["workloads"])) * len(runner.POLICIES), 3078)
        self.assertEqual(len({row["fingerprint"] for row in audit["workloads"]}), 38)

    def test_reconstruction_detects_tampered_dependency_or_resource_provenance(self):
        entry = next(row for row in read(ROOT / HELDOUT)["entries"] if row["status"] == "extracted")
        source = next(row for row in read(ROOT / ACQUISITION)["datasets"]
                      if row["family"] == entry["family"] and row["filename"] == entry["instance"])
        original = read(ROOT / entry["manifest_path"])
        for tamper in ("dependencies", "resource_seed"):
            with self.subTest(tamper=tamper), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source_path = root / source["local_path"]
                source_path.parent.mkdir(parents=True)
                source_path.write_bytes((ROOT / source["local_path"]).read_bytes())
                data = json.loads(json.dumps(original))
                if tamper == "dependencies":
                    data["dependencies"][0]["data_size"] += 1
                else:
                    data["provenance"]["resource_assignment_seed"] = 999
                manifest_path = root / entry["manifest_path"]
                manifest_path.parent.mkdir(parents=True)
                manifest_path.write_text(json.dumps(data))
                if tamper == "resource_seed":
                    with self.assertRaisesRegex(ValueError, "Resource seed"):
                        reconstruct(entry, source, root)
                else:
                    with self.assertRaisesRegex(ValueError, "Dependency/payload mismatch"):
                        reconstruct(entry, source, root)


if __name__ == "__main__":
    unittest.main()
