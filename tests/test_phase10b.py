import json
import tempfile
import unittest
from pathlib import Path

import torch

from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
from Envs.edge_cloud_simulator import Dependency, Node, Task
from rl.features import build_candidate_features, resolve_candidates
from rl.phase10_validation import (
    build_corrected_manifest,
    build_original_workloads,
    canonical_fingerprint,
    sha256_file,
)
from rl.ppo_agent import PPOAgent, PPOConfig
from rl.rollout_buffer import RolloutBuffer, Transition
from rl.actor_critic import ActorCritic
from run_phase10_ablations import (
    build_pre_execution_metadata,
    _create_run_directory,
    _validate_tree_status,
    build_training_manifest,
)


class Phase10BValidationGridTests(unittest.TestCase):
    def test_canonical_workload_deduplication_counts_cases_across_delays(self):
        manifest = build_corrected_manifest()
        self.assertEqual(manifest["original_workload_count"], 35)
        self.assertEqual(manifest["removed_duplicate_workloads"], 3)
        self.assertEqual(manifest["unique_workload_count"], 32)
        self.assertEqual(manifest["original_case_count"], 105)
        self.assertEqual(manifest["removed_duplicate_cases"], 9)
        self.assertEqual(manifest["unique_case_count"], 96)
        groups = manifest["duplicate_groups"]
        self.assertEqual(len(groups), 3)
        self.assertTrue(all(len(group["workloads"]) == 2 for group in groups))
        self.assertEqual(
            manifest["distribution"]["unique"]["workflows_by_topology"],
            {"narrow": 15, "trace": 5, "wide": 12},
        )

    def test_canonical_fingerprints_are_not_label_based(self):
        from rl.workload_provider import synthetic_layered_dag

        narrow = synthetic_layered_dag(10, 90000, max_layer_width=5)
        wide = synthetic_layered_dag(10, 90000, max_layer_width=5)
        self.assertEqual(canonical_fingerprint(*narrow), canonical_fingerprint(*wide))


class Phase10BObservationIsolationTests(unittest.TestCase):
    def test_hidden_actual_resources_do_not_change_candidates_or_features(self):
        nodes = [Node("edge", "edge", 2.0, 2.0)]
        tasks = [Task("task", duration=1.0, cpu=1.0, memory=1.0)]
        env_a = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission")
        env_b = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission")
        observation_a = env_a.reset(nodes, tasks, [])
        observation_b = env_b.reset(nodes, tasks, [])

        env_b.sim.nodes["edge"].available_cpu = 0.25
        candidates_a = env_a.get_candidate_actions()
        candidates_b = env_b.get_candidate_actions()
        self.assertEqual(observation_a["time"], observation_b["time"])
        self.assertEqual(candidates_a, candidates_b)

        features_a = build_candidate_features(
            env_a.sim, resolve_candidates(env_a.sim, candidates_a)
        )
        features_b = build_candidate_features(
            env_b.sim, resolve_candidates(env_b.sim, candidates_b)
        )
        self.assertEqual(features_a, features_b)
        actor_critic = ActorCritic(features_a["feature_dim"], features_a["global_dim"])
        tensor_a = torch.tensor(features_a["candidate_features"], dtype=torch.float32)
        global_a = torch.tensor(features_a["global_features"], dtype=torch.float32)
        tensor_b = torch.tensor(features_b["candidate_features"], dtype=torch.float32)
        global_b = torch.tensor(features_b["global_features"], dtype=torch.float32)
        logits_a, value_a = actor_critic(tensor_a, global_a)
        logits_b, value_b = actor_critic(tensor_b, global_b)
        self.assertTrue(torch.equal(logits_a, logits_b))
        self.assertTrue(torch.equal(value_a, value_b))

        admitted = env_a.step(0)
        rejected = env_b.step(0)
        self.assertTrue(admitted.info["admitted"])
        self.assertFalse(rejected.info["admitted"])
        self.assertEqual(rejected.info["reason"], "insufficient_actual_cpu")

    def test_pessimistic_observations_preserve_legacy_candidate_sets(self):
        nodes = [Node("edge", "edge", 2.0, 2.0)]
        tasks = [Task(f"t{i}", duration=2.0, cpu=1.0, memory=1.0) for i in range(3)]
        dependencies = [Dependency("t0", "t2"), Dependency("t1", "t2")]
        observed = EdgeCloudSchedulingEnv(
            observation_mode="observed_only_admission"
        )
        legacy = EdgeCloudSchedulingEnv(observation_mode="legacy_intersection")
        observed_obs = observed.reset(nodes, tasks, dependencies, observation_delay=5.0)
        legacy_obs = legacy.reset(nodes, tasks, dependencies, observation_delay=5.0)
        while not observed_obs["done"]:
            for env in (observed, legacy):
                for node_id, state in env.sim.nodes.items():
                    self.assertLessEqual(
                        env.sim._observed_cpu[node_id], state.available_cpu
                    )
                    self.assertLessEqual(
                        env.sim._observed_memory[node_id], state.available_memory
                    )
            candidates_observed = observed.get_candidate_actions()
            candidates_legacy = legacy.get_candidate_actions()
            self.assertEqual(candidates_observed, candidates_legacy)
            self.assertTrue(candidates_observed)
            action = 0
            observed_result = observed.step(action)
            legacy_result = legacy.step(action)
            observed_obs = observed_result.observation
            legacy_obs = legacy_result.observation

    def test_legacy_intersection_mode_remains_available(self):
        nodes = [Node("edge", "edge", 2.0, 2.0)]
        tasks = [Task("task", duration=1.0, cpu=1.0, memory=1.0)]
        env = EdgeCloudSchedulingEnv(observation_mode="legacy_intersection")
        env.reset(nodes, tasks, [])
        env.sim.nodes["edge"].available_cpu = 0.25
        self.assertEqual(env.get_candidate_actions(), [])


class Phase10BReproducibilityTests(unittest.TestCase):
    def test_sha256_hash_tracks_configuration_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"learning_rate": 0.0003}), encoding="utf-8")
            first = sha256_file(path)
            path.write_text(json.dumps({"learning_rate": 0.00003}), encoding="utf-8")
            self.assertNotEqual(first, sha256_file(path))

    def test_pre_execution_metadata_captures_cleanliness_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            manifest = directory / "training_workloads.json"
            effective = directory / "effective_configuration.json"
            manifest.write_text('[{"fingerprint":"abc"}]', encoding="utf-8")
            effective.write_text('{"learning_rate":0.0003}', encoding="utf-8")
            manifest_hash = sha256_file(manifest)
            metadata = build_pre_execution_metadata(
                "A_control", 1234, "test-commit", " M source.py\n",
                manifest, effective, {"learning_rate": 0.0003},
                1, None, 25,
            )
        self.assertEqual(metadata["git_commit"], "test-commit")
        self.assertFalse(metadata["working_tree_clean_before_execution"])
        self.assertEqual(metadata["python_version"], __import__("sys").version)
        self.assertEqual(metadata["pytorch_version"], str(torch.__version__))
        self.assertEqual(
            metadata["training_workload_manifest"]["sha256"],
            manifest_hash,
        )
        self.assertIn("configs\\phase10_ablation_plan.json",
                      metadata["configuration_sha256"])
        self.assertIn("run_phase10_ablations.py", metadata["source_sha256"])

    def test_run_directories_are_isolated_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = _create_run_directory(
                "A_control", 1234, run_id="fixed-run", root=directory
            )
            self.assertTrue(output.is_dir())
            with self.assertRaises(FileExistsError):
                _create_run_directory(
                    "A_control", 1234, run_id="fixed-run", root=directory
                )
            other = _create_run_directory(
                "B_mixed", 1234, run_id="fixed-run", root=directory
            )
            self.assertNotEqual(output, other)

    def test_strict_clean_tree_mode_rejects_dirty_status(self):
        self.assertTrue(_validate_tree_status("", require_clean=True))
        with self.assertRaises(RuntimeError):
            _validate_tree_status("?? generated.txt\n", require_clean=True)
        self.assertFalse(_validate_tree_status("?? generated.txt\n", require_clean=False))

    def test_training_workloads_are_separate_from_corrected_validation(self):
        config_path = Path("configs/ppo_full_training.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["curriculum"]["machine_readable_stages"] = [
            {"name": "stage1", "episodes": 4, "size_min": 10, "size_max": 10},
            {"name": "stage2", "episodes": 8, "size_min": 20, "size_max": 30},
            {"name": "stage3", "episodes": 8, "size_min": 10, "size_max": 50},
        ]
        curriculum, manifest = build_training_manifest("B_mixed", 789, config)
        control_curriculum, _ = build_training_manifest("A_control", 789, config)
        self.assertEqual(len(curriculum), 20)
        self.assertEqual(len(manifest), 20)
        for mixed, control in zip(curriculum[:4], control_curriculum[:4]):
            self.assertEqual(mixed[0], control[0])
            self.assertEqual(
                canonical_fingerprint(mixed[1], mixed[2]),
                canonical_fingerprint(control[1], control[2]),
            )
        validation, _ = build_original_workloads()
        validation_fingerprints = {row["fingerprint"] for row in validation}
        self.assertTrue(all(
            row["workflow_fingerprint"] not in validation_fingerprints
            for row in manifest
        ))
        self.assertEqual(
            sum(row["workflow_size"] == 10 for row in manifest[4:12]), 2
        )
        self.assertEqual(
            sum("size20_30" in row["workload"] for row in manifest[4:12]), 2
        )


class Phase10BPpoDiagnosticsTests(unittest.TestCase):
    def test_update_reports_kl_clip_and_transition_diagnostics(self):
        from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv

        env = EdgeCloudSchedulingEnv()
        nodes = [Node("edge", "edge", 2.0, 2.0)]
        tasks = [Task("task", duration=1.0, cpu=1.0, memory=1.0)]
        observation = env.reset(nodes, tasks, [])
        features = build_candidate_features(
            env.sim, resolve_candidates(env.sim, observation["candidates"])
        )
        candidates = torch.tensor(features["candidate_features"], dtype=torch.float32)
        global_features = torch.tensor(features["global_features"], dtype=torch.float32)
        agent = PPOAgent(
            features["feature_dim"], features["global_dim"],
            PPOConfig(update_epochs=2), seed=13,
        )
        action, log_prob, value = agent.act(candidates, global_features)
        result = env.step(action)
        buffer = RolloutBuffer()
        buffer.add(Transition(
            candidates, global_features, action, float(log_prob), float(value),
            result.reward, result.terminated, result.truncated,
        ))
        stats = agent.update(buffer, complete_episodes=int(result.terminated))
        for key in ("approx_kl", "clip_fraction", "grad_norm", "learning_rate"):
            self.assertIn(key, stats)
            self.assertTrue(torch.isfinite(torch.tensor(stats[key])).item())
        self.assertGreaterEqual(stats["clip_fraction"], 0.0)
        self.assertLessEqual(stats["clip_fraction"], 1.0)
        self.assertEqual(stats["rollout_transitions"], 1)
        self.assertEqual(stats["complete_episodes"], 1)

    def test_saved_checkpoint_preserves_deterministic_policy(self):
        nodes = [Node("edge", "edge", 2.0, 2.0)]
        tasks = [Task("task", duration=1.0, cpu=1.0, memory=1.0)]
        env = EdgeCloudSchedulingEnv()
        observation = env.reset(nodes, tasks, [])
        features = build_candidate_features(
            env.sim, resolve_candidates(env.sim, observation["candidates"])
        )
        candidates = torch.tensor(features["candidate_features"], dtype=torch.float32)
        global_features = torch.tensor(features["global_features"], dtype=torch.float32)
        agent = PPOAgent(features["feature_dim"], features["global_dim"], seed=17)
        expected = agent.act(candidates, global_features, deterministic=True)[0]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            torch.manual_seed(101)
            agent.save(str(checkpoint))
            expected_sample = agent.act(candidates, global_features)[0]
            loaded = PPOAgent.load(str(checkpoint), restore_rng=True)
        self.assertEqual(
            loaded.act(candidates, global_features, deterministic=True)[0], expected
        )
        self.assertEqual(loaded.act(candidates, global_features)[0], expected_sample)


if __name__ == "__main__":
    unittest.main()
