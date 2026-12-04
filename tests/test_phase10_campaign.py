import contextlib
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_phase10_ablations as runner
from analyze_phase10_ablations import analyze_runs
from rl.experiment_provenance import CampaignGuard


REPOSITORY = Path(__file__).resolve().parents[1]


def _git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), *args], stderr=subprocess.PIPE
    ).decode("utf-8")


class CampaignGitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = (Path(self.temporary.name) / "repository").resolve()
        subprocess.check_call(
            ["git", "clone", "--quiet", "--local", "--shared", "--no-checkout",
             str(REPOSITORY), str(self.root)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        _git(self.root, "config", "core.sparseCheckout", "true")
        patterns = self.root / ".git" / "info" / "sparse-checkout"
        patterns.write_text(
            "/run_phase10_ablations.py\n/configs/ppo_full_training.json\n",
            encoding="utf-8",
        )
        _git(self.root, "read-tree", "-mu", "HEAD")
        self.assertEqual(_git(self.root, "status", "--porcelain"), "")

    def guard(self, require_clean=True):
        return CampaignGuard(
            self.root, self.root / "results" / "phase10_ablations" / "campaign_test",
            require_clean, {"experiments": ["A_control", "B_mixed"], "max_episodes": 1},
        )

    def test_reproduces_legacy_clean_check_failure_after_first_output(self):
        runner._validate_tree_status(_git(self.root, "status", "--porcelain"), True)
        output = self.root / "results" / "bounded_smoke.json"
        output.parent.mkdir()
        output.write_text('{"episodes":1,"transitions":1}', encoding="utf-8")
        dirty = _git(self.root, "status", "--porcelain", "--untracked-files=all")
        self.assertIn("bounded_smoke.json", dirty)
        with self.assertRaisesRegex(RuntimeError, "initially clean"):
            runner._validate_tree_status(dirty, True)

    def test_clean_initial_snapshot_and_expected_outputs_remain_honest(self):
        guard = self.guard()
        self.assertTrue(guard.initial["working_tree_clean"])
        second = guard.verify()
        self.assertFalse(second["working_tree_clean"])
        self.assertIn("campaign_metadata.json", second["git_status_porcelain"])
        self.assertEqual(second["source_sha256"], guard.initial["source_sha256"])

    def test_consecutive_runs_allow_only_their_own_outputs(self):
        guard = self.guard()
        completed = []
        for arm in ("A_control", "B_mixed", "C_decay"):
            directory = runner._create_run_directory(
                arm, 1234, run_id="bounded", root=guard.output_root
            )
            path = directory / "run_summary.json"
            guard.write_json(path, {"episodes": 1})
            completed.append(str(directory))
            guard.record_state(completed, "running")
        snapshot = guard.record_state(completed, "completed")
        self.assertFalse(snapshot["working_tree_clean"])
        state = json.loads((guard.output_root / "campaign_state.json").read_text())
        self.assertEqual(len(state["completed_runs"]), 3)
        self.assertTrue(state["pre_campaign"]["working_tree_clean"])

    def test_unexpected_source_modification_is_rejected(self):
        guard = self.guard()
        path = self.root / "run_phase10_ablations.py"
        path.write_bytes(path.read_bytes() + b"\n# changed\n")
        with self.assertRaisesRegex(RuntimeError, "source_sha256"):
            guard.verify()

    def test_unexpected_configuration_modification_is_rejected(self):
        guard = self.guard()
        path = self.root / "configs" / "ppo_full_training.json"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(RuntimeError, "configuration_sha256"):
            guard.verify()

    def test_commit_change_is_rejected(self):
        guard = self.guard()
        original_git = guard._git

        def changed_git(*arguments):
            if arguments == ("rev-parse", "HEAD"):
                return b"different-commit\n"
            return original_git(*arguments)

        with patch.object(guard, "_git", side_effect=changed_git):
            with self.assertRaisesRegex(RuntimeError, "git_commit"):
                guard.verify()

    def test_initially_dirty_tree_is_rejected_without_creating_outputs(self):
        (self.root / "unexpected.txt").write_text("dirty", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "initially clean"):
            self.guard()
        self.assertFalse((self.root / "results").exists())

    def test_unexpected_file_inside_campaign_is_not_implicitly_ignored(self):
        guard = self.guard()
        (guard.output_root / "unexpected.txt").write_text("not authorized", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "Unexpected working-tree change"):
            guard.verify()

    def test_preexisting_results_are_preserved_and_monitored(self):
        old = self.root / "results" / "historical.json"
        old.parent.mkdir()
        old.write_text('{"preserved":true}', encoding="utf-8")
        before = hashlib.sha256(old.read_bytes()).hexdigest()
        with self.assertWarns(RuntimeWarning):
            guard = self.guard(require_clean=False)
        guard.record_state([], "completed")
        self.assertEqual(hashlib.sha256(old.read_bytes()).hexdigest(), before)
        with self.assertRaises(ValueError):
            guard.write_json(old, {"preserved": False})
        old.write_text("external modification", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "Initial dirty file changed"):
            guard.verify()

    def test_modified_campaign_output_is_rejected(self):
        guard = self.guard()
        output = guard.output_root / "test.json"
        guard.write_json(output, {"original": True})
        output.write_text("external modification", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "outside its writer"):
            guard.verify()
        with self.assertRaisesRegex(RuntimeError, "modified campaign output"):
            guard.write_json(output, {"original": False})

    def test_existing_campaign_cannot_be_overwritten(self):
        guard = self.guard()
        with self.assertRaises(FileExistsError):
            self.guard()
        guard.verify()

    def test_main_shares_one_guard_for_multiple_arms_and_seeds(self):
        snapshots = []

        def bounded_run(arm, seed, max_episodes, max_transitions, frequency,
                        require_clean=False, campaign=None):
            snapshots.append(campaign.verify())
            directory = runner._create_run_directory(
                arm, seed, run_id="bounded", root=campaign.output_root
            )
            summary = {"episodes_executed": max_episodes, "environment_transitions": 1}
            campaign.write_json(directory / "run_summary.json", summary)
            return directory, summary

        with patch.object(runner, "ROOT", self.root), patch.object(
            runner, "RESULTS_ROOT", self.root / "results" / "phase10_ablations"
        ), patch.object(runner, "run_one", side_effect=bounded_run) as execution:
            with contextlib.redirect_stdout(io.StringIO()):
                runner.main([
                    "--experiments", "A_control", "B_mixed", "--seeds", "1234", "2345",
                    "--max-episodes", "1", "--require-clean",
                ])
        self.assertEqual(execution.call_count, 4)
        self.assertTrue(all(not row["working_tree_clean"] for row in snapshots))
        self.assertEqual(len({row["git_commit"] for row in snapshots}), 1)


class ScientificComparisonTests(unittest.TestCase):
    def _write_run(self, root, arm, seed, means, incomplete=False):
        directory = root / f"{arm}_{seed}"
        directory.mkdir()

        def cases(mean):
            return [{
                "fingerprint": "fixed-workflow", "delay": 0.0, "size": 10,
                "source": "synthetic", "topology": "narrow",
                "makespan": mean, "completed": not incomplete, "truncated": incomplete,
            }]

        baseline = {policy: {"per_case": cases(100.0)} for policy in (
            "fcfs", "sjf", "independent_fcfs_min_finish",
            "independent_sjf_min_finish", "joint_min_finish",
        )}
        validation = [{"after_episode": index, "per_case": cases(mean)}
                      for index, mean in means]
        payloads = {
            "pre_execution_metadata.json": {
                "validation_manifest": {"sha256": "fixed-grid"},
                "pre_campaign": {
                    "source_sha256": {"runner.py": "fixed-source"},
                    "configuration_sha256": {"config.json": "fixed-configuration"},
                },
            },
            "run_summary.json": {
                "experiment": arm, "seed": seed, "wall_clock_seconds": 10.0,
                "baseline_wall_clock_seconds": 1.0,
                "training_and_validation_wall_clock_seconds": 9.0,
            },
            "training_log.json": [{
                "transitions": 10, "completion_rate": 1.0,
                "truncated": False, "ppo_update_performed": True,
            }] * means[-1][0],
            "validation_log.json": validation,
            "baseline_validation.json": baseline,
        }
        for filename, payload in payloads.items():
            (directory / filename).write_text(json.dumps(payload), encoding="utf-8")
        return directory

    def test_all_prespecified_metrics_have_known_numerical_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = []
            for seed in (1234, 2345, 3456):
                runs.append(self._write_run(
                    root, "A_control", seed,
                    [(episode, 90.0 if episode == 25 else 100.0)
                     for episode in range(25, 1001, 25)],
                ))
                runs.append(self._write_run(
                    root, "B_mixed", seed,
                    [(episode, 80.0 if episode == 25 else 90.0)
                     for episode in range(25, 1001, 25)],
                ))
            result = analyze_runs(runs)
        arm = next(row for row in result["runs"] if row["experiment"] == "B_mixed")
        self.assertEqual(arm["best"]["mean_makespan_completed"], 80.0)
        self.assertEqual(arm["final"]["mean_makespan_completed"], 90.0)
        self.assertEqual(arm["median_final_nine_mean_makespan"], 90.0)
        self.assertEqual(arm["best_to_final_degradation_seconds"], 10.0)
        self.assertEqual(arm["best_to_final_degradation_percent"], 12.5)
        self.assertEqual(arm["paired_vs_strongest_heuristic"]["improvement_percent"], 10.0)
        self.assertEqual(arm["environment_transitions"], 10000)
        self.assertEqual(arm["ppo_updates"], 1000)
        self.assertEqual(arm["training_truncation_rate"], 0.0)
        self.assertEqual(arm["validation_all_checkpoints"]["completion_rate"], 1.0)
        self.assertEqual(result["cross_seed_variability"]["B_mixed"]["sample_standard_deviation"], 0.0)
        self.assertTrue(result["paired_vs_A_control"]["B_mixed"]["screening_pass"])
        self.assertTrue(result["paired_vs_A_control"]["B_mixed"]["sustained_performance_pass"])

    def test_smoke_data_cannot_pass_full_campaign_criteria(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [self._write_run(root, arm, 1234, [(1, 90.0)])
                    for arm in ("A_control", "B_mixed")]
            result = analyze_runs(runs)
        self.assertIsNone(result["runs"][0]["median_final_nine_mean_makespan"])
        self.assertIsNone(result["paired_vs_A_control"]["B_mixed"]["screening_pass"])
        self.assertIsNone(result["cross_seed_variability"]["A_control"]["sample_standard_deviation"])

    def test_mismatched_cases_and_baselines_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            control = self._write_run(root, "A_control", 1234, [(1, 100.0)])
            treatment = self._write_run(root, "B_mixed", 1234, [(1, 90.0)])
            path = treatment / "validation_log.json"
            payload = json.loads(path.read_text())
            payload[0]["per_case"][0]["fingerprint"] = "different"
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "fixed baseline grid"):
                analyze_runs([control, treatment])

    def test_mismatched_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            control = self._write_run(root, "A_control", 1234, [(1, 100.0)])
            treatment = self._write_run(root, "B_mixed", 1234, [(1, 90.0)])
            path = treatment / "pre_execution_metadata.json"
            payload = json.loads(path.read_text())
            payload["pre_campaign"]["configuration_sha256"]["config.json"] = "changed"
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "campaign configurations"):
                analyze_runs([control, treatment])


if __name__ == "__main__":
    unittest.main()
