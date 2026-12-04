import math
import unittest
from pathlib import Path

from Envs.edge_cloud_simulator import EdgeCloudSimulator, Node
from Envs.wfcommons_importer import (
    ExclusionRecord,
    ResourceProfile,
    WfCommonsImportError,
    assign_synthetic_resources,
    import_montage_workflow,
)

DATASET_PATH = Path("datasets/pegasus/montage.json")


class WfCommonsImporterDatasetTests(unittest.TestCase):
    """Tests against the real, committed Montage dataset."""

    @classmethod
    def setUpClass(cls):
        cls.imported = import_montage_workflow(DATASET_PATH, resource_seed=7)

    def test_counts_match_documented_dataset_statistics(self):
        provenance = self.imported.provenance
        self.assertEqual(provenance.original_task_count, 4846)
        self.assertEqual(provenance.excluded_task_count, 117)
        self.assertEqual(provenance.imported_task_count, 4729)
        self.assertEqual(provenance.dependency_count, 12849)
        self.assertEqual(len(self.imported.tasks), 4729)
        self.assertEqual(len(self.imported.dependencies), 12849)

    def test_excluded_tasks_are_isolated_zero_runtime_records(self):
        self.assertEqual(len(self.imported.provenance.excluded_tasks), 117)
        for record in self.imported.provenance.excluded_tasks:
            self.assertIsInstance(record, ExclusionRecord)
            self.assertIn("isolated", record.reason)

    def test_task_ids_are_preserved_strings_and_unique(self):
        ids = [task.task_id for task in self.imported.tasks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(isinstance(task_id, str) for task_id in ids))
        self.assertIn("mProject_ID0000001", ids)

    def test_durations_are_measured_runtimes_not_rescaled(self):
        task_by_id = {task.task_id: task for task in self.imported.tasks}
        self.assertAlmostEqual(task_by_id["mProject_ID0000001"].duration, 26.864)

    def test_synthetic_resources_are_positive_and_within_profile(self):
        profile = self.imported.provenance.resource_profile
        for task in self.imported.tasks:
            self.assertGreater(task.cpu, 0)
            self.assertGreater(task.memory, 0)
            self.assertGreaterEqual(task.cpu, profile.cpu_min)
            self.assertLessEqual(task.cpu, profile.cpu_max)
            self.assertGreaterEqual(task.memory, profile.memory_min)
            self.assertLessEqual(task.memory, profile.memory_max)

    def test_dependency_payload_is_sum_of_shared_files(self):
        dependency_by_pair = {
            (dep.parent, dep.child): dep for dep in self.imported.dependencies
        }
        pair = ("mProject_ID0000057", "mDiffFit_ID0000687")
        self.assertIn(pair, dependency_by_pair)
        self.assertGreater(dependency_by_pair[pair].data_size, 0)

    def test_provenance_records_source_and_recorded_makespan(self):
        provenance = self.imported.provenance
        self.assertEqual(provenance.workflow_name, "montage-0")
        self.assertEqual(provenance.schema_version, "1.6")
        self.assertEqual(provenance.recorded_makespan_seconds, 7109.0)
        self.assertEqual(provenance.source_path, str(DATASET_PATH))

    def test_imported_dag_is_acyclic_and_tasks_run_in_simulator(self):
        # Use a small node whose capacity comfortably exceeds the default
        # synthetic resource profile maxima, scheduling a bounded prefix of
        # the workflow to keep this test fast.
        subset_ids = {task.task_id for task in self.imported.tasks[:50]}
        tasks = [t for t in self.imported.tasks if t.task_id in subset_ids]
        dependencies = [
            d for d in self.imported.dependencies
            if d.parent in subset_ids and d.child in subset_ids
        ]
        node = Node("single", "edge", cpu_capacity=1000, memory_capacity=1000)
        simulator = EdgeCloudSimulator([node], tasks, dependencies)
        metrics = simulator.run()
        self.assertEqual(metrics["completed_tasks"], len(tasks))

    def test_dataset_is_never_modified_on_disk(self):
        before = DATASET_PATH.read_bytes()
        import_montage_workflow(DATASET_PATH, resource_seed=1)
        after = DATASET_PATH.read_bytes()
        self.assertEqual(before, after)


class WfCommonsImporterUnitTests(unittest.TestCase):
    """Tests using small synthetic workflow objects, not the full dataset."""

    @staticmethod
    def _wfcommons_doc(spec_tasks, exec_tasks, files=None):
        return {
            "name": "unit-test-workflow",
            "schemaVersion": "1.6",
            "createdAt": "2024-01-01T00:00:00Z",
            "author": {"name": "tester"},
            "runtimeSystem": {"name": "Pegasus", "version": "4.9.3"},
            "workflow": {
                "specification": {"tasks": spec_tasks, "files": files or []},
                "execution": {
                    "makespanInSeconds": 10.0,
                    "tasks": exec_tasks,
                    "machines": [],
                },
            },
        }

    def _write(self, tmp_path, doc):
        path = Path(tmp_path) / "sample.json"
        import json
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path

    def test_resource_assignment_is_deterministic_and_order_independent(self):
        ids = ["a", "b", "c"]
        profile = ResourceProfile()
        first = assign_synthetic_resources(ids, profile, seed=42)
        second = assign_synthetic_resources(list(reversed(ids)), profile, seed=42)
        self.assertEqual(first, second)
        third = assign_synthetic_resources(ids, profile, seed=43)
        self.assertNotEqual(first, third)

    def test_different_resource_profiles_are_isolated(self):
        ids = ["a"]
        narrow = ResourceProfile(name="narrow", cpu_min=1, cpu_max=1.0001, memory_min=1, memory_max=1.0001)
        wide = ResourceProfile(name="wide", cpu_min=10, cpu_max=20, memory_min=10, memory_max=20)
        narrow_values = assign_synthetic_resources(ids, narrow, seed=0)
        wide_values = assign_synthetic_resources(ids, wide, seed=0)
        self.assertAlmostEqual(narrow_values["a"][0], 1.0, places=3)
        self.assertGreaterEqual(wide_values["a"][0], 10)

    def test_duplicate_specification_ids_are_rejected(self):
        spec = [
            {"id": "x", "name": "x", "children": [], "parents": [], "inputFiles": [], "outputFiles": []},
            {"id": "x", "name": "x2", "children": [], "parents": [], "inputFiles": [], "outputFiles": []},
        ]
        exec_tasks = [{"id": "x", "runtimeInSeconds": 1.0}]
        doc = self._wfcommons_doc(spec, exec_tasks)
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            with self.assertRaisesRegex(WfCommonsImportError, "not unique"):
                import_montage_workflow(path)

    def test_missing_execution_record_is_rejected(self):
        spec = [
            {"id": "x", "name": "x", "children": [], "parents": [], "inputFiles": [], "outputFiles": []},
        ]
        doc = self._wfcommons_doc(spec, [])
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            with self.assertRaisesRegex(WfCommonsImportError, "no matching"):
                import_montage_workflow(path)

    def test_inconsistent_parent_child_edges_are_rejected(self):
        spec = [
            {"id": "a", "name": "a", "children": ["b"], "parents": [], "inputFiles": [], "outputFiles": []},
            {"id": "b", "name": "b", "children": [], "parents": [], "inputFiles": [], "outputFiles": []},
        ]
        exec_tasks = [
            {"id": "a", "runtimeInSeconds": 1.0},
            {"id": "b", "runtimeInSeconds": 1.0},
        ]
        doc = self._wfcommons_doc(spec, exec_tasks)
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            with self.assertRaisesRegex(WfCommonsImportError, "inconsistent edge"):
                import_montage_workflow(path)

    def test_unknown_file_reference_is_rejected(self):
        spec = [
            {"id": "a", "name": "a", "children": [], "parents": [], "inputFiles": [], "outputFiles": ["missing.dat"]},
        ]
        exec_tasks = [{"id": "a", "runtimeInSeconds": 1.0}]
        doc = self._wfcommons_doc(spec, exec_tasks, files=[])
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            with self.assertRaisesRegex(WfCommonsImportError, "unknown file"):
                import_montage_workflow(path)

    def test_invalid_runtime_is_rejected(self):
        spec = [
            {"id": "a", "name": "a", "children": [], "parents": [], "inputFiles": [], "outputFiles": []},
        ]
        exec_tasks = [{"id": "a", "runtimeInSeconds": -1.0}]
        doc = self._wfcommons_doc(spec, exec_tasks)
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            with self.assertRaisesRegex(WfCommonsImportError, "invalid runtimeInSeconds"):
                import_montage_workflow(path)

    def test_unsupported_schema_version_is_rejected(self):
        spec = [{"id": "a", "name": "a", "children": [], "parents": [], "inputFiles": [], "outputFiles": []}]
        exec_tasks = [{"id": "a", "runtimeInSeconds": 1.0}]
        doc = self._wfcommons_doc(spec, exec_tasks)
        doc["schemaVersion"] = "9.9"
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            with self.assertRaisesRegex(WfCommonsImportError, "unsupported WfCommons schema version"):
                import_montage_workflow(path)

    def test_isolated_zero_runtime_task_excluded_by_default(self):
        spec = [
            {"id": "isolated", "name": "isolated", "children": [], "parents": [], "inputFiles": [], "outputFiles": []},
            {"id": "a", "name": "a", "children": ["b"], "parents": [], "inputFiles": [], "outputFiles": []},
            {"id": "b", "name": "b", "children": [], "parents": ["a"], "inputFiles": [], "outputFiles": []},
        ]
        exec_tasks = [
            {"id": "isolated", "runtimeInSeconds": 0.0},
            {"id": "a", "runtimeInSeconds": 1.0, "avgCPU": 10.0, "machines": ["m1"]},
            {"id": "b", "runtimeInSeconds": 1.0, "avgCPU": 10.0, "machines": ["m1"]},
        ]
        doc = self._wfcommons_doc(spec, exec_tasks)
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            imported = import_montage_workflow(path)
        self.assertEqual(imported.provenance.excluded_task_count, 1)
        self.assertEqual(imported.provenance.imported_task_count, 2)
        self.assertEqual({t.task_id for t in imported.tasks}, {"a", "b"})

    def test_non_isolated_zero_runtime_task_is_kept(self):
        spec = [
            {"id": "a", "name": "a", "children": ["b"], "parents": [], "inputFiles": [], "outputFiles": []},
            {"id": "b", "name": "b", "children": [], "parents": ["a"], "inputFiles": [], "outputFiles": []},
        ]
        exec_tasks = [
            {"id": "a", "runtimeInSeconds": 0.0, "avgCPU": 5.0, "machines": ["m1"]},
            {"id": "b", "runtimeInSeconds": 1.0, "avgCPU": 5.0, "machines": ["m1"]},
        ]
        doc = self._wfcommons_doc(spec, exec_tasks)
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            imported = import_montage_workflow(path)
        self.assertEqual(imported.provenance.excluded_task_count, 0)
        self.assertEqual({t.task_id for t in imported.tasks}, {"a", "b"})

    def test_full_import_can_be_requested_without_exclusion(self):
        spec = [
            {"id": "isolated", "name": "isolated", "children": [], "parents": [], "inputFiles": [], "outputFiles": []},
        ]
        exec_tasks = [{"id": "isolated", "runtimeInSeconds": 0.0}]
        doc = self._wfcommons_doc(spec, exec_tasks)
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            imported = import_montage_workflow(
                path, exclude_isolated_zero_runtime_tasks=False
            )
        self.assertEqual(imported.provenance.excluded_task_count, 0)
        self.assertEqual(imported.provenance.imported_task_count, 1)

    def test_dependency_payload_sums_only_shared_files(self):
        spec = [
            {
                "id": "a", "name": "a", "children": ["b"], "parents": [],
                "inputFiles": [], "outputFiles": ["f1", "f2"],
            },
            {
                "id": "b", "name": "b", "children": [], "parents": ["a"],
                "inputFiles": ["f1", "f3"], "outputFiles": [],
            },
        ]
        files = [
            {"id": "f1", "sizeInBytes": 100},
            {"id": "f2", "sizeInBytes": 200},
            {"id": "f3", "sizeInBytes": 300},
        ]
        exec_tasks = [
            {"id": "a", "runtimeInSeconds": 1.0, "avgCPU": 1.0, "machines": ["m"]},
            {"id": "b", "runtimeInSeconds": 1.0, "avgCPU": 1.0, "machines": ["m"]},
        ]
        doc = self._wfcommons_doc(spec, exec_tasks, files=files)
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            imported = import_montage_workflow(path)
        self.assertEqual(len(imported.dependencies), 1)
        self.assertEqual(imported.dependencies[0].data_size, 100.0)

    def test_cyclic_workflow_is_rejected(self):
        spec = [
            {"id": "a", "name": "a", "children": ["b"], "parents": ["b"], "inputFiles": [], "outputFiles": []},
            {"id": "b", "name": "b", "children": ["a"], "parents": ["a"], "inputFiles": [], "outputFiles": []},
        ]
        exec_tasks = [
            {"id": "a", "runtimeInSeconds": 1.0, "avgCPU": 1.0, "machines": ["m"]},
            {"id": "b", "runtimeInSeconds": 1.0, "avgCPU": 1.0, "machines": ["m"]},
        ]
        doc = self._wfcommons_doc(spec, exec_tasks)
        with tempfile_dir() as tmp_path:
            path = self._write(tmp_path, doc)
            with self.assertRaisesRegex(WfCommonsImportError, "DAG"):
                import_montage_workflow(path)

    def test_invalid_resource_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            ResourceProfile(cpu_min=2.0, cpu_max=1.0)
        with self.assertRaises(ValueError):
            ResourceProfile(memory_min=-1.0, memory_max=1.0)


class tempfile_dir:
    """Minimal context manager wrapper around tempfile.TemporaryDirectory."""

    def __enter__(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        return self._tmp.__enter__()

    def __exit__(self, *exc_info):
        return self._tmp.__exit__(*exc_info)


if __name__ == "__main__":
    unittest.main()
