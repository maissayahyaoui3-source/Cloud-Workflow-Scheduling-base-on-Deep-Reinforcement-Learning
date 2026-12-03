import tempfile
import unittest
from pathlib import Path

from Envs.edge_cloud_simulator import EdgeCloudSimulator, Node
from Envs.wfcommons_importer import (
    ImportedWorkflow,
    Provenance,
    ResourceProfile,
    Task,
    Dependency,
    import_montage_workflow,
)
from Envs.workflow_extractor import (
    WorkflowExtractionError,
    compute_source_hash,
    extract_connected_subgraph,
    extract_dependency_closure,
    extract_topological_prefix,
    workflows_are_distinct,
)

DATASET_PATH = Path("datasets/pegasus/montage.json")


def _fake_dataset_path(tmp_path):
    """A tiny stand-in file so compute_source_hash has something to read."""
    path = Path(tmp_path) / "fake.json"
    path.write_text("{}", encoding="utf-8")
    return path


def _build_imported_workflow(tasks, dependencies, seed=0):
    provenance = Provenance(
        source_path="fake.json",
        workflow_name="unit-test-workflow",
        schema_version="1.6",
        created_at="2024-01-01T00:00:00Z",
        author="tester",
        runtime_system={"name": "Pegasus", "version": "4.9.3"},
        recorded_makespan_seconds=None,
        original_task_count=len(tasks),
        excluded_task_count=0,
        imported_task_count=len(tasks),
        dependency_count=len(dependencies),
        resource_profile=ResourceProfile(),
        resource_assignment_seed=seed,
    )
    return ImportedWorkflow(tasks=list(tasks), dependencies=list(dependencies), provenance=provenance)


def _diamond_workflow():
    # a -> b -> d
    # a -> c -> d
    tasks = [
        Task("a", 1.0, 1.0, 1.0),
        Task("b", 2.0, 1.0, 1.0),
        Task("c", 3.0, 1.0, 1.0),
        Task("d", 4.0, 1.0, 1.0),
    ]
    deps = [
        Dependency("a", "b", 10.0),
        Dependency("a", "c", 20.0),
        Dependency("b", "d", 30.0),
        Dependency("c", "d", 40.0),
    ]
    return _build_imported_workflow(tasks, deps)


def _chain_of_ten():
    tasks = [Task(f"t{i}", float(i + 1), 1.0, 1.0) for i in range(10)]
    deps = [Dependency(f"t{i}", f"t{i + 1}", float(i * 5)) for i in range(9)]
    return _build_imported_workflow(tasks, deps)


class ConnectedSubgraphExtractionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = _fake_dataset_path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_deterministic_with_identical_seed(self):
        workflow = _chain_of_ten()
        first = extract_connected_subgraph(workflow, self.path, target_size=5, seed=3)
        second = extract_connected_subgraph(workflow, self.path, target_size=5, seed=3)
        self.assertEqual(
            [t.task_id for t in first.tasks], [t.task_id for t in second.tasks]
        )
        self.assertEqual(
            [(d.parent, d.child) for d in first.dependencies],
            [(d.parent, d.child) for d in second.dependencies],
        )

    def test_preserves_original_task_ids_durations_and_resources(self):
        workflow = _diamond_workflow()
        extracted = extract_connected_subgraph(workflow, self.path, target_size=4, seed=1)
        original_by_id = {t.task_id: t for t in workflow.tasks}
        for task in extracted.tasks:
            original = original_by_id[task.task_id]
            self.assertEqual(task.duration, original.duration)
            self.assertEqual(task.cpu, original.cpu)
            self.assertEqual(task.memory, original.memory)

    def test_preserves_internal_dependencies_and_payloads(self):
        workflow = _diamond_workflow()
        extracted = extract_connected_subgraph(workflow, self.path, target_size=4, seed=1)
        pairs = {(d.parent, d.child): d.data_size for d in extracted.dependencies}
        self.assertEqual(pairs, {
            ("a", "b"): 10.0, ("a", "c"): 20.0, ("b", "d"): 30.0, ("c", "d"): 40.0,
        })

    def test_extracted_dag_is_acyclic_and_runs_in_simulator(self):
        workflow = _diamond_workflow()
        extracted = extract_connected_subgraph(workflow, self.path, target_size=4, seed=2)
        node = Node("n", "edge", cpu_capacity=10, memory_capacity=10)
        metrics = EdgeCloudSimulator([node], extracted.tasks, extracted.dependencies).run()
        self.assertEqual(metrics["completed_tasks"], 4)

    def test_boundary_dependencies_are_reported_not_discarded(self):
        workflow = _diamond_workflow()
        extracted = extract_connected_subgraph(workflow, self.path, target_size=3, seed=5)
        selected_ids = {t.task_id for t in extracted.tasks}
        expected_boundary_pairs = {
            (dep.parent, dep.child)
            for dep in workflow.dependencies
            if (dep.parent in selected_ids) != (dep.child in selected_ids)
        }
        reported_pairs = {
            (b.parent, b.child) for b in extracted.provenance.boundary_dependencies
        }
        self.assertEqual(expected_boundary_pairs, reported_pairs)
        if expected_boundary_pairs:
            self.assertTrue(extracted.provenance.external_input_assumption)

    def test_invalid_target_size_is_rejected(self):
        workflow = _chain_of_ten()
        with self.assertRaises(WorkflowExtractionError):
            extract_connected_subgraph(workflow, self.path, target_size=0, seed=0)

    def test_target_size_exceeding_component_is_reported_not_forced(self):
        workflow = _diamond_workflow()
        extracted = extract_connected_subgraph(workflow, self.path, target_size=100, seed=0)
        self.assertEqual(extracted.provenance.actual_task_count, 4)
        self.assertIsNotNone(extracted.provenance.size_limitation)

    def test_full_workflow_extraction(self):
        workflow = _chain_of_ten()
        extracted = extract_connected_subgraph(workflow, self.path, target_size=10, seed=9)
        self.assertEqual(extracted.provenance.actual_task_count, 10)
        self.assertEqual(len(extracted.dependencies), 9)

    def test_provenance_is_complete(self):
        workflow = _diamond_workflow()
        extracted = extract_connected_subgraph(workflow, self.path, target_size=4, seed=1)
        provenance = extracted.provenance
        self.assertEqual(provenance.source_dataset_sha256, compute_source_hash(self.path))
        self.assertEqual(provenance.extraction_strategy, "connected_subgraph")
        self.assertEqual(provenance.extraction_seed, 1)
        self.assertEqual(provenance.target_task_count, 4)
        self.assertEqual(provenance.actual_task_count, 4)
        self.assertEqual(provenance.preserved_edge_count, 4)
        self.assertEqual(provenance.resource_assignment_seed, workflow.provenance.resource_assignment_seed)
        self.assertGreater(provenance.total_reference_runtime_seconds, 0)
        self.assertGreater(provenance.weighted_critical_path_seconds, 0)
        self.assertGreater(provenance.total_dependency_payload_bytes, 0)
        self.assertEqual(provenance.connected_components, 1)

    def test_duplicate_extractions_are_detected(self):
        workflow = _chain_of_ten()
        a = extract_connected_subgraph(workflow, self.path, target_size=5, seed=1)
        b = extract_connected_subgraph(workflow, self.path, target_size=5, seed=1)
        self.assertFalse(workflows_are_distinct(a, b))

    def test_different_seeds_usually_produce_distinct_workloads(self):
        workflow = _chain_of_ten()
        a = extract_connected_subgraph(workflow, self.path, target_size=4, seed=1)
        b = extract_connected_subgraph(workflow, self.path, target_size=4, seed=99)
        self.assertTrue(workflows_are_distinct(a, b))


class TopologicalPrefixExtractionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = _fake_dataset_path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_deterministic_prefix(self):
        workflow = _chain_of_ten()
        first = extract_topological_prefix(workflow, self.path, target_size=5)
        second = extract_topological_prefix(workflow, self.path, target_size=5)
        self.assertEqual(
            [t.task_id for t in first.tasks], [t.task_id for t in second.tasks]
        )

    def test_root_overrepresentation_on_wide_dag(self):
        tasks = [Task(f"root{i}", 1.0, 1.0, 1.0) for i in range(5)] + [Task("sink", 1.0, 1.0, 1.0)]
        deps = [Dependency(f"root{i}", "sink", 1.0) for i in range(5)]
        workflow = _build_imported_workflow(tasks, deps)
        extracted = extract_topological_prefix(workflow, self.path, target_size=3)
        self.assertEqual(len(extracted.dependencies), 0)


class DependencyClosureExtractionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = _fake_dataset_path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_closure_includes_all_transitive_predecessors(self):
        workflow = _diamond_workflow()
        extracted = extract_dependency_closure(workflow, self.path, ["d"])
        self.assertEqual({t.task_id for t in extracted.tasks}, {"a", "b", "c", "d"})
        self.assertIsNotNone(extracted.provenance.size_limitation)

    def test_unknown_target_task_is_rejected(self):
        workflow = _diamond_workflow()
        with self.assertRaises(WorkflowExtractionError):
            extract_dependency_closure(workflow, self.path, ["does-not-exist"])

    def test_empty_target_list_is_rejected(self):
        workflow = _diamond_workflow()
        with self.assertRaises(WorkflowExtractionError):
            extract_dependency_closure(workflow, self.path, [])


class RealDatasetExtractionSmokeTests(unittest.TestCase):
    """Minimal checks against the real imported Montage workflow."""

    @classmethod
    def setUpClass(cls):
        cls.imported = import_montage_workflow(DATASET_PATH, resource_seed=7)

    def test_connected_subgraph_of_fifty_tasks_is_schedulable(self):
        extracted = extract_connected_subgraph(
            self.imported, DATASET_PATH, target_size=50, seed=1
        )
        self.assertEqual(extracted.provenance.actual_task_count, 50)
        self.assertEqual(extracted.provenance.connected_components, 1)
        node = Node("n", "edge", cpu_capacity=1000, memory_capacity=1000)
        metrics = EdgeCloudSimulator([node], extracted.tasks, extracted.dependencies).run()
        self.assertEqual(metrics["completed_tasks"], 50)

    def test_source_hash_matches_real_dataset_file(self):
        extracted = extract_connected_subgraph(
            self.imported, DATASET_PATH, target_size=10, seed=1
        )
        self.assertEqual(
            extracted.provenance.source_dataset_sha256,
            compute_source_hash(DATASET_PATH),
        )


if __name__ == "__main__":
    unittest.main()
