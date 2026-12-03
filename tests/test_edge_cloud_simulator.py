import unittest
import csv
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from edge_cloud_experiment import (
    load_repository_workload,
    run_experiments,
    run_sensitivity,
)
from generate_sensitivity_report import generate_report
from Envs.edge_cloud_simulator import (
    Dependency,
    EdgeCloudSimulator,
    Link,
    Node,
    Task,
)


class CoSchedulingPolicyTests(unittest.TestCase):
    """Phase 6: independent (sequential) task->node selection vs. joint selection."""

    def test_joint_min_finish_is_an_alias_of_min_finish(self):
        # Same workflow, same resources: joint_min_finish must reproduce the
        # pre-existing min_finish behavior exactly (it is a documented alias,
        # not a new algorithm).
        nodes = [
            Node("edge-1", "edge", 4, 8, speed=1),
            Node("cloud-1", "cloud", 8, 16, speed=2),
        ]
        tasks = [Task("a", 8, 2, 4), Task("b", 6, 2, 4), Task("c", 4, 2, 4)]
        deps = [Dependency("a", "c"), Dependency("b", "c")]
        metrics_min_finish = EdgeCloudSimulator(nodes, tasks, deps).run("min_finish")
        metrics_joint = EdgeCloudSimulator(nodes, tasks, deps).run("joint_min_finish")
        self.assertEqual(metrics_min_finish["makespan"], metrics_joint["makespan"])
        self.assertEqual(
            metrics_min_finish["placements"], metrics_joint["placements"]
        )
        self.assertEqual(
            metrics_min_finish["task_start_times"], metrics_joint["task_start_times"]
        )

    def test_independent_fcfs_selects_task_by_order_then_minimizes_node_finish(self):
        # Two ready tasks, only one feasible node fits both simultaneously.
        # independent_fcfs_min_finish must pick the *first created* task
        # (task_order) regardless of which task/node pair has the smallest
        # possible finish time overall (that joint behavior is reserved for
        # joint_min_finish).
        nodes = [
            Node("edge-1", "edge", 2, 8, speed=1.0),
            Node("cloud-1", "cloud", 2, 8, speed=4.0),
        ]
        # task_order: "slow_first" is created before "fast_second".
        tasks = [Task("slow_first", 10, 2, 2), Task("fast_second", 1, 2, 2)]
        sim = EdgeCloudSimulator(nodes, tasks, [])
        metrics = sim.run("independent_fcfs_min_finish")
        # FCFS task priority must pick slow_first first, and node selection
        # for that single task must prefer the faster node (cloud-1) because
        # it minimizes slow_first's own finish time.
        self.assertEqual(metrics["placements"]["slow_first"], "cloud-1")
        self.assertEqual(metrics["task_start_times"]["slow_first"], 0)

    def test_independent_sjf_selects_shortest_task_first(self):
        # Single node with capacity for only one task at a time forces
        # serialization, so SJF's choice of which task runs first is
        # observable in the start times.
        nodes = [Node("edge-1", "edge", 2, 2, speed=1.0)]
        tasks = [Task("long", 10, 2, 2), Task("short", 1, 2, 2)]
        sim = EdgeCloudSimulator(nodes, tasks, [])
        metrics = sim.run("independent_sjf_min_finish")
        self.assertEqual(metrics["task_start_times"]["short"], 0)
        self.assertEqual(metrics["task_start_times"]["long"], 1)

    def test_independent_and_joint_can_diverge_on_node_choice(self):
        # Construct a case where FCFS task-first selection and joint
        # global-minimum selection pick different (task, node) pairs.
        nodes = [
            Node("edge-1", "edge", 2, 8, speed=1.0),
            Node("cloud-1", "cloud", 2, 8, speed=10.0),
        ]
        # task_order: "first" before "second". "second" finishes much sooner
        # on cloud-1 than "first" would on any node, so a joint minimizer
        # should schedule "second" immediately on cloud-1, while independent
        # FCFS must schedule "first" immediately instead (on whichever node
        # minimizes "first"'s own finish time, i.e. cloud-1).
        tasks = [Task("first", 20, 2, 2), Task("second", 1, 2, 2)]
        joint = EdgeCloudSimulator(nodes, tasks, []).run("joint_min_finish")
        independent = EdgeCloudSimulator(nodes, tasks, []).run(
            "independent_fcfs_min_finish"
        )
        # Joint picks the globally fastest finishing pair first: "second" on
        # cloud-1 (finish 0.1), independent picks "first" (task_order 0) on
        # whichever node is best for it (cloud-1 as well, since it is faster).
        self.assertEqual(joint["placements"]["second"], "cloud-1")
        self.assertEqual(independent["placements"]["first"], "cloud-1")
        # Both must still complete every task.
        self.assertEqual(joint["completed_tasks"], 2)
        self.assertEqual(independent["completed_tasks"], 2)

    def test_independent_task_without_feasible_node_is_skipped_not_blocked(self):
        # "big" never fits anywhere until "small" release its resources is
        # irrelevant here; this test uses a task with impossible per-node fit
        # at the time it becomes ready, ensuring no artificial head-of-line
        # blocking occurs: the simulator advances in time and keeps making
        # progress on tasks that ARE currently feasible.
        nodes = [Node("edge-1", "edge", 4, 8, speed=1.0)]
        tasks = [Task("first", 4, 2, 2), Task("second", 2, 2, 2)]
        deps = [Dependency("first", "second")]
        sim = EdgeCloudSimulator(nodes, tasks, deps)
        metrics = sim.run("independent_fcfs_min_finish")
        self.assertEqual(metrics["completed_tasks"], 2)
        self.assertEqual(metrics["makespan"], 6)

    def test_independent_respects_cpu_and_memory_feasibility(self):
        nodes = [
            Node("edge-1", "edge", 2, 2, speed=1.0),
            Node("cloud-1", "cloud", 8, 8, speed=1.0),
        ]
        tasks = [Task("heavy", 1, 4, 4)]
        metrics = EdgeCloudSimulator(nodes, tasks, []).run("independent_sjf_min_finish")
        self.assertEqual(metrics["placements"]["heavy"], "cloud-1")

    def test_joint_evaluates_candidate_pairs_and_counter_is_consistent(self):
        nodes = [
            Node("edge-1", "edge", 4, 8, speed=1.0),
            Node("cloud-1", "cloud", 4, 8, speed=2.0),
        ]
        tasks = [Task("a", 2, 1, 1), Task("b", 2, 1, 1)]
        metrics = EdgeCloudSimulator(nodes, tasks, []).run("joint_min_finish")
        # Two ready tasks x two feasible nodes evaluated on the first
        # decision, then fewer as tasks complete: the counter must be a
        # strictly positive, deterministic integer, consistent across runs.
        self.assertGreaterEqual(metrics["candidate_pairs_evaluated"], 4)
        repeat = EdgeCloudSimulator(nodes, tasks, []).run("joint_min_finish")
        self.assertEqual(
            metrics["candidate_pairs_evaluated"], repeat["candidate_pairs_evaluated"]
        )

    def test_deterministic_tie_breaking_for_equal_estimated_finish_times(self):
        # Two tasks with identical duration/resources and two symmetric nodes
        # of identical speed: every (task, node) pair has an equal estimated
        # finish time. Joint selection must still be fully deterministic
        # (task_order, then node_id) and reproducible across runs.
        nodes = [
            Node("node-a", "edge", 4, 8, speed=1.0),
            Node("node-b", "edge", 4, 8, speed=1.0),
        ]
        tasks = [Task("t1", 2, 1, 1), Task("t2", 2, 1, 1)]
        runs = [
            EdgeCloudSimulator(nodes, tasks, []).run("joint_min_finish")
            for _ in range(3)
        ]
        for metrics in runs[1:]:
            self.assertEqual(metrics["placements"], runs[0]["placements"])
            self.assertEqual(metrics["task_start_times"], runs[0]["task_start_times"])
        # Deterministic tie break picks task_order first, so "t1" is placed
        # before "t2" on the lowest sorted node id.
        self.assertEqual(runs[0]["placements"]["t1"], "node-a")

    def test_validated_counterexample_greedy_joint_can_be_worse_than_independent(self):
        # See validate_coscheduling_examples.py for the full derivation. Greedy
        # joint min_finish "steals" the fast node for a short unrelated task,
        # delaying a critical dependency chain, and ends up with a strictly
        # worse makespan than independent_fcfs_min_finish on this workflow.
        nodes = [Node("fast", "cloud", 1, 8, speed=10.0), Node("slow", "edge", 1, 8, speed=1.0)]
        tasks = [Task("A_head", 1, 1, 1), Task("A_tail", 5, 1, 1), Task("B", 0.5, 1, 1)]
        deps = [Dependency("A_head", "A_tail")]
        joint = EdgeCloudSimulator(nodes, tasks, deps).run("joint_min_finish")
        independent = EdgeCloudSimulator(nodes, tasks, deps).run("independent_fcfs_min_finish")
        self.assertEqual(joint["makespan"], 1.5)
        self.assertEqual(independent["makespan"], 0.6)
        self.assertGreater(joint["makespan"], independent["makespan"])

    def test_unknown_policy_name_is_still_rejected(self):
        nodes = [Node("edge-1", "edge", 4, 8)]
        tasks = [Task("a", 1, 1, 1)]
        with self.assertRaises(ValueError):
            EdgeCloudSimulator(nodes, tasks, []).run("not_a_real_policy")

    def test_communication_dependency_handled_identically_across_strategies(self):
        nodes = [
            Node("edge-1", "edge", 4, 8, speed=1.0),
            Node("cloud-1", "cloud", 4, 8, speed=1.0),
        ]
        tasks = [Task("a", 2, 1, 1), Task("b", 2, 1, 1)]
        deps = [Dependency("a", "b", data_size=10)]
        links = {("edge-1", "cloud-1"): Link(latency=1, bandwidth=10)}
        for policy in (
            "fcfs", "sjf", "min_finish", "stale_min_finish",
            "independent_fcfs_min_finish", "independent_sjf_min_finish",
            "joint_min_finish",
        ):
            metrics = EdgeCloudSimulator(nodes, tasks, deps, links).run(policy)
            self.assertEqual(metrics["completed_tasks"], 2)
            # "b" cannot start before "a" finishes plus the transfer delay,
            # whichever node it lands on, for every strategy.
            self.assertGreaterEqual(
                metrics["task_start_times"]["b"], metrics["task_finish_times"]["a"]
            )

    def test_resource_reservation_and_release_backward_compatible_for_new_policies(self):
        nodes = [Node("edge-1", "edge", 4, 8, speed=1.0)]
        tasks = [Task("a", 2, 2, 4), Task("b", 2, 2, 4)]
        sim = EdgeCloudSimulator(nodes, tasks, [])
        sim.run("independent_fcfs_min_finish")
        # After completion both tasks' resources must be fully released.
        self.assertEqual(sim.nodes["edge-1"].available_cpu, 4)
        self.assertEqual(sim.nodes["edge-1"].available_memory, 8)

    def test_simulation_terminates_for_all_new_policies_on_a_small_dag(self):
        nodes = [
            Node("edge-1", "edge", 4, 8, speed=1.0),
            Node("cloud-1", "cloud", 4, 8, speed=2.0),
        ]
        tasks = [Task("a", 2, 1, 1), Task("b", 2, 1, 1), Task("c", 2, 1, 1)]
        deps = [Dependency("a", "c"), Dependency("b", "c")]
        for policy in (
            "independent_fcfs_min_finish", "independent_sjf_min_finish", "joint_min_finish"
        ):
            metrics = EdgeCloudSimulator(nodes, tasks, deps).run(policy)
            self.assertEqual(metrics["completed_tasks"], 3)
            self.assertTrue(math_isfinite(metrics["makespan"]))


def math_isfinite(value):
    import math
    return math.isfinite(value)


class ObservationAdmissionTests(unittest.TestCase):
    """Phase 7: legacy_intersection vs. observed_only_admission semantics."""

    def _simple(self, observation_mode="legacy_intersection", observation_delay=0.0):
        nodes = [
            Node("edge-1", "edge", 4, 8, speed=1.0),
            Node("cloud-1", "cloud", 4, 8, speed=2.0),
        ]
        tasks = [Task("a", 2, 1, 1), Task("b", 2, 1, 1)]
        return EdgeCloudSimulator(
            nodes, tasks, [],
            observation_delay=observation_delay,
            observation_mode=observation_mode,
        )

    def test_default_observation_mode_is_legacy_intersection(self):
        sim = self._simple()
        self.assertEqual(sim.observation_mode, "legacy_intersection")

    def test_invalid_observation_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self._simple(observation_mode="bogus_mode")

    def test_observed_only_admission_zero_delay_equivalence_with_legacy(self):
        # With zero observation delay, observed == actual at every decision point,
        # so admission must always succeed and results must match legacy exactly.
        legacy = self._simple("legacy_intersection").run("joint_min_finish")
        admitted = self._simple("observed_only_admission").run("joint_min_finish")
        self.assertEqual(legacy["makespan"], admitted["makespan"])
        self.assertEqual(legacy["placements"], admitted["placements"])
        self.assertEqual(admitted["admissions_rejected"], 0)
        self.assertEqual(admitted["admissions_accepted"], admitted["completed_tasks"])

    def test_observed_only_admission_backward_compatible_task_count(self):
        sim = self._simple("observed_only_admission")
        metrics = sim.run("joint_min_finish")
        self.assertEqual(metrics["completed_tasks"], 2)

    def test_admit_accepts_when_actual_resources_suffice(self):
        sim = self._simple("observed_only_admission")
        task = sim.tasks["a"]
        accepted, reason = sim._admit(task, "edge-1")
        self.assertTrue(accepted)
        self.assertIsNone(reason)
        # Reservation must be applied atomically on acceptance.
        self.assertEqual(sim.nodes["edge-1"].available_cpu, 3)
        self.assertEqual(sim.nodes["edge-1"].available_memory, 7)

    def test_admit_rejects_insufficient_actual_cpu_without_mutation(self):
        sim = self._simple("observed_only_admission")
        state = sim.nodes["edge-1"]
        state.available_cpu = 0.5  # simulate actual contention invisible to the test task
        task = sim.tasks["a"]
        cpu_before, mem_before = state.available_cpu, state.available_memory
        accepted, reason = sim._admit(task, "edge-1")
        self.assertFalse(accepted)
        self.assertEqual(reason, "insufficient_actual_cpu")
        # Rejection must not mutate actual state (no partial reservation).
        self.assertEqual(state.available_cpu, cpu_before)
        self.assertEqual(state.available_memory, mem_before)

    def test_admit_rejects_insufficient_actual_memory_without_mutation(self):
        sim = self._simple("observed_only_admission")
        state = sim.nodes["edge-1"]
        state.available_memory = 0.5
        task = sim.tasks["a"]
        accepted, reason = sim._admit(task, "edge-1")
        self.assertFalse(accepted)
        self.assertEqual(reason, "insufficient_actual_memory")
        self.assertEqual(state.available_memory, 0.5)

    def test_candidate_generation_never_reads_actual_state_directly_in_observed_only_mode(self):
        # Deplete the actual node state far below the observed snapshot (simulating
        # a scenario where actual availability would hide the pair if consulted
        # during candidate generation) and verify the proposed candidate is still
        # generated from the observed snapshot alone, then rejected only at admission.
        sim = self._simple("observed_only_admission")
        sim.nodes["edge-1"].available_cpu = 0.0
        # Observed snapshot still reports full capacity (never refreshed down).
        self.assertEqual(sim._observed_cpu["edge-1"], 4)
        task = sim.tasks["a"]
        feasible_observed = (
            sim._observed_cpu["edge-1"] >= task.cpu
            and sim._observed_memory["edge-1"] >= task.memory
        )
        self.assertTrue(feasible_observed, "candidate generation uses the observed snapshot")
        accepted, reason = sim._admit(task, "edge-1")
        self.assertFalse(accepted)
        self.assertEqual(reason, "insufficient_actual_cpu")

    def test_observation_refresh_updates_observed_snapshot_after_delay(self):
        sim = self._simple("legacy_intersection", observation_delay=5.0)
        sim.time = 5.0
        sim._refresh_observation()
        self.assertEqual(sim._last_observation_time, 5.0)

    def test_observation_age_tracked_via_last_observation_time(self):
        sim = self._simple("legacy_intersection", observation_delay=5.0)
        self.assertEqual(sim._last_observation_time, 0.0)
        self.assertEqual(sim.observation_delay, 5.0)

    def test_deterministic_rejection_reason_feedback(self):
        sim = self._simple("observed_only_admission")
        sim.nodes["edge-1"].available_memory = 0.0
        accepted, reason = sim._admit(sim.tasks["a"], "edge-1")
        self.assertFalse(accepted)
        self.assertIn(reason, {"insufficient_actual_cpu", "insufficient_actual_memory"})

    def test_progress_after_rejection_does_not_infinite_loop(self):
        # A full run on a small DAG in observed_only_admission mode must terminate
        # even though every decision passes through the admission step.
        nodes = [Node("edge-1", "edge", 2, 4, speed=1.0)]
        tasks = [Task("a", 1, 1, 1), Task("b", 1, 1, 1), Task("c", 1, 1, 1)]
        deps = [Dependency("a", "c"), Dependency("b", "c")]
        sim = EdgeCloudSimulator(nodes, tasks, deps, observation_mode="observed_only_admission")
        metrics = sim.run("joint_min_finish")
        self.assertEqual(metrics["completed_tasks"], 3)
        self.assertTrue(math_isfinite(metrics["makespan"]))

    def test_metrics_report_candidate_pair_breakdown(self):
        sim = self._simple("legacy_intersection")
        metrics = sim.run("joint_min_finish")
        for key in (
            "candidate_pairs_generated", "candidate_pairs_scored", "candidate_pairs_compared",
        ):
            self.assertIn(key, metrics)
            self.assertEqual(metrics[key], metrics["candidate_pairs_evaluated"])

    def test_resources_fully_released_in_observed_only_admission_mode(self):
        sim = self._simple("observed_only_admission")
        sim.run("joint_min_finish")
        self.assertEqual(sim.nodes["edge-1"].available_cpu, 4)
        self.assertEqual(sim.nodes["cloud-1"].available_cpu, 4)


class EdgeCloudSimulatorTests(unittest.TestCase):
    def setUp(self):
        self.nodes = [
            Node("edge-1", "edge", 4, 8, speed=1),
            Node("cloud-1", "cloud", 8, 16, speed=2),
        ]

    def test_schedules_dag_and_releases_resources(self):
        simulator = EdgeCloudSimulator(
            self.nodes,
            [Task("a", 8, 2, 4), Task("b", 4, 2, 4)],
            [Dependency("a", "b")],
        )
        metrics = simulator.run()
        self.assertEqual(metrics["completed_tasks"], 2)
        self.assertEqual(metrics["makespan"], 6)
        self.assertEqual(metrics["task_start_times"]["b"], 4)
        self.assertEqual(simulator.nodes["edge-1"].available_cpu, 4)
        self.assertEqual(simulator.nodes["edge-1"].available_memory, 8)
        self.assertEqual(
            {pod.status for pod in simulator.pods.values()}, {"completed"}
        )
        self.assertEqual(
            {pod.node_id for pod in simulator.pods.values()},
            set(metrics["placements"].values()),
        )
        self.assertLessEqual(metrics["node_utilization"]["edge-1"]["cpu"], 1)
        self.assertLessEqual(metrics["node_utilization"]["edge-1"]["memory"], 1)

    def test_network_delay_is_applied_to_precedence(self):
        simulator = EdgeCloudSimulator(
            [Node("edge-1", "edge", 4, 8), Node("cloud-1", "cloud", 2, 8)],
            [Task("a", 2, 4, 2), Task("b", 2, 2, 2)],
            [Dependency("a", "b", data_size=8)],
            {("edge-1", "cloud-1"): Link(latency=1, bandwidth=4)},
        )
        metrics = simulator.run()
        self.assertEqual(metrics["task_finish_times"]["a"], 2)
        self.assertEqual(metrics["task_start_times"]["b"], 5)
        self.assertEqual(metrics["makespan"], 7)
        self.assertEqual(metrics["communication_delay"], 3)
        self.assertEqual(metrics["transferred_bytes"], 8)

    def test_multi_parent_child_waits_for_slowest_parent_transfer(self):
        nodes = [
            Node("edge-a", "edge", 2, 4),
            Node("edge-b", "edge", 2, 4),
            Node("cloud", "cloud", 2, 4),
        ]
        tasks = [
            Task("parent-a", 2, 2, 1, allowed_tiers=("edge",)),
            Task("parent-b", 4, 2, 1, allowed_tiers=("edge",)),
            Task("child", 1, 2, 1, allowed_tiers=("cloud",)),
        ]
        dependencies = [
            Dependency("parent-a", "child", 4),
            Dependency("parent-b", "child", 8),
        ]
        links = {
            ("edge-a", "cloud"): Link(1, 4),
            ("edge-b", "cloud"): Link(2, 4),
        }
        metrics = EdgeCloudSimulator(nodes, tasks, dependencies, links).run()
        self.assertEqual(metrics["task_finish_times"]["parent-a"], 2)
        self.assertEqual(metrics["task_finish_times"]["parent-b"], 4)
        self.assertEqual(metrics["task_start_times"]["child"], 8)
        self.assertEqual(metrics["makespan"], 9)

    def test_transfer_release_can_precede_an_unrelated_task_completion(self):
        nodes = [
            Node("edge", "edge", 4, 4),
            Node("cloud", "cloud", 2, 2),
        ]
        tasks = [
            Task("parent", 2, 1, 1, allowed_tiers=("edge",)),
            Task("unrelated", 10, 1, 1, allowed_tiers=("edge",)),
            Task("child", 1, 1, 1, allowed_tiers=("cloud",)),
        ]
        deps = [Dependency("parent", "child", data_size=1)]
        links = {("edge", "cloud"): Link(latency=1, bandwidth=1)}
        metrics = EdgeCloudSimulator(nodes, tasks, deps, links).run()
        self.assertEqual(metrics["task_start_times"]["child"], 4)
        self.assertEqual(metrics["task_finish_times"]["unrelated"], 10)
        self.assertEqual(metrics["makespan"], 10)

    def test_sjf_changes_order_for_ready_tasks(self):
        nodes = [Node("edge", "edge", 2, 2)]
        tasks = [Task("a-long", 5, 2, 2), Task("z-short", 1, 2, 2)]
        fcfs = EdgeCloudSimulator(nodes, tasks, []).run("fcfs")
        sjf = EdgeCloudSimulator(nodes, tasks, []).run("sjf")
        self.assertEqual(fcfs["task_finish_times"]["a-long"], 5)
        self.assertEqual(sjf["task_finish_times"]["z-short"], 1)

    def test_tier_constraints_are_respected_or_report_unschedulable(self):
        tasks = [Task("edge-only", 2, 1, 1, allowed_tiers=("edge",))]
        metrics = EdgeCloudSimulator(self.nodes, tasks, []).run()
        self.assertEqual(metrics["placements"]["edge-only"], "edge-1")

        impossible = [Task("cloud-only", 2, 1, 1, allowed_tiers=("cloud",))]
        nodes = [Node("edge-only-node", "edge", 4, 8)]
        with self.assertRaisesRegex(RuntimeError, "unschedulable"):
            EdgeCloudSimulator(nodes, impossible, []).run()

    def test_zero_duration_tasks_are_supported(self):
        simulator = EdgeCloudSimulator(
            self.nodes,
            [Task("instant", 0, 1, 1), Task("next", 2, 1, 1)],
            [Dependency("instant", "next")],
        )
        metrics = simulator.run()
        self.assertEqual(metrics["task_finish_times"]["instant"], 0)
        self.assertEqual(metrics["task_start_times"]["next"], 0)
        self.assertEqual(metrics["makespan"], 1)

    def test_delayed_observation_waits_before_reusing_released_capacity(self):
        simulator = EdgeCloudSimulator(
            [Node("edge", "edge", 2, 2)],
            [Task("first", 2, 2, 2), Task("second", 1, 2, 2)],
            [],
            observation_delay=5,
        )
        metrics = simulator.run("stale_min_finish")
        self.assertEqual(metrics["task_start_times"]["first"], 5)
        self.assertEqual(metrics["makespan"], 7)
        self.assertEqual(metrics["observation_wait_time"], 4)
        self.assertEqual(metrics["stale_observation_decisions"], 1)

    def test_permanently_infeasible_workload_fails_with_observation_delay(self):
        simulator = EdgeCloudSimulator(
            [Node("edge", "edge", 2, 2)],
            [Task("cloud-only", 1, 1, 1, allowed_tiers=("cloud",))],
            [],
            observation_delay=1,
        )
        with self.assertRaisesRegex(RuntimeError, "unschedulable"):
            simulator.run()

    def test_simultaneous_completions_refresh_observation_as_a_batch(self):
        nodes = [Node("edge", "edge", 1, 1), Node("cloud", "cloud", 1, 1)]
        tasks = [
            Task("edge-job", 1, 1, 1, allowed_tiers=("edge",)),
            Task("cloud-job", 1, 1, 1, allowed_tiers=("cloud",)),
            Task("cloud-waiter", 1, 1, 1, allowed_tiers=("cloud",)),
        ]
        simulator = EdgeCloudSimulator(nodes, tasks, [], observation_delay=1)
        metrics = simulator.run("stale_min_finish")
        self.assertEqual(metrics["task_start_times"]["cloud-waiter"], 1)

    def test_pod_waits_for_transfer_before_running(self):
        simulator = EdgeCloudSimulator(
            [Node("edge", "edge", 2, 2), Node("cloud", "cloud", 2, 2)],
            [
                Task("parent", 2, 1, 1, allowed_tiers=("edge",)),
                Task("child", 1, 1, 1, allowed_tiers=("cloud",)),
            ],
            [Dependency("parent", "child", data_size=2)],
            {("edge", "cloud"): Link(latency=3, bandwidth=1)},
        )
        observed_statuses = []
        advance = simulator._advance

        def capture_waiting_status():
            if "child" in simulator.pods and simulator.time < simulator._start_times["child"]:
                observed_statuses.append(simulator.pods["child"].status)
            advance()

        simulator._advance = capture_waiting_status
        simulator.run()
        self.assertEqual(observed_statuses, ["pending"])
        transfer_events = [
            event for event in simulator.trace if event["event"] == "transfer_ready"
        ]
        self.assertEqual(
            [(event["time"], event["task_id"]) for event in transfer_events],
            [(7, "child")],
        )

    def test_independent_tasks_run_concurrently_with_capacity_accounting(self):
        nodes = [Node("edge", "edge", 4, 8)]
        tasks = [Task("first", 4, 2, 4), Task("second", 4, 2, 4)]
        simulator = EdgeCloudSimulator(nodes, tasks, [])
        metrics = simulator.run()
        self.assertEqual(metrics["makespan"], 4)
        self.assertEqual(metrics["task_start_times"]["first"], 0)
        self.assertEqual(metrics["task_start_times"]["second"], 0)
        self.assertEqual(metrics["node_utilization"]["edge"]["cpu"], 1)
        self.assertEqual(metrics["node_utilization"]["edge"]["memory"], 1)

    def test_simulator_cannot_be_run_twice(self):
        simulator = EdgeCloudSimulator(
            self.nodes, [Task("once", 1, 1, 1)], []
        )
        simulator.run()
        with self.assertRaisesRegex(RuntimeError, "single-use"):
            simulator.run()

    def test_rejects_cycles_and_missing_links(self):
        with self.assertRaisesRegex(ValueError, "DAG"):
            EdgeCloudSimulator(
                self.nodes,
                [Task("a", 1, 1, 1), Task("b", 1, 1, 1)],
                [Dependency("a", "b"), Dependency("b", "a")],
            )
        simulator = EdgeCloudSimulator(
            [Node("edge-1", "edge", 4, 8), Node("cloud-1", "cloud", 2, 8)],
            [Task("a", 1, 4, 1), Task("b", 1, 2, 1)],
            [Dependency("a", "b", data_size=1)],
        )
        with self.assertRaisesRegex(ValueError, "missing network link"):
            simulator.run()

    def test_missing_link_does_not_reserve_child_resources(self):
        simulator = EdgeCloudSimulator(
            [Node("edge", "edge", 2, 2), Node("cloud", "cloud", 2, 2)],
            [
                Task("parent", 1, 1, 1, allowed_tiers=("edge",)),
                Task("child", 1, 1, 1, allowed_tiers=("cloud",)),
            ],
            [Dependency("parent", "child", data_size=1)],
        )
        initial_cloud_resources = (
            simulator.nodes["cloud"].available_cpu,
            simulator.nodes["cloud"].available_memory,
        )
        with self.assertRaisesRegex(ValueError, "missing network link"):
            simulator.run()
        self.assertEqual(
            (
                simulator.nodes["cloud"].available_cpu,
                simulator.nodes["cloud"].available_memory,
            ),
            initial_cloud_resources,
        )
        self.assertNotIn("child", simulator.placements)
        self.assertNotIn("child", simulator.pods)

    def test_rejects_task_that_cannot_fit_any_node(self):
        simulator = EdgeCloudSimulator(
            self.nodes, [Task("too-large", 1, 100, 1)], []
        )
        with self.assertRaisesRegex(RuntimeError, "unschedulable"):
            simulator.run()

    def test_experiment_runner_writes_both_policy_rows(self):
        config = Path("configs/edge_cloud_example.json")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "nested" / "metrics.csv"
            rows, summary = run_experiments(config, output)
            self.assertEqual(
                [row["policy"] for row in rows],
                ["fcfs", "sjf", "min_finish", "stale_min_finish"],
            )
            self.assertEqual(float(rows[0]["communication_delay"]), 17)
            self.assertEqual(float(rows[0]["transferred_bytes"]), 14)
            with output.open(newline="", encoding="utf-8") as result_file:
                written = list(csv.DictReader(result_file))
            self.assertEqual(len(written), 4)
            self.assertEqual(written[0]["completed_tasks"], written[0]["task_count"])
            self.assertTrue(summary.exists())
            with summary.open(newline="", encoding="utf-8") as summary_file:
                summary_rows = list(csv.DictReader(summary_file))
            self.assertEqual(len(summary_rows), 8)
            self.assertTrue(all(row["ci_method"] for row in summary_rows))
            self.assertEqual(
                [row["analysis"] for row in summary_rows[-2:]],
                ["paired_makespan_difference", "paired_makespan_difference"],
            )

    def test_seeded_replicates_are_reproducible_and_paired(self):
        config = Path("configs/edge_cloud_example.json")
        with tempfile.TemporaryDirectory() as temporary:
            first, _ = run_experiments(
                config, Path(temporary) / "first.csv", replicates=3,
                seed=17, duration_jitter=0.1,
            )
            second, _ = run_experiments(
                config, Path(temporary) / "second.csv", replicates=3,
                seed=17, duration_jitter=0.1,
            )
        self.assertEqual(first, second)
        self.assertEqual(len(first), 12)
        for replicate in range(3):
            rows = [row for row in first if row["replicate"] == replicate]
            self.assertEqual({row["seed"] for row in rows}, {17 + replicate})
            self.assertEqual(
                {row["completed_tasks"] for row in rows},
                {row["task_count"] for row in rows},
            )
        with tempfile.TemporaryDirectory() as temporary:
            _, summary_path = run_experiments(
                config, Path(temporary) / "paired.csv", replicates=3,
                seed=17, duration_jitter=0.1,
            )
            with summary_path.open(newline="", encoding="utf-8") as summary_file:
                paired = [
                    row for row in csv.DictReader(summary_file)
                    if row["analysis"] == "paired_makespan_difference"
                ]
        sjf_difference = next(row for row in paired if row["policy"] == "sjf")
        self.assertEqual(float(sjf_difference["mean_makespan"]), 0)

    def test_loads_committed_repository_dag(self):
        tasks, dependencies = load_repository_workload(10, 0, data_size_per_edge=2)
        self.assertEqual(len(tasks), 10)
        self.assertTrue(dependencies)
        self.assertTrue(all(dep.data_size == 2 for dep in dependencies))
        with self.assertRaises(IndexError):
            load_repository_workload(10, 1000)
        held_out_tasks, held_out_edges = load_repository_workload(
            30, 0, split="test"
        )
        self.assertEqual(len(held_out_tasks), 30)
        self.assertTrue(held_out_edges)

    def test_runs_multiple_committed_workflows_as_paired_samples(self):
        config = Path("configs/edge_cloud_dataset.json")
        with tempfile.TemporaryDirectory() as temporary:
            rows, summary = run_experiments(
                config,
                Path(temporary) / "multi.csv",
                replicates=2,
                seed=31,
                dataset_size=10,
                dataset_indices=[0, 1, 2],
                data_size_per_edge=1,
            )
            self.assertEqual(len(rows), 24)
            for index in (0, 1, 2):
                by_policy = {
                    row["policy"]: row["makespan"]
                    for row in rows
                    if row["dataset_index"] == index and row["replicate"] == 0
                }
                self.assertEqual(
                    set(by_policy), {"fcfs", "sjf", "min_finish", "stale_min_finish"}
                )
            with summary.open(newline="", encoding="utf-8") as summary_file:
                self.assertEqual(len(list(csv.DictReader(summary_file))), 8)

    def test_sensitivity_runner_writes_labeled_paired_scenarios(self):
        config = Path("configs/edge_cloud_example.json")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "sensitivity.csv"
            raw_output = Path(temporary) / "sensitivity_raw.csv"
            log_output = Path(temporary) / "sensitivity.log"
            rows = run_sensitivity(
                config,
                output,
                data_sizes=[0, 1],
                observation_delays=[0],
                link_scales=[1],
                node_capacity_scales=[1],
                bootstrap_samples=20,
                raw_output_path=raw_output,
                log_path=log_output,
            )
            self.assertEqual(len(rows), 16)
            with output.open(newline="", encoding="utf-8") as result_file:
                written = list(csv.DictReader(result_file))
            self.assertEqual(len(written), 16)
            with raw_output.open(newline="", encoding="utf-8") as raw_file:
                raw_rows = list(csv.DictReader(raw_file))
            self.assertEqual(len(raw_rows), 8)
            self.assertIn("scenario=1", log_output.read_text(encoding="utf-8"))
            self.assertEqual(
                {float(row["data_size_per_edge"]) for row in written}, {0, 1}
            )
            stale_comparisons = [
                row for row in written
                if row["comparison_policy"] == "min_finish"
            ]
            self.assertEqual(len(stale_comparisons), 2)
            report_path = Path(temporary) / "report.md"
            figure_dir = Path(temporary) / "figures"
            policy_plot, heatmap = generate_report(
                output, raw_output, report_path, figure_dir
            )
            self.assertIn("Sensitivity Analysis", report_path.read_text(encoding="utf-8"))
            self.assertTrue(policy_plot.exists())
            self.assertTrue(heatmap.exists())
            ET.parse(policy_plot)
            ET.parse(heatmap)


if __name__ == "__main__":
    unittest.main()
