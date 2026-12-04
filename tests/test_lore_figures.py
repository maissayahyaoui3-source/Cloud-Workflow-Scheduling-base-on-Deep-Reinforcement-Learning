"""Pure postprocessing tests; never evaluate scheduling policies."""

import unittest
from types import SimpleNamespace

from generate_lore_style_figures import (
    PPOS, descriptive_mean, interval_curve, normalized, select_representatives,
)


class LoreFigureTests(unittest.TestCase):
    def test_estimands_are_distinct(self):
        rows = []
        for i, (p, b) in enumerate(((5, 10), (80, 100))):
            for policy, value in (("p", p), ("b", b)):
                rows.append(dict(workflow_fingerprint=str(i), resource_configuration="C",
                                 observation_delay=5, policy=policy, makespan=value))
        ratio, individual = normalized(rows, "p", "b")
        self.assertAlmostEqual(ratio, 85/110)
        self.assertAlmostEqual(individual, .65)

    def test_normalization_rejects_unpaired_or_zero_reference(self):
        row = dict(workflow_fingerprint="x", resource_configuration="C", observation_delay=5)
        with self.assertRaises(ValueError):
            normalized([{**row, "policy": "p", "makespan": 10}], "p", "b")
        with self.assertRaises(ValueError):
            normalized([{**row, "policy": p, "makespan": v} for p, v in (("p", 10), ("b", 0))], "p", "b")

    def test_cross_seed_average_is_one_point_per_condition(self):
        rows = [dict(condition_key="x", policy=p, makespan=v) for p, v in zip(PPOS, (10, 20, 30))]
        self.assertEqual(len(descriptive_mean(rows)), 1)
        self.assertEqual(descriptive_mean(rows)[0]["makespan"], 20)
        with self.assertRaises(ValueError):
            descriptive_mean(rows[:2])

    def fixture(self):
        tasks = [SimpleNamespace(task_id="a", cpu=2, memory=4),
                 SimpleNamespace(task_id="b", cpu=1, memory=2)]
        nodes = [dict(node_id="n1", tier="edge", cpu_capacity=4, memory_capacity=8),
                 dict(node_id="n2", tier="cloud", cpu_capacity=8, memory_capacity=16)]
        row = dict(makespan=4, placements={"a": "n1", "b": "n2"},
                   task_start_times={"a": 0, "b": 2}, task_finish_times={"a": 2, "b": 4},
                   native_node_utilization={"n1": {"cpu": .25, "memory": .25},
                                            "n2": {"cpu": .0625, "memory": .0625}})
        return row, tasks, nodes

    def test_active_curve_capacity_weighting(self):
        row, tasks, nodes = self.fixture()
        segments, avg = interval_curve(row, tasks, nodes)
        self.assertAlmostEqual(avg["cpu"], 12.5)
        self.assertAlmostEqual(avg["memory"], 12.5)
        self.assertEqual(len(segments), 4)

    def test_tier_includes_idle_time(self):
        row, tasks, nodes = self.fixture()
        _, avg = interval_curve(row, tasks, nodes, "edge")
        self.assertAlmostEqual(avg["cpu"], 25)

    def test_no_reservation_inferred_before_running_start(self):
        row, tasks, nodes = self.fixture()
        segments, _ = interval_curve(row, tasks, nodes, "cloud")
        self.assertEqual(next(r["utilization_pct"] for r in segments if r["start_seconds"] == 0), 0)

    def test_incomplete_intervals_rejected(self):
        row, tasks, nodes = self.fixture()
        del row["task_finish_times"]["a"]
        with self.assertRaises(ValueError):
            interval_curve(row, tasks, nodes)

    def test_representative_selection_uses_depth_then_id(self):
        rows = []
        for family, size in (("montage", 30), ("epigenomics", 30), ("1000genome", 26)):
            for name, depth in (("c", 2), ("b", 5), ("a", 5)):
                rows.append(dict(family=family, actual_task_count=size, dag_depth=depth, workload_id=name))
        self.assertTrue(all(r["workload_id"] == "a" for r in select_representatives(rows)))


if __name__ == "__main__":
    unittest.main()
