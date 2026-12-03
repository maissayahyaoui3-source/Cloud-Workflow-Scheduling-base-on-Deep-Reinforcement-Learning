"""Phase 6, Task 4 — Analytical validation of independent vs joint scheduling.

Small, hand-derivable DAG examples executed against the real
EdgeCloudSimulator (Envs/edge_cloud_simulator.py), comparing the actual
output with manually computed expected values. This script does not modify
the simulator; it only exercises the policies already implemented there:
fcfs, sjf, min_finish, stale_min_finish, independent_fcfs_min_finish,
independent_sjf_min_finish, joint_min_finish.

Run: python validate_coscheduling_examples.py
"""

from Envs.edge_cloud_simulator import Dependency, EdgeCloudSimulator, Link, Node, Task


def check(label, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}" + (f" -- {detail}" if detail else ""))
    return condition


def example_1_single_task_multiple_nodes():
    print("\nExample 1: single task, multiple feasible nodes")
    print("  Expect: both independent and joint place the task on the fastest feasible node (cloud).")
    nodes = [Node("edge-1", "edge", 4, 8, speed=1.0), Node("cloud-1", "cloud", 4, 8, speed=4.0)]
    tasks = [Task("a", 4, 2, 2)]
    results = {}
    for policy in ("independent_fcfs_min_finish", "joint_min_finish"):
        metrics = EdgeCloudSimulator(nodes, tasks, []).run(policy)
        results[policy] = metrics
    ok = True
    for policy, metrics in results.items():
        ok &= check(f"{policy} places 'a' on cloud-1 (finish=1.0s)",
                    metrics["placements"]["a"] == "cloud-1" and metrics["makespan"] == 1.0,
                    f"placement={metrics['placements']}, makespan={metrics['makespan']}")
    return ok


def example_2_multiple_independent_tasks():
    print("\nExample 2: multiple mutually independent tasks, ample capacity")
    print("  Expect: no DAG precedence constraint -> both strategies run all tasks concurrently, makespan = max(duration/speed).")
    nodes = [Node("edge-1", "edge", 8, 8, speed=1.0), Node("cloud-1", "cloud", 8, 8, speed=1.0)]
    tasks = [Task("a", 3, 1, 1), Task("b", 5, 1, 1), Task("c", 2, 1, 1)]
    ok = True
    for policy in ("independent_fcfs_min_finish", "joint_min_finish"):
        metrics = EdgeCloudSimulator(nodes, tasks, []).run(policy)
        ok &= check(f"{policy} makespan == 5.0 (longest task, all start at t=0)",
                    metrics["makespan"] == 5.0 and all(v == 0 for v in metrics["task_start_times"].values()),
                    f"makespan={metrics['makespan']}, starts={metrics['task_start_times']}")
    return ok


def example_3_two_ready_tasks_node_dependent_finish():
    print("\nExample 3: two ready tasks, node-dependent finish times -> independent vs joint diverge")
    print("  task_order: 'first' created before 'second'. 'second' is much shorter.")
    print("  Expected independent_fcfs_min_finish: picks 'first' (task priority), runs it on fastest node (cloud-1).")
    print("  Expected joint_min_finish: picks the globally fastest pair first: 'second' on cloud-1 (finish 0.1s) before 'first'.")
    nodes = [Node("edge-1", "edge", 2, 8, speed=1.0), Node("cloud-1", "cloud", 2, 8, speed=10.0)]
    tasks = [Task("first", 20, 2, 2), Task("second", 1, 2, 2)]
    joint = EdgeCloudSimulator(nodes, tasks, []).run("joint_min_finish")
    independent = EdgeCloudSimulator(nodes, tasks, []).run("independent_fcfs_min_finish")
    ok = check("joint schedules 'second' on cloud-1 first (finish=0.1)",
               joint["placements"]["second"] == "cloud-1" and joint["task_finish_times"]["second"] == 0.1,
               f"placements={joint['placements']}, finishes={joint['task_finish_times']}")
    ok &= check("independent schedules 'first' on cloud-1 first (task priority, finish=2.0)",
                independent["placements"]["first"] == "cloud-1" and independent["task_finish_times"]["first"] == 2.0,
                f"placements={independent['placements']}, finishes={independent['task_finish_times']}")
    return ok


def example_4_communication_dependency():
    print("\nExample 4: workflow with a communication dependency across tiers")
    print("  a (edge) -> b, data_size=10, link latency=1s bandwidth=10 B/s => transfer delay = 1 + 10/10 = 2s.")
    print("  Expected: b cannot start before a.finish + 2s, for both independent and joint strategies.")
    nodes = [Node("edge-1", "edge", 4, 8, speed=1.0), Node("cloud-1", "cloud", 4, 8, speed=1.0)]
    tasks = [Task("a", 2, 1, 1, allowed_tiers=("edge",)), Task("b", 2, 1, 1, allowed_tiers=("cloud",))]
    deps = [Dependency("a", "b", data_size=10)]
    links = {("edge-1", "cloud-1"): Link(latency=1, bandwidth=10)}
    ok = True
    for policy in ("independent_fcfs_min_finish", "joint_min_finish"):
        metrics = EdgeCloudSimulator(nodes, tasks, deps, links).run(policy)
        expected_start_b = metrics["task_finish_times"]["a"] + 2.0
        ok &= check(f"{policy}: b starts at a.finish+2.0 = {expected_start_b}",
                    metrics["task_start_times"]["b"] == expected_start_b,
                    f"start_b={metrics['task_start_times']['b']}")
    return ok


def example_5_resource_constrained_workflow():
    print("\nExample 5: resource-constrained workflow forcing serialization")
    print("  One node, capacity=2 CPU; two tasks each need 2 CPU -> must run sequentially regardless of policy.")
    nodes = [Node("edge-1", "edge", 2, 8, speed=1.0)]
    tasks = [Task("a", 3, 2, 2), Task("b", 2, 2, 2)]
    ok = True
    for policy in ("independent_fcfs_min_finish", "joint_min_finish"):
        metrics = EdgeCloudSimulator(nodes, tasks, []).run(policy)
        ok &= check(f"{policy}: tasks serialized, makespan == 5.0",
                    metrics["makespan"] == 5.0,
                    f"makespan={metrics['makespan']}, starts={metrics['task_start_times']}")
    return ok


def example_6_temporarily_infeasible_task():
    print("\nExample 6: a task temporarily unable to fit any node until a predecessor releases resources")
    print("  Single node cap=2 CPU. 'blocker' (cpu=2, duration=4) is created first; 'waiter' (cpu=2, duration=2)")
    print("  has NO dependency on blocker but also needs the full node capacity, so only one can run at t=0.")
    print("  Expected independent_fcfs_min_finish: picks 'blocker' first by task_order; 'waiter' has zero")
    print("  feasible nodes at t=0 and is correctly skipped (no deadlock/head-of-line blocking), starting at t=4.")
    print("  Expected joint_min_finish: picks whichever single feasible pair minimizes finish time; since only")
    print("  one task can run at a time, it (correctly) prefers 'waiter' (finish=2.0) over 'blocker' (finish=4.0).")
    nodes = [Node("edge-1", "edge", 2, 8, speed=1.0)]
    tasks = [Task("blocker", 4, 2, 2), Task("waiter", 2, 2, 2)]
    independent = EdgeCloudSimulator(nodes, tasks, []).run("independent_fcfs_min_finish")
    joint = EdgeCloudSimulator(nodes, tasks, []).run("joint_min_finish")
    ok = check("independent: 'blocker' runs first (task priority), 'waiter' starts at 4.0, no deadlock",
               independent["task_start_times"]["blocker"] == 0.0
               and independent["task_start_times"]["waiter"] == 4.0
               and independent["completed_tasks"] == 2,
               f"starts={independent['task_start_times']}")
    ok &= check("joint: 'waiter' runs first (lower finish time), 'blocker' starts at 2.0, no deadlock",
                joint["task_start_times"]["waiter"] == 0.0
                and joint["task_start_times"]["blocker"] == 2.0
                and joint["completed_tasks"] == 2,
                f"starts={joint['task_start_times']}")
    ok &= check("independent and joint diverge here: FCFS task priority ignores the finish-time payoff "
                "that joint selection captures",
                independent["task_start_times"] != joint["task_start_times"])
    return ok


def example_7_deterministic_tie_breaking():
    print("\nExample 7: equal estimated finish times -> deterministic tie-breaking")
    print("  Two symmetric tasks, two symmetric nodes (same speed/capacity).")
    print("  Expected: joint_min_finish deterministically picks (t1, node-a) first by (task_order, node_id),")
    print("  reproducible across repeated runs with no randomness involved.")
    nodes = [Node("node-a", "edge", 4, 8, speed=1.0), Node("node-b", "edge", 4, 8, speed=1.0)]
    tasks = [Task("t1", 2, 1, 1), Task("t2", 2, 1, 1)]
    runs = [EdgeCloudSimulator(nodes, tasks, []).run("joint_min_finish") for _ in range(5)]
    ok = all(r["placements"] == runs[0]["placements"] for r in runs[1:])
    ok &= check("deterministic across 5 repeated runs", ok)
    ok &= check("t1 placed on node-a (lowest task_order, lowest node_id tie-break)",
                runs[0]["placements"]["t1"] == "node-a", f"placements={runs[0]['placements']}")
    return ok


def counterexample_greedy_joint_not_globally_optimal():
    print("\nCounterexample: greedy joint min_finish is NOT guaranteed globally makespan-optimal")
    print("  fast node (speed=10, cap=1 cpu), slow node (speed=1, cap=1 cpu).")
    print("  Critical chain: A_head(duration=1) -> A_tail(duration=5). Unrelated short task: B(duration=0.5).")
    print("  At t=0, ready={A_head, B}. Greedy joint_min_finish picks the single pair with the smallest")
    print("  estimated finish time among ALL ready pairs: (B, fast) finishes at 0.05, beating")
    print("  (A_head, fast) which finishes at 0.1. So joint 'steals' the fast node for the short,")
    print("  unrelated task B, forcing A_head onto the slow node (finish=1.0) instead. A_tail, which")
    print("  depends on A_head, is then delayed to start at 1.0, finishing at 1.5 -> makespan 1.5.")
    print("  independent_fcfs_min_finish instead picks A_head FIRST (task priority, created before B),")
    print("  places it on whichever node minimizes ITS OWN finish time (fast, finish=0.1), leaving B to")
    print("  run concurrently on the slow node (finish=0.5). A_tail starts at 0.1 on the now-free fast")
    print("  node, finishing at 0.6 -> makespan 0.6.")
    print("  RESULT: greedy joint (locally optimal per decision) produces makespan=1.5s, STRICTLY WORSE")
    print("  than independent FCFS+min_finish's makespan=0.6s on this workflow. This is a genuine,")
    print("  validated counterexample: minimizing each decision's own estimated finish time is not the")
    print("  same objective as minimizing the DAG's final makespan, because it ignores which ready task")
    print("  sits on the critical path. See Task 11 (RQ5) for the scientific interpretation.")
    nodes = [Node("fast", "cloud", 1, 8, speed=10.0), Node("slow", "edge", 1, 8, speed=1.0)]
    tasks = [Task("A_head", 1, 1, 1), Task("A_tail", 5, 1, 1), Task("B", 0.5, 1, 1)]
    deps = [Dependency("A_head", "A_tail")]
    joint = EdgeCloudSimulator(nodes, tasks, deps).run("joint_min_finish")
    independent = EdgeCloudSimulator(nodes, tasks, deps).run("independent_fcfs_min_finish")
    print(f"  Actual simulator output: joint makespan={joint['makespan']}, "
          f"independent_fcfs makespan={independent['makespan']}")
    ok = check("joint makespan == 1.5 (confirmed worse)", joint["makespan"] == 1.5,
               f"joint={joint['makespan']}")
    ok &= check("independent_fcfs makespan == 0.6 (confirmed better)", independent["makespan"] == 0.6,
                f"independent={independent['makespan']}")
    ok &= check("counterexample validated: joint strictly worse than independent here",
                joint["makespan"] > independent["makespan"])
    return ok


def main():
    results = [
        example_1_single_task_multiple_nodes(),
        example_2_multiple_independent_tasks(),
        example_3_two_ready_tasks_node_dependent_finish(),
        example_4_communication_dependency(),
        example_5_resource_constrained_workflow(),
        example_6_temporarily_infeasible_task(),
        example_7_deterministic_tie_breaking(),
        counterexample_greedy_joint_not_globally_optimal(),
    ]
    print("\n" + "=" * 70)
    print(f"Analytical validation: {sum(results)}/{len(results)} example groups fully matched expectations.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
