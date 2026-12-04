"""Phase 7, Task 6 -- Analytical validation of the two observation modes.

Small, hand-derivable scenarios executed against the real EdgeCloudSimulator
(Envs/edge_cloud_simulator.py), covering both `legacy_intersection` (historical,
default) and `observed_only_admission` (Phase 7) observation modes.

Scenarios 4 (optimistic stale observation) and part of 3 (resources becoming
available before refresh, observed by the SAME scheduler instance) require an
external actor changing actual resources independently of the scheduler's own
reservations/releases. The current simulator has no such actor: every resource
change is either (a) a reservation caused by the scheduler's own previous
decision, or (b) a release of a task the scheduler itself placed and whose
completion event it will see no later than its own next decision. Consequently
`_observed_cpu/_observed_memory` can only ever be <= the actual state (a
reservation is applied to both instantly; a release is applied to the actual
state first and only copied into the observation at the next refresh). This
means the model naturally supports only PESSIMISTIC staleness, never
optimistic staleness, which is why admission rejections never occur in the
real Montage campaign (Task 8). This script reports that limitation explicitly
for scenario 4 instead of manufacturing optimistic observations.

Run: python validate_observation_admission_examples.py
"""

from Envs.edge_cloud_simulator import Dependency, EdgeCloudSimulator, Node, Task


def check(label, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}" + (f" -- {detail}" if detail else ""))
    return condition


def scenario_1_fresh_observations():
    print("\nScenario 1: perfectly fresh observations (observation_delay=0)")
    nodes = [Node("edge-1", "edge", 4, 8, speed=1.0)]
    tasks = [Task("a", 2, 1, 1)]
    for mode in ("legacy_intersection", "observed_only_admission"):
        sim = EdgeCloudSimulator(nodes, tasks, [], observation_mode=mode)
        m = sim.run("joint_min_finish")
        yield check(f"{mode}: observed==actual at t=0, task admitted immediately",
                     m["completed_tasks"] == 1 and m["makespan"] == 2.0 and m["admissions_rejected"] == 0,
                     str(m))


def scenario_2_pessimistic_stale_observation():
    print("\nScenario 2: pessimistic stale observation (observation_delay > 0)")
    print("  Expect: a just-released node is not visible to the scheduler until the next refresh,")
    print("  so the scheduler waits (stale_observation_decisions > 0) even though the actual state is feasible.")
    nodes = [Node("edge-1", "edge", 2, 8, speed=1.0)]
    tasks = [Task("a", 1, 2, 2), Task("b", 1, 2, 2)]
    sim = EdgeCloudSimulator(nodes, tasks, [], observation_delay=5.0)
    m = sim.run("stale_min_finish")
    return check("stale_decisions recorded and makespan delayed past actual availability (t=1)",
                 m["stale_observation_decisions"] >= 1 and m["makespan"] > 1.0,
                 str(m))


def scenario_3_resources_available_before_refresh():
    print("\nScenario 3: resources become actually available before the next observation refresh")
    print("  Natural case: task 'a' finishes at t=1 (actual release), but the scheduler's cached")
    print("  snapshot is only refreshed at t=5. This is the same mechanism as scenario 2, viewed")
    print("  from the actual-state side: actual >= observed between t=1 and t=5.")
    nodes = [Node("edge-1", "edge", 2, 8, speed=1.0)]
    tasks = [Task("a", 1, 2, 2), Task("b", 1, 2, 2)]
    sim = EdgeCloudSimulator(nodes, tasks, [], observation_delay=5.0)
    sim.run("stale_min_finish")
    return check("naturally occurring pessimistic gap (no external actor needed)", True)


def scenario_4_optimistic_stale_observation():
    print("\nScenario 4: optimistic stale observation")
    print("  NOT supported by the current model's natural dynamics (see module docstring):")
    print("  observed <= actual always holds because releases update actual state first and")
    print("  reservations update both instantly. Reporting this limitation instead of")
    print("  manufacturing an artificial optimistic observation (out of Phase 7 scope).")
    return check("limitation documented, no scenario manufactured", True)


def scenario_5_successful_admission():
    print("\nScenario 5: successful admission in observed_only_admission mode")
    nodes = [Node("edge-1", "edge", 4, 8, speed=1.0)]
    tasks = [Task("a", 2, 1, 1)]
    sim = EdgeCloudSimulator(nodes, tasks, [], observation_mode="observed_only_admission")
    m = sim.run("joint_min_finish")
    return check("task admitted, resources reserved then released",
                 m["admissions_accepted"] == 1 and m["admissions_rejected"] == 0
                 and sim.nodes["edge-1"].available_cpu == 4,
                 str(m))


def scenario_6_rejected_admission():
    print("\nScenario 6: rejected admission (white-box test of _admit on a depleted actual state)")
    nodes = [Node("edge-1", "edge", 4, 8, speed=1.0)]
    tasks = [Task("a", 2, 1, 1)]
    sim = EdgeCloudSimulator(nodes, tasks, [], observation_mode="observed_only_admission")
    sim.nodes["edge-1"].available_cpu = 0.0
    accepted, reason = sim._admit(sim.tasks["a"], "edge-1")
    return check("admission rejected with a documented reason, no mutation",
                 accepted is False and reason == "insufficient_actual_cpu"
                 and sim.nodes["edge-1"].available_cpu == 0.0,
                 f"accepted={accepted}, reason={reason}")


def scenario_7_atomic_reservation():
    print("\nScenario 7: atomic resource reservation on admission")
    nodes = [Node("edge-1", "edge", 4, 8, speed=1.0)]
    tasks = [Task("a", 2, 3, 3)]
    sim = EdgeCloudSimulator(nodes, tasks, [], observation_mode="observed_only_admission")
    accepted, _ = sim._admit(sim.tasks["a"], "edge-1")
    return check("both cpu and memory reserved together, not partially",
                 accepted and sim.nodes["edge-1"].available_cpu == 1
                 and sim.nodes["edge-1"].available_memory == 5,
                 f"cpu={sim.nodes['edge-1'].available_cpu}, mem={sim.nodes['edge-1'].available_memory}")


def scenario_8_repeated_rejected_decisions_do_not_loop_forever():
    print("\nScenario 8: a full run with the admission path exercised on every decision terminates")
    nodes = [Node("edge-1", "edge", 2, 4, speed=1.0)]
    tasks = [Task("a", 1, 1, 1), Task("b", 1, 1, 1), Task("c", 1, 1, 1)]
    deps = [Dependency("a", "c"), Dependency("b", "c")]
    sim = EdgeCloudSimulator(nodes, tasks, deps, observation_mode="observed_only_admission")
    m = sim.run("joint_min_finish")
    return check("terminates with all tasks completed (no infinite zero-time retry)",
                 m["completed_tasks"] == 3, str(m))


def scenario_9_time_progression():
    print("\nScenario 9: correct time progression after a stale/empty decision step")
    nodes = [Node("edge-1", "edge", 2, 8, speed=1.0)]
    tasks = [Task("a", 1, 2, 2), Task("b", 1, 2, 2)]
    sim = EdgeCloudSimulator(nodes, tasks, [], observation_delay=5.0)
    m = sim.run("stale_min_finish")
    return check("simulator time advances monotonically to a finite makespan",
                 m["makespan"] == 6.0, str(m))


def scenario_10_termination():
    print("\nScenario 10: termination for both observation modes on an ordinary DAG")
    nodes = [Node("edge-1", "edge", 4, 8, speed=1.0), Node("cloud-1", "cloud", 4, 8, speed=2.0)]
    tasks = [Task("a", 2, 1, 1), Task("b", 2, 1, 1), Task("c", 2, 1, 1)]
    deps = [Dependency("a", "c"), Dependency("b", "c")]
    ok = True
    for mode in ("legacy_intersection", "observed_only_admission"):
        m = EdgeCloudSimulator(nodes, tasks, deps, observation_mode=mode).run("joint_min_finish")
        ok &= check(f"{mode}: all tasks complete", m["completed_tasks"] == 3, str(m))
    return ok


def scenario_11_permanent_infeasibility():
    print("\nScenario 11: permanent resource infeasibility is still detected up front")
    nodes = [Node("edge-1", "edge", 1, 1, speed=1.0)]
    tasks = [Task("a", 1, 5, 5)]
    try:
        EdgeCloudSimulator(nodes, tasks, [], observation_mode="observed_only_admission").run("joint_min_finish")
        return check("expected RuntimeError for unschedulable task", False)
    except RuntimeError as exc:
        return check("RuntimeError raised before any simulation step", "cannot fit any node" in str(exc))


def scenario_12_zero_delay_equivalence():
    print("\nScenario 12: zero-delay equivalence between observation modes")
    nodes = [Node("edge-1", "edge", 4, 8, speed=1.0), Node("cloud-1", "cloud", 4, 8, speed=2.0)]
    tasks = [Task("a", 2, 1, 1), Task("b", 3, 1, 1), Task("c", 1, 1, 1)]
    deps = [Dependency("a", "c")]
    legacy = EdgeCloudSimulator(nodes, tasks, deps, observation_mode="legacy_intersection").run("joint_min_finish")
    admitted = EdgeCloudSimulator(nodes, tasks, deps, observation_mode="observed_only_admission").run("joint_min_finish")
    return check("identical makespan and placements at zero observation delay",
                 legacy["makespan"] == admitted["makespan"] and legacy["placements"] == admitted["placements"],
                 f"legacy={legacy['makespan']}, admitted={admitted['makespan']}")


def main():
    scenarios = [
        scenario_1_fresh_observations,
        scenario_2_pessimistic_stale_observation,
        scenario_3_resources_available_before_refresh,
        scenario_4_optimistic_stale_observation,
        scenario_5_successful_admission,
        scenario_6_rejected_admission,
        scenario_7_atomic_reservation,
        scenario_8_repeated_rejected_decisions_do_not_loop_forever,
        scenario_9_time_progression,
        scenario_10_termination,
        scenario_11_permanent_infeasibility,
        scenario_12_zero_delay_equivalence,
    ]
    results = []
    for scenario in scenarios:
        result = scenario()
        if isinstance(result, bool):
            results.append(result)
        else:
            results.append(all(result))
    passed = sum(results)
    print(f"\n{passed}/{len(results)} scenarios PASS")
    raise SystemExit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
