"""Phase 4 pilot experimental campaign: FCFS / SJF / min_finish / stale_min_finish
on real Pegasus-derived Montage sub-workflows.

This script does not modify the original dataset, the simulator, or any
scheduling policy. It:

1. Re-imports the original Montage dataset through
   ``Envs.wfcommons_importer.import_montage_workflow`` and verifies its
   SHA-256 hash against the recorded provenance in each workload manifest.
2. Reconstructs each pilot workload by re-running
   ``Envs.workflow_extractor.extract_connected_subgraph`` with the exact
   seed/target size recorded in its manifest, then checks the regenerated
   selected task IDs match the manifest exactly (end-to-end reproducibility
   check).
3. Loads a dedicated reference Edge-Cloud cluster
   (``configs/edge_cloud_pegasus.json``).
4. Runs a smoke test on one 10-task workload.
5. Runs the controlled pilot campaign (100 simulation runs total: 75 fresh
   observation runs for FCFS/SJF/min_finish over 25 workloads, plus 25
   exploratory stale_min_finish runs with a documented nonzero observation
   refresh interval).
6. Exports raw CSV results, run configuration/environment metadata, and a
   task-level trace for one representative workload.

Boundary-dependency assumption (documented, applied identically to every
policy and workload): tasks outside an extracted sub-workflow are not
simulated. Any input an included task would have received from an excluded
(boundary) parent is assumed already available at simulation time zero; no
producer task and no transfer delay are modeled for it. This is the same
assumption already recorded in each workload's
``external_input_assumption`` field and is not altered here.
"""

import csv
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from Envs.edge_cloud_simulator import EdgeCloudSimulator
from Envs.wfcommons_importer import import_montage_workflow
from Envs.workflow_extractor import compute_source_hash, extract_connected_subgraph
from edge_cloud_experiment import load_config

DATASET_PATH = Path("datasets/pegasus/montage.json")
MANIFEST_ROOT = Path("datasets/pegasus/workloads")
CLUSTER_CONFIG_PATH = Path("configs/edge_cloud_pegasus.json")
OUTPUT_ROOT = Path("results/pegasus_pilot")
RESOURCE_SEED = 7

# Nonzero observation refresh interval for stale_min_finish.
# Justification: across the 25 small pilot workloads the mean task duration
# is ~9.4s (total_runtime_seconds / actual_size from pilot_summary.csv,
# averaged over the 10/20/30/40/50-task workloads). An observation refresh
# interval of 5.0s is therefore smaller than a typical task duration (so the
# scheduler still observes meaningful state changes) but large enough that,
# with several tasks becoming ready within one window, the scheduler
# frequently acts on resource/finish-time estimates that are already stale
# by the time a decision is made -- the effect this exploratory run is meant
# to expose.
OBSERVATION_DELAY_SECONDS = 5.0

SMALL_SIZES = (10, 20, 30, 40, 50)
SEEDS = (1, 2, 3, 4, 5)
FRESH_POLICIES = ("fcfs", "sjf", "min_finish")


def _workflow_id(size, seed):
    return f"montage-sub-{size}-seed{seed}"


def _manifest_path(size, seed):
    return MANIFEST_ROOT / str(size) / f"seed{seed}.json"


def reconstruct_workload(size, seed, imported, dataset_hash):
    """Re-run the extractor with the manifest's recorded parameters and
    verify the result matches the stored manifest exactly."""
    manifest = json.loads(_manifest_path(size, seed).read_text(encoding="utf-8"))
    provenance = manifest["provenance"]
    if provenance["source_dataset_sha256"] != dataset_hash:
        raise RuntimeError(
            f"dataset hash mismatch for {_workflow_id(size, seed)}: "
            f"manifest={provenance['source_dataset_sha256']} actual={dataset_hash}"
        )
    extracted = extract_connected_subgraph(
        imported, DATASET_PATH, provenance["target_task_count"], provenance["extraction_seed"]
    )
    actual_ids = [t.task_id for t in extracted.tasks]
    if actual_ids != list(provenance["selected_task_ids"]):
        raise RuntimeError(
            f"reconstruction mismatch for {_workflow_id(size, seed)}: "
            f"selected task IDs differ from manifest"
        )
    return extracted


def run_one(workflow_id, extracted, nodes, links, policy, observation_delay):
    """Run one simulation on an independent copy of nodes/tasks/dependencies
    so no state leaks between runs sharing the same workload."""
    sim_nodes = [replace(n) for n in nodes]
    sim_tasks = [replace(t) for t in extracted.tasks]
    sim_deps = [replace(d) for d in extracted.dependencies]
    simulator = EdgeCloudSimulator(
        sim_nodes, sim_tasks, sim_deps, links=dict(links), observation_delay=observation_delay
    )
    start_wall = time.perf_counter()
    status = "ok"
    error = ""
    metrics = None
    try:
        metrics = simulator.run(policy=policy)
    except Exception as exc:  # noqa: BLE001 - we want to record failures, not hide them
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
    wall_time = time.perf_counter() - start_wall
    return simulator, metrics, status, error, wall_time


def smoke_test(imported, dataset_hash, nodes, links):
    print("=== TASK 5: smoke test (montage-sub-10-seed1) ===")
    extracted = reconstruct_workload(10, 1, imported, dataset_hash)
    workflow_id = _workflow_id(10, 1)
    for policy in ("fcfs", "sjf", "min_finish"):
        simulator, metrics, status, error, wall_time = run_one(
            workflow_id, extracted, nodes, links, policy, observation_delay=0.0
        )
        assert status == "ok", f"{policy} failed: {error}"
        assert metrics["completed_tasks"] == len(extracted.tasks), (
            f"{policy}: completed={metrics['completed_tasks']} expected={len(extracted.tasks)}"
        )
        for node_id, state in simulator.nodes.items():
            assert state.available_cpu <= state.spec.cpu_capacity + 1e-9
            assert state.available_memory <= state.spec.memory_capacity + 1e-9
            assert state.available_cpu >= -1e-9
            assert state.available_memory >= -1e-9
        for dep in extracted.dependencies:
            parent_finish = metrics["task_finish_times"][dep.parent]
            child_start = metrics["task_start_times"][dep.child]
            assert child_start + 1e-9 >= parent_finish, (
                f"{policy}: dependency {dep.parent}->{dep.child} violated: "
                f"child starts at {child_start} before parent finishes at {parent_finish}"
            )
        all_times = list(metrics["task_start_times"].values()) + list(metrics["task_finish_times"].values())
        assert all(t >= 0 and t == t and t != float("inf") for t in all_times), "non-finite or negative event time"
        assert metrics["makespan"] == max(metrics["task_finish_times"].values())
        print(
            f"  policy={policy:12s} tasks={metrics['completed_tasks']:3d} "
            f"edges={len(extracted.dependencies):3d} makespan={metrics['makespan']:8.3f}s "
            f"comm_delay={metrics['communication_delay']:8.3f}s "
            f"transferred={metrics['transferred_bytes']:.0f}B wall={wall_time*1000:.2f}ms"
        )
        print(f"    placements: {metrics['placements']}")
        print(f"    start_times: {metrics['task_start_times']}")
        print(f"    finish_times: {metrics['task_finish_times']}")

    # Zero-delay equivalence check: stale_min_finish with observation_delay=0
    # must select identical placements/times to min_finish, since both use
    # exactly the same estimated_finish criterion in
    # Envs/edge_cloud_simulator.py and differ only in observation_delay.
    _, metrics_mf, _, _, _ = run_one(workflow_id, extracted, nodes, links, "min_finish", 0.0)
    _, metrics_smf, _, _, _ = run_one(workflow_id, extracted, nodes, links, "stale_min_finish", 0.0)
    assert metrics_mf["placements"] == metrics_smf["placements"]
    assert metrics_mf["task_start_times"] == metrics_smf["task_start_times"]
    assert metrics_mf["makespan"] == metrics_smf["makespan"]
    print("  zero-delay equivalence check (min_finish vs stale_min_finish @ delay=0): PASS")
    print("Smoke test PASSED.\n")


def main():
    imported = import_montage_workflow(DATASET_PATH, resource_seed=RESOURCE_SEED)
    dataset_hash = compute_source_hash(DATASET_PATH)
    nodes, _, _, links = load_config(CLUSTER_CONFIG_PATH)

    smoke_test(imported, dataset_hash, nodes, links)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    results_rows = []
    representative_trace = None
    representative_id = _workflow_id(10, 1)
    experiment_id = 0

    print("=== TASK 6: controlled pilot campaign ===")
    for size in SMALL_SIZES:
        for seed in SEEDS:
            workflow_id = _workflow_id(size, seed)
            extracted = reconstruct_workload(size, seed, imported, dataset_hash)
            provenance = extracted.provenance

            for policy in FRESH_POLICIES:
                experiment_id += 1
                simulator, metrics, status, error, wall_time = run_one(
                    workflow_id, extracted, nodes, links, policy, observation_delay=0.0
                )
                results_rows.append(_result_row(
                    experiment_id, workflow_id, dataset_hash, provenance,
                    policy, 0.0, metrics, status, error, wall_time, len(extracted.tasks)
                ))
                if workflow_id == representative_id and policy == "min_finish" and metrics:
                    representative_trace = simulator.trace

            # Exploratory stale_min_finish run with nonzero observation delay.
            experiment_id += 1
            simulator, metrics, status, error, wall_time = run_one(
                workflow_id, extracted, nodes, links, "stale_min_finish",
                observation_delay=OBSERVATION_DELAY_SECONDS,
            )
            results_rows.append(_result_row(
                experiment_id, workflow_id, dataset_hash, provenance,
                "stale_min_finish", OBSERVATION_DELAY_SECONDS, metrics, status, error,
                wall_time, len(extracted.tasks)
            ))
            print(f"  {workflow_id}: 4 runs completed")

    assert experiment_id == 100, f"expected 100 runs, got {experiment_id}"

    _write_results_csv(results_rows)
    _write_trace_csv(representative_trace, representative_id)
    _write_run_metadata(dataset_hash)

    print(f"\nWrote {len(results_rows)} rows to {OUTPUT_ROOT / 'pilot_results.csv'}")
    failed = [r for r in results_rows if r["status"] != "ok"]
    print(f"Failed runs: {len(failed)}")


def _result_row(experiment_id, workflow_id, dataset_hash, provenance, policy,
                 observation_delay, metrics, status, error, wall_time, task_count):
    ok = status == "ok" and metrics is not None
    completed = metrics["completed_tasks"] if ok else 0
    completion_rate = completed / task_count if task_count else 0.0
    cpu_util = None
    mem_util = None
    if ok and metrics["node_utilization"]:
        cpu_values = [v["cpu"] for v in metrics["node_utilization"].values()]
        mem_values = [v["memory"] for v in metrics["node_utilization"].values()]
        cpu_util = sum(cpu_values) / len(cpu_values)
        mem_util = sum(mem_values) / len(mem_values)
    return {
        "experiment_id": experiment_id,
        "workflow_id": workflow_id,
        "source_dataset_sha256": dataset_hash,
        "extraction_seed": provenance.extraction_seed,
        "resource_seed": provenance.resource_assignment_seed,
        "task_count": task_count,
        "edge_count": provenance.preserved_edge_count,
        "dag_depth": provenance.dag_depth,
        "policy": policy,
        "observation_delay_seconds": observation_delay,
        "cluster_config": str(CLUSTER_CONFIG_PATH),
        "makespan_seconds": metrics["makespan"] if ok else "",
        "completed_tasks": completed,
        "completion_rate": completion_rate,
        "communication_delay_seconds": metrics["communication_delay"] if ok else "",
        "transferred_bytes": metrics["transferred_bytes"] if ok else "",
        "stale_observation_decisions": metrics["stale_observation_decisions"] if ok else "",
        "observation_wait_time_seconds": metrics["observation_wait_time"] if ok else "",
        "mean_cpu_utilization": cpu_util if cpu_util is not None else "",
        "mean_memory_utilization": mem_util if mem_util is not None else "",
        "simulation_wall_clock_seconds": wall_time,
        "status": status,
        "error": error,
    }


def _write_results_csv(rows):
    path = OUTPUT_ROOT / "pilot_results.csv"
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_trace_csv(trace, workflow_id):
    if not trace:
        return
    path = OUTPUT_ROOT / f"trace_{workflow_id}_min_finish.csv"
    fieldnames = sorted({key for event in trace for key in event})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for event in trace:
            writer.writerow(event)


def _git_info():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except Exception:  # noqa: BLE001
        commit, dirty = "unknown", None
    return commit, dirty


def _package_version(name):
    try:
        module = __import__(name)
        return getattr(module, "__version__", "unknown")
    except ImportError:
        return "not installed"


def _write_run_metadata(dataset_hash):
    commit, dirty = _git_info()
    metadata = {
        "description": "Phase 4 pilot experimental campaign metadata",
        "dataset_path": str(DATASET_PATH),
        "dataset_sha256": dataset_hash,
        "cluster_config": str(CLUSTER_CONFIG_PATH),
        "resource_profile_seed": RESOURCE_SEED,
        "observation_delay_seconds_stale_min_finish": OBSERVATION_DELAY_SECONDS,
        "workload_sizes": list(SMALL_SIZES),
        "seeds_per_size": list(SEEDS),
        "fresh_policies": list(FRESH_POLICIES),
        "exploratory_policy": "stale_min_finish",
        "total_runs": 100,
        "git_commit": commit,
        "git_dirty": dirty,
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": _package_version("numpy"),
        "matplotlib_version": _package_version("matplotlib"),
        "execution_commands": [
            "python run_montage_pilot_experiments.py",
        ],
        "boundary_dependency_assumption": (
            "Boundary parent tasks are excluded from the simulated workflow. "
            "Any input an included child task would have received from an "
            "excluded parent is assumed already available at simulation "
            "time zero (no producer task, no transfer delay simulated). "
            "Applied identically to every policy and every workload."
        ),
    }
    path = OUTPUT_ROOT / "run_metadata.json"
    path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
